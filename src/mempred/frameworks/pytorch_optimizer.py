"""PyTorch / DeepSpeed / Megatron optimizer state initialization, temp scratch, and zero_grad."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config import TrainingPlan
from ..graph import MemoryGraph
from ..schema import ModelManifest, StaticLedger, dtype_width
from .base import LedgerRuntime, RuntimeHookExecutor


class OptimizerRuntime:
    """Model-agnostic optimizer runtime covering lazy Step-1 state init and update scratch."""

    def __init__(
        self,
        graph: MemoryGraph,
        manifest: ModelManifest,
        plan: TrainingPlan,
        ledger: StaticLedger,
        hooks: Optional[RuntimeHookExecutor] = None,
    ) -> None:
        self.g = graph
        self.manifest = manifest
        self.p = plan
        self.rs = plan.resolved_runtime_spec()
        self.ledger = ledger
        self.hooks = hooks
        self.initialized = False
        self.source_main_grad = False
        self.moment_blocks: List[int] = []

    def step(
        self,
        unit_runtime: Optional[LedgerRuntime],
        param_blocks: Optional[Dict[str, int]] = None,
    ) -> None:
        self.g.phase = "optimizer"
        self.g.microbatch = 0

        if self.hooks is not None:
            self.hooks.run("optimizer_step", module="optimizer")

        if self.p.effective_cpu_offload_optimizer:
            self.g.emit(
                f"cpu.{self.p.optimizer}.step",
                module="optimizer",
                external=True,
            )
            if self.hooks is not None:
                self.hooks.release("optimizer_step", module="optimizer")
            return

        grad_inputs: List[int] = []
        if unit_runtime:
            grad_inputs.extend(bid for bids in unit_runtime.accum_grads.values() for bid in bids)
            if unit_runtime.resident_grad_bufs:
                grad_inputs.extend(unit_runtime.resident_grad_bufs.values())
        main_copy = None
        # The built-in Core baselines consume the local main_grad view before Adam.
        # Explicit event programs describe this conversion themselves.
        if ((self.source_main_grad or self.rs.framework in ("mindspeed", "megatron_core"))
                and self.p.master_dtype == "fp32"
                and self.p.effective_persistent_grad_buffer and not hasattr(unit_runtime, "rules")
                and self.ledger.y2_master and grad_inputs):
            if (self.p.main_grad_dtype or self.p.grad_dtype) == "fp32":
                self.g.emit("optimizer.main_grad.alias", module="optimizer", inputs=grad_inputs, external=True)
            else:
                main_copy = self.g.temp("optimizer.main_grad.float", self.ledger.y2_master, module="optimizer",
                                        inputs=grad_inputs, category="gradient", dtype="fp32",
                                        external=True, pinned=True)
                grad_inputs = [main_copy]
        per_param_mode = self.p.sharding_strategy == "none" and self.rs.param_shard_mode == "auto"

        # Step 1 cold state creation (Y3 moments become resident on device)
        if not self.initialized:
            if per_param_mode:
                for entry in self.ledger.entries:
                    if entry.category_y == "Y3_optimizer" and entry.nbytes > 0:
                        pname = entry.name[:-len(".opt_state")] if entry.name.endswith(".opt_state") else entry.name
                        if self.p.optimizer.startswith("adamw"):
                            half = entry.nbytes // 2
                            bids = self.g.emit(
                                f"adam_init_state:{pname}",
                                module=pname.split(".")[0],
                                inputs=grad_inputs[:1],
                                outputs=[
                                    (f"adam.m.{pname}", "moment", half, entry.shape, entry.dtype),
                                    (f"adam.v.{pname}", "moment", entry.nbytes - half, entry.shape, entry.dtype),
                                ],
                                external=True,
                                resident=True,
                            )
                        else:
                            bids = self.g.emit(
                                f"opt_init:{pname}",
                                module=pname.split(".")[0],
                                inputs=grad_inputs[:1],
                                outputs=[(entry.name, "moment", entry.nbytes, entry.shape, entry.dtype)],
                                external=True,
                                resident=True,
                            )
                        self.moment_blocks.extend(bids)
            else:
                for uname, gdata in self.ledger.group_bytes.items():
                    if gdata["moment"] > 0:
                        if "optimizer_elements" in gdata and self.p.optimizer.startswith("adamw"):
                            elements = gdata["optimizer_elements"]
                            labels = ("m", "v", "max_v") if self.p.amsgrad else ("m", "v")
                            outputs = [(f"{uname}.{label}", "moment", elements * dtype_width(self.p.moment_dtype),
                                        (elements,), self.p.moment_dtype) for label in labels]
                        else:
                            half = gdata["moment"] // 2
                            outputs = [
                                (f"{uname}.m", "moment", half, (gdata["shard_elements"],), self.p.moment_dtype),
                                (f"{uname}.v", "moment", gdata["moment"] - half, (gdata["shard_elements"],), self.p.moment_dtype),
                            ]
                        g_in = list(unit_runtime.accum_grads.get(uname, ())) if unit_runtime else []
                        if not g_in and unit_runtime:
                            g_in = list(unit_runtime.resident_grad_by_unit.get(uname, ()))
                        bids = self.g.emit(
                            f"adam.init_state.{uname}",
                            module=uname,
                            inputs=g_in,
                            outputs=outputs,
                            external=True,
                            resident=True,
                        )
                        self.moment_blocks.extend(bids)
            self.initialized = True

        if param_blocks:
            weight_inputs = list(param_blocks.values())
        elif unit_runtime:
            weight_inputs = [bid for bids in unit_runtime.resident_weights.values() for bid in bids]
        else:
            weight_inputs = []

        opt_mode = self.rs.optimizer_temp_mode
        if opt_mode == "auto":
            if self.p.optimizer == "adamw_foreach":
                opt_mode = "foreach_1x"
            elif self.p.optimizer == "adamw_single":
                opt_mode = "single_per_param"
            else:
                opt_mode = "fused_0x"

        if opt_mode == "foreach_1x" and self.ledger.y3_optimizer > 0:
            if per_param_mode:
                tmp_ids: List[int] = []
                for entry in self.ledger.entries:
                    if entry.category_y == "Y3_optimizer" and entry.nbytes > 0:
                        pname = entry.name[:-len(".opt_state")] if entry.name.endswith(".opt_state") else entry.name
                        sz = entry.nbytes // (3 if self.p.amsgrad else 2)
                        tid = self.g.temp(
                            f"adam._foreach_sqrt:{pname}",
                            sz,
                            module=pname.split(".")[0],
                            inputs=grad_inputs[:1],
                            category="optimizer_temp",
                            shape=entry.shape,
                            dtype=entry.dtype,
                            external=True,
                            pinned=True,
                        )
                        if tid is not None:
                            tmp_ids.append(tid)
                self.g.emit(
                    "adam._multi_tensor_adam_update_and_free_temps",
                    module="optimizer",
                    inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs, *tmp_ids],
                    free_ids=tmp_ids,
                    external=True,
                )
            else:
                scratch_bytes = self.ledger.y3_optimizer // (3 if self.p.amsgrad else 2)
                self.g.emit(
                    "adamw._foreach_sqrt_and_update",
                    module="optimizer",
                    inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs],
                    outputs=[("adamw.foreach_sqrt", "optimizer_temp", scratch_bytes, (scratch_bytes,), self.p.moment_dtype)],
                    external=True,
                )
        elif opt_mode == "single_per_param" and self.ledger.y3_optimizer > 0:
            largest = max(
                (e.nbytes // (3 if self.p.amsgrad else 2) for e in self.ledger.entries if e.category_y == "Y3_optimizer"),
                default=0,
            )
            self.g.emit(
                "adamw.single_tensor_step",
                module="optimizer",
                inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs],
                outputs=[("adamw.single_tmp", "optimizer_temp", largest, (largest,), self.p.moment_dtype)],
                external=True,
            )
        elif opt_mode == "flat_single_2x_plus_fp32_grad" and self.ledger.y3_optimizer > 0:
            # Flat partitioned optimizer step (DeepSpeed ZeRO-1/2/3):
            # Convert/prepare FP32 sub-group grad (releasing dynamic non-resident BF16 grads if any) + single-tensor Adam (sqrt + denom)
            mult = 3 if self.p.amsgrad else 2
            opt_sharded_elems = self.ledger.y3_optimizer // max(1, dtype_width(self.p.moment_dtype) * mult)
            fp32_grad_bytes = opt_sharded_elems * 4
            free_dyn = [
                bid
                for bid in grad_inputs
                if not self.g.blocks[bid].resident and not self.g.blocks[bid].released
            ]
            fg_id = self.g.temp(
                "zero._prepare_fp32_grad_for_sub_group",
                fp32_grad_bytes,
                module="optimizer",
                inputs=grad_inputs,
                category="optimizer_temp",
                shape=(opt_sharded_elems,),
                dtype="fp32",
                external=True,
                pinned=True,
                free_ids=free_dyn,
            )
            if free_dyn and unit_runtime:
                unit_runtime.accum_grads.clear()
            adam_tmp = self.g.temp(
                "adam._single_tensor_adam_flat",
                2 * fp32_grad_bytes,
                module="optimizer",
                inputs=[*self.moment_blocks, fg_id],
                category="optimizer_temp",
                shape=(opt_sharded_elems,),
                dtype="fp32",
                external=True,
                pinned=True,
            )
            self.g.emit(
                "zero.optimizer_step_free_temps",
                module="optimizer",
                inputs=[*weight_inputs, fg_id, adam_tmp],
                free_ids=[fg_id, adam_tmp],
                external=True,
            )
        else:
            self.g.emit(
                f"{self.p.optimizer}.step",
                module="optimizer",
                inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs],
                external=True,
            )

        if main_copy is not None:
            self.g.release("optimizer.release_main_grad_copy", [main_copy], module="optimizer", external=True)
        if self.hooks is not None:
            self.hooks.release("optimizer_step", module="optimizer")

    def zero_grad(self, unit_runtime: Optional[LedgerRuntime]) -> None:
        self.g.phase = "zero_grad"
        if self.hooks is not None:
            self.hooks.run("zero_grad", module="optimizer")
        if (self.p.zero_grad_set_to_none or self.rs.separate_param_grad_copy) and not self.p.cpu_offload_params:
            if unit_runtime and unit_runtime.accum_grads:
                all_grad_ids = [bid for bids in unit_runtime.accum_grads.values() for bid in bids]
                self.g.release(
                    "optimizer.zero_grad(set_to_none=True)",
                    all_grad_ids,
                    module="optimizer",
                    external=True,
                )
                unit_runtime.accum_grads.clear()
        if self.hooks is not None:
            self.hooks.release("zero_grad", module="optimizer")
