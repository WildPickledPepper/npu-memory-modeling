"""Off-graph runtime builders: FSDP2/HSDP/ZeRO, ActivationOffload, EP All-to-All, Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import TrainingPlan
from .graph import MemoryGraph
from .schema import ModelSpec, StaticLedger, dtype_width


@dataclass(frozen=True)
class WrapUnit:
    name: str
    compute_elements: int
    shard_elements: int
    weight_bytes: int
    master_bytes: int
    moment_bytes: int
    grad_bytes: int
    trainable_elements: int = 0
    trainable_shard_elements: int = 0
    is_expert_only: bool = False
    is_trainable: bool = True

    def compute_bytes(self, compute_dtype: str) -> int:
        return self.compute_elements * dtype_width(compute_dtype)

    def trainable_bytes(self, dtype: str) -> int:
        elems = self.trainable_elements if self.is_trainable else 0
        return elems * dtype_width(dtype)

    def reduce_bytes(self, reduce_dtype: str) -> int:
        elems = self.trainable_elements if (self.is_trainable and self.trainable_elements > 0) else self.compute_elements
        return elems * dtype_width(reduce_dtype)

    def shard_reduce_bytes(self, reduce_dtype: str) -> int:
        elems = (
            self.trainable_shard_elements
            if (self.is_trainable and self.trainable_shard_elements > 0)
            else self.shard_elements
        )
        return elems * dtype_width(reduce_dtype)

    def shard_grad_bytes(self, grad_dtype: str) -> int:
        elems = (
            self.trainable_shard_elements
            if (self.is_trainable and self.trainable_shard_elements > 0)
            else self.shard_elements
        )
        return elems * dtype_width(grad_dtype)


def build_wrap_units(model: ModelSpec, plan: TrainingPlan, ledger: StaticLedger) -> Dict[str, WrapUnit]:
    """Group model parameters into FSDP/ZeRO runtime units matching wrap granularity."""
    units: Dict[str, WrapUnit] = {}
    groups = ledger.group_bytes
    w_width = dtype_width(plan.weight_dtype)

    for grp, gdata in groups.items():
        if grp == "ple_ngram" and plan.vp_host_by_cpu:
            continue
        is_tr = gdata["gradient_capacity"] > 0 or (
            plan.trainable_scope == "full" and gdata["trainable_compute_elements"] > 0
        )
        units[grp] = WrapUnit(
            name=grp,
            compute_elements=gdata["compute_elements"],
            shard_elements=gdata["shard_elements"],
            weight_bytes=gdata["weight_capacity"] if gdata["weight_capacity"] else gdata["compute_elements"] * w_width,
            master_bytes=gdata["master_capacity"],
            moment_bytes=gdata["moment_capacity"],
            grad_bytes=gdata["gradient_capacity"],
            trainable_elements=gdata.get("trainable_compute_elements", gdata["compute_elements"]),
            trainable_shard_elements=gdata.get("trainable_shard_elements", gdata["shard_elements"]),
            is_expert_only=grp.endswith(".experts"),
            is_trainable=is_tr,
        )
    return units


class FSDP2Runtime:
    """Models FSDP2 / HSDP / ZeRO unshard, prefetch, async reduce-scatter, and CPU offload."""

    def __init__(
        self,
        graph: MemoryGraph,
        model: ModelSpec,
        plan: TrainingPlan,
        ledger: StaticLedger,
        units: Dict[str, WrapUnit],
    ) -> None:
        self.g = graph
        self.m = model
        self.p = plan
        self.ledger = ledger
        self.units = units
        self.resident_weights: Dict[str, int] = {}
        self.resident_moments: Dict[str, int] = {}
        self.resident_grad_bufs: Dict[str, int] = {}
        self.accum_grads: Dict[str, List[int]] = {}
        self.pending_hsdp_shards: Dict[str, int] = {}
        self._pending_async_reduce: List[int] = []
        self._active_unsharded: Dict[str, List[int]] = {}

    def emit_init(self) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Emit resident static blocks matching StaticLedger Y1..Y7 exactly."""
        self.g.phase = "init"
        self.g.step = 0
        self.g.microbatch = 0

        param_blocks: Dict[str, int] = {}
        buffer_blocks: Dict[str, int] = {}

        # 1. Y6: other resident buffers
        if self.ledger.y6_other_buffer > 0:
            self.g.emit(
                "init.runtime_buffers",
                module="runtime",
                outputs=[("runtime.base_buffers", "other_buffer", self.ledger.y6_other_buffer, (self.ledger.y6_other_buffer,), "uint8")],
                external=True,
                resident=True,
            )

        # 2. Y5: persistent model buffers
        for entry in self.ledger.entries:
            if entry.category_y == "Y5_model_buffer" and entry.nbytes > 0:
                bid = self.g.emit(
                    f"init_buffer:{entry.name}",
                    module=entry.name.split(".")[0],
                    outputs=[(entry.name, "model_buffer", entry.nbytes, entry.shape, entry.dtype)],
                    external=True,
                    resident=True,
                )[0]
                buffer_blocks[entry.name] = bid

        # 3. Y1 + Y2 + Y7: resident weights, masters, padding/quant metadata per module group
        if not self.p.cpu_offload_params:
            by_grp: Dict[str, List] = {}
            for entry in self.ledger.entries:
                if entry.category_y in ("Y1_weight", "Y2_master", "Y7_padding_meta") and entry.nbytes > 0:
                    by_grp.setdefault(entry.name.split(".")[0] if self.m.architecture_family == "resnet" else entry.name, []).append(entry)

            # For ResNet / SimpleTransformer, keep per-parameter resident blocks so autograd graph maps directly
            if self.m.architecture_family == "resnet":
                for entry in self.ledger.entries:
                    if entry.category_y in ("Y1_weight", "Y2_master", "Y7_padding_meta") and entry.nbytes > 0:
                        cat = "weight" if entry.category_y == "Y1_weight" else ("master" if entry.category_y == "Y2_master" else "metadata_padding")
                        bid = self.g.emit(
                            f"init_param:{entry.name}",
                            module=entry.name.split(".")[0],
                            outputs=[(entry.name, cat, entry.nbytes, entry.shape, entry.dtype)],
                            external=True,
                            resident=True,
                        )[0]
                        param_blocks[entry.name] = bid
            else:
                # Group by WrapUnit name via ledger.group_bytes for clean Transformer/MoE init
                for uname, gdata in self.ledger.group_bytes.items():
                    outs = []
                    if gdata["weight"] > 0:
                        outs.append((f"{uname}.weight_shard", "weight", gdata["weight"], (gdata["shard_elements"],), self.p.weight_dtype))
                    if gdata["master"] > 0:
                        outs.append((f"{uname}.master_shard", "master", gdata["master"], (gdata["shard_elements"],), self.p.master_dtype))
                    if gdata["padding"] > 0:
                        outs.append((f"{uname}.pad_meta", "metadata_padding", gdata["padding"], (gdata["padding"],), "uint8"))
                    if outs:
                        bids = self.g.emit(f"init.{uname}", module=uname, outputs=outs, external=True, resident=True)
                        self.resident_weights[uname] = bids[0]

        # 4. Y4: persistent resident gradient buffers (if set_to_none=False or greedy budget)
        for entry in self.ledger.entries:
            if entry.category_y == "Y4_grad_buffer" and entry.nbytes > 0:
                bid = self.g.emit(
                    f"init_grad_buf:{entry.name}",
                    module=entry.name.split(".")[0],
                    outputs=[(entry.name, "gradient", entry.nbytes, entry.shape, entry.dtype)],
                    external=True,
                    resident=True,
                )[0]
                self.resident_grad_bufs[entry.name] = bid

        if self.p.init_workspace_bytes > 0:
            self.g.temp(
                "init.workspace",
                self.p.init_workspace_bytes,
                module="runtime",
                category="workspace",
                dtype="uint8",
                external=True,
            )

        return param_blocks, buffer_blocks

    def _effective_shards_for_unit(self, uname: str) -> int:
        if self.p.sharding_strategy in ("none", "ddp", "zero1", "zero2"):
            return 1
        return self.p.fsdp_size

    def unshard(self, uname: str, *, prefetch: bool = False, keep_comm: bool = False) -> Tuple[List[int], List[int]]:
        """Unshard a FSDP/ZeRO unit for forward/backward. Returns (all_weight_ids, comm_only_ids)."""
        if uname not in self.units:
            return [], []
        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        comp_bytes = unit.compute_bytes(self.p.compute_dtype)
        shard_comp_bytes = unit.shard_elements * dtype_width(self.p.compute_dtype)

        local_ids: List[int] = []
        if uname in self.resident_weights:
            local_ids.append(self.resident_weights[uname])

        staging_id: Optional[int] = None
        if self.p.cpu_offload_params:
            staging_id = self.g.temp(
                f"h2d.staging.{uname}",
                shard_comp_bytes,
                module=uname,
                category="staging",
                dtype=self.p.compute_dtype,
                external=True,
            )
            local_ids = [staging_id] if staging_id is not None else []
        elif self.p.compute_dtype != self.p.weight_dtype and local_ids:
            cast_id = self.g.temp(
                f"cast.{uname}",
                shard_comp_bytes,
                module=uname,
                inputs=local_ids,
                category="gathered_weight",
                dtype=self.p.compute_dtype,
                external=True,
            )
            if cast_id is not None:
                local_ids = [cast_id]

        if shards <= 1:
            return local_ids, []

        op_prefix = "prefetch" if prefetch else "all_gather"
        comm_id = self.g.temp(
            f"fsdp.{op_prefix}.{uname}",
            comp_bytes,
            module=uname,
            inputs=local_ids,
            category="comm_buffer",
            dtype=self.p.compute_dtype,
            external=True,
            pinned=True,
        )
        out_id = self.g.temp(
            f"fsdp.alloc_all_gather_outputs.{uname}",
            comp_bytes,
            module=uname,
            inputs=[comm_id] if comm_id is not None else local_ids,
            category="gathered_weight",
            dtype=self.p.compute_dtype,
            external=True,
            pinned=True,
        )
        if comm_id is not None and not self.p.all_gather_dual_buffer and not keep_comm:
            self.g.release(f"fsdp.free_ag_comm.{uname}", [comm_id], module=uname, external=True)
            comm_list: List[int] = []
        else:
            comm_list = [comm_id] if comm_id is not None else []

        weight_ids = [x for x in (out_id,) if x is not None]
        self._active_unsharded[uname] = [*weight_ids, *comm_list]
        return weight_ids, comm_list

    def prefetch_unit(self, uname: str) -> List[int]:
        """Prefetch a unit's AllGather buffer during backward (e.g. S2 bwd_prefetch=1)."""
        if uname not in self.units:
            return []
        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        if shards <= 1:
            return []
        comp_bytes = unit.compute_bytes(self.p.compute_dtype)
        bid = self.g.temp(
            f"fsdp.bwd_prefetch.{uname}",
            comp_bytes,
            module=uname,
            category="comm_buffer",
            dtype=self.p.compute_dtype,
            external=True,
            pinned=True,
        )
        return [bid] if bid is not None else []

    def reshard(self, uname: str, weight_ids: List[int], comm_ids: Optional[List[int]] = None, *, release_comm: bool = True) -> None:
        to_free = [bid for bid in weight_ids if not self.g.blocks[bid].resident]
        if release_comm and comm_ids:
            to_free.extend(bid for bid in comm_ids if not self.g.blocks[bid].resident)
        if uname in self._active_unsharded:
            if release_comm:
                self._active_unsharded.pop(uname, None)
            else:
                self._active_unsharded[uname] = [bid for bid in (comm_ids or []) if not self.g.blocks[bid].resident]
        if to_free:
            self.g.release(f"fsdp.reshard.{uname}", to_free, module=uname, external=True)

    def post_backward(
        self,
        uname: str,
        full_grad_ids: List[int],
        weight_ids: List[int],
        *,
        comm_ids: Optional[List[int]] = None,
        prefetched_ids: Optional[List[int]] = None,
        hold_async_reduce: bool = True,
    ) -> None:
        """Execute post-backward ReduceScatter / HSDP / Offload / NPU grad accumulation."""
        if uname not in self.units:
            return
        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        reduce_bytes = unit.reduce_bytes(self.p.reduce_dtype)
        shard_red_bytes = unit.shard_reduce_bytes(self.p.reduce_dtype)
        shard_grad_bytes = unit.shard_grad_bytes(self.p.grad_dtype)

        # Free forward/backward unpacked weights + comm buffers + prefetched handle if present (never resident blocks)
        raw_release: List[int] = [*weight_ids, *(comm_ids or []), *(prefetched_ids or [])]
        if uname in self._active_unsharded:
            raw_release.extend(self._active_unsharded.pop(uname))
        release_on_enter = [bid for bid in raw_release if not self.g.blocks[bid].resident]

        if not full_grad_ids and not unit.is_trainable:
            self.g.release(f"fsdp.reshard_frozen.{uname}", release_on_enter, module=uname, external=True)
            return
        if not full_grad_ids:
            self.g.release(f"fsdp.reshard_empty.{uname}", release_on_enter, module=uname, external=True)
            return

        # 1. Reshard unpacked weights before allocating FP32 ReduceScatter buffer (matches FSDP2 post_backward)
        if release_on_enter:
            self.g.release(f"fsdp.reshard_bwd.{uname}", release_on_enter, module=uname, external=True)

        # 2. Allocate ReduceScatter staging buffer (_to_dtype_if_needed / pack) BEFORE waiting on previous async reduce
        rs_buf: Optional[int] = None
        if shards > 1 or self.p.compute_dtype != self.p.reduce_dtype or self.p.world_size > shards:
            rs_buf = self.g.temp(
                f"fsdp.foreach_reduce.{uname}",
                reduce_bytes,
                module=uname,
                inputs=full_grad_ids,
                category="comm_buffer",
                dtype=self.p.reduce_dtype,
                external=True,
                pinned=True,
            )

        # 3. Drain previous unit's async reduce-scatter stream only on heavy collective units
        heavy_unit = unit.compute_elements > self.m.hidden_size * 4
        if self._pending_async_reduce and heavy_unit:
            self.g.release(
                f"fsdp.async_reduce_complete.{uname}",
                list(self._pending_async_reduce),
                module=uname,
                external=True,
            )
            self._pending_async_reduce.clear()

        # 4. Allocate ReduceScatter output shard (free full_grad once packed & reduced)
        shard_outs: List[int] = []
        if shards > 1:
            sb = self.g.temp(
                f"fsdp.reduce_scatter.{uname}",
                shard_red_bytes,
                module=uname,
                inputs=[rs_buf] if rs_buf is not None else full_grad_ids,
                category="grad_shard",
                dtype=self.p.reduce_dtype,
                external=True,
                pinned=True,
                free_ids=full_grad_ids,
            )
            if sb is not None:
                shard_outs = [sb]
        elif rs_buf is not None:
            if full_grad_ids:
                self.g.release(f"fsdp.free_full_grad.{uname}", full_grad_ids, module=uname, external=True)
            shard_outs = [rs_buf]
        else:
            shard_outs = list(full_grad_ids)

        shard_out = shard_outs[0] if shard_outs else None

        def _enqueue_or_release_rs_buf() -> None:
            if rs_buf is not None and rs_buf not in shard_outs:
                if self.p.async_reduce_scatter_overlap and hold_async_reduce:
                    self._pending_async_reduce.append(rs_buf)
                else:
                    self.g.release(f"fsdp.free_rs_buf.{uname}", [rs_buf], module=uname, external=True)

        # 5. HSDP deferred DP AllReduce (S3 discovery: shards stay pinned until final_callback!)
        if self.p.effective_hsdp_defer_sync:
            _enqueue_or_release_rs_buf()
            if shard_out is not None:
                if uname in self.pending_hsdp_shards:
                    self.g.emit(
                        f"hsdp.add_tied.{uname}",
                        module=uname,
                        inputs=[shard_out, self.pending_hsdp_shards[uname]],
                        free_ids=[shard_out],
                        external=True,
                    )
                else:
                    self.pending_hsdp_shards[uname] = shard_out
            return

        # 6. Non-deferred DP AllReduce (if dp_replicas > 1 and not deferred)
        if self.p.dp_replicas > 1 and shard_outs:
            self.g.emit(f"dp.all_reduce.{uname}", module=uname, inputs=shard_outs, external=True)

        # 7. Offload vs NPU Gradient Accumulation
        if self.p.cpu_offload_params:
            _enqueue_or_release_rs_buf()
            if shard_outs:
                self.g.emit(
                    f"fsdp.d2h_grad_shard.{uname}",
                    module=uname,
                    inputs=shard_outs,
                    free_ids=shard_outs,
                    external=True,
                )
            return

        # Pure NPU: cast shard to grad_dtype (e.g. BF16 in S7b) & accumulate across microbatches
        if shard_outs:
            if uname in self.accum_grads:
                self.g.emit(
                    f"grad.accumulate.{uname}",
                    module=uname,
                    inputs=[*shard_outs, *self.accum_grads[uname]],
                    free_ids=shard_outs,
                    external=True,
                )
            elif self.p.grad_dtype != self.p.reduce_dtype:
                cast_g = self.g.temp(
                    f"grad.to_dtype.{uname}",
                    shard_grad_bytes,
                    module=uname,
                    inputs=shard_outs,
                    category="gradient",
                    dtype=self.p.grad_dtype,
                    external=True,
                    pinned=True,
                    free_ids=shard_outs,
                )
                if cast_g is not None:
                    self.accum_grads[uname] = [cast_g]
            else:
                for sb in shard_outs:
                    self.g.blocks[sb].category = "gradient"
                    self.g.blocks[sb].pinned = True
                self.accum_grads[uname] = list(shard_outs)

        _enqueue_or_release_rs_buf()

    def flush_async_reduce(self) -> None:
        if self._pending_async_reduce:
            self.g.release(
                "fsdp.flush_async_reduce",
                list(self._pending_async_reduce),
                module="runtime",
                external=True,
            )
            self._pending_async_reduce.clear()

    def final_callback(self, clear_async_reduce: bool = True) -> None:
        """Execute FSDP2 _root_post_backward_final_callback (HSDP DP sync + cleanup)."""
        if clear_async_reduce:
            self.flush_async_reduce()
        if self.pending_hsdp_shards:
            self.g.emit(
                "hsdp.root_post_backward_final_callback",
                module="hsdp",
                inputs=list(self.pending_hsdp_shards.values()),
                external=True,
            )
            for uname, bid in list(self.pending_hsdp_shards.items()):
                self.g.emit(
                    f"hsdp.all_reduce_and_d2h.{uname}",
                    module=uname,
                    inputs=[bid],
                    free_ids=[bid],
                    external=True,
                )
            self.pending_hsdp_shards.clear()


class ActivationOffloadRuntime:
    """Models async CPU activation offload & sliding H2D prefetch window."""

    def __init__(self, graph: MemoryGraph, plan: TrainingPlan) -> None:
        self.g = graph
        self.p = plan
        self.window: Dict[int, int] = {}

    def offload_checkpoint(self, layer_idx: int, ckpt_id: Optional[int]) -> None:
        if ckpt_id is None:
            return
        self.g.emit(
            f"act_offload.d2h.layer.{layer_idx}",
            module=f"layer.{layer_idx}",
            inputs=[ckpt_id],
            free_ids=[ckpt_id],
            external=True,
        )

    def prefetch_for_backward(self, layer_idx: int, boundary_bytes: int) -> Optional[int]:
        win = self.p.activation_offload_prefetch_window
        for target in (layer_idx, layer_idx - 1):
            if target >= 0 and target not in self.window and len(self.window) < win:
                bid = self.g.temp(
                    f"act_offload.h2d_prefetch.layer.{target}",
                    boundary_bytes,
                    module=f"layer.{target}",
                    category="checkpoint",
                    dtype=self.p.compute_dtype,
                    external=True,
                    pinned=True,
                )
                if bid is not None:
                    self.window[target] = bid
        return self.window.get(layer_idx)

    def release_after_backward(self, layer_idx: int) -> None:
        bid = self.window.pop(layer_idx, None)
        if bid is not None:
            self.g.release(f"act_offload.free.layer.{layer_idx}", [bid], module=f"layer.{layer_idx}", external=True)


class EPRuntime:
    """Models Expert Parallel All-to-All dispatch & combine communication buffers."""

    def __init__(self, graph: MemoryGraph, plan: TrainingPlan) -> None:
        self.g = graph
        self.p = plan

    def all_to_all(self, op_name: str, module: str, x_id: Optional[int], msg_bytes: int) -> Optional[int]:
        if self.p.ep_size <= 1:
            return x_id
        return self.g.temp(
            op_name,
            msg_bytes,
            module=module,
            inputs=[x_id],
            category="comm_buffer",
            dtype=self.p.compute_dtype,
            external=True,
        )


class OptimizerRuntime:
    """Models cold optimizer state init, foreach/fused/single step, and zero_grad."""

    def __init__(self, graph: MemoryGraph, model: ModelSpec, plan: TrainingPlan, ledger: StaticLedger) -> None:
        self.g = graph
        self.m = model
        self.p = plan
        self.ledger = ledger
        self.initialized = False
        self.moment_blocks: List[int] = []

    def step(
        self,
        step_idx: int,
        fsdp_runtime: Optional[FSDP2Runtime],
        direct_grads: Optional[Dict[str, int]] = None,
        param_blocks: Optional[Dict[str, int]] = None,
    ) -> None:
        self.g.phase = "optimizer"
        self.g.microbatch = 0

        if self.p.effective_cpu_offload_optimizer:
            self.g.emit(
                f"cpu.{self.p.optimizer}.step",
                module="optimizer",
                external=True,
            )
            return

        # Step 1 cold state creation (Y3 moments become resident on device)
        if not self.initialized:
            if self.m.architecture_family == "resnet":
                for entry in self.ledger.entries:
                    if entry.category_y == "Y3_optimizer" and entry.nbytes > 0:
                        pname = entry.name[:-len(".opt_state")] if entry.name.endswith(".opt_state") else entry.name
                        g_in = [direct_grads[pname]] if direct_grads and pname in direct_grads else []
                        # Split into m, v (and scalar step if Adam) for exact parity
                        if self.p.optimizer.startswith("adamw"):
                            half = entry.nbytes // 2
                            bids = self.g.emit(
                                f"adam_init_state:{pname}",
                                module=pname.split(".")[0],
                                inputs=g_in,
                                outputs=[
                                    (f"adam.m.{pname}", "moment", half, entry.shape, entry.dtype),
                                    (f"adam.v.{pname}", "moment", entry.nbytes - half, entry.shape, entry.dtype),
                                ],
                                external=True,
                                resident=True,
                            )
                            self.moment_blocks.extend(bids)
                        else:
                            bids = self.g.emit(
                                f"opt_init:{pname}",
                                module=pname.split(".")[0],
                                inputs=g_in,
                                outputs=[(entry.name, "moment", entry.nbytes, entry.shape, entry.dtype)],
                                external=True,
                                resident=True,
                            )
                            self.moment_blocks.extend(bids)
            else:
                for uname, gdata in self.ledger.group_bytes.items():
                    if gdata["moment"] > 0:
                        half = gdata["moment"] // 2
                        g_in = list(fsdp_runtime.accum_grads.get(uname, ())) if fsdp_runtime else []
                        bids = self.g.emit(
                            f"adam.init_state.{uname}",
                            module=uname,
                            inputs=g_in,
                            outputs=[
                                (f"{uname}.m", "moment", half, (gdata["shard_elements"],), self.p.moment_dtype),
                                (f"{uname}.v", "moment", gdata["moment"] - half, (gdata["shard_elements"],), self.p.moment_dtype),
                            ],
                            external=True,
                            resident=True,
                        )
                        self.moment_blocks.extend(bids)
            self.initialized = True

        # Optimizer step temporary scratch (adamw_foreach materializes _foreach_sqrt / denom)
        grad_inputs = (
            list(direct_grads.values())
            if direct_grads
            else ([bid for bids in fsdp_runtime.accum_grads.values() for bid in bids] if fsdp_runtime else [])
        )
        weight_inputs = list(param_blocks.values()) if param_blocks else (list(fsdp_runtime.resident_weights.values()) if fsdp_runtime else [])

        if self.p.optimizer == "adamw_foreach" and self.ledger.y3_optimizer > 0:
            if self.m.architecture_family == "resnet":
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
        elif self.p.optimizer == "adamw_single" and self.ledger.y3_optimizer > 0:
            # Single-tensor sequential temp: only largest single param/group at a time
            largest = max((e.nbytes // (3 if self.p.amsgrad else 2) for e in self.ledger.entries if e.category_y == "Y3_optimizer"), default=0)
            self.g.emit(
                "adamw.single_tensor_step",
                module="optimizer",
                inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs],
                outputs=[("adamw.single_tmp", "optimizer_temp", largest, (largest,), self.p.moment_dtype)],
                external=True,
            )
        else:
            # Fused / SGD
            self.g.emit(
                f"{self.p.optimizer}.step",
                module="optimizer",
                inputs=[*grad_inputs, *self.moment_blocks, *weight_inputs],
                external=True,
            )

    def zero_grad(
        self,
        fsdp_runtime: Optional[FSDP2Runtime],
        direct_grads: Optional[Dict[str, int]] = None,
    ) -> None:
        self.g.phase = "zero_grad"
        if not self.p.zero_grad_set_to_none or self.p.cpu_offload_params:
            return
        if direct_grads:
            self.g.release("optimizer.zero_grad(set_to_none=True)", list(direct_grads.values()), module="optimizer", external=True)
            direct_grads.clear()
        if fsdp_runtime and fsdp_runtime.accum_grads:
            all_grad_ids = [bid for bids in fsdp_runtime.accum_grads.values() for bid in bids]
            self.g.release(
                "optimizer.zero_grad(set_to_none=True)",
                all_grad_ids,
                module="optimizer",
                external=True,
            )
            fsdp_runtime.accum_grads.clear()
