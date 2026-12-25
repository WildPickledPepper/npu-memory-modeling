"""Shared ledger initialization, wrap units and optional storage hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import TrainingPlan
from ..graph import MemoryGraph
from ..runtime_spec import CustomRuntimeHook, RuntimeSpec
from ..schema import ModelManifest, StaticLedger, dtype_width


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
    has_matrix_params: bool = True
    is_trainable: bool = True
    padded_shard_elements: Optional[int] = None
    gather_elements: Optional[int] = None
    reduce_input_elements: Optional[int] = None
    reduce_output_elements: Optional[int] = None

    def compute_bytes(self, compute_dtype: str) -> int:
        return self.compute_elements * dtype_width(compute_dtype)

    def trainable_bytes(self, dtype: str) -> int:
        elems = self.trainable_elements if self.is_trainable else 0
        return elems * dtype_width(dtype)

    def reduce_bytes(self, reduce_dtype: str) -> int:
        if self.reduce_input_elements is not None:
            return self.reduce_input_elements * dtype_width(reduce_dtype)
        elems = self.trainable_elements if (self.is_trainable and self.trainable_elements > 0) else self.compute_elements
        return elems * dtype_width(reduce_dtype)

    def shard_reduce_bytes(self, reduce_dtype: str) -> int:
        if self.reduce_output_elements is not None:
            return self.reduce_output_elements * dtype_width(reduce_dtype)
        elems = (
            self.trainable_shard_elements
            if (self.is_trainable and self.trainable_shard_elements > 0)
            else self.shard_elements
        )
        return elems * dtype_width(reduce_dtype)

    def shard_grad_bytes(self, grad_dtype: str) -> int:
        return self.shard_reduce_bytes(grad_dtype)


class RuntimeHookExecutor:
    """Evaluates and executes declarative CustomRuntimeHook entries across step phases."""

    def __init__(
        self,
        graph: MemoryGraph,
        plan: TrainingPlan,
        ledger: StaticLedger,
        rs: RuntimeSpec,
        units: Dict[str, WrapUnit],
    ) -> None:
        self.g = graph
        self.p = plan
        self.ledger = ledger
        self.rs = rs
        self.units = units
        self.pending: Dict[str, List[int]] = {}
        self.base_env: Dict[str, int] = {
            "total_param_bytes": ledger.y1_weight,
            "total_master_bytes": ledger.y2_master,
            "total_opt_bytes": ledger.y3_optimizer,
            "total_grad_buf_bytes": ledger.y4_grad_buffer,
            "world_size": plan.world_size,
            "fsdp_size": plan.fsdp_size,
            "tp_size": plan.tp_size,
            "pp_size": plan.pp_size,
            "cp_size": plan.cp_size,
            "ep_size": plan.ep_size,
            "grad_accum_steps": plan.grad_accum_steps,
        }

    def _unit_env(self, uname: str) -> Dict[str, int]:
        env = dict(self.base_env)
        u = self.units.get(uname)
        if u is not None:
            env["unit_compute_bytes"] = u.compute_bytes(self.p.compute_dtype)
            env["unit_shard_bytes"] = u.weight_bytes
            env["unit_reduce_bytes"] = u.reduce_bytes(self.p.reduction_dtype(uname))
            env["unit_grad_bytes"] = u.shard_grad_bytes(self.p.grad_dtype)
        else:
            env["unit_compute_bytes"] = 0
            env["unit_shard_bytes"] = 0
            env["unit_reduce_bytes"] = 0
            env["unit_grad_bytes"] = 0
        return env

    def run(self, phase: str, module: str = "runtime") -> None:
        if not self.rs.custom_hooks:
            return
        env = self._unit_env(module)
        for hook in self.rs.custom_hooks:
            if hook.phase != phase or not hook.matches_module(module):
                continue
            nbytes = hook.eval_nbytes(env)
            if nbytes <= 0:
                continue
            label = f"hook.{hook.name}.{module}" if module != "runtime" else f"hook.{hook.name}"
            if hook.release_at == "resident":
                self.g.emit(
                    label,
                    module=module,
                    outputs=[(label, hook.category, nbytes, (nbytes,), hook.dtype)],
                    external=True,
                    resident=True,
                )
            elif hook.release_at == "immediate":
                self.g.temp(
                    label,
                    nbytes,
                    module=module,
                    category=hook.category,
                    dtype=hook.dtype,
                    external=True,
                )
            else:
                bid = self.g.temp(
                    label,
                    nbytes,
                    module=module,
                    category=hook.category,
                    dtype=hook.dtype,
                    external=True,
                    pinned=True,
                )
                if bid is not None:
                    self.pending.setdefault(hook.release_at, []).append(bid)

    def release(self, point: str, module: str = "runtime") -> None:
        ids = self.pending.pop(point, [])
        if ids:
            self.g.release(f"hook.free.{point}", ids, module=module, external=True)

    def release_all_remaining(self) -> None:
        for point in list(self.pending.keys()):
            self.release(point)


def build_wrap_units(manifest: ModelManifest, plan: TrainingPlan, ledger: StaticLedger) -> Dict[str, WrapUnit]:
    """Group model parameters into runtime wrap units using manifest tensor ranks and static ledger."""
    matrix_by_group: Dict[str, bool] = {}
    for p in manifest.parameters:
        if p.host_only or p.tied_to is not None:
            continue
        matrix_by_group[p.module_group] = matrix_by_group.get(p.module_group, False) or (len(p.shape) >= 2)

    units: Dict[str, WrapUnit] = {}
    w_width = dtype_width(plan.weight_dtype)
    allowed = set(plan.wrap_units) if plan.wrap_units is not None else None

    for grp, gdata in ledger.group_bytes.items():
        if allowed is not None and grp not in allowed:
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
            padded_shard_elements=gdata.get("padded_shard_elements"),
            gather_elements=gdata.get("gather_elements"),
            reduce_input_elements=gdata.get("reduce_input_elements"),
            reduce_output_elements=gdata.get("reduce_output_elements"),
            has_matrix_params=matrix_by_group.get(grp, False),
            is_trainable=is_tr,
        )
    if allowed is not None and ledger.group_bytes and not units:
        raise ValueError(
            f"plan.wrap_units={sorted(allowed)} matched 0 manifest module groups; "
            f"available={sorted(ledger.group_bytes)}"
        )
    return units


class LedgerRuntime:
    """Initialize resident storage without choosing a collective schedule."""

    def __init__(
        self,
        graph: MemoryGraph,
        manifest: ModelManifest,
        plan: TrainingPlan,
        ledger: StaticLedger,
        units: Dict[str, WrapUnit],
        hooks: Optional[RuntimeHookExecutor] = None,
    ) -> None:
        self.g = graph
        self.manifest = manifest
        self.p = plan
        self.rs = plan.resolved_runtime_spec()
        self.persistent_grad = plan.effective_persistent_grad_buffer
        self.ledger = ledger
        self.units = units
        self.hooks = hooks
        self.last_micro = False
        self.resident_weights: Dict[str, List[int]] = {}
        self.resident_grad_bufs: Dict[str, int] = {}
        self.resident_grad_by_unit: Dict[str, List[int]] = {}
        self.accum_grads: Dict[str, List[int]] = {}

    def emit_init(self) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Emit resident static blocks matching StaticLedger Y1..Y7 byte-for-byte."""
        self.g.phase = "init"
        self.g.step = 0
        self.g.microbatch = 0

        param_blocks: Dict[str, int] = {}
        buffer_blocks: Dict[str, int] = {}

        # 1. Y6: other resident runtime buffers (configured base_runtime_bytes + RuntimeSpec.resident_buffers)
        for entry in self.ledger.entries:
            if entry.category_y == "Y6_other_buffer" and entry.nbytes > 0:
                self.g.emit(
                    f"init_other_buffer:{entry.name}",
                    module="runtime",
                    outputs=[(entry.name, "other_buffer", entry.nbytes, entry.shape, entry.dtype)],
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

        # 3. Y1 + Y2 + Y7: resident weights, masters, padding/quant metadata
        pmap = self.manifest.param_map()
        per_param_init = (self.p.sharding_strategy == "none" and self.rs.param_shard_mode == "auto")
        if not self.p.cpu_offload_params:
            if per_param_init:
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
                        if entry.category_y == "Y1_weight":
                            param_blocks[entry.name] = bid
                            if entry.name in pmap:
                                self.resident_weights.setdefault(pmap[entry.name].module_group, []).append(bid)
            else:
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
                        if gdata["weight"] > 0:
                            self.resident_weights[uname] = [bids[0]]

        # 4. Y4: persistent resident gradient buffers
        for entry in self.ledger.entries:
            if entry.category_y == "Y4_grad_buffer" and entry.nbytes > 0:
                base_pname = entry.name[:-len(".grad_buf")] if entry.name.endswith(".grad_buf") else entry.name
                if base_pname in pmap:
                    grp = pmap[base_pname].module_group
                elif ".lora_" in base_pname and base_pname.rsplit(".lora_", 1)[0] in pmap:
                    grp = pmap[base_pname.rsplit(".lora_", 1)[0]].module_group
                else:
                    grp = entry.name.split(".")[0]
                bid = self.g.emit(
                    f"init_grad_buf:{entry.name}",
                    module=grp,
                    outputs=[(entry.name, "gradient", entry.nbytes, entry.shape, entry.dtype)],
                    external=True,
                    resident=True,
                )[0]
                self.resident_grad_bufs[entry.name] = bid
                if entry.reason != "gradient_bucket_padding":
                    self.resident_grad_by_unit.setdefault(grp, []).append(bid)

        if self.p.init_workspace_bytes > 0:
            self.g.temp(
                "init.workspace",
                self.p.init_workspace_bytes,
                module="runtime",
                category="workspace",
                dtype="uint8",
                external=True,
            )

        if self.hooks is not None:
            self.hooks.run("init", module="runtime")

        return param_blocks, buffer_blocks
