"""PyTorch 2.10 FSDP2 / HSDP / ZeRO / DDP / custom RuntimeSpec lifecycle executor."""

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
            env["unit_reduce_bytes"] = u.reduce_bytes(self.p.reduce_dtype)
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
            has_matrix_params=matrix_by_group.get(grp, False),
            is_trainable=is_tr,
        )
    return units


class FSDP2Runtime:
    """Models PyTorch 2.10 FSDP2 / HSDP / ZeRO / DDP / custom RuntimeSpec parameter lifecycle and collectives."""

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
        self.resident_weights: Dict[str, List[int]] = {}
        self.resident_grad_bufs: Dict[str, int] = {}
        self.resident_grad_by_unit: Dict[str, List[int]] = {}
        self.accum_grads: Dict[str, List[int]] = {}
        self.pending_hsdp_shards: Dict[str, int] = {}
        self._pending_async_reduce: List[int] = []
        self._unsharded_state: Dict[str, Tuple[List[int], List[int]]] = {}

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

    def _effective_shards_for_unit(self, uname: str) -> int:
        _ = uname
        if self.rs.param_shard_mode == "replicated":
            return 1
        if self.rs.param_shard_mode == "fsdp":
            return self.p.fsdp_size
        if self.p.sharding_strategy in ("none", "ddp", "zero1", "zero2"):
            return 1
        return self.p.fsdp_size

    def _effective_grad_shards_for_unit(self, uname: str) -> int:
        _ = uname
        if self.rs.grad_shard_mode == "replicated":
            return 1
        if self.rs.grad_shard_mode == "fsdp":
            return self.p.fsdp_size
        if self.p.sharding_strategy in ("none", "ddp", "zero1"):
            return 1
        return self.p.fsdp_size

    def unshard(self, uname: str, *, prefetch: bool = False) -> Tuple[List[int], List[int]]:
        """Unshard a wrap unit uniformly (supports offload, cast, and dual-buffer AllGather)."""
        if uname not in self.units:
            return [], []
        if uname in self._unsharded_state:
            return self._unsharded_state[uname]

        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        comp_bytes = unit.compute_bytes(self.p.compute_dtype)
        shard_comp_bytes = unit.shard_elements * dtype_width(self.p.compute_dtype)
        local_ids = list(self.resident_weights.get(uname, ()))

        if self.p.cpu_offload_params:
            staging_id = self.g.temp(
                f"h2d.staging.{uname}",
                shard_comp_bytes,
                module=uname,
                category="staging",
                dtype=self.p.compute_dtype,
                external=True,
                pinned=True,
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
                pinned=True,
            )
            if cast_id is not None:
                local_ids = [cast_id]

        if shards <= 1:
            non_res = [bid for bid in local_ids if not self.g.blocks[bid].resident]
            if non_res:
                self._unsharded_state[uname] = (local_ids, [])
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
        for bid in local_ids:
            if not self.g.blocks[bid].resident:
                self.g.release(f"fsdp.free_local_staging.{uname}", [bid], module=uname, external=True)

        if comm_id is not None and not self.p.all_gather_dual_buffer:
            self.g.release(f"fsdp.free_ag_comm.{uname}", [comm_id], module=uname, external=True)
            comm_list: List[int] = []
        else:
            comm_list = [comm_id] if comm_id is not None else []

        weight_ids = [out_id] if out_id is not None else []
        self._unsharded_state[uname] = (weight_ids, comm_list)
        return weight_ids, comm_list

    def pre_forward(
        self,
        uname: Optional[str],
        *,
        prefetched: Optional[Tuple[str, Tuple[List[int], List[int]]]] = None,
    ) -> Tuple[List[int], List[int]]:
        if uname is None or uname not in self.units:
            return [], []
        if self.hooks is not None:
            self.hooks.run("pre_forward", module=uname)
        if prefetched is not None and prefetched[0] == uname:
            return prefetched[1]
        return self.unshard(uname, prefetch=False)

    def post_forward(self, uname: Optional[str]) -> None:
        if uname is None or uname not in self.units:
            return
        if self.p.reshard_after_forward:
            self.reshard(uname)
        elif not self.rs.keep_comm_buffer_on_noreshard:
            # Release temporary AllGather comm buffers after copy-out even when weights stay unsharded
            state = self._unsharded_state.get(uname)
            if state is not None:
                w_ids, c_ids = state
                to_free = [bid for bid in c_ids if not self.g.blocks[bid].resident]
                if to_free:
                    self.g.release(f"fsdp.free_ag_comm.{uname}", to_free, module=uname, external=True)
                    self._unsharded_state[uname] = (w_ids, [])
        if self.hooks is not None:
            self.hooks.run("post_forward", module=uname)
            self.hooks.release("post_forward", module=uname)

    def pre_backward(
        self,
        uname: Optional[str],
        *,
        prefetched: Optional[Tuple[str, Tuple[List[int], List[int]]]] = None,
    ) -> Tuple[List[int], List[int]]:
        if uname is None or uname not in self.units:
            return [], []
        if self.hooks is not None:
            self.hooks.run("pre_backward", module=uname)
        if uname in self._unsharded_state:
            return self._unsharded_state[uname]
        if prefetched is not None and prefetched[0] == uname:
            return prefetched[1]
        return self.unshard(uname, prefetch=False)

    def reshard(self, uname: str) -> None:
        state = self._unsharded_state.pop(uname, None)
        if state is None:
            return
        w_ids, c_ids = state
        to_free = [bid for bid in (*w_ids, *c_ids) if not self.g.blocks[bid].resident]
        if to_free:
            self.g.release(f"fsdp.reshard.{uname}", to_free, module=uname, external=True)

    def _accumulate_into_resident_grad_or_keep(
        self,
        uname: str,
        grad_ids: List[int],
        *,
        shard_bytes: int,
    ) -> None:
        """Handle gradient accumulation for persistent Y4 buckets or standard dynamic accum_grads."""
        res_y4 = self.resident_grad_by_unit.get(uname, [])
        if self.persistent_grad and res_y4:
            if self.rs.separate_param_grad_copy:
                # Copy into persistent bucket AND retain separate autograd param.grad (e.g. Accelerate / DDP view=False)
                self.g.emit(
                    f"grad.copy_to_bucket.{uname}",
                    module=uname,
                    inputs=[*grad_ids, *res_y4],
                    external=True,
                )
                target_grads = grad_ids
                if self.p.grad_dtype != self.g.blocks[grad_ids[0]].dtype:
                    cast_g = self.g.temp(
                        f"grad.to_dtype.{uname}",
                        shard_bytes,
                        module=uname,
                        inputs=grad_ids,
                        category="gradient",
                        dtype=self.p.grad_dtype,
                        external=True,
                        pinned=True,
                        free_ids=grad_ids,
                    )
                    target_grads = [cast_g] if cast_g is not None else []
                else:
                    for gid in target_grads:
                        self.g.blocks[gid].category = "gradient"
                        self.g.blocks[gid].pinned = True
                if uname in self.accum_grads and target_grads:
                    self.g.emit(
                        f"grad.accumulate.{uname}",
                        module=uname,
                        inputs=[*target_grads, *self.accum_grads[uname]],
                        free_ids=target_grads,
                        external=True,
                    )
                elif target_grads:
                    self.accum_grads[uname] = list(target_grads)
            else:
                self.g.emit(
                    f"grad.accumulate_resident.{uname}",
                    module=uname,
                    inputs=[*grad_ids, *res_y4],
                    free_ids=grad_ids,
                    external=True,
                )
            return

        # Standard dynamic accum_grads (freed at zero_grad)
        if uname in self.accum_grads:
            self.g.emit(
                f"grad.accumulate.{uname}",
                module=uname,
                inputs=[*grad_ids, *self.accum_grads[uname]],
                free_ids=grad_ids,
                external=True,
            )
            return

        cur_dtype = self.g.blocks[grad_ids[0]].dtype
        if self.p.grad_dtype != cur_dtype:
            cast_g = self.g.temp(
                f"grad.to_dtype.{uname}",
                shard_bytes,
                module=uname,
                inputs=grad_ids,
                category="gradient",
                dtype=self.p.grad_dtype,
                external=True,
                pinned=True,
                free_ids=grad_ids,
            )
            if cast_g is not None:
                self.accum_grads[uname] = [cast_g]
        else:
            for gid in grad_ids:
                self.g.blocks[gid].category = "gradient"
                self.g.blocks[gid].pinned = True
            self.accum_grads[uname] = list(grad_ids)

    def post_backward(
        self,
        uname: str,
        full_grad_ids: List[int],
        *,
        hold_async_reduce: bool = True,
    ) -> None:
        """Execute uniform parameter-group post_backward: reshard -> reduce/scatter -> accumulate/offload."""
        if uname not in self.units:
            return
        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        grad_shards = self._effective_grad_shards_for_unit(uname)
        reduce_bytes = unit.reduce_bytes(self.p.reduce_dtype)
        shard_red_bytes = (
            unit.shard_reduce_bytes(self.p.reduce_dtype)
            if shards > 1
            else max(1, reduce_bytes // max(1, grad_shards))
        )
        shard_grad_bytes = (
            unit.shard_grad_bytes(self.p.grad_dtype)
            if shards > 1
            else max(1, unit.trainable_bytes(self.p.grad_dtype) // max(1, grad_shards))
        )

        state = self._unsharded_state.pop(uname, ([], []))
        release_on_enter = [bid for bid in (*state[0], *state[1]) if not self.g.blocks[bid].resident]

        if not full_grad_ids:
            if release_on_enter:
                tag = "reshard_frozen" if not unit.is_trainable else "reshard_empty"
                self.g.release(f"fsdp.{tag}.{uname}", release_on_enter, module=uname, external=True)
            return

        # 1. Reshard unpacked weights & AllGather comm buffers before reduction staging
        if release_on_enter:
            self.g.release(f"fsdp.reshard_bwd.{uname}", release_on_enter, module=uname, external=True)

        if self.hooks is not None:
            self.hooks.run("post_backward", module=uname)

        try:
            # 2A. Direct unsharded path (single-device / PP without DP, or replicated DDP/DistOpt with persistent Y4)
            is_persistent_replicated = (
                grad_shards <= 1
                and self.persistent_grad
                and not self.p.cpu_offload_params
                and not self.p.effective_hsdp_defer_sync
                and bool(self.resident_grad_by_unit.get(uname))
            )
            is_single_direct = (
                shards <= 1
                and grad_shards <= 1
                and self.p.sharding_strategy == "none"
                and self.p.compute_dtype == self.p.reduce_dtype
                and not self.p.cpu_offload_params
                and self.p.dp_replicas <= 1
            )
            if is_single_direct or is_persistent_replicated:
                if self.p.dp_replicas > 1 or self.p.sharding_strategy in ("ddp", "zero1"):
                    res_y4 = self.resident_grad_by_unit.get(uname, [])
                    self.g.emit(
                        f"dp.all_reduce.{uname}",
                        module=uname,
                        inputs=[*full_grad_ids, *res_y4] if res_y4 else full_grad_ids,
                        external=True,
                    )
                self._accumulate_into_resident_grad_or_keep(uname, full_grad_ids, shard_bytes=shard_grad_bytes)
                return

            # 2B. Allocate reduction staging buffer (_to_dtype_if_needed / foreach_reduce) BEFORE draining async RS
            rs_buf: Optional[int] = None
            need_staging = (
                grad_shards > 1
                or self.p.compute_dtype != self.p.reduce_dtype
                or self.p.world_size > grad_shards
                or self.p.sharding_strategy in ("ddp", "zero1", "zero2")
            )
            if need_staging:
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

            # 3. Drain previous unit's async ReduceScatter buffer when a matrix unit enters reduction
            if self._pending_async_reduce and unit.has_matrix_params:
                self.g.release(
                    f"fsdp.async_reduce_complete.{uname}",
                    list(self._pending_async_reduce),
                    module=uname,
                    external=True,
                )
                self._pending_async_reduce.clear()

            # 4. Allocate ReduceScatter output shard and release full_grad
            shard_outs: List[int] = []
            if grad_shards > 1:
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

            # A single replica can retain RS outputs without a replica AllReduce.
            if self.p.effective_hsdp_defer_sync and (grad_shards > 1 or self.p.dp_replicas > 1):
                _enqueue_or_release_rs_buf()
                if shard_out is not None:
                    if uname in self.pending_hsdp_shards:
                        self.g.emit(
                            f"hsdp.add_tied.{uname}" if self.p.dp_replicas > 1 else f"fsdp.accumulate_rs.{uname}",
                            module=uname,
                            inputs=[shard_out, self.pending_hsdp_shards[uname]],
                            free_ids=[shard_out],
                            external=True,
                        )
                    else:
                        self.pending_hsdp_shards[uname] = shard_out
                        if not self.p.cpu_offload_params and self.p.grad_dtype != self.p.reduce_dtype:
                            # PyTorch 2.10 HSDP _to_dtype_if_needed creates BF16 .grad shard alongside pending FP32 RS shard
                            cast_g = self.g.temp(
                                f"grad.to_dtype.{uname}",
                                shard_grad_bytes,
                                module=uname,
                                inputs=[shard_out],
                                category="gradient",
                                dtype=self.p.grad_dtype,
                                external=True,
                                pinned=True,
                            )
                            if cast_g is not None:
                                self._accumulate_into_resident_grad_or_keep(uname, [cast_g], shard_bytes=shard_grad_bytes)
                return

            # 6. Immediate DP AllReduce
            if self.p.dp_replicas > 1 and shard_outs:
                self.g.emit(f"dp.all_reduce.{uname}", module=uname, inputs=shard_outs, external=True)

            # 7. CPUOffloadPolicy D2H vs on-device gradient shard accumulation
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

            if shard_outs:
                self._accumulate_into_resident_grad_or_keep(uname, shard_outs, shard_bytes=shard_grad_bytes)

            _enqueue_or_release_rs_buf()
        finally:
            if self.hooks is not None:
                self.hooks.release("post_backward", module=uname)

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
        """Execute PyTorch 2.10 `_root_post_backward_final_callback`."""
        if clear_async_reduce:
            self.flush_async_reduce()
        if self.hooks is not None:
            self.hooks.run("final_callback", module="runtime")
        if self.pending_hsdp_shards:
            cb_prefix = "hsdp" if self.p.dp_replicas > 1 else "fsdp"
            self.g.emit(
                f"{cb_prefix}.root_post_backward_final_callback",
                module=cb_prefix,
                inputs=list(self.pending_hsdp_shards.values()),
                external=True,
            )
            for uname, bid in list(self.pending_hsdp_shards.items()):
                # With matching dtypes the RS output itself becomes the gradient.
                free_after = self.p.cpu_offload_params or self.p.grad_dtype != self.p.reduce_dtype
                if self.p.dp_replicas > 1:
                    op_name = f"hsdp.all_reduce_and_d2h.{uname}" if self.p.cpu_offload_params else f"hsdp.all_reduce.{uname}"
                else:
                    action = "d2h" if self.p.cpu_offload_params else ("release_rs" if free_after else "grad")
                    op_name = f"fsdp.final_callback_{action}.{uname}"
                self.g.emit(
                    op_name,
                    module=uname,
                    inputs=[bid],
                    free_ids=[bid] if free_after else [],
                    external=True,
                )
                if not free_after:
                    self._accumulate_into_resident_grad_or_keep(uname, [bid], shard_bytes=self.g.blocks[bid].nbytes)
            self.pending_hsdp_shards.clear()
        if self.hooks is not None:
            self.hooks.release("final_callback", module="runtime")
