"""Preset collective schedules; declarative frameworks never instantiate this class."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..schema import dtype_width
from .base import LedgerRuntime


class FSDP2Runtime(LedgerRuntime):
    def __init__(self, *args, eager_sharded_reduction=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.eager_sharded_reduction = eager_sharded_reduction
        self.pending_hsdp_shards: Dict[str, int] = {}
        self._pending_async_reduce: List[int] = []
        self._all_reduce_refs: Dict[str, List[int]] = {}
        self._unsharded_state: Dict[str, Tuple[List[int], List[int]]] = {}
        self.buckets = [b for b in self.ledger.storage_layouts if b["kind"] == "gradient_bucket"]
        self.ready_units = set()
        self.in_flight = {}
        self.next_bucket = 0

    def _launch_ready(self, flush=False):
        if self.p.dp_replicas * self.p.fsdp_size == 1:
            return
        # Issue collectives in bucket order, even when a later bucket is ready first.
        while self.next_bucket < len(self.buckets):
            b = self.buckets[self.next_bucket]
            units = {part["unit"] for part in b["spans"]}
            if not units <= self.ready_units:
                if flush:
                    raise ValueError(f"{b['name']}: missing gradient producers {sorted(units - self.ready_units)}")
                return
            dtypes = {self.p.reduction_dtype(u) for u in units}
            if len(dtypes) != 1:
                raise ValueError("Mixed reduction dtypes in one gradient bucket")
            dtype = dtypes.pop()
            name = b["name"]
            ids = [self.resident_grad_bufs[s["name"] + ".grad_buf"] for s in b["spans"]]
            if name + ".padding" in self.resident_grad_bufs:
                ids.append(self.resident_grad_bufs[name + ".padding"])
            staging = []
            if dtype != (self.p.main_grad_dtype or self.p.grad_dtype):
                staging.append(self.g.temp("dp.cast." + name, b["padded_elements"] * dtype_width(dtype),
                                           module=name, inputs=ids, category="comm_buffer",
                                           dtype=dtype, external=True, pinned=True))
            collective = "reduce_scatter" if b["shards"] > 1 else "all_reduce"
            self.g.emit(f"dp.{collective}.launch.{name}", module=name, inputs=staging or ids, external=True)
            self.in_flight[name] = (ids, staging)
            self.next_bucket += 1
            if not self.p.overlap_grad_reduce:
                self._finish_bucket(name)

    def _finish_bucket(self, name):
        ids, staging = self.in_flight.pop(name)
        self.g.emit("dp.wait." + name, module=name, inputs=staging or ids, external=True)
        if staging:
            self.g.emit("dp.copy_back." + name, module=name, inputs=staging + ids, free_ids=staging, external=True)

    def finish_step(self):
        if self.p.inference_only:
            for unit in list(self._unsharded_state):
                self.reshard(unit)

    def boundary(self, phase: str):
        if phase == "final_callback":
            if self.last_micro or self.p.grad_sync_mode == "every_microbatch":
                self._launch_ready(flush=True)
                for name in list(self.in_flight):
                    self._finish_bucket(name)
                self.ready_units.clear()
                self.next_bucket = 0
                self.final_callback()
            else:
                self.flush_async_reduce()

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
        if self.p.framework_profile == "pytorch_2.10_fsdp1":
            comp_bytes = unit.shard_elements * shards * dtype_width(self.p.compute_dtype)
        shard_comp_bytes = unit.shard_elements * dtype_width(self.p.compute_dtype)
        local_ids = list(self.resident_weights.get(uname, ()))

        if self.p.cpu_offload_params:
            # FSDPParam.all_gather_inputs moves the local shard before casting.
            transfer_dtype = self.p.weight_dtype if self.eager_sharded_reduction else self.p.compute_dtype
            staging_id = self.g.temp(
                f"h2d.staging.{uname}",
                unit.shard_elements * dtype_width(transfer_dtype),
                module=uname,
                category="staging",
                dtype=transfer_dtype,
                external=True,
                pinned=True,
            )
            if staging_id is not None and transfer_dtype != self.p.compute_dtype:
                staging_id = self.g.temp(
                    f"h2d.cast.{uname}",
                    shard_comp_bytes,
                    module=uname,
                    inputs=[staging_id],
                    category="staging",
                    dtype=self.p.compute_dtype,
                    external=True,
                    pinned=True,
                    free_ids=[staging_id],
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
        # In FSDP2 backward, prefetch starts the collective; wait_for_unshard
        # copies it into parameter storage only when this unit is consumed.
        bwd_copy = self.g.phase == "backward" and bool(self.rs.release_backward_ag_after_copy)
        for bid in local_ids:
            if not self.g.blocks[bid].resident:
                self.g.release(f"fsdp.free_local_staging.{uname}", [bid], module=uname, external=True)
        if comm_id is None:
            return [], []
        if bwd_copy and prefetch:
            return [], [comm_id]
        return self._copy_out(uname, comm_id, release_comm=bwd_copy or not self.p.all_gather_dual_buffer)

    def _copy_out(self, uname: str, comm_id: int, *, release_comm: bool) -> Tuple[List[int], List[int]]:
        out_id = self.g.temp(
            f"fsdp.alloc_all_gather_outputs.{uname}",
            self.g.blocks[comm_id].nbytes,
            module=uname,
            inputs=[comm_id],
            category="gathered_weight",
            dtype=self.p.compute_dtype,
            external=True,
            pinned=True,
        )
        if release_comm:
            self.g.release(f"fsdp.free_ag_comm.{uname}", [comm_id], module=uname, external=True)
        comm_list = [] if release_comm else [comm_id]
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

    def post_forward(self, uname: Optional[str], *, is_loss=False) -> None:
        if is_loss or uname is None or uname not in self.units:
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
            weights, comm = prefetched[1]
            if not weights and comm:
                return self._copy_out(uname, comm[0], release_comm=True)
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
        held = self._all_reduce_refs.get(uname, ())
        consumed = [bid for bid in grad_ids if bid not in held]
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
                        free_ids=consumed,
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
                        free_ids=[bid for bid in target_grads if bid not in held],
                        external=True,
                    )
                elif target_grads:
                    self.accum_grads[uname] = list(target_grads)
            else:
                self.g.emit(
                    f"grad.accumulate_resident.{uname}",
                    module=uname,
                    inputs=[*grad_ids, *res_y4],
                    free_ids=consumed,
                    external=True,
                )
            return

        # Standard dynamic accum_grads (freed at zero_grad)
        if uname in self.accum_grads:
            self.g.emit(
                f"grad.accumulate.{uname}",
                module=uname,
                inputs=[*grad_ids, *self.accum_grads[uname]],
                free_ids=consumed,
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
                free_ids=consumed,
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
        final_use: bool = True,
    ) -> None:
        """Execute uniform parameter-group post_backward: reshard -> reduce/scatter -> accumulate/offload."""
        if not final_use:
            # A shared unit retained after forward still has later backward consumers.
            if self.p.reshard_after_forward or not self.eager_sharded_reduction:
                self.reshard(uname)
            return
        if uname not in self.units:
            return
        unit = self.units[uname]
        shards = self._effective_shards_for_unit(uname)
        grad_shards = self._effective_grad_shards_for_unit(uname)
        reduce_bytes = unit.reduce_bytes(self.p.reduction_dtype(uname))
        shard_red_bytes = (
            unit.shard_reduce_bytes(self.p.reduction_dtype(uname))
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

        retained_grad: Optional[int] = None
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
                and self.p.compute_dtype == self.p.reduction_dtype(uname)
                and not self.p.cpu_offload_params
                and self.p.dp_replicas <= 1
            )
            if is_single_direct or is_persistent_replicated:
                if self.buckets:
                    self._accumulate_into_resident_grad_or_keep(uname, full_grad_ids, shard_bytes=shard_grad_bytes)
                    if self.last_micro or self.p.grad_sync_mode == "every_microbatch":
                        self.ready_units.add(uname)
                        if self.p.overlap_grad_reduce:
                            self._launch_ready()
                    return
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

            # FSDP2 waits on the previous RS before entering foreach_reduce.
            eager_fsdp = self.eager_sharded_reduction and grad_shards > 1
            if eager_fsdp:
                self._complete_async_reduce(uname)
                self._drop_all_reduce_ref(uname)

            rs_buf: Optional[int] = None
            need_staging = (
                grad_shards > 1
                or self.p.compute_dtype != self.p.reduction_dtype(uname)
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
                    dtype=self.p.reduction_dtype(uname),
                    external=True,
                    pinned=True,
                )

            if not eager_fsdp and unit.has_matrix_params:
                self._complete_async_reduce(uname)

            # v2.10 _fsdp_collectives.py:504-530: clear() drops the list after
            # copy-in, but the Python loop variable still references the last grad.
            if eager_fsdp:
                retained_grad = full_grad_ids[-1]
                self.g.release(f"fsdp.free_full_grad.{uname}", full_grad_ids[:-1], module=uname)

            shard_outs: List[int] = []
            if grad_shards > 1:
                sb = self.g.temp(
                    f"fsdp.reduce_scatter.{uname}",
                    shard_red_bytes,
                    module=uname,
                    inputs=[rs_buf] if rs_buf is not None else full_grad_ids,
                    category="grad_shard",
                    dtype=self.p.reduction_dtype(uname),
                    external=True,
                    pinned=True,
                    free_ids=[] if eager_fsdp else full_grad_ids,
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
                        if not self.p.cpu_offload_params and self.p.grad_dtype != self.p.reduction_dtype(uname):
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
            if (self.p.dp_replicas > 1 or (eager_fsdp and self.p.has_replica_group)) and shard_outs:
                self.g.emit(f"dp.all_reduce.{uname}", module=uname, inputs=shard_outs, external=True)

            # foreach_reduce returns all_reduce_input as an alias of the *pre-cast*
            # shard. AllReduceState keeps it until the group waits, even for 1 x N.
            # If the same device storage becomes .grad it already has a longer owner.
            into_bucket = (self.persistent_grad and bool(self.resident_grad_by_unit.get(uname))
                           and not self.rs.separate_param_grad_copy)
            hold = eager_fsdp and self.p.has_replica_group and (
                self.p.grad_dtype != self.p.reduction_dtype(uname) or self.p.cpu_offload_params
                or uname in self.accum_grads or into_bucket)
            if hold:
                self._all_reduce_refs[uname] = list(shard_outs)

            # foreach_reduce converts the RS output on device *before* D2H
            # or accumulation. Both shards and the RS input overlap here.
            if eager_fsdp and shard_outs and self.p.reduction_dtype(uname) != self.p.grad_dtype:
                cast = self.g.temp(
                    f"fsdp.foreach_reduce.{uname}.to_dtype",
                    shard_grad_bytes,
                    module=uname,
                    inputs=shard_outs,
                    category="staging" if self.p.cpu_offload_params else "gradient",
                    dtype=self.p.grad_dtype,
                    external=True,
                    pinned=True,
                    free_ids=[] if hold else shard_outs,
                )
                shard_outs = [cast] if cast is not None else []

            if self.p.cpu_offload_params:
                if shard_outs:
                    self.g.emit(
                        f"fsdp.d2h_grad_shard.{uname}",
                        module=uname,
                        inputs=shard_outs,
                        free_ids=[] if hold and self.p.grad_dtype == self.p.reduction_dtype(uname) else shard_outs,
                        external=True,
                    )
                _enqueue_or_release_rs_buf()
                return

            if shard_outs:
                self._accumulate_into_resident_grad_or_keep(uname, shard_outs, shard_bytes=shard_grad_bytes)

            _enqueue_or_release_rs_buf()
        finally:
            if retained_grad is not None:
                self.g.release(f"fsdp.release_last_grad.{uname}", [retained_grad], module=uname)
            if self.hooks is not None:
                self.hooks.release("post_backward", module=uname)

    def _drop_all_reduce_ref(self, uname: str) -> None:
        self.g.release(f"fsdp.drop_all_reduce_state.{uname}", self._all_reduce_refs.pop(uname, []),
                       module=uname, external=True)

    def _complete_async_reduce(self, uname: str) -> None:
        if self._pending_async_reduce:
            self.g.release(f"fsdp.async_reduce_complete.{uname}", self._pending_async_reduce, module=uname)
            self._pending_async_reduce.clear()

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
        for uname in list(self._all_reduce_refs):
            self._drop_all_reduce_ref(uname)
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
                free_after = self.p.cpu_offload_params or self.p.grad_dtype != self.p.reduction_dtype(uname)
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
