"""Replicated parameters, persistent main_grad storage and data-parallel synchronization."""
from collections import defaultdict

from .buckets import BucketRuntime
from ..schema import dtype_width


class CoreRuntime(BucketRuntime):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.buckets:
            return
        # No verified subdivision. One logical collective per communication
        # group and reduction dtype, with no extra padding or allocation.
        self.g.backend.assumptions["Core bucket boundaries unknown. Group main_grad by expert ownership "
                                   "and reduction dtype and synchronize at the backward boundary."] = None
        groups = defaultdict(list)
        params = self.manifest.param_map()
        for entry in reversed(self.ledger.entries):
            if entry.category_y != "Y4_grad_buffer" or not entry.nbytes:
                continue
            key = entry.name.removesuffix(".grad_buf")
            p = params[key]
            group = (p.is_expert, self.p.reduction_dtype(p.module_group))
            groups[group].append(dict(name=key, unit=p.module_group,
                                      count=entry.nbytes // dtype_width(entry.dtype)))
        for (experts, _), spans in groups.items():
            dp = self.p.dp_replicas * self.p.fsdp_size
            participants = dp // self.p.ep_size if experts else dp
            if participants > 1:
                self.buckets.append(dict(name=f"main_grad.{len(self.buckets)}", spans=spans,
                    padded_elements=sum(s["count"] for s in spans),
                    shards=participants if self.rs.opt_shard_mode == "fsdp" else 1))

    def unshard(self, uname, *, prefetch=False):
        return self.resident_weights.get(uname, []), []

    def pre_forward(self, uname, *, prefetched=None):
        return self.unshard(uname)

    pre_backward = pre_forward

    def post_forward(self, uname, *, is_loss=False):
        pass

    def post_backward(self, uname, full_grad_ids, *, hold_async_reduce=True, final_use=True):
        if not final_use or not full_grad_ids:
            return
        buffers = self.resident_grad_by_unit.get(uname)
        if not buffers:
            raise ValueError(f"No resident main_grad for {uname}")
        self.g.emit(f"core.accumulate_main_grad.{uname}", module=uname,
                    inputs=[*full_grad_ids, *buffers], free_ids=full_grad_ids, external=True)
        if self.last_micro or self.p.grad_sync_mode == "every_microbatch":
            self.ready_units.add(uname)
            if self.p.overlap_grad_reduce:
                self._launch_ready()

    def boundary(self, phase):
        if phase == "final_callback" and (self.last_micro or self.p.grad_sync_mode == "every_microbatch"):
            self._drain_buckets()
        elif phase == "before_optimizer" and self.in_flight:
            raise ValueError("Unfinished main_grad collective at optimizer entry")

    def finish_step(self):
        if self.in_flight or self.ready_units:
            raise ValueError("Unfinished gradient synchronization at step end")
