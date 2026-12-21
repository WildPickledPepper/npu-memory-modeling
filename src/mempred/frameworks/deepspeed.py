"""ZeRO storage rules on top of shared group, transfer and optimizer primitives."""
from .pytorch_fsdp2 import FSDP2Runtime
from ..schema import dtype_width


class ZeroRuntime(FSDP2Runtime):
    """A contiguous ZeRO-1/2 IPG bucket belongs to the backward pass, not a layer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ipg = []
        self.next_slot = 0

    def post_backward(self, uname, full_grad_ids, *, hold_async_reduce=True, final_use=True):
        if not self.p.zero_ipg_elements or not final_use or not full_grad_ids:
            return super().post_backward(uname, full_grad_ids, hold_async_reduce=hold_async_reduce,
                                         final_use=final_use)
        self.reshard(uname)
        if self.hooks:
            self.hooks.run("post_backward", module=uname)
        if not self.ipg:
            width = self.p.zero_ipg_elements
            count = 2 if self.p.async_reduce_scatter_overlap else 1
            self.ipg = self.g.emit("zero.setup_buckets", module="runtime", pinned=True, external=True,
                outputs=[(f"zero.ipg.{i}", "comm_buffer", width * dtype_width(self.p.weight_dtype),
                          (width,), self.p.weight_dtype) for i in range(count)])
        slot = self.ipg[self.next_slot]
        self.next_slot = (self.next_slot + 1) % len(self.ipg)
        # An oversized gradient bypasses the narrow view, but the bucket remains allocated.
        fit = [bid for bid in full_grad_ids if self.g.blocks[bid].nbytes <= self.g.blocks[slot].nbytes]
        if fit:
            self.g.emit(f"zero.stage_gradients.{uname}", inputs=[slot, *fit], module=uname, external=True)
        # Stage 2 replicates weights but partitions gradients. Only the ledger
        # knows the local gradient extent, including its own alignment.
        size = self.units[uname].grad_bytes
        if self.p.sharding_strategy == "zero2":
            output = self.g.temp(f"zero.reduce_scatter.{uname}", size, module=uname,
                                 inputs=[slot, *full_grad_ids], category="grad_shard", dtype=self.p.grad_dtype,
                                 free_ids=full_grad_ids, external=True, pinned=True)
            grads = [] if output is None else [output]
        else:
            self.g.emit(f"zero.all_reduce.{uname}", module=uname, inputs=[slot, *full_grad_ids], external=True)
            grads = full_grad_ids
        if grads:
            self._accumulate_into_resident_grad_or_keep(uname, grads, shard_bytes=size)
        if self.hooks:
            self.hooks.release("post_backward", module=uname)

    def boundary(self, phase):
        super().boundary(phase)
        if phase == "final_callback" and self.ipg:
            self.g.release("zero.release_ipg_buffers", self.ipg, module="runtime")
            self.ipg = []
            self.next_slot = 0
