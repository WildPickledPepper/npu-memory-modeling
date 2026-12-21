"""PyTorch 2.10 FSDP1. Each module group denotes one flattened handle."""
from .pytorch_fsdp2 import FSDP2Runtime


class FSDP1Runtime(FSDP2Runtime):
    def _copy_out(self, uname, comm_id, *, release_comm):
        # FlatParamHandle._all_gather_flat_param writes directly to _full_param_padded.
        self.g.blocks[comm_id].category = "gathered_weight"
        self._unsharded_state[uname] = ([comm_id], [])
        return self._unsharded_state[uname]

    def post_forward(self, uname, *, is_loss=False):
        if uname == self.p.fsdp_root_unit and not is_loss:
            # _post_forward_reshard keeps the root's unsharded storage.
            if self.hooks:
                self.hooks.run("post_forward", module=uname)
                self.hooks.release("post_forward", module=uname)
            return
        super().post_forward(uname, is_loss=is_loss)

    def post_backward(self, uname, full_grad_ids, *, hold_async_reduce=True, final_use=True):
        if not final_use:
            return
        self.reshard(uname)
        if not full_grad_ids:
            return
        if self.hooks:
            self.hooks.run("post_backward", module=uname)
        unit = self.units[uname]
        dtype = self.p.reduction_dtype(uname)
        inputs = full_grad_ids
        if any(self.g.blocks[i].dtype != dtype for i in inputs):
            inputs = [self.g.temp(f"fsdp1.cast_flat_grad.{uname}", unit.reduce_bytes(dtype),
                                  module=uname, inputs=inputs, category="gradient", dtype=dtype,
                                  external=True, pinned=True)]
        cast = inputs
        padded = unit.shard_reduce_bytes(dtype) * self.p.fsdp_size
        if padded > unit.reduce_bytes(dtype):
            inputs = [self.g.temp(f"fsdp1.pad_flat_grad.{uname}", padded, module=uname, inputs=cast,
                                  category="comm_buffer", dtype=dtype, external=True, pinned=True)]
        shard = self.g.temp(f"fsdp1.reduce_scatter.{uname}", unit.shard_reduce_bytes(dtype),
                            module=uname, inputs=inputs, category="grad_shard", dtype=dtype,
                            external=True, pinned=True)
        if self.p.cpu_offload_params:
            self.g.emit(f"fsdp1.d2h_grad_shard.{uname}", module=uname, inputs=[shard],
                        free_ids=[shard], external=True)
        else:
            self._accumulate_into_resident_grad_or_keep(
                uname, [shard], shard_bytes=unit.shard_grad_bytes(self.p.grad_dtype))
        # _post_backward_hook retains autograd_computed_grad until _reduce_grad returns.
        self.g.release(f"fsdp1.release_flat_grad.{uname}", list(dict.fromkeys(full_grad_ids + cast + inputs)),
                       module=uname, external=True)
        if self.hooks:
            self.hooks.release("post_backward", module=uname)
