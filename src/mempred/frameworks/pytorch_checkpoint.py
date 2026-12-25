"""Activation offload (saved_tensors_hooks) and Expert-Parallel All-to-All runtime."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..config import TrainingPlan
from ..graph import MemoryGraph


class ActivationOffloadRuntime:
    """Models async CPU activation offload & bounded H2D prefetch window over arbitrary block keys."""

    def __init__(self, graph: MemoryGraph, plan: TrainingPlan) -> None:
        self.g = graph
        self.p = plan
        self.window: Dict[str, List[int]] = {}

    def offload_boundary(self, block_name: str, ckpt_ids: List[int]) -> None:
        valid = [cid for cid in ckpt_ids if cid is not None]
        if not valid:
            return
        self.g.emit(
            f"act_offload.d2h.{block_name}",
            module=block_name,
            inputs=valid,
            free_ids=valid,
            external=True,
        )

    def prefetch_for_backward(
        self,
        block_order: List[str],
        cur_pos: int,
        boundary_specs_by_block: Dict[str, List[Tuple[Tuple[int, ...], str, int]]],
    ) -> List[int]:
        win = self.p.activation_offload_prefetch_window
        for offset in (0, 1):
            idx = cur_pos + offset
            if 0 <= idx < len(block_order):
                bname = block_order[idx]
                if bname not in self.window and len(self.window) < win:
                    specs = boundary_specs_by_block.get(bname, [])
                    h2d_ids: List[int] = []
                    for s_idx, (shp, dt, nbytes) in enumerate(specs):
                        bid = self.g.temp(
                            f"act_offload.h2d_prefetch.{bname}.{s_idx}",
                            nbytes,
                            module=bname,
                            category="checkpoint",
                            shape=shp,
                            dtype=dt,
                            external=True,
                            pinned=True,
                        )
                        if bid is not None:
                            h2d_ids.append(bid)
                    if h2d_ids:
                        self.window[bname] = h2d_ids
        return list(self.window.get(block_order[cur_pos], ()))

    def release_after_backward(self, block_name: str) -> None:
        bids = self.window.pop(block_name, [])
        if bids:
            self.g.release(f"act_offload.free.{block_name}", bids, module=block_name, external=True)


class EPRuntime:
    """Models Expert Parallel All-to-All dispatch & combine communication buffers."""

    def __init__(self, graph: MemoryGraph, plan: TrainingPlan) -> None:
        self.g = graph
        self.p = plan

    def all_to_all(self, op_name: str, module: str, x_id: Optional[int], msg_bytes: int,
                   shape: Tuple[int, ...] = (), dtype: Optional[str] = None) -> Optional[int]:
        if self.p.ep_size <= 1:
            return x_id
        return self.g.temp(
            op_name,
            msg_bytes,
            module=module,
            inputs=[x_id],
            category="comm_buffer",
            shape=shape,
            dtype=dtype or self.p.compute_dtype,
            external=True,
        )
