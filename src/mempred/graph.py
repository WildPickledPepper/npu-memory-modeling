"""Unified storage DAG and inclusive lifetime sweep engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .backend import BackendAllocations


@dataclass
class StorageBlock:
    block_id: int
    name: str
    category: str
    nbytes: int
    shape: Tuple[int, ...]
    dtype: str
    born_event: int
    last_event: int
    resident: bool
    pinned: bool
    source: str  # "in_graph" | "off_graph"
    module: str
    device: str = "device"
    released: bool = False
    grad_layout: Optional[str] = None


@dataclass
class Event:
    event_id: int
    step: int
    microbatch: int
    phase: str
    source: str  # "in_graph" | "off_graph"
    module: str
    op: str
    reads: List[int] = field(default_factory=list)
    writes: List[int] = field(default_factory=list)
    explicit_frees: List[int] = field(default_factory=list)
    note: str = ""


@dataclass
class SweepResult:
    rows: List[Dict[str, Any]]
    phase_peaks: Dict[str, Dict[str, Any]]
    cold_peak: Dict[str, Any]
    steady_peak: Dict[str, Any]
    final_resident_bytes: int


class MemoryGraph:
    """Tracks storage allocations/releases across in-graph ops and off-graph runtime events."""

    def __init__(self, backend=None) -> None:
        self.backend = BackendAllocations(backend)
        self.auto_cp = False
        self.sp_gather_buffers: Dict[str, int] = {}
        self.ep_dispatches: Dict[str, Dict[str, Any]] = {}
        self.events: List[Event] = []
        self.blocks: List[StorageBlock] = []
        self.step: int = 0
        self.microbatch: int = 0
        self.phase: str = "init"

    def emit(
        self,
        op: str,
        *,
        module: str = "",
        inputs: Iterable[Optional[int]] = (),
        outputs: Iterable[Tuple[str, str, int, Tuple[int, ...], str]] = (),
        free_ids: Iterable[Optional[int]] = (),
        external: bool = False,
        resident: bool = False,
        pinned: bool = False,
        note: str = "",
    ) -> List[int]:
        event_id = len(self.events)
        source = "off_graph" if external else "in_graph"

        reads = list(dict.fromkeys(i for i in inputs if i is not None))
        for bid in reads:
            blk = self.blocks[bid]
            if blk.released:
                raise AssertionError(f"Use-after-free on block {bid} ({blk.name}) in op {op}")
            if not blk.pinned and not blk.resident and event_id > blk.last_event:
                blk.last_event = event_id

        writes: List[int] = []
        for label, cat, nbytes, shape, dtype in outputs:
            if nbytes == 0:
                continue
            if type(nbytes) is not int or nbytes < 0:
                raise ValueError(f"Invalid block byte size {nbytes!r} for {label}")
            bid = len(self.blocks)
            writes.append(bid)
            self.blocks.append(
                StorageBlock(
                    block_id=bid,
                    name=label,
                    category=cat,
                    nbytes=nbytes,
                    shape=tuple(shape),
                    dtype=dtype,
                    born_event=event_id,
                    last_event=event_id,
                    resident=resident,
                    pinned=pinned or resident,
                    source=source,
                    module=module,
                )
            )

        explicit_frees: List[int] = []
        for bid in dict.fromkeys(i for i in free_ids if i is not None):
            blk = self.blocks[bid]
            if blk.resident:
                raise AssertionError(f"Cannot free resident block {bid} ({blk.name})")
            if blk.released:
                continue
            blk.released = True
            blk.last_event = event_id
            explicit_frees.append(bid)

        self.events.append(
            Event(
                event_id=event_id,
                step=self.step,
                microbatch=self.microbatch,
                phase=self.phase,
                source=source,
                module=module,
                op=op,
                reads=reads,
                writes=writes,
                explicit_frees=explicit_frees,
                note=note,
            )
        )
        return writes

    def scratch(self, event_id: int, name: str, size: int) -> None:
        """Attach call-local scratch to an existing event, alongside its inputs and outputs."""
        if not size:
            return
        event = self.events[event_id]
        bid = len(self.blocks)
        self.blocks.append(StorageBlock(bid, name, "workspace", size, (size,), "uint8",
                                        event_id, event_id, False, False, event.source, event.module))
        event.writes.append(bid)

    def temp(
        self,
        op: str,
        size: int,
        *,
        module: str = "",
        inputs: Iterable[Optional[int]] = (),
        category: str = "activation",
        shape: Tuple[int, ...] = (),
        dtype: str = "bf16",
        external: bool = False,
        pinned: bool = False,
        free_ids: Iterable[Optional[int]] = (),
        note: str = "",
    ) -> Optional[int]:
        if size <= 0:
            if inputs or free_ids:
                self.emit(op, module=module, inputs=inputs, free_ids=free_ids, external=external, note=note)
            return None
        res = self.emit(
            op,
            module=module,
            inputs=inputs,
            outputs=[(op, category, size, shape or (size,), dtype)],
            free_ids=free_ids,
            external=external,
            pinned=pinned,
            note=note,
        )
        return res[0] if res else None

    def release(
        self,
        op: str,
        block_ids: Iterable[Optional[int]],
        *,
        module: str = "",
        external: bool = True,
        note: str = "",
    ) -> None:
        ids = [i for i in block_ids if i is not None]
        if not ids:
            return
        self.emit(op, module=module, free_ids=ids, external=external, note=note)

    def sweep(self, expected_steady_bytes: Optional[int] = None) -> SweepResult:
        """Sweep events in topological order (allocate outputs before releasing last-use inputs)."""
        if not self.events:
            raise ValueError("Cannot sweep empty MemoryGraph")
        last_idx = len(self.events) - 1
        ends: Dict[int, List[int]] = defaultdict(list)

        for blk in self.blocks:
            if blk.resident:
                blk.last_event = last_idx
            else:
                if blk.pinned and not blk.released:
                    raise AssertionError(f"Pinned non-resident block {blk.block_id} ({blk.name}) was never freed")
                ends[blk.last_event].append(blk.block_id)

        rows: List[Dict[str, Any]] = []
        phase_peaks: Dict[str, Dict[str, Any]] = {}
        live_by_cat: Counter[str] = Counter()
        total = 0
        resident_base = 0

        for ev in self.events:
            eid = ev.event_id
            before = total
            for bid in ev.writes:
                blk = self.blocks[bid]
                total += blk.nbytes
                if blk.resident:
                    resident_base += blk.nbytes
                live_by_cat[blk.category] += blk.nbytes

            peak_here = total
            alloc_here = peak_here - before
            cat_snap = {k: v for k, v in live_by_cat.items() if v > 0}

            row = {
                "event_id": eid,
                "step": ev.step,
                "microbatch": ev.microbatch,
                "phase": ev.phase,
                "source": ev.source,
                "module": ev.module,
                "op": ev.op,
                "before_bytes": before,
                "alloc_bytes": alloc_here,
                "peak_bytes": peak_here,
                "resident_bytes": resident_base,
                "dynamic_bytes": peak_here - resident_base,
                "by_category_bytes": cat_snap,
                "note": ev.note,
            }

            if ev.op.startswith("act_offload.d2h."):
                row["offloaded_bytes"] = sum(self.blocks[i].nbytes for i in ev.reads)
            pkey = f"step{ev.step}:{ev.phase}"
            if pkey not in phase_peaks or phase_peaks[pkey]["peak_bytes"] < peak_here:
                phase_peaks[pkey] = dict(row)

            freed_here = 0
            for bid in ends.get(eid, ()):
                blk = self.blocks[bid]
                total -= blk.nbytes
                live_by_cat[blk.category] -= blk.nbytes
                freed_here += blk.nbytes

            row["free_bytes"] = freed_here
            row["after_bytes"] = total
            rows.append(row)

        if total != resident_base:
            leaked = [b.name for b in self.blocks if not b.resident and b.last_event >= last_idx and not b.released]
            raise AssertionError(
                f"Conservation violated at sweep end: after={total} != resident={resident_base}; leaked={leaked[:5]}"
            )
        if expected_steady_bytes is not None and resident_base != expected_steady_bytes:
            raise AssertionError(
                f"Static/Graph resident mismatch: graph_resident={resident_base} != static_steady={expected_steady_bytes}"
            )

        def build_peak_detail(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not candidates:
                candidates = rows
            pk = max(candidates, key=lambda r: r["peak_bytes"])
            pk_eid = pk["event_id"]
            live_blocks = [
                b for b in self.blocks
                if b.born_event <= pk_eid and (b.resident or b.last_event >= pk_eid)
            ]
            reconciled_sum = sum(b.nbytes for b in live_blocks)
            if reconciled_sum != pk["peak_bytes"]:
                raise AssertionError(
                    f"Peak live manifest mismatch at event {pk_eid}: {reconciled_sum} != {pk['peak_bytes']}"
                )
            # Group top live contributors by (name_prefix/category)
            by_cat: Counter[str] = Counter()
            for b in live_blocks:
                by_cat[b.category] += b.nbytes
            top_blocks = sorted(live_blocks, key=lambda b: b.nbytes, reverse=True)[:40]
            return {
                "event_id": pk_eid,
                "step": pk["step"],
                "microbatch": pk["microbatch"],
                "phase": pk["phase"],
                "source": pk["source"],
                "module": pk["module"],
                "op": pk["op"],
                "peak_bytes": pk["peak_bytes"],
                "resident_bytes": pk["resident_bytes"],
                "dynamic_bytes": pk["dynamic_bytes"],
                "reconciled_live_bytes": reconciled_sum,
                "live_block_count": len(live_blocks),
                "by_category_bytes": {k: v for k, v in by_cat.most_common()},
                "top_live_blocks": [
                    {
                        "block_id": b.block_id,
                        "name": b.name,
                        "category": b.category,
                        "module": b.module,
                        "source": b.source,
                        "nbytes": b.nbytes,
                        "born_event": b.born_event,
                        "last_event": b.last_event,
                        "allocation_note": self.events[b.born_event].note,
                        "dtype": b.dtype,
                        "shape": list(b.shape),
                    }
                    for b in top_blocks
                ],
            }

        step1_rows = [r for r in rows if r["step"] == 1]
        max_step = max(r["step"] for r in rows)
        steady_rows = [r for r in rows if r["step"] == max_step] if max_step > 1 else step1_rows
        cold_peak = build_peak_detail(step1_rows or rows)
        steady_peak = build_peak_detail(steady_rows or rows)

        return SweepResult(
            rows=rows,
            phase_peaks=phase_peaks,
            cold_peak=cold_peak,
            steady_peak=steady_peak,
            final_resident_bytes=resident_base,
        )
