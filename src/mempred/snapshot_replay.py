"""Restricted offline allocator snapshot (.pickle) replayer."""

from __future__ import annotations

import hashlib
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "slice"),
    ("builtins", "range"),
    ("builtins", "bytearray"),
}


class SafeSnapshotUnpickler(pickle.Unpickler):
    """Unpickler allowing only plain built-in data containers (blocks code/object execution)."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_GLOBALS:
            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            return __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)  # type: ignore[index]
        raise pickle.UnpicklingError(f"Disallowed pickle global in snapshot: {module}.{name}")


def _format_stack(event: Dict[str, Any]) -> str:
    frames = event.get("frames", [])
    if not frames:
        return "no_frames"
    py_frames = [f for f in frames if str(f.get("filename", "")).endswith(".py")]
    if py_frames:
        return " > ".join(
            f"{Path(str(f.get('filename', ''))).name}:{f.get('name', '?')}:{f.get('line', 0)}"
            for f in py_frames[:4]
        )
    useful = [
        str(f.get("name", "")).split("(")[0]
        for f in frames
        if "Backward" in str(f.get("name", ""))
        or "AccumulateGrad" in str(f.get("name", ""))
        or (str(f.get("name", "")).startswith("at::_ops::") and "empty" not in str(f.get("name", "")))
    ]
    if useful:
        return " > ".join(dict.fromkeys(useful))[:300]
    return " > ".join(
        f"{Path(str(f.get('filename', ''))).name}:{f.get('name', '?')}:{f.get('line', 0)}"
        for f in frames[:4]
    )


def replay_snapshot(
    path: Path,
    device_index: Optional[int] = None,
    release_event: Optional[str] = None,
) -> Dict[str, Any]:
    """Safely unpickle and replay an Ascend torch_npu / PyTorch allocator snapshot."""
    snap_path = Path(path)
    raw = snap_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()

    import io

    data = SafeSnapshotUnpickler(io.BytesIO(raw)).load()
    if not isinstance(data, dict) or "device_traces" not in data:
        raise ValueError(f"Unexpected snapshot structure in {snap_path}")

    traces: List[List[Dict[str, Any]]] = data["device_traces"]
    if device_index is None:
        non_empty = [idx for idx, tr in enumerate(traces) if tr]
        if not non_empty:
            raise ValueError(f"No non-empty device traces in {snap_path}")
        dev = non_empty[0]
    else:
        dev = int(device_index)
        if dev < 0 or dev >= len(traces) or not traces[dev]:
            raise ValueError(f"No trace events for device_index={dev} in {snap_path}")

    trace = traces[dev]
    rel = release_event
    if rel is None:
        has_req = any(e.get("action") == "free_requested" for e in trace)
        rel = "free_requested" if has_req else "free_completed"
    if rel not in ("free_requested", "free_completed"):
        raise ValueError(f"Unsupported release_event: {rel!r}")

    states = {"active_allocated"}
    if rel == "free_completed":
        states.update(("active_pending_free", "active_awaiting_free"))

    segments = data.get("segments", [])
    end_allocated = sum(
        int(blk.get("size", 0))
        for seg in segments
        if seg.get("device") == dev
        for blk in seg.get("blocks", [])
        if blk.get("state") in states
    )

    markers: Counter[tuple[Any, int]] = Counter()
    delta = 0
    minimum = 0
    maximum = 0
    peak_idx = -1
    excluded_ws_bytes = 0

    for idx, ev in enumerate(trace):
        action = ev.get("action")
        if action == "workspace_snapshot":
            markers[(ev.get("addr"), int(ev.get("size", 0)))] += 1
            continue
        if action == "alloc":
            sz = int(ev.get("size", 0))
            key = (ev.get("addr"), sz)
            if markers[key] and not ev.get("frames"):
                markers[key] -= 1
                excluded_ws_bytes += sz
                continue
            delta += sz
        elif action == rel:
            delta -= int(ev.get("size", 0))

        if delta > maximum:
            maximum = delta
            peak_idx = idx
        if delta < minimum:
            minimum = delta

    start_allocated = end_allocated - delta if segments else max(0, -minimum)
    if segments and start_allocated < 0:
        start_allocated = max(0, -minimum)

    peak_allocated = start_allocated + maximum
    trigger = _format_stack(trace[peak_idx]) if peak_idx >= 0 else "before_trace"
    return {
        "sha256": sha256,
        "trace_device": dev,
        "release": rel,
        "event_count": len(trace),
        "start_allocated_bytes": start_allocated,
        "peak_allocated_bytes": peak_allocated,
        "peak_event_index": peak_idx,
        "trigger_stack": trigger,
        "end_allocated_bytes": end_allocated,
        "excluded_workspace_bytes": excluded_ws_bytes,
    }
