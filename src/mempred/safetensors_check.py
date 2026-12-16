"""Offline safetensors header inspector (reads metadata headers only, never loads weights)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

from .schema import ModelSpec

_VALID_SHARD_RE = re.compile(r"^[\w.\-/]+$")


def read_safetensors_headers(model_dir: Path) -> Dict[str, Any]:
    """Read tensor shapes, dtypes, and element counts from local safetensors headers."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = raw_idx.get("weight_map", {})
        files = sorted(set(wmap.values()))
        if not files:
            raise ValueError(f"Empty weight_map in {index_path}")
        for fname in files:
            if not _VALID_SHARD_RE.match(fname) or ".." in Path(fname).parts or Path(fname).is_absolute():
                raise ValueError(f"Unsafe shard path in {index_path}: {fname!r}")
    elif (root / "model.safetensors").is_file():
        files = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {root}")

    tensors: Dict[str, Dict[str, Any]] = {}
    total_elements = 0
    for fname in files:
        fpath = root / fname
        with fpath.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            if not 0 < hdr_len <= 100_000_000:
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {fpath}")
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"Duplicate tensor {name!r} across safetensors shards")
            shape = [int(d) for d in spec["shape"]]
            numel = math.prod(shape) if shape else 1
            tensors[name] = {
                "dtype": str(spec.get("dtype", "unknown")),
                "shape": shape,
                "numel": numel,
                "file": fname,
            }
            total_elements += numel

    return {
        "files": files,
        "tensor_count": len(tensors),
        "total_elements": total_elements,
        "tensors": tensors,
    }


def verify_model_spec_against_safetensors(spec: ModelSpec, model_dir: Path) -> Dict[str, Any]:
    """Compare a parsed ModelSpec element count against safetensors header metadata."""
    hdr = read_safetensors_headers(model_dir)
    summary = spec.summary()
    dev_elems = int(summary["device_parameter_elements"])
    host_elems = int(summary["host_only_parameter_elements"])
    hdr_elems = int(hdr["total_elements"])
    matched_with_host = hdr_elems == (dev_elems + host_elems)
    ok = (hdr_elems == dev_elems) or matched_with_host
    expected = (dev_elems + host_elems) if matched_with_host else dev_elems
    return {
        "ok": ok,
        "spec_elements": dev_elems,
        "host_only_elements": host_elems,
        "header_elements": hdr_elems,
        "delta_elements": dev_elems - hdr_elems if not matched_with_host else 0,
        "matched_expected": expected,
        "tensor_count": hdr["tensor_count"],
        "files": hdr["files"],
    }
