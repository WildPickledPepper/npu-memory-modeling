"""Offline safetensors header inspector, manifest extractor, and per-tensor verifier."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schema import ModelManifest, ParameterSpec, normalize_dtype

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


def _infer_group_and_role(tensor_name: str) -> tuple[str, str, bool]:
    m_layer = re.search(r"(?:^|\.)layers\.(\d+)\.", tensor_name)
    if m_layer:
        grp = f"layer.{m_layer.group(1)}"
    elif "embed_tokens" in tensor_name or "wte" in tensor_name:
        grp = "embedding"
    elif "lm_head" in tensor_name:
        grp = "lm_head"
    elif "model.norm" in tensor_name or tensor_name == "norm.weight":
        grp = "norm"
    elif "visual." in tensor_name:
        m_vis = re.search(r"visual\.blocks\.(\d+)\.", tensor_name)
        grp = f"vision.block.{m_vis.group(1)}" if m_vis else "vision"
    else:
        grp = tensor_name.split(".", 1)[0]

    is_exp = ".experts." in tensor_name or tensor_name.endswith(".experts")
    if "embed" in tensor_name:
        role = "embed"
    elif "lm_head" in tensor_name:
        role = "head"
    elif "norm" in tensor_name:
        role = "norm"
    elif is_exp:
        role = "expert"
    elif "visual." in tensor_name:
        role = "vision"
    else:
        role = "weight"
    return grp, role, is_exp


def extract_manifest_from_safetensors(model_dir: Path, name: Optional[str] = None) -> ModelManifest:
    """Build a ModelManifest directly from safetensors tensor metadata headers."""
    hdr = read_safetensors_headers(model_dir)
    params: List[ParameterSpec] = []
    for tname, info in hdr["tensors"].items():
        grp, role, is_exp = _infer_group_and_role(tname)
        raw_dt = str(info["dtype"]).lower()
        try:
            dt = normalize_dtype(raw_dt)
        except ValueError:
            dt = "bf16"
        params.append(
            ParameterSpec(
                name=tname,
                module_group=grp,
                shape=tuple(info["shape"]),
                dtype=dt,
                role=role,
                is_expert=is_exp,
            )
        )
    return ModelManifest(
        name=name or Path(model_dir).name,
        parameters=tuple(params),
        source_files=tuple(hdr["files"]),
    )


def verify_manifest_against_safetensors(manifest: ModelManifest, model_dir: Path) -> Dict[str, Any]:
    """Compare a ModelManifest against safetensors headers by total elements and overlapping tensor shapes."""
    hdr = read_safetensors_headers(model_dir)
    summary = manifest.summary()
    dev_elems = int(summary["device_parameter_elements"])
    host_elems = int(summary["host_only_parameter_elements"])
    hdr_elems = int(hdr["total_elements"])
    matched_with_host = hdr_elems == (dev_elems + host_elems)
    elem_ok = (hdr_elems == dev_elems) or matched_with_host
    expected = (dev_elems + host_elems) if matched_with_host else dev_elems

    hdr_tensors: Dict[str, Dict[str, Any]] = hdr["tensors"]
    manifest_unique = {p.name: p for p in manifest.parameters if p.tied_to is None}
    overlapping = [n for n in manifest_unique if n in hdr_tensors]
    shape_mismatches: List[Dict[str, Any]] = []
    for n in overlapping:
        m_shp = list(manifest_unique[n].shape)
        h_shp = list(hdr_tensors[n]["shape"])
        if m_shp != h_shp:
            shape_mismatches.append({"name": n, "manifest_shape": m_shp, "header_shape": h_shp})

    missing_in_header: List[str] = []
    extra_in_header: List[str] = []
    if overlapping:
        missing_in_header = [n for n in manifest_unique if n not in hdr_tensors and not manifest_unique[n].host_only][:20]
        extra_in_header = [n for n in hdr_tensors if n not in manifest_unique][:20]

    ok = elem_ok and (not shape_mismatches)
    return {
        "ok": ok,
        "spec_elements": dev_elems,
        "host_only_elements": host_elems,
        "header_elements": hdr_elems,
        "delta_elements": dev_elems - hdr_elems if not matched_with_host else 0,
        "matched_expected": expected,
        "overlapping_tensors": len(overlapping),
        "shape_mismatches": shape_mismatches,
        "missing_in_header": missing_in_header,
        "extra_in_header": extra_in_header,
        "tensor_count": hdr["tensor_count"],
        "files": hdr["files"],
    }
