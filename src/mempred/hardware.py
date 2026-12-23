"""Offline hardware knowledge. A product family does not identify usable HBM or a kernel binary."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import re


PRODUCTS = "https://www.hiascend.com/en-sg/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html"
HCCL = "https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/maintenref/envvar/envref_07_0080.html"
FLASH = ("https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/"
         "context/ops-transformer/aclnnFlashAttentionScoreGrad.md")
EMBEDDING = {
    "9.2.0": ("88d0eaa8cf020c81b9c91a7896949664d14fdcbf", 234, 337, 378),
    "9.3.0": ("c240d52a125090c191a2110721e92f1d819698a6", 270, 385, 441),
}
# CANN architecture number and the internal ops-nn dispatch family are different fields.
_FAMILIES = {
    "A2": (2201, "DAV_2201", ("A2", "800T A2", "800I A2", "900 A2 POD", "200T A2 BOX16", "300I A2",
                              "A200I A2 BOX", "910B", "910B1", "910B2", "910B3", "910B4")),
    "A3": (2201, "DAV_2201", ("A3", "800T A3", "800I A3", "9000 A3 SUPERPOD", "900 A3 SUPERPOD",
                              "A200T A3 BOX8", "910_93")),
    "950": (3510, "regbase", ("950", "950PR", "950DT", "ATLAS 350", "ATLAS 850", "ATLAS 650",
                              "ATLAS 850E", "ATLAS 650E", "950 SUPERPOD", "950 SUPERPOD FLEX")),
}
_FEATURES = ("flash_attention", "use_fused_rmsnorm")
PROFILE_FIELDS = {"device_capacity_bytes", "safety_margin_bytes", "hccl_buffers_mib",
                  "operator_support", "profile_source", "flash_attention_api"}


def _product(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a non-empty hardware name")
    label = name.strip().upper()
    key = re.sub(r"^(ASCEND|ATLAS)\s*", "", label)
    for family, (number, arch, names) in _FAMILIES.items():
        if (key in names or label in names or (family == "A2" and re.fullmatch(r"910B\d{1,2}", key))
                or (family == "A3" and re.fullmatch(r"910_93\d{2}", key))
                or (family == "950" and re.fullmatch(r"950(PR|DT)_95\d{2}", key))):
            return family, number, arch
    return None, None, None


def architecture(config):
    name = config.get("hardware")
    known = _product(name)[2] if name is not None else None
    if known and config.get("arch", known) != known:
        raise ValueError("Hardware conflicts with backend arch")
    return config.get("arch", known)


def hardware_capabilities(hardware=None):
    """Return a fresh, JSON-safe catalog or the scope of one device's rules."""
    if hardware is None:
        return {family: hardware_capabilities(family) for family in _FAMILIES}
    family, number, arch = _product(hardware)
    entries = {}
    if family:
        for version, (revision, *lines) in EMBEDDING.items():
            entries[version] = dict(
                revision=revision, lines=lines, dispatch="aclnn",
                full_table_fp32="conditional" if arch == "DAV_2201" else "none",
                source=f"https://gitcode.com/cann/ops-nn/blob/{revision}/index/embedding_dense_grad_v2/"
                       "op_api/aclnn_embedding_dense_backward.cpp")
    return dict(hardware=hardware, family=family, npu_arch=number, arch=arch,
                names=list(_FAMILIES[family][2]) if family else [],
                status="architecture_rules" if family else "unknown",
                source=PRODUCTS if family else None, embedding_backward=entries,
                flash_attention_grad=(dict(api="aclnnFlashAttentionScoreGrad", cann="9.2.0",
                                           query_heads=[1, 256], head_dim=[1, 768],
                                           saved_stats=["softmaxMax", "softmaxSum"], fp32_lanes=8, source=FLASH)
                                      if family else None),
                device_capacity_bytes=None, workspace="exact signature only",
                operator_overrides=list(_FEATURES),
                hccl=dict(source=HCCL, policy="explicit per-domain send and receive buffers only"),
                unknown=["usable device memory", "allocator fragmentation", "communication timing",
                         "unmatched kernel workspaces", "throughput"])


def merge_backend(*inputs):
    """Combine target, plan and verified evidence without silently replacing a setting."""
    from .backend import validate_backend
    result = {}
    for config in inputs:
        if config is None:
            continue
        if not isinstance(config, dict):
            raise ValueError("Hardware profile must be a JSON object")
        for key, value in config.items():
            if key in result and (type(result[key]) is not type(value) or result[key] != value):
                raise ValueError(f"Backend {key} conflicts with another hardware input")
            result[key] = value
    validate_backend(result)
    return deepcopy(result)


def resolve_backend(plan, facts):
    fields = {key[8:]: fact["value"] for key, fact in (facts or {}).get("derived", {}).items()
              if key.startswith("backend:")}
    return merge_backend(plan.backend, fields)


def validate_profile(config):
    architecture(config)
    if "flash_attention_api" in config and config["flash_attention_api"] != "aclnnFlashAttentionScore":
        raise ValueError("Unknown flash_attention_api")
    for key in ("device_capacity_bytes", "safety_margin_bytes"):
        minimum = 1 if key == "device_capacity_bytes" else 0
        if key in config and (type(config[key]) is not int or config[key] < minimum):
            raise ValueError(f"Invalid {key}")
    buffers = config.get("hccl_buffers_mib", [])
    if not isinstance(buffers, list) or any(type(v) is not int or v < 1 for v in buffers):
        raise ValueError("hccl_buffers_mib requires positive integer sizes per active communicator")
    support = config.get("operator_support", {})
    if (not isinstance(support, dict) or set(support) - set(_FEATURES)
            or any(type(v) is not bool for v in support.values())):
        raise ValueError(f"operator_support requires boolean values for {_FEATURES}")
    if "profile_source" in config and (not isinstance(config["profile_source"], str) or not config["profile_source"].strip()):
        raise ValueError("Expected a non-empty profile_source")
    if "device_capacity_bytes" in config and memory_budget(config)["allocated_budget_bytes"] <= 0:
        raise ValueError("Hardware reservations leave no allocated budget")


def memory_budget(config, limit=None):
    """All quantities are per logical device. External buffers are outside allocated."""
    physical = config.get("device_capacity_bytes")
    margin = config.get("safety_margin_bytes", 0)
    buffers = config.get("hccl_buffers_mib")
    hccl = None if buffers is None else 2 * sum(buffers) * 1024**2
    available = physical - margin - (hccl or 0) if physical is not None else None
    budget = min((v for v in (available, limit) if v is not None), default=None)
    return dict(device_capacity_bytes=physical, safety_margin_bytes=margin,
                hccl_buffer_bytes=hccl, requested_allocated_bytes=limit, allocated_budget_bytes=budget)


def hardware_report(config, limit=None):
    name = config.get("hardware")
    profile = hardware_capabilities(name) if name else {}
    notes = []
    if name and not profile.get("family"):
        notes.append(f"Unknown hardware {name}. No automatic architecture mapping.")
    if name and "device_capacity_bytes" not in config:
        notes.append("Physical memory per logical device was not provided.")
    if "device_capacity_bytes" not in config and (config.get("hccl_buffers_mib") or config.get("safety_margin_bytes")):
        notes.append("No physical capacity supplied. Reservations are informational only.")
    if config.get("hccl_buffers_mib"):
        notes.append("Assumed independent HCCL send and receive buffers per supplied domain. "
                     "Verify concurrent domains, buffer ownership and runtime version.")
    if "device_capacity_bytes" in config:
        notes.append("Unspecified external memory and fragmentation are not deducted from the device budget.")
    if config.get("flash_attention_api"):
        notes.append("When active, ACLNN training attention saves softmaxMax and softmaxSum. Verify scratch separately.")
    if name and not config.get("dispatch"):
        notes.append("Hardware alone does not verify kernel dispatch. Check the active CANN and torch_npu path.")
    return dict(profile=profile, effective_arch=architecture(config), budget=memory_budget(config, limit),
                operator_support=deepcopy(config.get("operator_support", {})),
                environment={k: config.get(k) for k in ("cann", "torch_npu", "dispatch", "flash_attention_api")},
                profile_source=config.get("profile_source"), hccl_source=HCCL if config.get("hccl_buffers_mib") else None,
                assumptions=notes)


def check_operators(config, graph):
    support = config.get("operator_support", {})
    if support.get("flash_attention") is False and any(
            n.op == "flash_attention" for b in graph.blocks for n in b.ops):
        raise ValueError("Hardware profile disables flash_attention")


def attention_stats(config, plan, query, key, value, heads):
    """Resolve saved training statistics only for an explicitly selected ACLNN API."""
    if plan.inference_only or not config.get("flash_attention_api"):
        return None
    from .optimizer import UnmodeledConfiguration
    rule = hardware_capabilities(config["hardware"])["flash_attention_grad"] if config.get("hardware") else None
    if (not rule or config.get("dispatch") != "aclnn" or config.get("cann") != rule["cann"]
            or len(query) not in (3, 4)):
        raise UnmodeledConfiguration("Verify flash_attention_api on the selected architecture, CANN and layout")
    divisor = heads if len(query) == 3 else 1
    dim, k_dim, v_dim = (shape[-1] // divisor for shape in (query, key, value))
    if not (1 <= heads <= rule["query_heads"][1] and 1 <= v_dim <= dim == k_dim <= rule["head_dim"][1]):
        raise ValueError("Local attention shape outside aclnnFlashAttentionScoreGrad constraints")
    return rule


def add_hardware_options(parser):
    parser.add_argument("--hardware", help="Target device, e.g. 910B2, A3, Ascend910_93, 950PR")
    parser.add_argument("--hardware-profile", type=Path, help="JSON backend settings and per-device memory budget")


def hardware_options(args):
    profile = json.loads(args.hardware_profile.read_text(encoding="utf-8-sig")) if args.hardware_profile else {}
    if not isinstance(profile, dict):
        raise ValueError("Hardware profile must be a JSON object")
    return merge_backend(profile, {"hardware": args.hardware} if args.hardware else {})


def probe_device(index, cann=None):
    """Explicit opt-in only. No training, weights, free-memory snapshots or host identifiers."""
    try:
        import torch_npu
    except ImportError as exc:
        raise ValueError("probe-hardware requires torch_npu on an Ascend host") from exc
    npu = torch_npu.npu
    if not 0 <= index < npu.device_count():
        raise ValueError("Select a visible logical NPU index")
    props = npu.get_device_properties(index)
    profile = dict(hardware=props.name, torch_npu=str(torch_npu.__version__),
                   device_capacity_bytes=props.total_memory,
                   profile_source=f"torch_npu.get_device_properties({index})")
    if cann:
        profile["cann"] = cann
    return merge_backend(profile)


def bind_hardware(plan, config):
    if config is None:
        return plan
    if not isinstance(config, dict):
        raise ValueError("Hardware profile must be a JSON object")
    if not config:
        return plan
    if isinstance(plan, dict):
        return dict(plan, backend=merge_backend(plan.get("backend"), config))
    return replace(plan, backend=merge_backend(plan.backend, config))
