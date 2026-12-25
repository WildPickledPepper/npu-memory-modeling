"""Versioned device-side allocation decisions. No runtime imports or fitted residuals."""
from __future__ import annotations

import json
import math
import re

from .hardware import EMBEDDING as _CANN, PROFILE_FIELDS, architecture, hardware_report, validate_profile
from .tensor_layout import contiguous
from .workspace_model import TARGET, VERSION, WorkspaceAudit, modeled
from . import workspace_contracts as contracts

_KEYS = {"hardware", "arch", "cann", "torch_npu", "dispatch", "tied_grad_add", "workspaces",
         "aclnn_matmul", "aclnn_ops", "cube_math_type", "linear_layout", "workspace_model"}
MATRIX_OPS = {"linear", "conv1d", "conv2d", "grouped_matmul"}


def backend_dependencies(config):
    """Describe which existing device rule revision a candidate can use, without guessing dispatch."""
    version = config.get("cann")
    revisions = {v: data[0] for v, data in _CANN.items() if version is None or v == version}
    result = dict(hardware=config.get("hardware"), arch=architecture(config), target=hardware_report(config),
                cann=version, torch_npu=config.get("torch_npu"), dispatch=config.get("dispatch"),
                embedding_revisions=revisions, workspace_count=len(config.get("workspaces", [])))
    if "aclnn_matmul" in config:
        result.update(matmul_queries=len(config["aclnn_matmul"]["queries"]),
                      cube_math_type=config["cube_math_type"])
    return result


def _missing_fields(sig):
    return [k for k in ("hardware", "cann", "torch_npu", "dispatch", "layout")
            if not isinstance(sig.get(k), str) or sig[k].strip() in ("", "unspecified")]


def validate_backend(config):
    if not isinstance(config, dict) or set(config) - (_KEYS | PROFILE_FIELDS):
        raise ValueError(f"Expected backend fields {sorted(_KEYS | PROFILE_FIELDS)}")
    for key, value in config.items():
        if key not in PROFILE_FIELDS and key not in ("workspaces", "aclnn_matmul", "aclnn_ops", "cube_math_type") and (
                not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Expected a non-empty backend.{key}")
    if "cube_math_type" in config and (type(config["cube_math_type"]) is not int or config["cube_math_type"] not in range(4)):
        raise ValueError("Invalid cube_math_type")
    if config.get("linear_layout", "ND") != "ND":
        raise ValueError("Only ND is supported for linear_layout")
    if "workspace_model" in config and (config["workspace_model"] not in (VERSION, contracts.VERSION) or any(
            config.get(k) != v for k, v in TARGET.items())):
        raise ValueError("Offline workspace model requires matching A2 hardware, dispatch and versions")
    if "aclnn_matmul" in config:
        from .matmul_workspace import validate_cache
        validate_cache(config)
    if "aclnn_ops" in config:
        from .operator_workspace import validate
        validate(config)
    if config.get("tied_grad_add", "out_of_place") not in ("inplace", "out_of_place"):
        raise ValueError("Invalid tied_grad_add")
    validate_profile(config)
    rows = config.get("workspaces", [])
    if not isinstance(rows, list):
        raise ValueError("Expected backend.workspaces list")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"signature", "bytes", "source"}:
            raise ValueError("Workspace requires signature, bytes and source")
        if not isinstance(row["source"], str) or not row["source"].strip() or not isinstance(row["signature"], dict):
            raise ValueError("Workspace requires a signature and provenance")
        if type(row["bytes"]) is not int or row["bytes"] < 0:
            raise ValueError("Invalid workspace bytes")
        missing = _missing_fields(row["signature"])
        if missing:
            raise ValueError(f"Workspace requires explicit signature.{missing[0]}. "
                             "Set backend fields and graph node attrs.layout, then regenerate the signature.")


def embedding_rule(config, rows, shape, scale):
    """Model only the additional full-table FP32 intermediate on the ACLNN path."""
    arch = architecture(config)
    version = config.get("cann")
    if (config.get("dispatch") != "aclnn" or version not in _CANN
            or arch not in ("DAV_2201", "regbase") or not rows or len(shape) != 2):
        return None
    revision, condition, cast, alloc = _CANN[version]
    num_weights, hidden = shape
    small = (rows + num_weights) * hidden * 2 < 100 * 1024**2
    cast_fp32 = arch == "DAV_2201" and (rows < 512 or small or scale)
    return dict(arch=arch, cann=version, revision=revision, lines=[condition, cast, alloc],
                rows=rows, small=small, scale_grad_by_freq=scale, dtype="fp32" if cast_fp32 else "none")


def assumed_embedding_rule(config, rows, shape, scale):
    """Use only the common branch of supported releases. Never complete a workspace signature."""
    if (not config.get("hardware") or not architecture({"hardware": config["hardware"]})
            or config.get("dispatch", "aclnn") != "aclnn"
            or not re.fullmatch(r"2\.10(?:\.\d+)?(?:\.post\d+)?", config.get("torch_npu", ""))):
        return None
    versions = [config["cann"]] if "cann" in config else list(_CANN)
    rules = [embedding_rule(dict(config, cann=v, dispatch="aclnn"), rows, shape, scale) for v in versions]
    if not all(rules) or len({r["dtype"] for r in rules}) != 1:
        return None
    return dict(assumed=True, dtype=rules[0]["dtype"], candidates=rules,
                missing=[k for k in ("cann", "dispatch") if k not in config])


class BackendAllocations:
    def __init__(self, config):
        self.config = config or {}
        self.used = set()
        self.sites = {}
        self.assumptions = {}
        self.operator_records = self.config.get("aclnn_ops", {}).get("records", {})
        self.profile_ops = {json.loads(k)[0] for k in self.operator_records}
        self.missed_ops = set()
        self.transposed_dw = set()
        self.contracts = self.config.get("workspace_model") == contracts.VERSION
        self.plateaus = None
        if self.contracts and "aclnn_matmul" in self.config:
            from .matmul_workspace import plateau_index
            self.plateaus = plateau_index(self.config["aclnn_matmul"])
        self.workspace_audit = WorkspaceAudit(self.config["workspace_model"]) if self.config.get("workspace_model") else None
        if self.contracts:
            self.assumptions["Conditional A2 paths use explicit reference implementations. Check rotary layout, "
                             "expert dispatch, loss tiles and fused operator contracts before using the estimate."] = None
        if self.workspace_audit:
            self.assumptions["Offline A2 workspace estimates are empirical. Check workspace_coverage for "
                             "unmatched dispatch, custom implementations and composite storage."] = None
        if self.operator_records:
            self.assumptions["Isolated ACLNN samples assume matching dispatch, contiguous output gradients "
                             "and dense weights. Unmatched shapes or layouts have no measured correction."] = None
        if "aclnn_matmul" in self.config:
            self.assumptions["ACLNN matmul planning bytes assumed allocator-visible. Verify ND weights, "
                             "contiguous output gradient, dW-first execution and math mode on this device."] = None

    def record(self, name, event, size, alternative, reason, **extra):
        key = (name, size, alternative, json.dumps(extra.get("signature"), sort_keys=True))
        item = self.sites.setdefault(key, dict(name=name, events=[], bytes=size, alternative_bytes=alternative,
                                               reason=reason, **extra))
        if "signature" in extra:
            item["missing_signature_fields"] = _missing_fields(extra["signature"])
        item["events"].append(event)

    def workspace(self, ctx, node, phase):
        """Return total allocator-visible scratch for this event. Never add two estimates."""
        signature = {k: self.config.get(k) for k in ("hardware", "arch", "cann", "torch_npu", "dispatch")}
        signature["arch"] = architecture(self.config)
        if node.op == "flash_attention":
            signature["flash_attention_api"] = self.config.get("flash_attention_api")
        signature.update(node=node.id, op=node.op, phase=phase, dtype=ctx.plan.compute_dtype,
                         inputs=[list(ctx.tensors[n].shape) for n in node.inputs],
                         input_dtypes=[ctx.tensors[n].dtype for n in node.inputs],
                         params=[list(ctx.effective_param_shape(n)) for n in node.params],
                         attrs=node.attrs, layout=node.attrs.get("layout", "unspecified"),
                         grad_targets=[name for name, *_ in ctx.param_grad_targets(node.params)] if phase == "backward" else [])
        if node.op == "linear" and "_sp_tokens" in node.attrs:
            signature["inputs"][0][1] = node.attrs["_sp_tokens"]
        if node.op == "linear" and phase == "backward":
            signature["input_grad"] = ctx.tensors[node.inputs[0]].requires_grad
        if node.op == "linear":
            x = ctx.tensors[node.inputs[0]]
            signature["layout"] = node.attrs.get("layout", self.config.get("linear_layout", "unspecified"))
            if "cube_math_type" in self.config:
                signature["cube_math_type"] = self.config["cube_math_type"]
            if x.storage_offset or not contiguous(x.shape, x.stride):
                signature["noncontiguous_input"] = True
        signature = json.loads(json.dumps(signature))
        matches = [(i, item) for i, item in enumerate(self.config.get("workspaces", []))
                   if item["signature"] == signature and
                   json.dumps(item["signature"], sort_keys=True) == json.dumps(signature, sort_keys=True)]
        if len(matches) > 1:
            raise ValueError(f"Duplicate workspace for {node.id}")
        if matches:
            i, item = matches[0]
            self.used.add(i)
            if self.workspace_audit:
                self.workspace_audit.mark(node.op, phase, "exact")
            return item["bytes"], item["source"], signature
        if node.op in self.profile_ops:
            from .operator_workspace import descriptor
            entry = self.operator_records.get(descriptor(ctx, node, phase))
            if entry is not None:
                if self.workspace_audit:
                    self.workspace_audit.mark(node.op, phase, "exact")
                return entry["bytes"], entry["source"], signature
            if not self.workspace_audit:
                self.missed_ops.add((node.op, phase))
        if node.op == "linear" and "aclnn_matmul" in self.config:
            from .matmul_workspace import lookup_linear
            record = lookup_linear(signature, self.config["aclnn_matmul"], index=self.plateaus)
            if record is not None:
                if phase == "backward":
                    self.transposed_dw.add(node.id)
                if self.workspace_audit:
                    self.workspace_audit.mark(node.op, phase, "empirical" if record.get("estimated") else "exact")
                return record["bytes"], record["source"], signature
        if self.workspace_audit:
            size = modeled(ctx, node, phase)
            if self.contracts and size is None:
                size = contracts.projection(ctx, node, phase)
                if size is not None:
                    self.workspace_audit.mark(node.op, phase, "conditional")
                    return size, contracts.VERSION, signature
            self.workspace_audit.mark(node.op, phase, "empirical" if size is not None else "unknown")
            if size is not None:
                return size, VERSION, signature
            self.missed_ops.add((node.op, phase))
        return None, None, signature

    def embedding(self, ctx, node, event):
        shape = ctx.effective_param_shape(node.params[0])
        rows = math.prod(ctx.tensors[node.inputs[0]].shape)
        attrs = node.attrs
        scale = attrs.get("scale_grad_by_freq", False)
        if type(scale) is not bool:
            raise ValueError("scale_grad_by_freq must be boolean")
        value = attrs.get("backward_accum_dtype")
        if value not in (None, "none", "fp32"):
            raise ValueError("Invalid backward_accum_dtype")
        rule = None if attrs.get("sparse") else embedding_rule(self.config, rows, shape, scale)
        if rule and value is not None and value != rule["dtype"]:
            raise ValueError(f"{node.id}: backward_accum_dtype conflicts with selected CANN rule")
        if rule is None and value is None and not attrs.get("sparse") and ctx.plan.compute_dtype in ("fp16", "bf16"):
            rule = assumed_embedding_rule(self.config, rows, shape, scale)
        full = math.prod(shape) * 4
        size, source, signature = self.workspace(ctx, node, "backward")
        dtype = rule["dtype"] if rule else value
        fallback = full if dtype == "fp32" else 0
        alternative = fallback
        if size is None:
            size = fallback
            alternative = 0 if size else full
            if rule:
                source = "ACLNN full-table intermediate only; other workspace and allocator reuse unknown"
                if rule.get("assumed"):
                    source = (f"Assumed ACLNN backward_accum_dtype={dtype} from compatible rules "
                              f"{[r['cann'] for r in rule['candidates']]}, missing {rule['missing']}. "
                              "Dispatch/version unverified, other workspace unknown.")
                if "scale_grad_by_freq" not in attrs:
                    self.assumptions[f"{node.id}: scale_grad_by_freq=False by default"] = None
            elif value is not None:
                source = f"graph backward_accum_dtype={value}"
            else:
                source = "backward_accum_dtype unresolved; no full-table accumulator included"
            if rule or value is None:
                self.assumptions[f"{node.id}: {source}"] = None
        self.record(f"{node.id}.embedding_backward", event, size, alternative, source, rule=rule, signature=signature)
        return size

    def impact(self, rows):
        """Recompute peaks for a single event-local substitution, preserving competing peaks."""
        if not rows:
            return []
        last = max(r["step"] for r in rows)
        orders = {step: sorted((i for i, r in enumerate(rows) if r["step"] == step),
                               key=lambda i: -rows[i]["peak_bytes"]) for step in {1, last}}
        ranked = []
        for item in self.sites.values():
            windows = {}
            for label, step in (("cold", 1), ("steady", last)):
                events = {i for i in item["events"] if rows[i]["step"] == step}
                if not events:
                    continue
                order = orders[step]
                hit = max(events, key=lambda i: (rows[i]["peak_bytes"], -i))
                peak = rows[order[0]]["peak_bytes"]
                alt = item["alternative_bytes"]
                change = None
                if alt is not None:
                    other = next((rows[i]["peak_bytes"] for i in order if i not in events), 0)
                    change = max(other, rows[hit]["peak_bytes"] - item["bytes"] + alt) - peak
                windows[label] = dict(event_id=hit, headroom_bytes=peak - rows[hit]["peak_bytes"],
                                      peak_delta_bytes=change)
            if not windows:
                continue
            chosen = max(windows, key=lambda k: (abs(windows[k]["peak_delta_bytes"] or 0),
                                                  -windows[k]["headroom_bytes"], k == "steady"))
            change = windows[chosen]["peak_delta_bytes"]
            ranked.append({**item, **windows[chosen], "windows": windows, "window": chosen,
                           "review": "unbounded" if change is None else "changes_peak" if change else "no_change"})
        return sorted(ranked, key=lambda r: ({"changes_peak": 0, "unbounded": 1, "no_change": 2}[r["review"]],
                                             -abs(r["peak_delta_bytes"] or 0), r["headroom_bytes"], r["name"]))


def nearest_workspace(rows, impacts):
    """Minimum additional live bytes at an unmatched workspace site to exceed the all-step peak."""
    candidates = ((i, item) for item in impacts if item["review"] == "unbounded" and item.get("signature")
                  for i in item["events"])
    hit = max(candidates, key=lambda pair: rows[pair[0]]["peak_bytes"], default=None)
    if hit is None:
        return None
    i, item = hit
    event = rows[i]
    peak = max(row["peak_bytes"] for row in rows)
    return dict(name=item["name"], event_id=event["event_id"], step=event["step"],
                microbatch=event["microbatch"], phase=event["phase"], module=event["module"],
                event_peak_bytes=event["peak_bytes"], assumed_bytes=item["bytes"],
                additional_bytes_to_exceed=peak - event["peak_bytes"] + 1,
                missing_signature_fields=item["missing_signature_fields"])
