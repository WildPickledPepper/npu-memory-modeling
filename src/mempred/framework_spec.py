"""Auditable lifecycle programs supplied by the caller, never imported as Python."""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import TrainingPlan
from .schema import STORAGE_CATEGORIES, eval_dim_expr, normalize_dtype
from .source_audit import CallIndex
from .source_integrity import read_complete


PHASES = (
    "prefetch_forward", "pre_forward", "post_forward",
    "prefetch_backward", "pre_backward", "post_backward", "final_callback",
    "before_optimizer", "after_optimizer",
)
AUDIT = ("placement", "schedule", "offload", "optimizer", *PHASES)
FIELDS = {
    "allocate": {"name", "bytes", "category", "dtype"},
    "alias": {"name", "source"},
    "cast": {"name", "source", "dtype"},
    "clone": {"name", "source"},
    "launch": {"name", "source", "target"},
    "join": {"name"},
    "copy": {"source", "target"},
    "copy_temp": {"source", "target", "dtype", "site"},
    "wait": {"name"},
    "release": {"name"},
    "bind": {"name"},
    "publish": {"name"},
}
CONDITIONS = {"has_grad", "no_grad", "first_micro", "last_micro", "final_use", "reused"}
SIZES = {
    "weight_bytes", "local_weight_bytes", "compute_shard_bytes", "reduce_bytes",
    "reduce_shard_bytes", "grad_shard_bytes", "full_grad_bytes", "world_size",
    "fsdp_size", "step", "microbatch",
}
_DEALLOC_TOKENS = (
    "release", "free", "reshard", "clear", "pop", "resize_", "empty_",
    "drop", "dealloc", "evict", "discard", "reset", "unmap", "offload",
    "record_stream", "set_", "zero_grad", "finalize",
)
_SKIP_GUARD_TOKENS = ("is_root", "world_size", "reshard_after_forward", "no_reshard", "offload")
_SCALAR_NAME_TOKENS = (
    "numel", "size", "len", "offset", "index", "idx", "dim", "rank", "world",
    "step", "count", "shape", "stride", "chunk", "num_", "max_", "min_",
    "start", "end", "pad", "align", "factor", "bytes",
)
_SCALAR_CALL_NAMES = (
    "numel", "size", "dim", "ndimension", "nelement", "element_size",
    "len", "range", "slice", "max", "min", "int", "stride", "storage_offset",
)
_OUT_OF_PLACE_CALLS = ("to", "float", "bfloat16", "half", "cat", "stack", "clone", "contiguous")


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Expected an evidence file under the evidence root: {name}")
    return path


def inspect_framework(plan: TrainingPlan, root: Path, sources: list[str]) -> dict:
    """Index definitions without executing the trainer or claiming verification."""
    files = {}
    for name in sources:
        path = _file(root, name)
        data = read_complete(path)
        entry = {"sha256": hashlib.sha256(data).hexdigest(), "lines": len(data.splitlines())}
        if path.suffix == ".py":
            nodes = ast.walk(ast.parse(data))
            entry["definitions"] = [
                [n.name, n.lineno, n.end_lineno] for n in nodes
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
        files[name] = entry
    return {
        "schema_version": "mempred-framework-v1",
        "framework": "", "version": "", "plan_sha256": _digest(plan.to_dict()),
        "files": files,
        "evidence": {key: {"status": "unknown", "note": ""} for key in AUDIT},
        "rules": {phase: [] for phase in PHASES},
    }


def _check_event(phase: str, event: dict) -> None:
    if not isinstance(event, dict) or not isinstance(event.get("action"), str) or event["action"] not in FIELDS:
        raise ValueError(f"{phase}: unsupported action {event!r}")
    action = event["action"]
    required = FIELDS[action] | {"action"}
    extra = set(event) - required - {"unit", "when", "if_live", "if_absent", "label"}
    if action == "release" and (event.get("until") == "phase_end" or (
            phase in ("pre_backward", "post_backward") and event.get("until") == "final_callback")):
        extra.discard("until")
    if extra or required - set(event):
        raise ValueError(f"{phase}.{action}: missing {required - set(event)}, unexpected {extra}")
    for key, value in event.items():
        if key != "bytes" and (not isinstance(value, str) or not value.strip()):
            if key in ("if_live", "if_absent"):
                raise ValueError(f"{phase}.{action}: {key} must be a non-empty storage name string, got {value!r}")
            raise ValueError(f"{phase}.{action}: invalid {key}")
    if "when" in event and event["when"] not in CONDITIONS:
        raise ValueError(f"{phase}: invalid condition {event['when']}")
    if action == "bind" and phase not in ("pre_forward", "pre_backward"):
        raise ValueError(f"{phase}: bind belongs before computation")
    if action in ("copy_temp", "cast") and event["dtype"] not in {"compute", "weight", "reduce", "grad"}:
        if normalize_dtype(event["dtype"]) == "none":
            raise ValueError(f"{phase}: {action} needs an explicit result dtype")
    if action == "allocate":
        if event["category"] not in STORAGE_CATEGORIES:
            raise ValueError(f"{phase}: unknown storage category")
        if event["dtype"] not in {"compute", "weight", "reduce", "grad"}:
            normalize_dtype(event["dtype"])
        try:
            eval_dim_expr(event["bytes"], dict.fromkeys(SIZES, 1))
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{phase}: invalid bytes expression: {exc}") from exc


def _binding(data, key):
    item = data["evidence"][key]
    return _digest({
        "phase": key, "framework": data["framework"], "version": data["version"],
        "plan": data["plan_sha256"], "files": data["files"],
        "claim": {k: v for k, v in item.items() if k != "review_sha256"},
        "events": data["rules"].get(key, []),
    })


def _has_dealloc_evidence(nodes: list[ast.AST]) -> bool:
    for node in nodes:
        if isinstance(node, ast.Delete):
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant) and node.value.value is None:
            return True
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func).split(".")[-1].lower()
            if any(tok in fn for tok in _DEALLOC_TOKENS):
                return True
    return False


def _find_skip_guards(nodes: list[ast.AST]) -> list[str]:
    found: set[str] = set()
    for node in nodes:
        if isinstance(node, (ast.If, ast.IfExp)):
            cond = ast.unparse(node.test)
            for tok in _SKIP_GUARD_TOKENS:
                if tok in cond:
                    found.add(tok)
    return sorted(found)


def _find_implicit_temp_ops(nodes: list[ast.AST]) -> list[str]:
    ignored_binop_ids: set[int] = set()
    scalar_call_ids: set[int] = set()
    for node in nodes:
        if isinstance(node, ast.Subscript):
            for sub_n in ast.walk(node.slice):
                ignored_binop_ids.add(id(sub_n))
        elif isinstance(node, ast.Call):
            fn = ast.unparse(node.func).split(".")[-1]
            if fn in ("range", "len", "slice", "min", "max"):
                for arg_n in ast.walk(node):
                    ignored_binop_ids.add(id(arg_n))
            if fn in _SCALAR_CALL_NAMES:
                for sub_n in ast.walk(node):
                    scalar_call_ids.add(id(sub_n))

    hits: list[str] = []
    seen: set[str] = set()
    for node in sorted(nodes, key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
        if (
            isinstance(node, ast.BinOp)
            and id(node) not in ignored_binop_ids
            and isinstance(node.op, (ast.Div, ast.Mult, ast.Add, ast.Sub))
        ):
            if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
                continue
            idents = [
                n.id.lower()
                for n in ast.walk(node)
                if id(n) not in scalar_call_ids and isinstance(n, ast.Name)
            ] + [
                n.attr.lower()
                for n in ast.walk(node)
                if id(n) not in scalar_call_ids and isinstance(n, ast.Attribute)
            ]
            if not idents or all(any(tok in ident for tok in _SCALAR_NAME_TOKENS) for ident in idents):
                continue
            desc = f"line {node.lineno}: {ast.unparse(node)[:80]}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            fn = node.func.attr
            if fn not in _OUT_OF_PLACE_CALLS:
                continue
            if fn == "to" and not (node.args or node.keywords):
                continue
            desc = f"line {node.lineno}: {ast.unparse(node)[:80]}"
        else:
            continue
        if desc not in seen:
            seen.add(desc)
            hits.append(desc)
            if len(hits) >= 5:
                break
    return hits


def _helper_release(index, file, call):
    """Recognize only a uniquely resolved, unconditional, one-statement release wrapper."""
    matches = index.resolve(file, call)
    if len(matches) != 1:
        return None
    _, fn = matches[0]
    if fn.decorator_list or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Expr):
        return None
    inner = fn.body[0].value
    if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "release" and len(inner.args) == 1 and isinstance(inner.args[0], ast.Name)):
        return None
    params = fn.args.posonlyargs + fn.args.args
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "self":
        params = params[1:]
    if len(params) != len(call.args) or call.keywords:
        return None
    for param, value in zip(params, call.args):
        if param.arg == inner.args[0].id and isinstance(value, (ast.Name, ast.Attribute)):
            return ast.unparse(value).split(".")[-1]
    return None


def _check_reference(key, item, content, plan, data, index) -> list[str]:
    warnings: list[str] = []
    start, end = item["lines"]
    snippet = b"\n".join(content.splitlines()[start - 1:end]).decode("utf-8-sig")
    if item["status"] == "config_verified":
        cfg = json.loads(content)
        if not isinstance(cfg, dict):
            raise ValueError(f"{key}: expected a configuration object")
        resolved = plan.to_dict()
        for field in cfg.keys() & resolved.keys():
            if field == "runtime_spec" or json.dumps(field) not in snippet:
                continue
            if json.dumps(cfg[field], sort_keys=True) != json.dumps(resolved[field], sort_keys=True):
                raise ValueError(f"{key}: cited {field} conflicts with plan")
        if not snippet.strip(" \n\t{},"):
            raise ValueError(f"{key}: empty config citation")
        return warnings
    if not item["file"].endswith(".py"):
        raise ValueError(f"{key}: use Python source or mark this evidence as assumed")
    tree = index.trees[item["file"]]
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant):
            if any(isinstance(t, ast.Name) and t.id in ("VERSION", "__version__") for t in n.targets):
                if isinstance(n.value.value, str) and n.value.value != data["version"]:
                    raise ValueError(f"{key}: version contradicts {item['file']}:{n.lineno}")
    nodes = [n for n in ast.walk(tree) if start <= getattr(n, "lineno", 0) <= end]
    if not any(isinstance(n, (ast.Call, ast.Assign, ast.AnnAssign, ast.Delete, ast.Return, ast.If))
               for n in nodes):
        raise ValueError(f"{key}: no executable evidence in citation")
    # Where handles are named explicitly in source, check the ordered operations.
    # Other implementations (views, reference drops, C++ hooks) still require review.
    if key not in PHASES:
        return warnings
    actions = []
    helper_releases = set()
    for node in sorted(nodes, key=lambda n: (n.lineno, n.col_offset)):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        if (isinstance(node.func, ast.Attribute) and node.func.attr in ("release", "publish")
                and isinstance(node.args[0], (ast.Name, ast.Attribute))):
            actions.append((node.func.attr, ast.unparse(node.args[0]).split(".")[-1]))
        elif not index.guards(node) and (name := _helper_release(index, item["file"], node)):
            actions.append(("release", name))
            helper_releases.add(name)
    events = data["rules"].get(key, [])
    # A deferred handle drop can represent an implicit Python reference transfer.
    # Preserve all explicit named calls, including their order and multiplicity.
    ordered = []
    for event in events:
        if event["action"] not in ("release", "publish"):
            continue
        action = (event["action"], event["name"])
        if event.get("until") and action not in actions:
            warnings.append(f"{key}: verify implicit retention of {event['name']} until {event['until']}")
            continue
        ordered.append(action)
    if actions and ordered != actions:
        raise ValueError(f"{key}: release/publish order contradicts cited calls {actions}")
    if key in ("pre_forward", "post_forward", "pre_backward", "post_backward"):
        has_early_release = any(
            ev["action"] == "release" and not ev.get("until") and ev["name"] not in helper_releases
            and any(
                later["action"] in ("allocate", "copy_temp", "cast", "clone")
                and (ev.get("unit", "*") == "*" or later.get("unit", "*") == "*" or ev.get("unit") == later.get("unit"))
                for later in events[idx + 1:]
            )
            for idx, ev in enumerate(events)
        )
        if has_early_release and not _has_dealloc_evidence(nodes):
            raise ValueError(
                f"{key}: early release before allocate requires explicit deallocation evidence in cited lines "
                f"(del, '= None', resize_(0), free/reshard/release/clear/pop); otherwise defer release until after allocations"
            )
        if any(ev["action"] == "release" and ev.get("unit", "*") == "*" for ev in events):
            guards = _find_skip_guards(nodes)
            if guards:
                warnings.append(
                    f"{key}: cited source contains conditional guard(s) {guards} while release rules use "
                    f"wildcard unit='*'; verify no wrap unit skips release"
                )
    if key in ("pre_forward", "post_forward", "pre_backward", "post_backward", "final_callback", "before_optimizer", "after_optimizer"):
        implicit_ops = _find_implicit_temp_ops(nodes)
        if implicit_ops:
            warnings.append(
                f"{key}: cited source contains out-of-place tensor op/cast {implicit_ops}; "
                f"verify whether Python allocates a full temporary tensor while inputs remain live"
            )
    return warnings


@dataclass(frozen=True)
class FrameworkSpec:
    data: dict[str, Any]
    evidence_root: Path

    @classmethod
    def from_json(cls, path: Path, evidence_root: Path | None = None) -> FrameworkSpec:
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8-sig")), evidence_root or path.parent)

    def bind_review(self, plan: TrainingPlan) -> FrameworkSpec:
        """Pin explicitly reviewed claims. This records a decision, not proof of intent."""
        result = deepcopy(self)
        for key, claim in result.data["evidence"].items():
            if claim.get("status") in ("source_verified", "config_verified"):
                claim["review_sha256"] = _binding(result.data, key)
        result.audit(plan)
        return result

    def audit(self, plan: TrainingPlan, *, indexed=None, request=None) -> dict:
        d = self.data
        if not isinstance(d, dict) or set(d) != {
            "schema_version", "framework", "version", "plan_sha256", "files", "evidence", "rules"
        } or d["schema_version"] != "mempred-framework-v1":
            raise ValueError("Invalid FrameworkSpec; start with inspect-framework")
        if not all(isinstance(d[k], str) and d[k].strip() for k in ("framework", "version")):
            raise ValueError("Framework name and version are required")
        if not plan.framework_profile.startswith("custom"):
            raise ValueError("FrameworkSpec requires framework_profile=custom or custom:<name>, not a preset")
        rs = plan.resolved_runtime_spec()
        if rs.custom_hooks or rs.release_backward_ag_after_copy is not None or rs.defer_dp_allreduce_to_root is not None:
            raise ValueError("Move legacy collective flags and custom_hooks into FrameworkSpec events")
        if d["plan_sha256"] != _digest(plan.to_dict()):
            raise ValueError("TrainingPlan changed; re-audit the framework for this plan")
        if not all(isinstance(d[k], dict) for k in ("rules", "files", "evidence")):
            raise ValueError("rules, files and evidence must be objects")
        if set(d["rules"]) != set(PHASES) or set(d["evidence"]) != set(AUDIT):
            raise ValueError("Missing or unknown lifecycle phase/evidence; compare with inspect-framework")
        for phase, events in d["rules"].items():
            if not isinstance(events, list):
                raise ValueError(f"{phase} must be an ordered event list")
            for event in events:
                _check_event(phase, event)
        issues = []
        assumptions = []
        checked = {}
        for name, info in d["files"].items():
            content = read_complete(_file(self.evidence_root, name))
            if not isinstance(info, dict) or hashlib.sha256(content).hexdigest() != info.get("sha256"):
                raise ValueError(f"Evidence changed: {name}; inspect and review again")
            checked[name] = content
        for name, content in (indexed or {}).items():
            if name in checked and content != checked[name]:
                raise ValueError(f"Conflicting framework and fact sources: {name}")
            checked[name] = content
        index = CallIndex(checked)
        warnings: list[str] = []
        reviewed_answers = set()
        for key, item in d["evidence"].items():
            if not isinstance(item, dict):
                raise ValueError(f"Invalid evidence: {key}")
            status = item.get("status")
            note = item.get("note")
            if status == "unknown" or not isinstance(note, str) or not note.strip():
                issues.append(key)
                continue
            if status == "assumed":
                assumptions.append(f"{key}: {note}")
                continue
            if status not in ("source_verified", "config_verified"):
                raise ValueError(f"{key}: invalid evidence status")
            ref = item.get("file")
            if not isinstance(ref, str) or ref not in d["files"]:
                raise ValueError(f"{key}: missing evidence file reference")
            lines = item.get("lines")
            if not (isinstance(lines, list) and len(lines) == 2 and all(type(i) is int for i in lines)
                    and 1 <= lines[0] <= lines[1] <= len(checked[ref].splitlines())):
                raise ValueError(f"{key}: expected valid [first_line, last_line] in {ref}")
            warnings.extend(_check_reference(key, item, checked[ref], plan, d, index))
            reviews = item.get("question_reviews", {})
            if not isinstance(reviews, dict):
                raise ValueError(f"{key}: expected question_reviews object")
            for claim in reviews.values():
                if (not isinstance(claim, dict) or not isinstance(claim.get("note"), str)
                        or not claim["note"].strip()):
                    raise ValueError(f"{key}: missing question review reason")
                path, span = claim.get("file"), claim.get("lines")
                if (path not in checked or not isinstance(span, list) or len(span) != 2
                        or not all(type(i) is int for i in span)
                        or not 1 <= span[0] <= span[1] <= len(checked[path].splitlines())):
                    raise ValueError(f"{key}: invalid question review citation")
                answer = (path, *span, claim["note"].strip())
                if answer in reviewed_answers:
                    raise ValueError(f"{key}: identical answer reused for multiple questions")
                reviewed_answers.add(answer)
            if item.get("review_sha256") != _binding(d, key):
                raise ValueError(f"{key}: missing or stale review; inspect the claim and events before binding")
        if issues:
            raise ValueError(f"Unresolved framework evidence: {', '.join(issues)}")
        analysis = index.trace(d["evidence"], d["rules"], _find_implicit_temp_ops, request=request or {})
        warnings.extend(analysis["pending"])
        if analysis["callee_hints"]:
            warnings.append(f"{len(analysis['callee_hints'])} possible out-of-place expressions in callees; "
                            "review source_analysis.callee_hints")
        return {
            "framework": d["framework"], "version": d["version"], "spec_sha256": _digest(d),
            "semantic_proof": False,
            "source_analysis": analysis,
            "source_hashes": {name: hashlib.sha256(content).hexdigest() for name, content in checked.items()},
            "assumptions": assumptions, "warnings": warnings, "evidence": d["evidence"],
        }
