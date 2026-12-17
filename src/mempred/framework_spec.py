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


PHASES = (
    "prefetch_forward", "pre_forward", "post_forward",
    "prefetch_backward", "pre_backward", "post_backward", "final_callback",
    "before_optimizer", "after_optimizer",
)
AUDIT = ("placement", "schedule", "offload", "optimizer", *PHASES)
FIELDS = {
    "allocate": {"name", "bytes", "category", "dtype"},
    "alias": {"name", "source"},
    "copy": {"source", "target"},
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
        data = path.read_bytes()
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
    if extra or required - set(event):
        raise ValueError(f"{phase}.{action}: missing {required - set(event)}, unexpected {extra}")
    for key, value in event.items():
        if key != "bytes" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{phase}.{action}: invalid {key}")
    if "when" in event and event["when"] not in CONDITIONS:
        raise ValueError(f"{phase}: invalid condition {event['when']}")
    if action == "bind" and phase not in ("pre_forward", "pre_backward"):
        raise ValueError(f"{phase}: bind belongs before computation")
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


def _check_reference(key, item, content, plan, data):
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
        return
    if not item["file"].endswith(".py"):
        raise ValueError(f"{key}: use Python source or mark this evidence as assumed")
    tree = ast.parse(content)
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
    actions = []
    for node in sorted(nodes, key=lambda n: (n.lineno, n.col_offset)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or not node.args:
            continue
        if node.func.attr in ("release", "publish") and isinstance(node.args[0], (ast.Name, ast.Attribute)):
            actions.append((node.func.attr, ast.unparse(node.args[0]).split(".")[-1]))
    events = data["rules"].get(key, [])
    if actions and [(e["action"], e["name"]) for e in events if e["action"] in ("release", "publish")] != actions:
        raise ValueError(f"{key}: release/publish order contradicts cited calls {actions}")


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
        result.audit(plan, allow_assumptions=True)
        return result

    def audit(self, plan: TrainingPlan, *, allow_assumptions: bool = False) -> dict:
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
        if plan.pp_schedule != "none" and plan.grad_accum_steps > 1:
            raise ValueError("FrameworkSpec does not yet model overlapping pipeline microbatches")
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
            content = _file(self.evidence_root, name).read_bytes()
            if not isinstance(info, dict) or hashlib.sha256(content).hexdigest() != info.get("sha256"):
                raise ValueError(f"Evidence changed: {name}; inspect and review again")
            checked[name] = content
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
            _check_reference(key, item, checked[ref], plan, d)
            if item.get("review_sha256") != _binding(d, key):
                raise ValueError(f"{key}: missing or stale review; inspect the claim and events before binding")
        if issues:
            raise ValueError(f"Unresolved framework evidence: {', '.join(issues)}")
        if assumptions and not allow_assumptions:
            raise ValueError("Assumptions require --allow-assumptions: " + "; ".join(assumptions))
        return {
            "framework": d["framework"], "version": d["version"], "spec_sha256": _digest(d),
            "mode": "scenario" if assumptions else "evidence_checked",
            "semantic_proof": False,
            "source_hashes": {name: info["sha256"] for name, info in d["files"].items()},
            "assumptions": assumptions, "evidence": d["evidence"],
        }
