"""One evidence pass for preset, custom and program-based training plans."""
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .candidate_evidence import CandidateEvidence
from .facts import apply_facts, audit_graph, pending_questions, verify_facts
from .framework_spec import PHASES, _file, _find_implicit_temp_ops
from .source_audit import CallIndex
from .source_integrity import read_complete
from .mesh import resolve_mesh
from .source_lookup import verify_lookup


def indexed_inputs(facts, root):
    files = {}
    for name, digest in facts.get("files", {}).items():
        files[name] = read_complete(_file(root, name), digest)
    return files


@lru_cache(maxsize=8)
def _preset_trace(python_sources, trainer, entry):
    """Share only source traversal. Branch selection and storage depend on the current plan."""
    rules = {phase: [] for phase in PHASES}
    return CallIndex(dict(python_sources)).trace(
        {}, rules, _find_implicit_temp_ops, request=dict(trainer=trainer, entry=entry))


def review_framework(plan, spec, facts, root):
    request = facts.get("request", {})
    if spec is not None:
        audit = spec.audit(plan, indexed=indexed_inputs(facts, root), request=request)
        for phase, item in audit["evidence"].items():
            if phase in PHASES and item["status"] == "config_verified":
                audit["assumptions"].append(f"{phase}: using declared events; configuration alone "
                                            f"cannot establish execution order ({item['note']})")
    else:
        if plan.framework_profile.startswith("custom") and plan.runtime_spec is None:
            raise ValueError("Custom framework requires a FrameworkSpec or RuntimeSpec")
        cache = facts.traces if isinstance(facts, CandidateEvidence) else {}
        key = getattr(facts, "trace_key", None)
        if key not in cache:
            files = indexed_inputs(facts, root)
            sources = tuple((k, v) for k, v in files.items() if k.endswith(".py"))
            cache[key] = _preset_trace(sources, request.get("trainer"), request.get("entry"))
        info = deepcopy(cache[key])
        from .frameworks.execution import runtime_name
        selected_runtime = runtime_name(plan.framework_profile, plan=plan)
        schedule = (f"Using {selected_runtime} collective scheduling with custom RuntimeSpec placement and hooks."
                    if plan.framework_profile.startswith("custom") else
                    f"Using {plan.framework_profile} schedule without a reviewed event program.")
        audit = {"source_analysis": info, "source_hashes": facts.get("files", {}),
                 "semantic_proof": False, "warnings": [], "evidence": {},
                 "assumptions": [schedule]}
    audit["comparison_inputs"] = comparison_inputs(plan, facts, root)
    audit["warnings"].extend(audit["comparison_inputs"]["issues"])
    info = audit["source_analysis"]
    from .references import classify_paths
    classify_paths(info["reference_paths"], plan.main_grad_dtype or plan.grad_dtype)
    if spec is None and plan.framework_profile == "pytorch_2.10_fsdp2":
        plan = resolve_mesh(plan, facts)
        inferred = facts.get("derived", {}).get("fsdp_mesh_ndim") or facts.get("derived", {}).get("mesh:replica_axis")
        source = inferred["source"] if inferred else "plan" if plan.fsdp_mesh_ndim else "strategy fallback"
        audit["mesh"] = dict(ndim=plan.fsdp_mesh_ndim, replica_group=plan.has_replica_group,
                             replicas=plan.dp_replicas, source=source)
        audit["assumptions"].append(f"Replica group present={plan.has_replica_group} "
                                    f"with {plan.dp_replicas} replica(s), from {source}. "
                                    "Check aliases retained across dtype conversion and callback waits.")
    if info["unresolved_calls"]:
        audit["warnings"].append(f"{len(info['unresolved_calls'])} calls not followed; see source_analysis.unresolved_calls")
    missing = [p for p, v in info["coverage"].items() if not v["roots"]]
    if missing:
        audit["warnings"].append("No source entry for: " + ", ".join(missing))
    speculative = [p for p, v in info["coverage"].items() if v["status"] == "candidate_only"]
    if speculative:
        audit["warnings"].append("Only name-based candidates, no verified framework entry for: " + ", ".join(speculative))
    if not info["indexed_python"]:
        audit["warnings"].append("No Python implementation was indexed; call analysis has no coverage.")
    audit["pending_questions"] = pending_questions(facts, audit) if facts else []
    audit["assumptions"].extend(f"Using declared plan and events pending review: {q}"
                                for q in audit["pending_questions"])
    audit["assumptions"].extend(f"No automatic extra allocation for unbound candidate: {q}" for q in info["pending"])
    return audit


def comparison_inputs(plan, facts, root):
    """Flag incomplete or contradictory workload evidence before running the simulator."""
    request = facts.get("request", {})
    index, config = request.get("case_index"), request.get("config")
    issues = []
    if index:
        rows = json.loads(read_complete(_file(root, index), facts["files"][index]))
        case = next(row for row in rows if str(row["id"]) == str(request["case_id"]))
        for key in ("grad_accum_steps", "world_size"):
            if isinstance(facts, CandidateEvidence) and key in facts.changes:
                continue
            if key in case and case[key] != getattr(plan, key):
                issues.append(f"{key}={getattr(plan, key)} differs from index {case[key]}")
        devices = case.get("physical_device_ids")
        ranks = case.get("ranks")
        if isinstance(ranks, list) and plan.rank not in ranks:
            issues.append(f"rank {plan.rank} missing from index")
        elif isinstance(devices, list) and isinstance(ranks, list):
            i = ranks.index(plan.rank)
            if i >= len(devices) or devices[i] != plan.device_id:
                issues.append(f"rank {plan.rank} / device {plan.device_id} differs from index")
    elif config:
        cfg = json.loads(read_complete(_file(root, config), facts["files"][config]))
        if "case_id" in cfg:
            issues.append("Case configuration supplied without --case-index and --case-id")
    micro = facts.get("derived", {}).get("cli:num_microbatches")
    if micro and not plan.inference_only and micro["value"] != plan.grad_accum_steps:
        issues.append(f"grad_accum_steps={plan.grad_accum_steps} differs from CLI {micro['value']}")
    return {"index": index, "case_id": request.get("case_id"), "issues": issues,
            "indexed_workload_consistent": bool(index) and not issues}


def review_inputs(graph, plan, spec, facts, root, lookup, profile):
    root = root or Path.cwd()
    view = isinstance(facts, CandidateEvidence)
    verified = facts if view else verify_facts(facts, root) if facts is not None else {}
    if verified:
        apply_facts(dict(plan.to_dict(), sequence_parallel=plan.sequence_parallel), verified)
        if view:
            if facts.original:
                profile["facts"] = facts.original
            if facts.target:
                profile["target_facts"] = facts.target
        else:
            profile["facts"] = verified
    audit = review_framework(plan, spec, verified, root)
    if view:
        audit["candidate"] = deepcopy(facts.provenance)
        audit["warnings"].extend(facts.pending)
    notes = audit["assumptions"]
    if lookup is not None:
        if not verified:
            raise ValueError("Source lookup records must be linked to indexed training facts")
        checked = verify_lookup(lookup, root, verified)
        profile["source_lookup"] = checked
        notes.extend(f"{side} ({item['status']}): {item['impact']}" for side, item in checked.items()
                     if side != "training")
    if not verified or (view and not facts.original and not facts.target):
        notes.append("No independent training facts supplied; using the provided graph and plan.")
    # Record all effective values that have no verified origin, including dataclass defaults.
    fields = {k: v for k, v in plan.to_dict().items()
              if k in plan.__dataclass_fields__ and k not in verified.get("locked", {})}
    audit["unverified_plan_values"] = fields
    for key, value in (plan.backend or {}).items():
        if key != "workspaces" and f"backend:{key}" not in verified.get("derived", {}):
            notes.append(f"backend.{key}={value!r} supplied by plan, not independently verified")
    required = {"world_size", "weight_dtype", "compute_dtype", "fsdp_size", "grad_accum_steps"}
    micro = verified.get("derived", {}).get("cli:num_microbatches")
    if micro and "grad_accum_steps" in fields and not plan.inference_only:
        required.discard("grad_accum_steps")
        notes.append(f"Using grad_accum_steps={plan.grad_accum_steps}. CLI implies {micro['value']} "
                     f"from {micro['source']}. Trainer semantics unverified.")
    if not plan.inference_only:
        required.update(("optimizer", "grad_dtype", "reduce_dtype", "zero_grad_set_to_none"))
        if plan.optimizer.startswith("adam"):
            required.update(("master_dtype", "moment_dtype"))
    notes.extend(f"{k}={fields[k]!r} from plan/default; unresolved in facts" for k in sorted(required & fields.keys()))
    audit["graph"] = audit_graph(graph, plan, verified or {"derived": {}, "request": {"sources": []}}, root)
    if audit["graph"]["unmatched"]:
        audit["warnings"].append(f"Graph dimensions not compared: {audit['graph']['unmatched']}")
    for name, item in audit["graph"]["backend"].items():
        if item.get("assumed"):
            notes.append(f"{name}: using backward_accum_dtype={item['value']} without a kernel citation")
    if spec:
        profile.update(framework=audit["framework"], version=audit["version"], framework_spec=spec.data)
    profile["audit"] = audit
    return audit
