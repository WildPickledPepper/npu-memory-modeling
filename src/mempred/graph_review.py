"""Source review of the symbolic graph, before simulation or candidate enumeration."""
from collections import defaultdict
from copy import deepcopy
import json
import re

from .framework_spec import _digest, _file
from .ir import ModelGraphSpec
from .source_integrity import read_complete


def _review_sites(graph):
    groups = defaultdict(list)
    for block in graph.blocks:
        for node in block.ops:
            if node.op != "custom_op":
                continue
            # Repeated layer numbers may differ. Keep distinct signatures separate.
            norm = lambda s: re.sub(r"(?<=\.)\d+(?=\.)", "*", s)
            signature = [norm(node.id), [norm(p) for p in node.params],
                         [(o["shape"], o.get("dtype")) for o in node.attrs.get("outputs", [])],
                         [norm(x) for x in node.attrs.get("save_inputs", node.inputs)],
                         [norm(x) for x in node.attrs.get("save_outputs", [])],
                         node.attrs.get("backward_temps", [])]
            groups[f"custom/{norm(node.id)}/{_digest(signature)[:12]}"].append(node.id)
    return dict(groups)


def _missing_wrappers(graph, patterns):
    """An existing parameter declaration alone does not establish execution of its hook."""
    used = {p for block in graph.blocks for node in block.ops for p in node.params}
    paths = {p.name for p in graph.manifest.parameters if p.name in used and not p.host_only}
    for pattern in patterns:
        parts = pattern.split(".")
        prefix = re.compile(r"\.".join(r"\d+" if s == "{*}" else re.escape(s) for s in parts) + r"\.")
        if not any(prefix.match(name) for name in paths):
            yield pattern


def _checklist(raw, plan, facts, root):
    if not facts or not facts.get("files"):
        raise ValueError("Graph review requires indexed source evidence")
    graph = ModelGraphSpec.from_dict(raw)
    checks = {
        "execution": "Trace actual inputs, active branches, repeats, checkpoint boundaries and loss.",
        "storage": "Check parameter ownership, aliases, saved tensors, backward temporaries and release.",
        "placement": "Trace rank-local parameter and activation placement, wrapper boundaries and communication.",
        "environment": "Check framework versions, patches, dispatch and unquantified workspace.",
    }
    if plan.tp_size > 1:
        checks["vocabulary"] = "Check embedding and output partition axes, logit gathering and loss implementation."
    config = facts["request"].get("config")
    cfg = {}
    if config:
        cfg = json.loads(read_complete(_file(root, config), facts["files"][config]))
        if cfg.get("env_profile") and not facts["request"].get("env_profiles"):
            raise ValueError("Missing environment binding. Extract facts with --env-profiles.")
    patterns = facts["derived"].get("execution:lifecycle", {}).get("value", {}).get("patterns")
    patterns = patterns or cfg.get("fsdp_apply_modules")
    if patterns:
        if not isinstance(patterns, list) or not all(isinstance(p, str) and p for p in patterns):
            raise ValueError("Verify wrapper registration paths")
        checks["wrapping"] = "Match nested wrapper registrations against actual parameter owners and prefetch order."
        for pattern in _missing_wrappers(graph, patterns):
            checks["missing_wrapper/" + pattern] = (
                "No matching device parameter in graph operations. Trace the entry, inputs and dispatch guard. "
                "Restore active calls and their prefetch edges, cite inactivity or leave unresolved.")
    sites = _review_sites(graph)
    for key in sites:
        checks[key] = "Inspect the implementation, intermediate storage, aliasing, saved values and backward scratch."
    return dict(graph_sha256=_digest(raw), plan_sha256=_digest(plan.to_dict()), facts_sha256=_digest(facts),
                sites=sites, unknown=list(graph.unknown_items), checks=checks)


def review_graph(raw, plan, facts, root, *, draft=None, decisions=None):
    """Return a review worksheet or a new graph bound to the agent's cited decisions."""
    if "agent_review" in raw:
        raise ValueError("Review the unbound graph, preserving previous receipts separately")
    record = _checklist(raw, plan, facts, root)
    if draft is not None:
        record["draft_sha256"] = _digest(draft)
        if record["draft_sha256"] != record["graph_sha256"]:
            record["checks"]["revision"] = "Explain changes from the draft, including replaced or removed operations."
            record["draft_sites"] = _review_sites(ModelGraphSpec.from_dict(draft))
            record["draft_unknown"] = draft.get("unknown_items", [])
    if decisions is None:
        return dict(record, decisions={k: dict(status="pending", note="", sources=[]) for k in record["checks"]})
    if not isinstance(decisions, dict) or {k: v for k, v in decisions.items() if k != "decisions"} != record:
        raise ValueError("Review inputs changed. Regenerate the worksheet for the actual revised graph and plan.")
    _validate_answers(decisions, facts, root)
    return dict(raw, agent_review=dict(worksheet=deepcopy(decisions), sha256=_digest(decisions)))


def _validate_answers(record, facts, root):
    answers = record.get("decisions")
    if not isinstance(answers, dict) or answers.keys() != record["checks"].keys():
        raise ValueError("Each graph review item needs a decision")
    lengths = {}
    for key, answer in answers.items():
        complete = "inactive" if key.startswith("missing_wrapper/") else "checked"
        if not isinstance(answer, dict) or answer.get("status") not in (complete, "unresolved"):
            raise ValueError(f"Pending agent review: {key}")
        if not isinstance(answer.get("note"), str) or not answer["note"].strip():
            raise ValueError(f"Explain the review decision for {key}")
        sources = answer.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Cite indexed source lines for {key}")
        for cite in sources:
            path, _, lineno = str(cite).rpartition(":")
            if path not in facts["files"] or not lineno.isdecimal():
                raise ValueError(f"Expected indexed relative/path:line for {key}")
            if path not in lengths:
                lengths[path] = len(read_complete(_file(root, path), facts["files"][path]).splitlines())
            if not 1 <= int(lineno) <= lengths[path]:
                raise ValueError(f"Source line out of range: {cite}")


def verify_review(raw, plan, facts, root):
    receipt = raw["agent_review"]
    if not isinstance(receipt, dict) or receipt.get("sha256") != _digest(receipt.get("worksheet")):
        raise ValueError("Graph review receipt changed")
    sheet = receipt["worksheet"]
    if not isinstance(sheet, dict):
        raise ValueError("Invalid graph review worksheet")
    graph = {k: v for k, v in raw.items() if k != "agent_review"}
    # The draft is retained by the reviewer. Recheck all current issues, hashes and source spans.
    current = _checklist(graph, plan, facts, root)
    if sheet.get("draft_sha256", sheet.get("graph_sha256")) != sheet.get("graph_sha256"):
        current["checks"]["revision"] = "Explain changes from the draft, including replaced or removed operations."
    if any(sheet.get(k) != v for k, v in current.items()):
        raise ValueError("Reviewed graph, plan or source evidence changed. Repeat graph review.")
    _validate_answers(sheet, facts, root)


def audit_review(raw, graph, plan, audit, switched):
    receipt = raw.get("agent_review")
    if receipt is None:
        if any(s.startswith("source_sha256=") for s in graph.manifest.notes):
            audit["graph_review"] = {"status": "draft"}
            audit["warnings"].append("Source graph is an unreviewed draft. Check active branches and storage.")
        return
    sheet = receipt["worksheet"]
    changed = (switched or _digest(plan.to_dict()) != sheet["plan_sha256"]
               or graph != ModelGraphSpec.from_dict(raw))
    gaps = {k: v["note"] for k, v in sheet["decisions"].items() if v["status"] == "unresolved"}
    status = "recheck_candidate" if changed else "reviewed_with_gaps" if gaps else "reviewed"
    audit["graph_review"] = dict(status=status, sha256=receipt["sha256"], unresolved=gaps,
                                 semantic_proof=False)
    if changed:
        audit["warnings"].append("Base graph review does not cover this candidate. Recheck changed execution paths.")
    audit["warnings"].extend(f"Agent review pending for {k}: {note}" for k, note in gaps.items())
