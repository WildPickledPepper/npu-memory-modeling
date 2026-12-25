"""Source review of the symbolic graph, before simulation or candidate enumeration."""
from collections import defaultdict
from copy import deepcopy
import json
import re

from .framework_spec import _digest, _file
from .frameworks.baselines import framework_for_plan, get_baseline
from .frameworks.knowledge import framework_capabilities
from .graph_patch import check_flow
from .ir import ModelGraphSpec
from .review_checks import source_conflicts
from .source_integrity import read_complete


OPERATOR_REVIEWS = {"chunk_delta": "delta_scan", "ngram_ids": "token_history",
                    "lookup_ids": "table_routing", "group_linear": "grouped_attention",
                    "stream_projection": "stream_mixing"}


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
    """Check each concrete owner, including repeated instances of the same pattern."""
    used = {p for block in graph.blocks for node in block.ops for p in node.params}
    paths = {p.name for p in graph.manifest.parameters if not p.host_only}
    for pattern in patterns:
        parts = pattern.split(".")
        prefix = re.compile(r"\.".join(r"\d+" if s == "{*}" else re.escape(s) for s in parts) + r"\.")
        owners = {m.group()[:-1] for name in paths if (m := prefix.match(name))}
        active = {m.group()[:-1] for name in paths & used if (m := prefix.match(name))}
        if not active or owners - active:
            yield pattern, sorted(owners - active)


def _source_paths(raw, facts):
    hashes = {n.partition("=")[2] for n in raw["manifest"].get("notes", [])
              if n.startswith(("source_sha256=", "module_sha256=", "configuration_source_sha256="))}
    return {path: sha for path, sha in facts["files"].items() if sha in hashes and path.endswith(".py")}


def _replacement_checks(changes, graph):
    """Group repeated replacements by their storage contract, keeping all site IDs."""
    affected = changes["nodes"]
    updated = set(affected["added"] + affected["changed"])
    groups = defaultdict(list)
    for block in graph.blocks:
        for node in block.ops:
            if node.id not in updated or node.op not in (
                    "custom_op", "flash_attention", "grouped_matmul", "chunked_cross_entropy", "rmsnorm",
                    "autograd", "chunk_delta", "delta_decay", "index_select_tokens", "index_mask",
                    "masked_scatter", "conv3d", "ngram_ids", "lookup_ids", "stream_projection", "group_linear"):
                continue
            signature = re.sub(r"(?<=\.)\d+(?=\.)", "*", node.id)
            groups[f"replacement/{node.op}/{signature}"].append(node.id)
    return {k: f"Account for saved tensors, backward temporaries and workspace at {', '.join(ids)}. "
               "Trace displaced allocations in the revision." for k, ids in groups.items()}


def _checklist(raw, plan, facts, root):
    if not facts or not facts.get("files"):
        raise ValueError("Graph review requires indexed source evidence")
    graph = ModelGraphSpec.from_dict(raw)
    check_flow(graph)
    indexed = set(facts["files"].values())
    for note in graph.manifest.notes:
        kind, _, digest = note.partition("=")
        if kind in {"source_sha256", "module_sha256", "trainer_sha256", "base_config_sha256",
                    "model_config_sha256", "configuration_source_sha256", "trainer_settings_sha256"} and digest not in indexed:
            raise ValueError(f"Review source {kind} is stale or absent. Index its original file in --facts.")
    checks = {
        "execution": "Trace actual inputs, active branches, repeats, checkpoint boundaries and loss.",
        "storage": "Check parameter ownership, aliases, saved tensors, backward temporaries and release.",
        "placement": "Trace rank-local parameter and activation placement, wrapper boundaries and communication.",
        "environment": "Check framework versions, patches, dispatch and unquantified workspace.",
    }
    if _source_paths(raw, facts):
        checks["implementation"] = ("Identify module definitions and guard locations in model code only. "
                                    "Do not include configuration-specific conclusions.")
    if any("conditional image fallback " in note for note in graph.manifest.notes):
        checks["conditional/image"] = ("Verify empty media, text_only, image token, processed grid, patch count, "
                                       "visual owners and scatter. State explicitly if only a fallback scenario.")
    if any(n.op == "chunk_delta" for b in graph.blocks for n in b.ops):
        checks["delta_scan"] = ("Verify no-cache execution, actual hub or eager dispatch, grouping, tile width, "
                                "pad and recurrent-state lifetimes. Record unresolved fused alternatives.")
    kinds = {n.op for b in graph.blocks for n in b.ops}
    if "ngram_ids" in kinds:
        checks["token_history"] = ("Check host or device table ownership, row partition, deduplication, sparse "
                                   "row gradients, mask and the lifetime of lookup and convolution buffers.")
    if "lookup_ids" in kinds:
        checks["table_routing"] = "Verify layer guards, token table dtype, indexed weights and routing normalization."
    if "group_linear" in kinds:
        checks["grouped_attention"] = ("Check compressor selection, sink, KV expansion, grouping and "
                                       "batched matrix copies.")
    if "stream_projection" in kinds:
        checks["stream_mixing"] = "Verify iterative normalization, parameter casts and residual stream layout."
    if plan.tp_size > 1:
        checks["vocabulary"] = "Check embedding and output partition axes, logit gathering and loss implementation."
    if plan.rank_order or plan.rank_devices:
        checks["placement"] += " Confirm logical mesh ordering and rank-to-device mapping."
    if plan.tp_splits or plan.cp_lengths:
        checks["placement"] += " Verify declared TP/CP extents and variable-size communication support."
    if plan.ep_expert_counts or plan.ep_dispatch_splits:
        checks["placement"] += (" Verify local expert ownership and the source of dispatch row counts. "
                                "Distinguish a routing scenario from observed traffic.")
    if plan.ep_routing == "upper_bound":
        checks["placement"] += (" Verify equal source token counts, distinct top-k, local expert ownership "
                                "and unpadded grouped dispatch. Each rank is stressed independently.")
    if plan.sequence_parallel:
        checks["placement"] += (" Verify sequence-parallel residual shards after CP, embedding reduce-scatter,"
                                " column input regather in backward and row output collectives.")
    if plan.framework_profile == "pytorch_2.10_fsdp2" and plan.fsdp_root_unit:
        checks["placement"] += (f" Check root owner {plan.fsdp_root_unit}, model/loss boundary and explicit"
                                " versus automatic root reshard policy independently of child hooks.")
    if plan.disable_implicit_prefetch_units:
        checks["prefetch_scope"] = ("Trace the setter, registration order and owners with implicit prefetch disabled: "
                                    + ", ".join(plan.disable_implicit_prefetch_units))
    config = facts["request"].get("config")
    cfg = {}
    if config:
        cfg = json.loads(read_complete(_file(root, config), facts["files"][config]))
        if cfg.get("env_profile") and not facts["request"].get("env_profiles"):
            raise ValueError("Missing environment binding. Extract facts with --env-profiles.")
    patterns = facts["derived"].get("execution:lifecycle", {}).get("value", {}).get("patterns")
    patterns = patterns or cfg.get("fsdp_apply_modules")
    covered = set()
    if patterns:
        if not isinstance(patterns, list) or not all(isinstance(p, str) and p for p in patterns):
            raise ValueError("Verify wrapper registration paths")
        checks["wrapping"] = "Match nested wrapper registrations against actual parameter owners and prefetch order."
        for pattern, owners in _missing_wrappers(graph, patterns):
            covered.update(owners)
            checks["missing_wrapper/" + pattern] = (
                f"No parameter use for {owners or [pattern]}. Trace the entry, inputs and dispatch guard. "
                "Restore active calls and their prefetch edges, cite inactivity or leave unresolved.")
    used = {p for b in graph.blocks for n in b.ops for p in n.params}
    used.update(graph.manifest.resolve_owner_param(name).name for name in tuple(used))
    unused = defaultdict(list)
    for p in graph.manifest.parameters:
        if (not p.host_only and not p.tied_to and p.name not in used
                and not any(p.name.startswith(owner + ".") for owner in covered)):
            unused[re.sub(r"(?<=\.)\d+(?=\.)", "*", p.module_group)].append(p.name)
    for group, names in unused.items():
        checks["missing_parameter/" + group] = (
            f"Declared device parameters have no execution site: {names}. Restore the operation or cite inactivity.")
    sites = _review_sites(graph)
    for block in graph.blocks:
        for node in block.ops:
            if node.op == "autograd":
                checks["autograd/" + node.id] = (
                    "Verify the active Function.apply, saved tensor aliases, gradient order and backward lifetimes.")
            if node.op == "chunked_cross_entropy" and node.attrs.get("tile_schedule"):
                checks["tile_loop/" + node.id] = (
                    "Verify active tile axis, slot count, producer/consumer waits, valid rows, "
                    "tail replacement and tensors saved across forward/backward.")
    for key in sites:
        checks[key] = "Inspect the implementation, intermediate storage, aliasing, saved values and backward scratch."
    for key, message in source_conflicts(graph, plan, facts, root).items():
        checks["conflict/" + key] = message
    if graph.unknown_items:
        checks["unknown"] = "Resolve or quantify the remaining assumptions. Keep outstanding risks visible."
    dependencies = _dependencies(raw, plan, facts, cfg, checks, graph, sites)
    return dict(graph_sha256=_digest(raw), plan_sha256=_digest(plan.to_dict()), facts_sha256=_digest(facts),
                sites=sites, unknown=list(graph.unknown_items), checks=checks, dependencies=dependencies)


def _dependencies(raw, plan, facts, cfg, checks, graph, sites):
    """Reuse only independent judgments, never peaks or the validity of a candidate."""
    values = plan.to_dict()
    # Explicit runtime fields can change without changing the model forward path.
    runtime = {"fwd_prefetch", "bwd_prefetch", "effective_bwd_prefetch", "activation_offload",
               "activation_offload_prefetch_window", "reshard_after_forward", "cpu_offload_params",
               "cpu_offload_optimizer", "all_gather_dual_buffer", "num_steps", "device_id"}
    config = facts["request"].get("config")
    evidence = {name: sha for name, sha in facts["files"].items() if name != config}
    common = _digest([evidence, {k: v for k, v in cfg.items() if k not in runtime},
                      {k: v for k, v in values.items() if k not in runtime},
                      facts["request"].get("entry"), facts["request"].get("trainer")])
    model = _digest([common, raw])
    # Operator storage is local to the unchanged graph. Do not transfer it
    # across changes in precision, layout or the operator's active branch.
    full = _digest([model, values, facts])
    scopes = {"environment": common, "execution": model, "implementation": _source_paths(raw, facts)}
    if sites or set(checks).intersection(OPERATOR_REVIEWS.values()):
        # Bind the producer chain and the complete containing block, not unrelated downstream blocks.
        lineage = {t.name: _digest(t.to_dict()) for t in graph.inputs}
        owners = {}
        contracts = defaultdict(list)
        inputs = _digest([common, graph.dims, graph.manifest.to_dict(), graph.unknown_items,
                          {k: values.get(k) for k in runtime - {"device_id", "num_steps"}}])
        for block in graph.blocks:
            edges = []
            for node in block.ops:
                fingerprint = _digest([node.to_dict(), [lineage[n] for n in node.inputs]])
                edges.append(fingerprint)
                for out in node.outputs:
                    lineage[out] = fingerprint
            scope = _digest([inputs, block.name, block.wrap_unit, block.pp_stage_group, block.checkpoint,
                             block.inputs, block.outputs, edges])
            for node in block.ops:
                if node.op == "custom_op":
                    owners[node.id] = scope
                if node.op in OPERATOR_REVIEWS:
                    contracts[OPERATOR_REVIEWS[node.op]].append(scope)
        scopes.update(contracts)
        for key, ids in sites.items():
            scopes[key] = [owners[i] for i in ids]
    return {k: _digest([msg, scopes.get(k, full)]) for k, msg in checks.items()}


def _changes(draft, raw):
    def parts(graph):
        parsed = ModelGraphSpec.from_dict(graph)
        return {"inputs": {t.name: t.to_dict() for t in parsed.inputs},
                "nodes": {n.id: n.to_dict() for b in parsed.blocks for n in b.ops},
                "parameters": {p.name: p.to_dict() for p in parsed.manifest.parameters},
                "buffers": {b.name: b.to_dict() for b in parsed.manifest.buffers},
                "blocks": {b.name: (b.wrap_unit, b.checkpoint, b.inputs, b.outputs, b.is_loss_block,
                                    b.pp_stage_group, tuple(n.id for n in b.ops))
                           for b in parsed.blocks}}
    before, after = parts(draft), parts(raw)
    changes = {}
    for category, old in before.items():
        new = after[category]
        changes[category] = dict(added=sorted(new.keys()-old.keys()), removed=sorted(old.keys()-new.keys()),
                                 changed=sorted(k for k in old.keys() & new.keys() if old[k] != new[k]))
    changes["order_changed"] = (list(before["blocks"]) != list(after["blocks"])
                                or list(before["nodes"]) != list(after["nodes"]))
    changes["removed_unknown"] = sorted(set(draft.get("unknown_items", [])) - set(raw.get("unknown_items", [])))
    return changes


def _reuse(sheet, previous, facts):
    receipt = previous.get("agent_review") if isinstance(previous, dict) else None
    if not isinstance(receipt, dict) or receipt.get("sha256") != _digest(receipt.get("worksheet")):
        raise ValueError("Expected a bound previous graph review")
    old = receipt["worksheet"]
    if not isinstance(old, dict) or not isinstance(old.get("decisions"), dict):
        raise ValueError("Invalid previous worksheet")
    if _digest({k: v for k, v in previous.items() if k != "agent_review"}) != old["graph_sha256"]:
        raise ValueError("Previous graph changed")
    for key, signature in sheet["dependencies"].items():
        if key.startswith(("conflict/", "missing_")) or old.get("dependencies", {}).get(key) != signature:
            continue
        answer = old["decisions"].get(key, {})
        if answer.get("status") != "checked":
            continue
        paths = [s.rpartition(":")[0] for s in answer["sources"]]
        if facts["request"].get("config") in paths and old["facts_sha256"] != sheet["facts_sha256"]:
            continue
        if any(path not in facts["files"] for path in paths):
            continue
        if key == "implementation" and not set(paths) <= set(_source_paths(previous, facts)):
            continue
        sheet["decisions"][key] = dict(deepcopy(answer), reused_from=receipt["sha256"])


def review_graph(raw, plan, facts, root, *, draft=None, decisions=None, previous=None, draft_plan=None,
                 _target_baseline=None):
    """Return a review worksheet or a new graph bound to the agent's cited decisions."""
    if "agent_review" in raw:
        raise ValueError("Review the unbound graph, preserving previous receipts separately")
    record = _checklist(raw, plan, facts, root)
    if draft is not None:
        if not _origins(draft) <= _origins(raw):
            raise ValueError("Cannot drop source evidence from the draft. Regenerate it for new sources.")
        record["draft_sha256"] = _digest(draft)
        if record["draft_sha256"] != record["graph_sha256"]:
            record["checks"]["revision"] = "Explain changes from the draft, including replaced or removed operations."
            record["changes"] = _changes(draft, raw)
            record["checks"].update(_replacement_checks(record["changes"], ModelGraphSpec.from_dict(raw)))
            record["draft_sites"] = _review_sites(ModelGraphSpec.from_dict(draft))
            record["draft_unknown"] = draft.get("unknown_items", [])
    if draft_plan is not None:
        old, new = draft_plan.to_dict(), plan.to_dict()
        record["draft_plan_sha256"] = _digest(old)
        record["plan_changes"] = {k: [old.get(k), new.get(k)] for k in plan.__dataclass_fields__
                                  if _digest(old.get(k)) != _digest(new.get(k))}
        if _target_baseline:
            record["target_baseline"] = _target_baseline
            pending = " ".join(_target_baseline["verification"]["pending"])
            record["checks"]["placement"] += f" For {_target_baseline['key']}: {pending}"
            record["dependencies"]["placement"] = _digest([record["dependencies"]["placement"], _target_baseline])
        for k in record["plan_changes"]:
            if _target_baseline and k in _target_baseline["derived_fields"]:
                continue
            record["checks"]["override/" + k] = "Cite the active implementation and explain the changed value."
    record = json.loads(json.dumps(record))
    if decisions is None:
        sheet = dict(record, decisions={k: dict(status="pending", note="", sources=[]) for k in record["checks"]})
        if previous is not None:
            _reuse(sheet, previous, facts)
        return sheet
    if not isinstance(decisions, dict) or {k: v for k, v in decisions.items() if k != "decisions"} != record:
        raise ValueError("Review inputs changed. Regenerate the worksheet for the actual revised graph and plan.")
    _validate_answers(decisions, facts, root, raw)
    return dict(deepcopy(raw), agent_review=dict(worksheet=deepcopy(decisions), sha256=_digest(decisions)))


def _origins(raw):
    return {note for note in raw["manifest"].get("notes", [])
            if note.partition("=")[0].endswith("_sha256")
            or note.startswith(("decoder_settings=", "shape_guard=", "decoder_forward_sites="))}


def _validate_answers(record, facts, root, raw):
    answers = record.get("decisions")
    if not isinstance(answers, dict) or answers.keys() != record["checks"].keys():
        raise ValueError("Each graph review item needs a decision")
    lengths = {}
    for key, answer in answers.items():
        complete = "inactive" if key.startswith("missing_") else "checked"
        if not isinstance(answer, dict) or answer.get("status") not in (complete, "unresolved"):
            raise ValueError(f"Pending agent review: {key}")
        if key.startswith("conflict/") and answer["status"] != "unresolved":
            raise ValueError(f"Correct {key} or explicitly mark it unresolved: {record['checks'][key]}")
        if not isinstance(answer.get("note"), str) or not answer["note"].strip():
            raise ValueError(f"Explain the review decision for {key}")
        sources = answer.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Cite indexed source lines for {key}")
        if "basis" in answer or "impact" in answer:
            from .review_evidence import validate_claim
            validate_claim(key, answer, record, facts, root)
        elif key == "override/pp_schedule" and answer["status"] == "checked":
            from .review_evidence import _schedule_evidence
            if not _schedule_evidence(record["plan_changes"]["pp_schedule"][1], sources, facts, root):
                raise ValueError("override/pp_schedule: cite the selected schedule or leave it unresolved")
        if (key.startswith(("override/", "replacement/", "missing_", "prefetch_scope", "tile_loop/",
                            "conditional/", "autograd/", "delta_scan", "table_routing", "stream_mixing",
                            "grouped_attention", "token_history"))
                and answer["status"] != "unresolved"
                and not any(str(s).rpartition(":")[0].endswith((".py", ".cpp", ".cc", ".cu", ".h")) for s in sources)):
            raise ValueError(f"{key}: configuration alone cannot establish the active implementation")
        if key == "implementation" and answer["status"] == "checked":
            if not all(str(s).rpartition(":")[0] in _source_paths(raw, facts) for s in sources):
                raise ValueError("Implementation inventory requires citations to the indexed model code")
        if key.startswith("replacement/") and answer["status"] == "checked":
            for field in ("saved", "temporaries", "workspace"):
                if not isinstance(answer.get(field), str) or not answer[field].strip():
                    raise ValueError(f"{key}: account for {field} or leave the replacement unresolved")
        if key in ("override/bwd_prefetch", "override/fwd_prefetch") and answer["status"] == "checked":
            order = answer.get("registration_order")
            if answer.get("scope") != "global" or not isinstance(order, str) or not order.strip():
                raise ValueError(f"{key}: verify global scope and registration_order before a plan-wide change")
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
        current["checks"].update(_replacement_checks(sheet["changes"], ModelGraphSpec.from_dict(graph)))
    for key, change in sheet.get("plan_changes", {}).items():
        if key not in plan.__dataclass_fields__ or _digest(change[1]) != _digest(plan.to_dict().get(key)):
            raise ValueError("Reviewed plan override changed")
        current["checks"]["override/" + key] = "Cite the active implementation and explain the changed value."
    if any(sheet.get(k) != v for k, v in current.items()):
        raise ValueError("Reviewed graph, plan or source evidence changed. Repeat graph review.")
    _validate_answers(sheet, facts, root, graph)


def candidate_review_facts(context, graph, plan, view):
    """Use the target runtime's effective facts plus only the source files bound to this model."""
    if framework_for_plan(plan) == framework_for_plan(context.plan):
        return context.facts
    facts = deepcopy(dict(view))
    origins = {n.partition("=")[2] for n in graph.manifest.notes if n.partition("=")[0].endswith("_sha256")}
    for name, digest in context.facts["files"].items():
        if digest in origins and facts["files"].setdefault(name, digest) != digest:
            raise ValueError(f"Conflicting model evidence for {name}")
    return facts


def _review_baseline(context, choice, inputs):
    from .configuration import _data_parallel, _sharding_changes, candidate_base_plan
    _, plan, _, profile = inputs
    family = framework_for_plan(plan)
    if family == framework_for_plan(context.plan):
        return None
    strategy = choice["sharding_strategy"]
    rule = get_baseline(family, strategy, version=profile["version"])
    if plan.framework_profile != rule.profile or plan.sharding_strategy != rule.placement:
        raise ValueError("Target profile or sharding placement differs from its framework baseline")
    entry = framework_capabilities(family, strategy, version=rule.version)
    # Derive the switch from the same placement code as prediction. Only exact matches
    # are covered. Source overrides, scheduling and other changes still need evidence.
    reset = candidate_base_plan(context.plan, choice, family)
    defaults = _sharding_changes(reset, choice, _data_parallel(plan))
    defaults.update(rule.bind(reset))
    before, after = context.plan.to_dict(), plan.to_dict()
    derived = []
    for name in plan.__dataclass_fields__:
        if before.get(name) == after.get(name):
            continue
        expected = defaults.get(name, getattr(reset, name))
        if getattr(plan, name) == expected:
            derived.append(name)
    target = context.framework_sources.get(family)
    return dict(key=rule.key, framework=family, strategy=strategy, version=rule.version,
                inherits=rule.inherits, derived_fields=derived, verification=entry["verification"],
                communication=entry["execution"]["communication"], source_references=entry["source_references"],
                rules_sha256=_digest(entry), target_sha256=_digest(target) if target else None,
                evidence_mode="indexed" if target else "preset")


def _candidate_binding(context, choice, inputs, baseline=None):
    _, _, program, profile = inputs
    fields = [context.graph["agent_review"]["sha256"], choice, program.data if program else None,
              profile["audit"]["execution_rules"]]
    if baseline:
        fields.extend([baseline, inputs[1].to_dict()])
    return _digest(fields)


def _candidate_sheet(context, choice, inputs, view, decisions=None):
    from .prediction import _branch_graph
    graph, plan, _, _ = inputs
    facts = candidate_review_facts(context, graph, plan, view)
    baseline = _review_baseline(context, choice, inputs)
    binding = _candidate_binding(context, choice, inputs, baseline)
    if decisions is not None and (not isinstance(decisions, dict) or decisions.get("binding") != binding
                                  or not isinstance(decisions.get("worksheet"), dict)):
        raise ValueError("Candidate review inputs changed")
    reviewed = review_graph(graph.to_dict(), plan, facts, context.evidence_root, _target_baseline=baseline,
                            draft=ModelGraphSpec.from_dict(_branch_graph(context, choice)).to_dict(), draft_plan=context.plan,
                            previous=context.graph if decisions is None else None,
                            decisions=decisions["worksheet"] if decisions is not None else None)
    return (dict(binding=binding, worksheet=reviewed) if decisions is None
            else dict(binding=binding, **reviewed["agent_review"]))


def review_candidate(point, *, decisions=None):
    """Review one materialized rank. The resulting graph still takes the original options once."""
    from .prediction import _point
    point = _point(point, None)
    ctx = point.context
    if len(point._ranks) != 1 or "agent_review" not in ctx.graph:
        raise ValueError("Prepare a single rank from a bound base graph")
    row = point._ranks[0]
    result = _candidate_sheet(ctx, point.choice, row.inputs, row.facts, decisions)
    if decisions is None:
        return result
    raw = deepcopy(ctx.graph)
    # Persist each reviewed rank and exact choice without overwriting other ranks.
    key = _digest([point.choice, point.plan.rank])
    raw["agent_review"].setdefault("candidates", {})[key] = result
    return raw


def review_blockers(review):
    """One policy for formal prediction bundles and search recommendations."""
    blockers = review.get("blockers") or []
    if not blockers and review.get("status") in ("blocked", "recheck_candidate"):
        return [review["status"]]
    return blockers


def _blockers(sheet):
    return [key for key, answer in sheet["decisions"].items()
            if answer["status"] == "unresolved" and (answer.get("impact") == "material" or key.startswith(
                ("conflict/", "missing_", "replacement/", "override/", "revision", "prefetch_scope",
                 "tile_loop/", "autograd/", "conditional/")))]


def audit_review(context, graph, plan, inputs, switched, choice, view=None):
    raw = context.graph
    audit = inputs[3]["audit"]
    receipt = raw.get("agent_review")
    if receipt is None:
        if any(s.startswith("source_sha256=") for s in graph.manifest.notes):
            audit["graph_review"] = {"status": "draft"}
            audit["warnings"].append("Source graph is an unreviewed draft. Check active branches and storage.")
        return
    sheet = receipt["worksheet"]
    # Source-derived changes are applied inside _prepare_simulation, even with no options.
    effective_graph, effective_plan = inputs[:2]
    changed = (switched or _digest(effective_plan.to_dict()) != sheet["plan_sha256"]
               or effective_graph != ModelGraphSpec.from_dict(raw))
    blockers = _blockers(sheet)
    candidate = receipt.get("candidates", {}).get(_digest([choice, plan.rank]))
    # Older receipts contained just one candidate. Do not transfer it to an
    # unrelated choice which happens to materialize the same graph.
    legacy = receipt.get("candidate")
    if not switched and not candidate and legacy and legacy.get("binding") == _candidate_binding(context, choice, inputs):
        candidate = legacy
    if changed and candidate:
        expected = _candidate_sheet(context, choice, inputs, view, candidate)
        if expected != candidate:
            raise ValueError("Candidate review receipt changed")
        receipt, sheet, changed = candidate, candidate["worksheet"], False
        blockers = sorted(set(blockers + _blockers(sheet)))
    if changed:
        blockers.append("recheck_candidate")
    gaps = {k: v["note"] for k, v in sheet["decisions"].items() if v["status"] == "unresolved"}
    baseline = sheet.get("target_baseline")
    if baseline and baseline["evidence_mode"] == "preset":
        gaps["target_framework"] = f"{baseline['key']} uses a preset without indexed target sources."
    status = ("recheck_candidate" if changed else "blocked" if blockers else
              "reviewed_with_gaps" if gaps or inputs[0].unknown_items else "reviewed")
    audit["graph_review"] = dict(status=status, sha256=receipt["sha256"], unresolved=gaps,
                                 base_sha256=raw["agent_review"]["sha256"], blockers=blockers,
                                 unknown_count=len(inputs[0].unknown_items),
                                 reused=[k for k, v in sheet["decisions"].items() if v.get("reused_from")],
                                 semantic_proof=False)
    if baseline:
        audit["graph_review"]["target_baseline"] = baseline["key"]
        audit["graph_review"]["evidence_mode"] = baseline["evidence_mode"]
    if changed:
        audit["warnings"].append("Base graph review does not cover this candidate. Recheck changed execution paths.")
    if blockers:
        audit["warnings"].append("Formal prediction blocked by: " + ", ".join(blockers))
    audit["warnings"].extend(f"Agent review pending for {k}: {note}" for k, note in gaps.items())
