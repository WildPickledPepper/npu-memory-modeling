"""Rank explicit counterfactuals without modifying or sealing the baseline."""

from copy import deepcopy
from dataclasses import replace

from .engine import _graph_with_contract, _simulate, _simulate_events
from .framework_spec import FrameworkSpec, _digest
from .lifetime_review import joint_impacts, preset_variants
from .mesh import resolve_mesh
from .execution_policy import resolve_execution
from .source_placement import bind_flat_graph, bind_nested_groups


def _candidates(plan, facts, program):
    locked = (facts or {}).get("locked", {})
    axes = {}
    micro = (facts or {}).get("derived", {}).get("cli:num_microbatches")
    if micro and not plan.inference_only:
        axes["grad_accum_steps"] = (micro["value"],)
    if plan.optimizer.startswith("adam"):
        if plan.weight_dtype != "fp32":
            axes["master_dtype"] = ("none", "fp32")
        axes["moment_dtype"] = ("bf16", "fp32")
    if plan.fsdp_size > 1:
        axes["reduce_dtype"] = ("bf16", "fp32")
        if program is None:
            if not plan.disable_implicit_prefetch_units:
                axes["bwd_prefetch"] = (0, 1)
            axes["reshard_after_forward"] = (True, False)
            axes["all_gather_dual_buffer"] = (True, False)
    return [
        {"name": f"{key}={value}", "plan": {key: value}}
        for key, values in axes.items() if key not in locked
        for value in values if value != (plan.effective_bwd_prefetch if key == "bwd_prefetch" else getattr(plan, key))
    ]


def analyze_uncertainty(graph, plan, alternatives=None, *, framework_spec=None, facts=None, evidence_root=None,
                        baseline_result=None):
    """One-at-a-time screening, or named combined alternatives supplied by a reviewer."""
    if alternatives is None:
        alternatives = _candidates(plan, facts, framework_spec)
        if not alternatives:
            raise ValueError("No unlocked automatic alternatives; supply explicit rule alternatives")
    if not isinstance(alternatives, list) or not alternatives:
        raise ValueError("Provide a non-empty JSON array of alternatives")

    def measure(candidate, program):
        result = baseline_result if candidate is plan and baseline_result is not None else _simulate(
            graph, candidate, framework_spec=program, facts=facts, evidence_root=evidence_root)
        peak = result.steady_peak
        return {"peak_bytes": peak["peak_bytes"], "phase": peak["phase"], "op": peak["op"]}

    baseline = measure(plan, framework_spec)
    rows = []
    for alternative in alternatives:
        if not isinstance(alternative, dict) or set(alternative) - {"name", "plan", "rules"}:
            raise ValueError("Expected {name, plan?, rules?}")
        name = alternative.get("name")
        patch = alternative.get("plan", {})
        rules = alternative.get("rules", {})
        if not name or not (patch or rules) or not isinstance(patch, dict) or not isinstance(rules, dict):
            raise ValueError("Each alternative needs a name and a plan or rule change")
        if set(patch) & {"rank", "device_id", "world_size", "framework_profile", "num_steps", "inference_only"}:
            raise ValueError("Keep the comparison on the same rank, device, framework and observation window")
        candidate = replace(plan, **patch)
        if rules and framework_spec is None:
            raise ValueError("Rule alternatives require a baseline FrameworkSpec")
        program = None
        if framework_spec is not None:
            data = deepcopy(framework_spec.data)
            if set(rules) - set(data["rules"]):
                raise ValueError(f"Unknown rule phases in {name}")
            data["rules"].update(rules)
            data["plan_sha256"] = _digest(candidate.to_dict())
            # A changed program cannot inherit the original review.
            for key in data["evidence"]:
                data["evidence"][key] = {"status": "assumed", "note": f"Counterfactual: {name}"}
            program = FrameworkSpec(data, framework_spec.evidence_root)
        peak = measure(candidate, program)
        delta = peak["peak_bytes"] - baseline["peak_bytes"]
        changed = (peak["phase"], peak["op"]) != (baseline["phase"], baseline["op"])
        rows.append({"name": name, **peak, "delta_bytes": delta, "trigger_changed": changed,
                     "plan_changes": patch, "rule_changes": rules})
    rows.sort(key=lambda r: (r["trigger_changed"], abs(r["delta_bytes"])), reverse=True)
    return {"mode": "sensitivity_only", "metric": "logical_device_allocated_bytes",
            "rank": plan.rank, "device_id": plan.device_id, "baseline": baseline, "alternatives": rows}


def prioritize_reviews(result, graph, plan, program, facts, root, *, quick=False, baseline_events=None):
    """Review release, allocation and overlapping alternatives without changing the baseline."""
    audit = result.framework_profile["audit"]
    options = dict(facts=facts, evidence_root=root, baseline_result=result)
    releases, joint = [], []
    if not quick and not plan.inference_only:
        report = check_release_sensitivity(graph, plan, program, _baseline_events=baseline_events, **options)
        releases, joint = report["checks"], report["joint_checks"]
        audit["release_review"] = report["schedule"]
    audit["release_impact"] = releases
    audit["joint_impact"] = joint
    trials = []
    if not quick and not plan.inference_only:
        for variant in _candidates(plan, facts, program):
            try:
                scan = analyze_uncertainty(graph, plan, [variant], framework_spec=program, **options)
                trials.extend(scan["alternatives"])
            except ValueError as exc:
                trials.append({**variant, "skipped": str(exc)})
    audit["plan_impact"] = trials
    queue = []
    for kind, items in (("allocation", audit["peak_impact"]), ("release", releases),
                        ("joint", joint), ("plan", trials)):
        for i, row in enumerate(items):
            delta = None if row.get("skipped") else row.get("peak_delta_bytes", row.get("delta_bytes"))
            if delta == 0 and not row.get("trigger_changed"):
                continue
            queue.append(dict(kind=kind, index=i, name=row["name"], delta_bytes=delta,
                              stress_test=row.get("stress_test", False),
                              window=row.get("window", "steady"), headroom_bytes=row.get("headroom_bytes")))
    for i, note in enumerate([*audit["source_analysis"]["pending"], *audit.get("lifecycle_pending", [])]):
        queue.append(dict(kind="source", index=i, name=note, delta_bytes=None))
    queue.sort(key=lambda row: (row.get("stress_test", False), row["delta_bytes"] is None, -abs(row["delta_bytes"] or 0),
                                row.get("headroom_bytes") or 0))
    audit["review_queue"] = queue


def check_release_sensitivity(
    graph,
    plan,
    framework_spec=None,
    *,
    facts=None,
    evidence_root=None,
    warn_threshold_pct: float = 5.0,
    baseline_result=None,
    _baseline_events=None,
):
    """Review preset lifetimes or change one explicit event rule per replay."""
    result = baseline_result or _simulate(graph, plan, framework_spec=framework_spec, facts=facts,
                                          evidence_root=evidence_root)
    backend = result.framework_profile["audit"]["backend"]
    graph = _graph_with_contract(graph, plan, facts)
    if framework_spec is None:
        graph = replace(graph, manifest=bind_nested_groups(graph.manifest, plan, facts, []))
    graph, plan = bind_flat_graph(graph, plan, facts, [])
    plan = resolve_execution(plan, graph.manifest, facts, evidence_root, [])

    def summary(pk):
        return {"peak_bytes": pk["peak_bytes"], "phase": pk["phase"], "op": pk["op"]}

    baseline = summary(result.steady_peak)
    base_peak = baseline["peak_bytes"]
    from .source_events import effective_rules
    from .source_attention import apply_attention
    attention = result.framework_profile["audit"].get("attention_source")
    original_graph = graph
    graph = apply_attention(graph, attention)
    if result.framework_profile["audit"].get("operator_storage"):
        from .source_storage import resolve_storage
        graph = resolve_storage(graph, plan, facts, evidence_root, dict(assumptions=[], graph={}))
    source = result.framework_profile["audit"].get("optimizer_source")
    execution = result.framework_profile["audit"].get("execution_rules", {}).get("rules")
    rules = effective_rules(framework_spec, source) if framework_spec else {}
    checks, joint = [], []
    if attention:
        program = (FrameworkSpec({**framework_spec.data, "rules": rules}, framework_spec.evidence_root)
                   if framework_spec else None)
        _, _, sweep = _simulate_events(original_graph, plan, program, backend, optimizer_source=source,
                                      execution=execution)
        peak = summary(sweep.steady_peak)
        delta = peak["peak_bytes"] - base_peak
        pct = 100 * delta / base_peak if base_peak else 0
        checks.append(dict(name="Omit inferred attention dropout", mutation="omit_attention_dropout",
                           storage="attention_dropout", **peak, delta_bytes=delta, delta_pct=round(pct, 2),
                           trigger_changed=(peak["phase"], peak["op"]) != (baseline["phase"], baseline["op"]),
                           high_risk=delta != 0 and abs(pct) >= warn_threshold_pct))
    base_sites = result.framework_profile["audit"]["peak_impact"]
    if framework_spec is None:
        plan = resolve_mesh(plan, facts)
        variants = []
        if execution and execution.get("reduce_input") == "next_reduce_or_last_callback":
            variants.append(("flush_each_microbatch", "reduce_scatter_state",
                             dict(execution, reduce_input="microbatch_callback")))
        elif execution and result.framework_profile["audit"].get("review_reduce_retention"):
            variants.append(("retain_until_next_reduce", "reduce_scatter_state",
                             dict(execution, reduce_input="next_reduce_or_last_callback")))
        if execution and execution.get("targets"):
            variants.append(("execution_order_prefetch", "all_gather_result",
                             dict(execution, targets={}, replace_window=False)))
        for name, storage, policy in variants:
            _, _, alternative = _simulate_events(graph, plan, None, backend, optimizer_source=source,
                                                  execution=policy)
            pk = summary(alternative.steady_peak)
            delta = pk["peak_bytes"] - base_peak
            pct = 100 * delta / base_peak if base_peak else 0
            checks.append(dict(name=name, mutation=name, storage=storage, **pk, delta_bytes=delta,
                               delta_pct=round(pct, 2), high_risk=bool(delta) and abs(pct) >= warn_threshold_pct,
                               trigger_changed=(pk["phase"], pk["op"]) != (baseline["phase"], baseline["op"])))
        memory, _, sweep = _baseline_events or _simulate_events(
            graph, plan, None, backend, optimizer_source=source, execution=execution)
        for name, count, variant in preset_variants(memory, sweep.rows):
            peak = max((r for r in variant if r["step"] == result.steady_peak["step"]),
                       key=lambda r: r["peak_bytes"])
            delta = peak["peak_bytes"] - base_peak
            pct = delta / base_peak * 100 if base_peak else 0
            checks.append(dict(name=name, storage=name.split(".")[-1], mutation=name,
                               stress_test=name.startswith("retain_through_next_allocation."),
                               **summary(peak), blocks=count, delta_bytes=delta, delta_pct=round(pct, 2),
                               trigger_changed=(peak["phase"], peak["op"]) !=
                                               (baseline["phase"], baseline["op"]),
                               high_risk=delta > 0 and pct >= warn_threshold_pct))
            joint.extend(joint_impacts(result, variant, memory.backend.sites.values(), name, base_sites))

    def run_variant(name: str, phase: str, idx: int, ev: dict, mutation: str, new_rules: dict):
        # Only the release timing changes. Reuse the checked graph and exact backend
        # instead of re-reading a potentially different source tree for every event.
        program = FrameworkSpec({**framework_spec.data, "rules": new_rules}, framework_spec.evidence_root)
        storage = ev["name"]
        unit = ev.get("unit", "*")
        try:
            memory, _, sweep = _simulate_events(graph, plan, program, backend)
            pk = summary(sweep.steady_peak)
            joint.extend(joint_impacts(result, sweep.rows, memory.backend.sites.values(), name, base_sites))
        except ValueError as exc:
            checks.append({
                "name": name,
                "rule_phase": phase,
                "index": idx,
                "storage": storage,
                "unit": unit,
                "mutation": mutation,
                "skipped": str(exc),
                "high_risk": False,
                "delta_bytes": 0,
                "delta_pct": 0.0,
            })
            return
        delta = pk["peak_bytes"] - base_peak
        delta_pct = round(delta / base_peak * 100.0, 2) if base_peak else 0.0
        changed = (pk["phase"], pk["op"]) != (baseline["phase"], baseline["op"])
        high_risk = (abs(delta_pct) >= warn_threshold_pct and delta != 0
                     if mutation in ("reuse_main_grad", "restore_optimizer_events")
                     else delta > 0 and delta_pct >= warn_threshold_pct)
        entry = {
            "name": name,
            "rule_phase": phase,
            "index": idx,
            "storage": storage,
            "unit": unit,
            "mutation": mutation,
            **pk,
            "delta_bytes": delta,
            "delta_pct": delta_pct,
            "trigger_changed": changed,
            "high_risk": high_risk,
        }
        if high_risk and mutation in ("reuse_main_grad", "restore_optimizer_events"):
            entry["audit_prompt"] = (
                f"Verify whether '{storage}' shares FP32 main_grad storage through a view or .float(). "
                "Check for explicit copies, device moves and layout changes."
            )
        elif high_risk:
            entry["audit_prompt"] = (
                f"Verify in source that '{storage}' (unit={unit}) is explicitly freed "
                f"(del / None / resize_(0) / reshard / release) BEFORE subsequent allocations "
                f"in {phase}, and check for conditional skip branches (e.g. is_root, "
                f"world_size==1, reshard_after_forward==False)."
            )
        checks.append(entry)

    if framework_spec and source and source.get("applied"):
        run_variant("Restore supplied optimizer gradient events", "before_optimizer", 0,
                    source["before"][0], "restore_optimizer_events", framework_spec.data["rules"])
    if plan.effective_persistent_grad_buffer and (plan.main_grad_dtype or plan.grad_dtype) == "fp32":
        for idx, ev in enumerate(rules.get("before_optimizer", [])):
            if (ev["action"] == "allocate" and ev.get("category") == "gradient"
                    and ev.get("dtype") == "fp32" and not ev["name"].startswith("@")):
                # A partition view may cover only part of main_grad. It still retains its backing storage.
                changed_rules = deepcopy(rules)
                replacement = changed_rules["before_optimizer"][idx]
                replacement.update(action="alias", source="main_grad")
                for field in ("bytes", "category", "dtype"):
                    del replacement[field]
                run_variant(f"before_optimizer[{idx}].{ev['name']} -> main_grad view",
                            "before_optimizer", idx, ev, "reuse_main_grad", changed_rules)
    for phase in ("pre_forward", "post_forward", "pre_backward", "post_backward", "final_callback",
                  "before_optimizer", "after_optimizer"):
        events = rules.get(phase, [])
        for idx, ev in enumerate(events):
            if ev.get("action") != "release" or ev.get("until"):
                continue
            storage = ev["name"]
            if any(e["action"] in ("allocate", "copy_temp", "cast", "clone") for e in events[idx+1:]):
                new_rules = deepcopy(rules)
                new_rules[phase][idx]["until"] = "phase_end"
                run_variant(
                    f"{phase}[{idx}].release({storage}) -> phase_end",
                    phase,
                    idx,
                    ev,
                    "defer_to_phase_end",
                    new_rules,
                )
            if phase in ("pre_backward", "post_backward"):
                # Keep the physical storage, not its Python name. The next microbatch or
                # wrap unit may bind that name again while a callback holds the old block.
                new_rules = deepcopy(rules)
                new_rules[phase][idx]["until"] = "final_callback"
                run_variant(f"{phase}[{idx}].release({storage}) -> final_callback",
                            phase, idx, ev, "defer_to_final_callback", new_rules)

    checks.sort(
        key=lambda r: (not bool(r.get("skipped")), r.get("high_risk", False), r.get("delta_bytes", 0)),
        reverse=True,
    )
    joint.sort(key=lambda r: abs(r["delta_bytes"]), reverse=True)
    for row in joint:
        denominator = result.steady_peak if row["window"] == "steady" else result.cold_peak
        row["high_risk"] = (row["delta_bytes"] > 0 and
                            row["delta_bytes"] * 100 >= warn_threshold_pct * denominator["peak_bytes"])
    return {
        "mode": "release_sensitivity",
        "schedule": "program" if framework_spec else "preset",
        "metric": "logical_device_allocated_bytes",
        "rank": plan.rank,
        "device_id": plan.device_id,
        "warn_threshold_pct": warn_threshold_pct,
        "baseline": baseline,
        "high_risk_count": sum(1 for r in checks if r.get("high_risk")),
        "joint_high_risk_count": sum(1 for r in joint if r["high_risk"]),
        "joint_checks": joint,
        "checks": checks,
    }
