"""Rank explicit counterfactuals without modifying or sealing the baseline."""

from copy import deepcopy
from dataclasses import replace

from .engine import _simulate
from .framework_spec import FrameworkSpec, _digest


def _candidates(plan, facts, program):
    locked = (facts or {}).get("locked", {})
    axes = {}
    if plan.optimizer.startswith("adam"):
        if plan.weight_dtype != "fp32":
            axes["master_dtype"] = ("none", "fp32")
        axes["moment_dtype"] = ("bf16", "fp32")
    if plan.fsdp_size > 1:
        axes["reduce_dtype"] = ("bf16", "fp32")
        if program is None:
            axes["bwd_prefetch"] = (0, 1)
            axes["reshard_after_forward"] = (True, False)
            axes["all_gather_dual_buffer"] = (True, False)
    return [
        {"name": f"{key}={value}", "plan": {key: value}}
        for key, values in axes.items() if key not in locked
        for value in values if value != (plan.effective_bwd_prefetch if key == "bwd_prefetch" else getattr(plan, key))
    ]


def analyze_uncertainty(graph, plan, alternatives=None, *, framework_spec=None, facts=None, evidence_root=None):
    """One-at-a-time screening, or named combined alternatives supplied by a reviewer."""
    if alternatives is None:
        alternatives = _candidates(plan, facts, framework_spec)
        if not alternatives:
            raise ValueError("No unlocked automatic alternatives; supply explicit rule alternatives")
    if not isinstance(alternatives, list) or not alternatives:
        raise ValueError("Provide a non-empty JSON array of alternatives")

    def measure(candidate, program):
        result = _simulate(graph, candidate, framework_spec=program, allow_assumptions=True,
                           facts=facts, evidence_root=evidence_root)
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
