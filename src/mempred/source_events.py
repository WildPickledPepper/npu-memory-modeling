"""Translate unambiguous optimizer source paths into executable storage events."""
from copy import deepcopy
import re

from .framework_spec import FrameworkSpec


def _gradient_path(plan, analysis):
    """Resolve the optimizer implementation, not every similarly named method in the index."""
    runtime = plan.resolved_runtime_spec()
    core = any(k in runtime.framework.lower() for k in ("megatron", "mindspeed"))
    sharded = runtime.opt_shard_mode == "fsdp" and plan.fsdp_size > 1
    candidates = []
    for path in analysis["reference_paths"]:
        chain = path["path"]
        if not (path["member"].endswith(".grad") and chain[0].get("main_gradient")
                and "_copy_model_grads_to_main_grads" in path["owner"].split(".")):
            continue
        file = chain[-1]["file"]
        if core and file.split("/")[-1] in ("optimizer.py", "distrib_optimizer.py"):
            if (file.split("/")[-1] == "distrib_optimizer.py") != sharded:
                continue
        guards = set(g for step in chain for g in step.get("guards", []))
        if any(not re.fullmatch(r"hasattr\(\w+, ['\"]main_grad['\"]\)", g)
               and not (core and sharded and g == "not (self.config.use_precision_aware_optimizer)")
               for g in guards):
            return None
        effects = path.get("storage_effects", [])
        if any(s["effect"] == "unknown" for s in effects):
            return None
        if not effects or effects[-1]["result_dtype"] != "fp32":
            continue
        if any(s["effect"] != "alias" for s in effects[:-1]):
            return None
        if chain[-2].get("transform") != "cast":
            return None
        candidates.append(dict(source=file, line=chain[-1]["line"], expression=chain[-1]["expression"],
                               guards=sorted(guards), effect=effects[-1]["effect"], sharded=sharded))
    return candidates[0] if len(candidates) == 1 else None


def derive_optimizer_events(plan, program, audit):
    """Preserve reviewed inputs. Rewrite only the effective copy of an assumed, paired lifetime."""
    if (plan.inference_only or plan.master_dtype != "fp32" or plan.weight_dtype == "fp32"
            or plan.effective_cpu_offload_optimizer
            or plan.cpu_offload_params or not plan.effective_persistent_grad_buffer):
        return program
    path = _gradient_path(plan, audit["source_analysis"])
    if not path:
        return program
    origin = f"{path['source']}:{path['line']}"
    path["source_dtype"] = plan.main_grad_dtype or plan.grad_dtype
    audit["optimizer_source"] = path
    note = (f"Assuming active optimizer conversion at {origin} with {path['source_dtype']} main_grad "
            f"({path['effect']}). Verify local patches and branch guards {path['guards']}.")
    if program is None:
        path["applied"] = True
        audit["assumptions"].append(note)
        return None

    rules = program.data["rules"]
    before, after = rules["before_optimizer"], rules["after_optimizer"]
    path["applied"] = False
    if not before and not after:
        if path["sharded"] and path["effect"] == "allocate":
            audit["warnings"].append(f"{origin}: verify optimizer shard extent before generating an FP32 copy.")
            return program
        name = "optimizer_main_grad"
    elif (len(before) == len(after) == 1 and before[0]["action"] == "allocate"
          and before[0].get("category") == "gradient" and before[0].get("dtype") == "fp32"
          and before[0]["name"] in ("fp32_grad", "main_param_grad", "optimizer_main_grad")
          and set(before[0]) == {"name", "action", "category", "dtype", "bytes"}
          and after[0] == {"action": "release", "name": before[0]["name"]}):
        name = before[0]["name"]
        if path["effect"] != "alias":
            return program
    else:
        if any(e["action"] == "allocate" and e.get("category") == "gradient" for e in before):
            audit["warnings"].append(f"{origin}: check explicit optimizer gradient lifetime against source.")
        return program
    if not all(program.data["evidence"][phase]["status"] == "assumed"
               for phase in ("before_optimizer", "after_optimizer")):
        audit["warnings"].append(f"{origin}: keeping reviewed optimizer events. Verify main_grad ownership.")
        return program
    if any(e.get(k) == name for phase, events in rules.items()
           if phase not in ("before_optimizer", "after_optimizer") for e in events
           for k in ("name", "source", "target", "if_live", "if_absent")):
        audit["warnings"].append(f"{origin}: {name} is used outside the optimizer. Review its aliases.")
        return program
    effective = deepcopy(rules)
    effective["before_optimizer"] = [dict(action="cast", source="main_grad", name=name, dtype="fp32",
                                          if_live="main_grad")]
    effective["after_optimizer"] = [dict(action="release", name=name, if_live=name)]
    path.update(applied=True, original_before=before, original_after=after,
                before=effective["before_optimizer"], after=effective["after_optimizer"])
    audit["assumptions"].append(note)
    if before:
        audit["warnings"].append(f"{origin}: replaced assumed {name} allocation with a main_grad view.")
    return FrameworkSpec({**program.data, "rules": effective}, program.evidence_root)


def effective_rules(program, source):
    rules = program.data["rules"]
    if source and source.get("applied") and "before" in source:
        return {**rules, "before_optimizer": source["before"], "after_optimizer": source["after"]}
    return rules
