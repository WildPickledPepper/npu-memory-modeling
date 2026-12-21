"""Separate, approximate projections of the early global graph, never used by the Skill."""
import json
from math import ceil

from mempred import TrainingPlan, extract_facts, prepare_prediction_context
from mempred.runtime_spec import RuntimeSpec, ShardingRule
from mempred.source_integrity import read_complete


def context(case, inputs, inventory):
    source = inputs.parent / "blind-eval-r2/r2c_qwen4_mindspeed/work/id_054/model_graph.json"
    graph = json.loads(read_complete(source, "7e1501c5a1740afc4573480ab4a66a0db3554d55eaaf543c5dedd661c74d3044"))
    cfg = json.loads((inputs / case["resolved_config_path"]).read_bytes())
    report = json.loads((inventory / f"{case['id']}.json").read_bytes())["model_source"]["config_bindings"]
    params = report["parameter_inventory"]["parameters"]
    original = {p["name"]: p for p in graph["manifest"]["parameters"] if not p["name"].startswith("model.visual.")}
    if set(params) != set(original) or any(p["shape"] != original[k]["shape"] for k, p in params.items()):
        raise ValueError("Source-derived text parameter layout changed")
    if report["config_sha256"] != case["model_config_sha256"]:
        raise ValueError("Inventory does not match the supplied model config")
    graph["manifest"]["notes"] = []
    dims = graph["dims"]
    tokens = cfg["micro_batch_size"] * cfg["seq_len"]
    scale = tokens / (dims["B"] * dims["S"])
    dims.update(B=cfg["micro_batch_size"], S=cfg["seq_len"])
    ep = cfg["ep_size"]
    wraps = cfg["fsdp_apply_modules"]
    for name, p in original.items():
        p["dtype"] = params[name]["dtype"]
        if ".mlp.experts." in name:
            p["is_expert"] = True
            if ep > 1 or any(s.endswith(".mlp.experts") for s in wraps):
                p["module_group"] += ".experts"
        if ".linear_attn." in name and any(s.endswith(".linear_attn") for s in wraps):
            p["module_group"] += ".linear_attn"
    for block in graph["blocks"]:
        if not block["name"].startswith("layer.") and block["name"] != "root_mixer":
            continue
        op = block["ops"][0]
        for tensor in op["attrs"]["outputs"] + op["attrs"].get("backward_temps", []):
            if len(tensor["shape"]) == 1:
                tensor["shape"][0] = ceil(tensor["shape"][0] * scale)
        if ep > 1 and block["name"].startswith("layer."):
            # Approximate the token exchange by two transfers around each opaque layer.
            before, after = op["inputs"][0], op["outputs"][0]
            op["inputs"] = [before + ".routed"]
            op["outputs"][0] = op["attrs"]["outputs"][0]["name"] = after + ".local"
            block["ops"] = [dict(id=before + ".dispatch", op="ep_all_to_all", inputs=[before],
                                 outputs=op["inputs"]), op,
                            dict(id=after + ".combine", op="ep_all_to_all", inputs=[after + ".local"],
                                 outputs=[after])]
    if cfg["enable_chunk_loss"]:
        yaml = (inputs / cfg["trainer_yaml_path"]).read_text(encoding="utf-8")
        if "impl_type: cce" not in yaml or "vocab_tile_size: 4096" not in yaml:
            raise ValueError("Unrecognized loss implementation")
        head = graph["blocks"][-1]
        head["ops"] = [dict(id="head.cce", op="chunked_cross_entropy", phase="loss",
                            inputs=head["inputs"], outputs=head["outputs"], params=["lm_head.weight"],
                            attrs=dict(tile_tokens=ceil(tokens * 4096 / dims["V"]), dual_dw_buffer=True))]
    overlay = None
    if ep > 1:
        overlay = RuntimeSpec(tp_rules=(ShardingRule(r"^layer\.\d+\.experts$", match_field="module_group",
                                                   shard_divisor_override=1),))
    fields = {k: v for k, v in cfg.items() if k in TrainingPlan.__dataclass_fields__}
    fields.update(framework_profile="pytorch_2.10_fsdp2", runtime_spec=overlay,
                  device_id=case["physical_device_ids"][0], num_steps=3,
                  bwd_prefetch=cfg["bwd_prefetch"] or None)
    facts = extract_facts(inputs, case_index="index/cases_144.json", case_id=case["id"],
                          env_profiles="04_env_specs/env_profiles.json")
    if "mesh:replica_axis" not in facts["derived"]:
        raise ValueError("Missing wrapper mesh selector evidence")
    return prepare_prediction_context(graph, TrainingPlan.from_dict(fields), facts=facts, evidence_root=inputs)
