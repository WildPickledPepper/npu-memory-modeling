"""Input-only runner. Do not load earlier graphs, plans or validation material."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred import extract_facts, predict_rank, prepare_prediction_context
from mempred.ast_graph import symbolic_graph_from_source
from mempred.frameworks.baselines import get_baseline


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__).resolve(), *sorted((root / "src/mempred").rglob("*.py"))]
    return digest("".join(digest(p.read_bytes()) for p in files).encode())


def save(path, data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def inputs(root, c, cfg):
    config = root / c["model_config_path"]
    expected = c["model_config_sha256"] or json.loads(
        (root / "manifests/sha256_manifest.json").read_bytes())[c["model_config_path"]]
    if digest(config.read_bytes()) != expected:
        raise ValueError("Model configuration digest mismatch")
    sources = [root / p for p in c["model_source_paths"]]
    trainer = root / c["train_script_path"] if c["train_script_path"] else None
    kw = dict(model_config=config, trainer=trainer)
    if "text_config" in json.loads(config.read_bytes()):
        base, = config.parent.glob("*raw_disk*.json")
        kw.update(base_model_config=base, config_section="text_config",
                  config_source=sources[2].with_name("configuration_qwen4_moe.py"))
        sources = sources[1:]
    elif sources[0].name == "gpt_model.py":
        kw.update(module_sources=sources[1:])
    sig = dict(architecture="decoder", weight_dtype=cfg["weight_dtype"],
               inputs=dict(input_ids=dict(shape=[cfg["micro_batch_size"], cfg["seq_len"]], dtype="int64")),
               loss="cross_entropy", checkpoint=cfg["gradient_checkpointing"],
               host_ngram=bool((cfg.get("vp_plan") or {}).get("host_by_cpu")),
               tp_scope="mlp" if "FFN only" in cfg.get("tp_partition_note", "") else "all",
               attention="flash" if "--use-flash-attn" in cfg.get("args", []) else "eager",
               release_logits_before_backward=bool(trainer and b"del logits" in trainer.read_bytes()))
    return sources[0], sig, kw


def settings(c, cfg, facts, graph):
    framework, mode = c["framework_entry"], c["mode"]
    strategy = cfg.get("sharding_strategy")
    family = "pytorch"
    extra, options, notes = {}, {}, []
    if "FSDPTurbo" in framework:
        family = "fsdpturbo"
        if cfg["ep_size"] > 1:
            options.update(framework=family, sharding_strategy=strategy,
                           expert_fully_shard_parallel_size=cfg["fsdp_size"] // cfg["ep_size"])
        notes.append("Verify native FSDP mesh, wrapper granularity and prefetch hooks.")
    elif framework == "DeepSpeed":
        family, strategy = "deepspeed", mode
        extra.update(optimizer="adamw_single", master_dtype="fp32", moment_dtype="fp32")
    elif "Megatron" in framework:
        family = "mindspeed"
        strategy = "distributed_optimizer" if "--use-distributed-optimizer" in cfg.get("args", []) else "ddp"
        # The persistent accumulation buffer may differ from the parameter gradient.
        # Leave resolution to the indexed launch flags and framework policy.
        if strategy == "distributed_optimizer":
            extra["fsdp_size"] = cfg["world_size"] // (cfg["tp_size"] * cfg["pp_size"] * cfg["cp_size"])
        notes.append("Factory layout and main-grad precision require runtime review.")
    elif mode in ("full1", "grad1"):
        strategy = "fsdp1"
        extra["reshard_after_forward"] = mode == "full1"
    elif strategy == "ddp":
        extra["gradient_as_bucket_view"] = framework != "Accelerate"
    if cfg.get("enable_chunk_loss"):
        options["loss_tile_tokens"] = 128
        notes.append("CCE token tile approximation. Verify actual vocabulary tiling.")
    if cfg.get("pp_size", 1) > 1:
        extra["pp_schedule"] = "fill_drain"
        notes.append("Pipeline stage placement and schedule require verification.")
        if cfg.get("micro_batches_fill_drain", 1) != facts["locked"].get(
                "grad_accum_steps", {}).get("value", cfg["grad_accum_steps"]):
            raise ValueError("Fill-drain microbatches conflict with declared accumulation")
        depth, stages = graph["dims"]["L"], cfg["pp_size"]
        groups = {j: [f"layer.{i}" for i in range(depth*j//stages, depth*(j+1)//stages)]
                  for j in range(stages)}
        groups[0].insert(0, "embed_tokens")
        groups[stages-1].extend(["norm", "lm_head"])
        extra["pp_stage_groups"] = groups
    for key in ("fwd_prefetch", "bwd_prefetch", "activation_offload"):
        if key in cfg:
            if key == "bwd_prefetch" and not cfg[key] and "FSDPTurbo" in framework:
                notes.append("Zero explicit backward targets assumed to retain native implicit prefetch.")
                continue
            extra[key] = cfg[key]
    base = get_baseline(family, strategy)
    plan = dict(framework_profile=base.profile, sharding_strategy=base.placement,
                rank=0, device_id=c["physical_device_ids"][0], num_steps=3, **extra)
    if base.overlay:
        plan["runtime_spec"] = base.overlay.to_dict()
    if "optimizer" not in facts["locked"] and "optimizer" not in plan:
        notes.append("Assume fused AdamW. Verify optimizer implementation.")
    return plan, options, notes


def run(root, c, out, version):
    out.mkdir(parents=True, exist_ok=False)
    result = dict(id=c["id"], version=version, status="input", files={})
    try:
        cfg = json.loads((root / c["resolved_config_path"]).read_bytes())
        path, sig, kw = inputs(root, c, cfg)
        result["status"] = "graph"
        graph = symbolic_graph_from_source(path, sig, **kw)
        result["files"]["graph.json"] = save(out / "graph.json", graph)
        result.update(ops=sum(len(b["ops"]) for b in graph["blocks"]), layers=graph["dims"]["L"],
                      aggregate=sum(n["op"] == "custom_op" for b in graph["blocks"] for n in b["ops"]))
        result["status"] = "framework"
        facts = extract_facts(root, case_index="index/cases_144.json", case_id=c["id"],
                              env_profiles="04_env_specs/env_profiles.json")
        plan, options, notes = settings(c, cfg, facts, graph)
        ctx = prepare_prediction_context(graph, plan, facts=facts, evidence_root=root)
        result["files"]["inputs.json"] = save(out / "inputs.json", dict(signature=sig, plan=ctx.plan.to_dict(),
            notes=notes, options=options, hashes=facts["files"]))
        result["status"] = "simulation"
        pred = predict_rank(ctx, options, rank=0)
        result.update(rank=pred.rank, device=pred.device_id, scope=pred.metric_scope, steps=ctx.plan.num_steps,
                      resident=pred.static_ledger.resident_steady_bytes, cold=pred.cold_peak["peak_bytes"],
                      peak=pred.steady_peak["peak_bytes"], trigger=pred.steady_peak["op"],
                      events=len(pred.event_table), status="ok")
        result["files"]["audit.json"] = save(out / "audit.json", pred.framework_profile["audit"])
    except (ValueError, KeyError, OSError, TypeError, RuntimeError, AssertionError) as exc:
        result["error"] = str(exc)[:450]
    checksum = save(out / "result.json", result)
    print(c["id"], result["status"], result.get("error", ""), flush=True)
    return checksum


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument("--version")
    args = p.parse_args()
    version = fingerprint()
    if args.version and version != args.version:
        raise ValueError("Source snapshot differs")
    root = args.root.resolve()
    index = (root / "index/cases_144.json").read_bytes()
    cases = {c["id"]: c for c in json.loads(index)}
    args.out.mkdir(parents=True, exist_ok=False)
    seals = {i: run(root, cases[i], args.out / str(i), version) for i in range(args.first, args.last + 1)}
    if version != fingerprint():
        raise ValueError("Source changed during run")
    print(save(args.out / "seal.json", dict(version=version, index=digest(index), results=seals)))


if __name__ == "__main__":
    main()
