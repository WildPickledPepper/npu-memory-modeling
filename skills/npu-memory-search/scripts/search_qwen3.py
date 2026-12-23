"""Build the dense Qwen3 training graph, search and export single-node Ascend jobs."""
import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
EXAMPLES = SKILL.parent / "npu-memory-modeling" / "examples"
sys.path.insert(0, str(SKILL.parents[1] / "src"))

from mempred import TrainingPlan, prepare_prediction_context, search_configurations
from mempred.search import _divisors
from mempred.search_inputs import add_prediction_inputs, export_solutions, prediction_inputs, resolve_workload
from mempred.schema import GIB


def build_graph(config, sequence, batch=1):
    # Share the symbolic decoder operations. Qwen3 changes projection widths,
    # Q/K normalization, biases, the output head and layer count.
    if (config.get("model_type") != "qwen3" or config.get("attention_bias", False)
            or config.get("tie_word_embeddings", False) or config.get("hidden_act") != "silu"
            or config.get("attention_dropout", 0) or config.get("use_sliding_window", False)):
        raise ValueError("Expected dense untied Qwen3 with bias-free, full causal attention and SiLU")
    if not 0 < sequence <= config["max_position_embeddings"]:
        raise ValueError("Check the requested sequence length")
    raw = json.loads((EXAMPLES / "qwen25_0.5b_graph.json").read_bytes())
    h, d, n, kv, layers = (config[k] for k in ("hidden_size", "head_dim", "num_attention_heads",
                                              "num_key_value_heads", "num_hidden_layers"))
    if min(h, d, n, kv, layers) <= 0 or d % 2 or n % kv:
        raise ValueError("Invalid grouped-query attention dimensions")
    raw["dims"] = dict(B=batch, S=sequence, H=h, D=d, NH=n, KV_H=kv, Q_D=n*d, KV_D=kv*d,
                       I=config["intermediate_size"], V=config["vocab_size"])
    manifest = raw["manifest"]
    manifest["name"] = f"Qwen3-{layers}L-{h}H"
    manifest["source_files"] = ["transformers/v4.57.1/models/qwen3/modeling_qwen3.py"]
    manifest["buffers"][0]["shape"] = [d // 2]
    params = manifest["parameters"] = [p for p in manifest["parameters"] if not p["name"].endswith(".bias")]
    for p in params:
        if "repeat" in p:
            p["repeat"] = layers
        if p["name"].endswith("q_proj.weight"):
            p["shape"] = ["Q_D", "H"]
        if p["name"].endswith("o_proj.weight"):
            p["shape"] = ["H", "Q_D"]
    params[-1].pop("tied_to")
    params[-1]["module_group"] = "lm_head"
    _, layer, norm, head, _ = raw["blocks"]
    layer["repeat"]["count"] = layers
    head["wrap_unit"] = "lm_head"
    norm["inputs"] = norm["ops"][0]["inputs"] = [f"layer.{layers-1}.out"]
    ops = []
    for node in layer["ops"]:
        if "params" in node:
            node["params"] = [p for p in node["params"] if not p.endswith(".bias")]
        if node["op"] == "repeat_kv":
            node["attrs"].update(num_heads=n, num_kv_heads=kv)
        if node["id"].endswith(".ctx_v"):
            node["attrs"]["shape"][-1] = "Q_D"
        ops.append(node)
        if node["id"].endswith((".q_view", ".k_view")):
            name = node["id"].split(".")[-1][0] + "_norm"
            weight = "model.layers.{i}.self_attn." + name + ".weight"
            params.insert(-2, dict(repeat=layers, name=weight, module_group="layer.{i}",
                                   shape=["D"], dtype="bf16", role="norm"))
            out = node["outputs"][0]
            node["outputs"] = [out + ".raw"]
            ops.append(dict(id="layer.{i}." + name, op="rmsnorm", inputs=node["outputs"], params=[weight],
                            attrs={"upcast_dtype": "fp32"}, outputs=[out]))
    layer["ops"] = ops
    raw["unknown_items"] = ["Eager attention estimates exclude rotary and causal mask temporaries, contiguous "
                            "copies, kernel-specific scratch and checkpoint loading."]
    return raw


def run(args):
    if args.cards < 1 or (args.sequence is not None and args.sequence <= 0):
        raise ValueError("Cards and sequence length must be positive")
    if args.out.exists():
        raise ValueError("Choose a new output directory")
    config = json.loads(args.model_config.read_bytes())
    evidence = prediction_inputs(args)
    root, facts = evidence["evidence_root"], evidence["facts"]
    config_name = facts["request"].get("config") if facts else None
    cfg = json.loads((root / config_name).read_bytes()) if config_name else {}
    sequence = args.sequence or cfg.get("seq_len", min(2048, config["max_position_embeddings"]))
    if args.sequence is not None and cfg.get("seq_len", sequence) != args.sequence:
        raise ValueError("Conflicting sequence length")
    graph = build_graph(config, sequence, cfg.get("micro_batch_size", 1))
    base = dict(framework_profile="pytorch_2.10_fsdp2", world_size=args.cards,
                fsdp_size=cfg.get("fsdp_size", args.cards))
    batch = args.global_batch if args.global_batch is not None else (evidence["training_requirements"] or {}).get("global_batch")
    graph, plan, total, notes = resolve_workload(graph, base, args.cards, batch,
                                                root, args.config, args.trainer, args.entry, facts=facts)
    ctx = prepare_prediction_context(graph, plan, global_batch=total, **evidence)
    plan, total = ctx.plan, ctx.global_batch
    sequence = graph["dims"]["S"]
    if (args.sequence is not None and sequence != args.sequence) or sequence > config["max_position_embeddings"]:
        raise ValueError("Training sequence conflicts with model limit or user request")
    # The launcher's subset applies only to export, independently of search.
    supported = TrainingPlan(**base, grad_accum_steps=plan.grad_accum_steps,
                             reshard_after_forward=plan.reshard_after_forward,
                             cpu_offload_params=plan.cpu_offload_params)
    if (not args.auto and plan != supported) or cfg.get("task", "causal_lm") != "causal_lm":
        raise ValueError("Launcher requires full BF16 causal LM training with FSDP2 and fused AdamW")
    dp = args.cards // (plan.tp_size * plan.cp_size * plan.pp_size)
    total = total if total is not None else graph["dims"]["B"] * dp * plan.grad_accum_steps
    if total <= 0 or (not args.auto and total % args.cards):
        raise ValueError("Global batch must be a positive multiple of the card count")
    allow_host = args.allow_offload or plan.cpu_offload_params
    checkpoints = ["none", "all"]
    if config["num_hidden_layers"] >= 4:
        checkpoints.append(config["num_hidden_layers"] // 2)
    space = dict(checkpoint=checkpoints, reshard_after_forward=[True, False],
                 fsdp_size=_divisors(args.cards),
                 cpu_offload_params=[False, True] if allow_host else [False],
                 micro_batch=_divisors(total // args.cards),
                 loss_tile_tokens=[0, 128] if sequence > 128 else [0])
    if args.auto:
        space = "auto"
        notes.append("Automatic search includes simulation-only configurations outside the example launcher.")
    report = search_configurations(ctx, space=space, budget=args.budget,
                                   capabilities=json.loads(args.capabilities.read_bytes()) if args.capabilities else None,
                                   allow_offload=args.auto and allow_host,
                                   capacity_bytes=int(args.capacity_gib*GIB) if args.capacity_gib is not None else None,
                                   host_capacity_bytes=int(args.host_capacity_gib*GIB)
                                   if args.host_capacity_gib is not None else None)
    if args.auto:
        notes.append("Base graph uses eager attention. Search may evaluate fused kernels and model parallelism.")
    report["assumptions"].extend(notes + [
        f"Single Ascend host, causal LM, {plan.trainable_scope}, {plan.compute_dtype}, {plan.optimizer}, "
        f"sequence={sequence}, global batch={total}, CPU offload allowed={allow_host}.",
        "Missing sequence defaults to min(2048, model limit), missing global batch to initial B × DP × GA.",
        "Tiled CE uses checkpointed projections in the launcher. Fused tile storage is an approximation.",
    ])
    for result in report["solutions"].values():
        local = TrainingPlan.from_dict(result["plan"])
        expected = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=args.cards, backend=local.backend,
                                fsdp_size=local.fsdp_size,
                                sharding_strategy="fsdp2" if local.fsdp_size == args.cards else "hsdp",
                                cpu_offload_params=local.cpu_offload_params,
                                reshard_after_forward=local.reshard_after_forward,
                                grad_accum_steps=local.grad_accum_steps)
        choice = result["choice"]
        if local.effective_bwd_prefetch == expected.effective_bwd_prefetch:
            local = replace(local, bwd_prefetch=None)
        result["launcher_compatible"] = (local == expected and not result.get("tile_schedule")
                                          and not report["screening_only"] and not choice.get("flash_attention")
                                          and choice.get("wrap_blocks", 1) == 1)
    export_solutions(report, args.out)
    def save(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    save(args.out / "search.json", report)
    if report["capacity_bytes"] is not None:
        print(f"Allocated budget per device: {report['capacity_bytes']/GIB:.4f} GiB")
    for framework, number in report["framework_best_ids"].items():
        label = f"{framework} {report['framework_versions'][framework]}"
        if number is None:
            print(label, "no feasible candidate evaluated")
        else:
            row = report["history"][number]
            print(label, row["sharding_strategy"], f"#{number} {row['peak_bytes']/GIB:.3f} GiB")
    for name, number in report["recommendations"].items():
        if number is None:
            print(name, "unavailable")
            continue
        result = report["solutions"][str(number)]
        if not result["launcher_compatible"]:
            print(name, number, "simulation only, graph and plan exported")
            continue
        job = dict(model_config=config, cards=args.cards, global_batch=total, sequence=sequence,
                   fsdp_size=result["plan"]["fsdp_size"], micro_batch=result["micro_batch"], grad_accum_steps=result["grad_accum_steps"],
                   checkpoint_layers=[int(b["name"].split(".")[1]) for b in result["graph"]["blocks"]
                                      if b["checkpoint"]],
                   reshard_after_forward=result["plan"]["reshard_after_forward"],
                   cpu_offload_params=result["plan"]["cpu_offload_params"],
                   loss_tile_tokens=result["choice"].get("loss_tile_tokens", 0))
        save(args.out / name / "train.json", job)
        print(f"{name} #{number}, {result['peak_bytes']/GIB:.3f} GiB on rank {result['worst_rank']}, "
              f"{result['trigger']['op']}, host budget {result['host_budget_used_bytes']/GIB:.3f} GiB")
    print("Complete:", report["complete"], "evaluated:", report["evaluated"], "pruned:", report["pruned"])
    return 0 if report["best"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=EXAMPLES / "qwen3_32b_config.json")
    parser.add_argument("--cards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence", type=int)
    parser.add_argument("--global-batch", type=int)
    parser.add_argument("--allow-offload", action="store_true")
    parser.add_argument("--capacity-gib", type=float)
    parser.add_argument("--host-capacity-gib", type=float)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--auto", action="store_true", help="Use the general graph-driven search space")
    parser.add_argument("--capabilities", type=Path, help="JSON allowlists for frameworks and training options")
    add_prediction_inputs(parser)
    try:
        sys.exit(run(parser.parse_args()))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
