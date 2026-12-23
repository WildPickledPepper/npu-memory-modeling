"""Build a prospective, paired validation set. No measurement inputs."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT / "skills/npu-memory-search/scripts"
EXAMPLES = ROOT / "skills/npu-memory-modeling/examples"
sys.path[:0] = [str(ROOT / "src"), str(SCRIPTS)]
from mempred import TrainingPlan, predict, prepare_candidate, prepare_prediction_context
from search_qwen3 import build_graph
from train_qwen3 import validate


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")


def trials():
    # Each pair differs only in CE tiling. A01 is the all-layer baseline.
    for i, layers in enumerate((64, 60, 56, 48)):
        for j, tile in enumerate((0, 128)):
            yield f"A{2*i+j+1:02}", layers, tile, 8, True, False
    yield "B01", 64, 0, 4, True, False
    yield "B02", 64, 0, 8, False, False
    yield "C01", 64, 0, 8, True, True
    yield "C02", 64, 128, 8, True, True


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    jobs = out / "jobs"
    jobs.mkdir()
    cfg = EXAMPLES / "qwen3_32b_config.json"
    files = [*sorted((ROOT / "src/mempred").rglob("*.py")), cfg, EXAMPLES / "qwen25_0.5b_graph.json",
             SCRIPTS / "search_qwen3.py", HERE / "forecast.py"]
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    config = json.loads(cfg.read_bytes())
    graph = build_graph(config, 2048)
    base = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=8, fsdp_size=8,
                        fsdp_mesh_ndim=1, num_steps=3)
    fixed = dict(world_size=8, seq_len=2048, global_batch=8, compute_dtype="bf16", trainable_scope="full",
                 optimizer="adamw_fused", micro_batch=1, grad_accum_steps=1, framework="pytorch")
    ctx = prepare_prediction_context(graph, base, training_requirements=fixed)
    # The trainer constructs a 2D mesh for the hybrid run. Pin that layout
    # before prediction instead of relying on the strategy-only fallback.
    hybrid = prepare_prediction_context(graph, replace(base, sharding_strategy="hsdp", fsdp_size=4,
                                                      fsdp_mesh_ndim=2), training_requirements=fixed)
    report = dict(status="forecast_only", metric="logical_device_allocated_bytes", base_plan=base.to_dict(),
                  requirements=fixed, context_sha256=ctx.fingerprint(), steps=3, lr=1e-5,
                  versions={"torch": "2.10", "transformers": "4.57.1", "torch_npu": "record on host",
                            "CANN": "record on host", "NPU": "record on host"},
                  sources=sources, cases=[])
    for name, layers, tile, shard, reshard, offload in trials():
        choice = dict(framework="pytorch", sharding_strategy="fsdp2" if shard == 8 else "hsdp",
                      fsdp_size=shard, micro_batch=1, checkpoint=layers, loss_tile_tokens=tile,
                      reshard_after_forward=reshard, cpu_offload_params=offload)
        active = ctx if shard == 8 else hybrid
        point = prepare_candidate(active, choice)
        summary = predict(point)
        if summary["status"] != "estimated" or len(summary["rank_peaks"]) != 8:
            raise RuntimeError(summary.get("unresolved"))
        plan = point.plan
        ck = summary["resolved_config"]["checkpoint"]
        assert ck == [f"layer.{i}" for i in range(layers)]
        assert plan.fsdp_mesh_ndim == (1 if shard == 8 else 2)
        job = dict(model_config=config, cards=8, global_batch=8, sequence=2048, fsdp_size=plan.fsdp_size,
                   micro_batch=1, grad_accum_steps=plan.grad_accum_steps, checkpoint_layers=list(range(layers)),
                   reshard_after_forward=plan.reshard_after_forward, cpu_offload_params=plan.cpu_offload_params,
                   loss_tile_tokens=tile)
        validate(job, config, 8, 3 * 8 * 2049, 3)
        path = jobs / f"{name}.json"
        write(path, job)
        host = sum(summary["rank_cpu_bytes"])
        if offload:
            host += sum(summary["rank_gradient_capacity_bytes"])
        case = dict(id=name, choice=choice, job_sha256=digest(path), host_budget_bytes=host,
                    context_sha256=active.fingerprint(), fsdp_mesh_ndim=plan.fsdp_mesh_ndim,
                    rank_first_bytes=[r["cold_bytes"] for r in summary["ranks"]],
                    rank_last_bytes=[r["steady_bytes"] for r in summary["ranks"]],
                    **{k: summary[k] for k in ("rank_peaks", "rank_lower_bounds", "peak_bytes", "worst_rank",
                                              "peak_attribution", "assumptions", "unresolved")})
        report["cases"].append(case)
        print(name, "max GiB", round(case["peak_bytes"] / 2**30, 3),
              "peak", case["peak_attribution"]["op"], flush=True)
    if any(digest(ROOT / p) != h for p, h in sources.items()):
        raise RuntimeError("Prediction inputs changed during generation. Use a stable snapshot.")
    report["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["ranking"] = sorted((c["id"] for c in report["cases"]),
                               key={c["id"]: c["peak_bytes"] for c in report["cases"]}.get)
    write(out / "forecast.json", report)
    write(out / "seal.json", {"forecast_sha256": digest(out / "forecast.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory. Existing results are never replaced.")
    generate(parser.parse_args().out)
