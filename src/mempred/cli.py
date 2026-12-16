"""CLI entrypoint for mempred (`python -m mempred ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import TrainingPlan
from .engine import run_prediction
from .model_parser import inspect_modeling_source, load_model_spec
from .report import write_prediction_bundle
from .safetensors_check import verify_model_spec_against_safetensors
from .schema import GIB
from .snapshot_replay import replay_snapshot
from .static_model import compute_static_ledger


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mempred", description="Offline GPU/NPU peak memory predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inspect = sub.add_parser("inspect-model", help="Inspect HF config.json + optional modeling_*.py AST")
    p_inspect.add_argument("--model-config", type=Path, required=True)
    p_inspect.add_argument("--model-source", type=Path, default=None)
    p_inspect.add_argument("--weights-dir", type=Path, default=None)

    p_static = sub.add_parser("static", help="Compute static resident memory ledger Y1..Y7")
    p_static.add_argument("--model-config", type=Path, required=True)
    p_static.add_argument("--model-source", type=Path, default=None)
    p_static.add_argument("--plan", type=Path, required=True)

    p_pred = sub.add_parser("predict", help="Run full static + graph/off-graph peak prediction")
    p_pred.add_argument("--model-config", type=Path, required=True)
    p_pred.add_argument("--model-source", type=Path, default=None)
    p_pred.add_argument("--weights-dir", type=Path, default=None)
    p_pred.add_argument("--plan", type=Path, required=True)
    p_pred.add_argument("--out", type=Path, required=True)

    p_replay = sub.add_parser("replay-snapshot", help="Safely replay an Ascend/PyTorch allocator snapshot pickle")
    p_replay.add_argument("path", type=Path)
    p_replay.add_argument("--device", type=int, default=None)
    p_replay.add_argument("--release", choices=["free_requested", "free_completed"], default=None)

    p_bench = sub.add_parser("benchmark", help="Run Qwen4 7-scenario Ascend 910B2 benchmark")
    p_bench.add_argument("--out", type=Path, default=Path("outputs/qwen4-benchmark"))

    p_held = sub.add_parser("benchmark-heldout", help="Run 12-case dense Ascend 910B2 held-out benchmark")
    p_held.add_argument("--out", type=Path, default=Path("outputs/heldout-dense-benchmark"))

    args = parser.parse_args(argv)

    if args.cmd == "replay-snapshot":
        info = replay_snapshot(args.path, device_index=args.device, release_event=args.release)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "benchmark":
        root = Path(__file__).resolve().parents[2]
        bench_dir = root / "benchmarks"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        from run_qwen4_benchmark import run_benchmark
        summary = run_benchmark(args.out)
        print(
            f"Qwen4 Benchmark: {summary['location_matches']}/{summary['measured_count']} peak locations matched | "
            f"MAPE={summary['mape_pct']:.2f}% | MaxAbsErr={summary['max_abs_error_pct']:.2f}%"
        )
        return 0

    if args.cmd == "benchmark-heldout":
        root = Path(__file__).resolve().parents[2]
        bench_dir = root / "benchmarks"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        from run_heldout_dense_benchmark import run_heldout_benchmark
        summary = run_heldout_benchmark(args.out)
        s = summary["stats"]["all"]
        off = summary["stats"]["offload"]
        print(
            f"Held-out Dense Benchmark: {summary['exact_param_models']}/{summary['total_models']} param models exact | "
            f"All MAPE={s['mape_pct']:.2f}% | Offload MAPE={off['mape_pct']:.2f}% | "
            f"TriggerHits={s['trigger_hits']}/{s['cases']} | CounterPhaseHits={s['phase_hits']}/{s['cases']}"
        )
        return 0

    if args.cmd == "inspect-model":
        spec = load_model_spec(args.model_config, args.model_source)
        payload = {"model_summary": spec.summary()}
        if args.model_source:
            insp = inspect_modeling_source(args.model_source)
            payload["source_inspection"] = {
                "overrides": insp.config_overrides,
                "module_classes": list(insp.module_classes[:30]),
                "detected_features": list(insp.detected_features),
            }
        if args.weights_dir:
            payload["safetensors_check"] = verify_model_spec_against_safetensors(spec, args.weights_dir)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    spec = load_model_spec(args.model_config, args.model_source)
    plan = TrainingPlan.from_json(args.plan)

    if args.cmd == "static":
        ledger = compute_static_ledger(spec, plan)
        print(json.dumps(ledger.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "predict":
        if args.weights_dir:
            chk = verify_model_spec_against_safetensors(spec, args.weights_dir)
            if not chk["ok"]:
                print(json.dumps({"error": "safetensors_mismatch", "safetensors_check": chk}, indent=2, ensure_ascii=False), file=sys.stderr)
                return 2
        result = run_prediction(spec, plan)
        paths = write_prediction_bundle(result, args.out)
        pk = result.steady_peak
        print(f"Model:        {spec.name} ({spec.architecture_family}, layers={spec.num_layers})")
        print(f"Static Base:  {result.static_ledger.resident_steady_bytes / GIB:.4f} GiB")
        print(f"Steady Peak:  {pk['peak_bytes'] / GIB:.4f} GiB @ event {pk['event_id']} ({pk['op']}, {pk['phase']})")
        print(f"Cold Peak:    {result.cold_peak['peak_bytes'] / GIB:.4f} GiB @ {result.cold_peak['op']}")
        print(f"Artifacts:    {paths}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
