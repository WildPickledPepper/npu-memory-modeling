"""CLI entrypoint for mempred (`python -m mempred ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import TrainingPlan
from .engine import run_prediction
from .framework_spec import FrameworkSpec, inspect_framework
from .ir import ModelGraphSpec
from .report import write_prediction_bundle
from .runtime_spec import RuntimeSpec
from .safetensors_check import extract_manifest_from_safetensors, verify_manifest_against_safetensors
from .schema import GIB, ModelManifest
from .snapshot_replay import replay_snapshot
from .source_inspect import inspect_modeling_source, inspect_training_script
from .static_model import compute_static_ledger


def _load_plan_with_runtime_spec(plan_path: Path, runtime_spec_path: Path | None) -> TrainingPlan:
    plan = TrainingPlan.from_json(plan_path)
    if runtime_spec_path is None:
        return plan
    overlay = RuntimeSpec.from_dict(json.loads(Path(runtime_spec_path).read_text(encoding="utf-8")))
    merged = plan.runtime_spec.merge_overlay(overlay) if plan.runtime_spec is not None else overlay
    raw = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    raw["runtime_spec"] = merged.to_dict()
    return TrainingPlan.from_dict(raw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mempred", description="Model-agnostic source-driven GPU/NPU memory predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-source", help="Extract AST facts from modeling_*.py and/or train script")
    p_ins.add_argument("--model-source", type=Path, default=None)
    p_ins.add_argument("--train-script", type=Path, default=None)

    p_ext = sub.add_parser("extract-safetensors", help="Build a ModelManifest JSON from safetensors headers")
    p_ext.add_argument("--weights-dir", type=Path, required=True)
    p_ext.add_argument("--name", type=str, default=None)
    p_ext.add_argument("--out", type=Path, default=None)

    p_ver = sub.add_parser("verify-manifest", help="Verify ModelGraph/ModelManifest against safetensors headers")
    p_ver.add_argument("--model-graph", type=Path, required=True)
    p_ver.add_argument("--weights-dir", type=Path, required=True)

    p_static = sub.add_parser("static", help="Compute static resident memory ledger Y1..Y7")
    p_static.add_argument("--model-graph", type=Path, required=True)
    p_static.add_argument("--plan", type=Path, required=True)
    p_static.add_argument("--runtime-spec", type=Path, default=None)
    p_static.add_argument(
        "--compact",
        action="store_true",
        help="Omit per-group and per-entry breakdowns; keep the summary and Y1..Y7 totals",
    )

    p_pred = sub.add_parser("predict", help="Run full static + graph/off-graph peak prediction")
    p_pred.add_argument("--model-graph", type=Path, required=True)
    p_pred.add_argument("--plan", type=Path, required=True)
    p_pred.add_argument("--out", type=Path, required=True)
    p_pred.add_argument("--weights-dir", type=Path, default=None)
    p_pred.add_argument("--runtime-spec", type=Path, default=None)
    p_ins_fw = sub.add_parser("inspect-framework", help="Index trainer files and create an unresolved FrameworkSpec")
    p_ins_fw.add_argument("--source", action="append", default=[], help="Relative to --evidence-root; repeat as needed")
    p_ins_fw.add_argument("--out", type=Path, required=True)
    p_check = sub.add_parser("check-framework", help="Verify framework evidence and program syntax")
    for command in (p_ins_fw, p_check):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--runtime-spec", type=Path)
    for command in (p_pred, p_check, p_ins_fw):
        command.add_argument("--evidence-root", type=Path)
    for command in (p_pred, p_check):
        command.add_argument("--framework-spec", type=Path, required=command is p_check)
        command.add_argument("--allow-assumptions", action="store_true")

    p_replay = sub.add_parser("replay-snapshot", help="Safely replay an Ascend/PyTorch allocator snapshot pickle")
    p_replay.add_argument("path", type=Path)
    p_replay.add_argument("--device", type=int, default=None)
    p_replay.add_argument("--release", choices=["free_requested", "free_completed"], default=None)

    p_held = sub.add_parser("benchmark-heldout", help="Run 12-case dense Ascend 910B2 held-out benchmark")
    p_held.add_argument("--out", type=Path, default=Path("outputs/heldout-dense-benchmark"))

    p_pub = sub.add_parser("benchmark-public", help="Run public ResNet50 Ascend & 4L Transformer benchmarks")
    p_pub.add_argument("--out", type=Path, default=Path("outputs/public-benchmarks"))
    p_pub.add_argument("--cache-dir", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.cmd in ("inspect-framework", "check-framework", "predict"):
        try:
            plan = _load_plan_with_runtime_spec(args.plan, args.runtime_spec)
            if args.cmd == "inspect-framework":
                template = inspect_framework(plan, args.evidence_root or Path.cwd(), args.source)
                with args.out.open("x", encoding="utf-8", newline="\n") as f:
                    json.dump(template, f, ensure_ascii=False, indent=2)
                    f.write("\n")
                return 0
            spec = FrameworkSpec.from_json(args.framework_spec, args.evidence_root) if args.framework_spec else None
            if args.cmd == "check-framework":
                print(json.dumps(spec.audit(plan, allow_assumptions=args.allow_assumptions), indent=2))
                return 0
        except (OSError, SyntaxError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))

    if args.cmd == "inspect-source":
        if args.model_source is None and args.train_script is None:
            parser.error("inspect-source requires at least one of --model-source or --train-script")
        payload = {}
        if args.model_source is not None:
            payload["model_source"] = inspect_modeling_source(args.model_source).to_dict()
        if args.train_script is not None:
            payload["training_script"] = inspect_training_script(args.train_script).to_dict()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "extract-safetensors":
        manifest = extract_manifest_from_safetensors(args.weights_dir, name=args.name)
        text = json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text, end="")
        return 0

    if args.cmd == "verify-manifest":
        manifest = ModelManifest.from_json(args.model_graph)
        chk = verify_manifest_against_safetensors(manifest, args.weights_dir)
        print(json.dumps(chk, indent=2, ensure_ascii=False))
        return 0 if chk["ok"] else 2

    if args.cmd == "replay-snapshot":
        info = replay_snapshot(args.path, device_index=args.device, release_event=args.release)
        print(json.dumps(info, indent=2, ensure_ascii=False))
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

    if args.cmd == "benchmark-public":
        root = Path(__file__).resolve().parents[2]
        bench_dir = root / "benchmarks"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        from run_public_snapshots import run_public_benchmarks
        summary = run_public_benchmarks(args.cache_dir, args.out)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "static":
        manifest = ModelManifest.from_json(args.model_graph)
        plan = _load_plan_with_runtime_spec(args.plan, args.runtime_spec)
        ledger = compute_static_ledger(manifest, plan)
        msum = manifest.summary()
        raw_out = ledger.to_dict()
        summary = {
            "model": msum["name"],
            "device_parameter_elements": msum["device_parameter_elements"],
            "local_shard_elements": sum(g.get("shard_elements", 0) for g in ledger.group_bytes.values()),
            "trainable_elements": sum(g.get("trainable_compute_elements", 0) for g in ledger.group_bytes.values()),
            "resident_init_bytes": ledger.resident_init_bytes,
            "resident_init_gib": round(ledger.resident_init_bytes / GIB, 4),
            "resident_steady_bytes": ledger.resident_steady_bytes,
            "resident_steady_gib": round(ledger.resident_steady_bytes / GIB, 4),
            "cpu_resident_gib": round(ledger.cpu_resident_bytes / GIB, 4),
        }
        payload = {"summary": summary, **raw_out}
        if args.compact:
            payload.pop("group_bytes", None)
            payload.pop("entries", None)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "predict":
        graph_spec = ModelGraphSpec.from_json(args.model_graph)
        if args.weights_dir:
            chk = verify_manifest_against_safetensors(graph_spec.manifest, args.weights_dir)
            if not chk["ok"]:
                print(json.dumps({"error": "safetensors_mismatch", "safetensors_check": chk}, indent=2, ensure_ascii=False), file=sys.stderr)
                return 2
        try:
            result = run_prediction(graph_spec, plan, framework_spec=spec, allow_assumptions=args.allow_assumptions)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(f"Framework:    {result.framework_profile['audit']['mode']}")
        paths = write_prediction_bundle(result, args.out)
        pk = result.steady_peak
        print(f"Model:        {graph_spec.manifest.name} (blocks={len(graph_spec.blocks)}, framework={plan.framework_profile})")
        print(f"Static Base:  {result.static_ledger.resident_steady_bytes / GIB:.4f} GiB")
        print(f"Steady Peak:  {pk['peak_bytes'] / GIB:.4f} GiB @ event {pk['event_id']} ({pk['op']}, {pk['phase']})")
        print(f"Cold Peak:    {result.cold_peak['peak_bytes'] / GIB:.4f} GiB @ {result.cold_peak['op']}")
        print(f"Artifacts:    {paths}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
