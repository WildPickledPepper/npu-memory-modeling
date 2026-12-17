"""CLI entrypoint for mempred (`python -m mempred ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ast_graph import graph_from_source
from .config import TrainingPlan
from .engine import run_prediction
from .facts import apply_facts, extract_facts, pending_questions, verify_facts
from .framework_spec import FrameworkSpec, inspect_framework
from .ir import ModelGraphSpec
from .report import write_prediction_bundle
from .runtime_spec import RuntimeSpec
from .safetensors_check import extract_manifest_from_safetensors, verify_manifest_against_safetensors
from .schema import GIB, ModelManifest
from .snapshot_replay import replay_snapshot
from .source_inspect import inspect_modeling_source, inspect_training_script
from .source_lookup import SIDES, fetch_source
from .static_model import compute_static_ledger
from .uncertainty import analyze_uncertainty


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _load_plan_with_runtime_spec(plan_path: Path, runtime_spec_path: Path | None, facts=None) -> TrainingPlan:
    raw = _read(plan_path)
    if facts is not None:
        raw = apply_facts(raw, facts)
    plan = TrainingPlan.from_dict(raw)
    if runtime_spec_path is None:
        return plan
    overlay = RuntimeSpec.from_dict(json.loads(Path(runtime_spec_path).read_text(encoding="utf-8")))
    merged = plan.runtime_spec.merge_overlay(overlay) if plan.runtime_spec is not None else overlay
    raw["runtime_spec"] = merged.to_dict()
    return TrainingPlan.from_dict(raw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mempred", description="Model-agnostic source-driven GPU/NPU memory predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-source", help="Extract AST facts from modeling_*.py and/or train script")
    p_ins.add_argument("--model-source", type=Path, default=None)
    p_ins.add_argument("--train-script", type=Path, default=None)

    p_fetch = sub.add_parser("fetch-source", help="Retrieve one public, versioned Python source and record the attempt")
    p_fetch.add_argument("--side", choices=SIDES, required=True)
    p_fetch.add_argument("--url", required=True)
    p_fetch.add_argument("--out", type=Path, required=True, help="New evidence subdirectory")

    p_facts = sub.add_parser("extract-facts", help="Extract locked plan fields and unresolved source questions")
    p_facts.add_argument("--config", help="Resolved trainer JSON relative to evidence root")
    p_facts.add_argument("--trainer", help="Python trainer relative to evidence root")
    p_facts.add_argument("--entry", help="Top-level trainer function to inspect")
    p_facts.add_argument("--zero-grad-owner", help="Verified defining class of the trainer's zero_grad method")
    p_facts.add_argument("--source", action="append", default=[], help="Framework source relative to evidence root")
    p_facts.add_argument("--evidence-root", type=Path, default=Path.cwd())
    p_facts.add_argument("--out", type=Path, required=True)
    p_graph = sub.add_parser("extract-graph", help="Lower supported straight-line torch.nn models without import")
    p_graph.add_argument("--model-source", type=Path, required=True)
    p_graph.add_argument("--signature", type=Path, required=True)
    p_graph.add_argument("--out", type=Path, required=True)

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
    p_pred.add_argument("--require-evidence", action="store_true", default=None,
                        help="Require critical field facts and a reviewed program (default)")
    p_pred.add_argument("--source-lookup", type=Path, help="Per-side lookup record for an explicit estimate")
    p_ins_fw = sub.add_parser("inspect-framework", help="Index trainer files and create an unresolved FrameworkSpec")
    p_ins_fw.add_argument("--source", action="append", default=[], help="Relative to --evidence-root; repeat as needed")
    p_ins_fw.add_argument("--out", type=Path, required=True)
    p_check = sub.add_parser("check-framework", help="Verify framework evidence and program syntax")
    p_bind = sub.add_parser("bind-review", help="Record review of a specific set of claims and ordered events")
    p_bind.add_argument("--confirm-reviewed", action="store_true", required=True)
    p_bind.add_argument("--out", type=Path, required=True)
    p_sens = sub.add_parser("sensitivity", help="Compare hypothetical plan and event changes without sealing")
    p_sens.add_argument("--model-graph", type=Path, required=True)
    p_sens.add_argument("--alternatives", type=Path, help="JSON scenarios; otherwise scan unlocked precision and gather options")
    p_sens.add_argument("--out", type=Path, required=True)
    for command in (p_ins_fw, p_check, p_bind, p_sens):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--runtime-spec", type=Path)
    for command in (p_pred, p_check, p_ins_fw, p_bind, p_static, p_sens):
        command.add_argument("--evidence-root", type=Path)
        command.add_argument("--facts", type=Path)
    for command in (p_pred, p_check, p_bind, p_sens):
        command.add_argument("--framework-spec", type=Path, required=command in (p_check, p_bind))
    for command in (p_pred, p_check):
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

    if args.cmd == "fetch-source":
        try:
            record = fetch_source(args.side, args.url, args.out)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(record, indent=2))
        return 1 if "error" in record else 0

    if args.cmd in ("extract-facts", "extract-graph", "inspect-framework", "check-framework",
                    "bind-review", "predict", "static", "sensitivity"):
        try:
            if args.cmd == "extract-graph":
                graph = graph_from_source(args.model_source, _read(args.signature))
                _write_new(args.out, graph.to_dict())
                return 0
            if args.cmd == "extract-facts":
                if not (args.source or args.config or args.trainer) or (args.entry and not args.trainer):
                    parser.error("Provide --config, --source or --trainer; --entry requires --trainer")
                report = extract_facts(args.evidence_root, config=args.config, trainer=args.trainer,
                                       entry=args.entry, sources=args.source, zero_grad_owner=args.zero_grad_owner)
                _write_new(args.out, report)
                print(json.dumps({"locked": report["locked"], "review": report["review"]}, indent=2))
                return 0
            root = args.evidence_root or (args.facts.parent if args.facts else Path.cwd())
            facts = verify_facts(_read(args.facts), root) if args.facts else None
            plan = _load_plan_with_runtime_spec(args.plan, args.runtime_spec, facts)
            if args.cmd == "inspect-framework":
                template = inspect_framework(plan, root, args.source)
                _write_new(args.out, template)
                return 0
            spec = (FrameworkSpec.from_json(args.framework_spec, args.evidence_root)
                    if getattr(args, "framework_spec", None) else None)
            if args.cmd == "bind-review":
                _write_new(args.out, spec.bind_review(plan).data)
                return 0
            if args.cmd == "sensitivity":
                analysis = analyze_uncertainty(ModelGraphSpec.from_json(args.model_graph), plan,
                                               _read(args.alternatives) if args.alternatives else None, framework_spec=spec,
                                               facts=facts, evidence_root=root)
                _write_new(args.out, analysis)
                return 0
            if args.cmd == "check-framework":
                audit = spec.audit(plan, allow_assumptions=args.allow_assumptions)
                pending = pending_questions(facts, audit) if facts else []
                if pending and not args.allow_assumptions:
                    parser.error("Unresolved facts: " + "; ".join(pending))
                if pending:
                    audit["mode"] = "scenario"
                    audit["assumptions"].extend(pending)
                print(json.dumps(audit, indent=2))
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
        if facts is not None:
            payload["facts"] = facts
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
            result = run_prediction(graph_spec, plan, framework_spec=spec, allow_assumptions=args.allow_assumptions,
                                    facts=facts, evidence_root=root, require_evidence=args.require_evidence,
                                    source_lookup=_read(args.source_lookup) if args.source_lookup else None)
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
