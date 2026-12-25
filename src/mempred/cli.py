"""CLI entrypoint for mempred (`python -m mempred ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ast_graph import symbolic_graph_from_source
from .config import TrainingPlan
from .prediction import predict_rank
from .facts import apply_facts, extract_facts, verify_facts
from .review import review_framework
from .frameworks.baselines import STRATEGIES, describe_baselines
from .hardware import (add_hardware_options, bind_hardware, hardware_capabilities, hardware_options,
                       hardware_report, probe_device, resolve_backend)
from .framework_spec import FrameworkSpec, inspect_framework, _file
from .source_integrity import source_window
from .ir import ModelGraphSpec
from .report import write_prediction_bundle
from .runtime_spec import RuntimeSpec
from .safetensors_check import extract_manifest_from_safetensors, verify_manifest_against_safetensors
from .schema import GIB, ModelManifest
from .search import search_configurations
from .search_inputs import add_prediction_inputs, export_solutions, prediction_inputs, resolve_workload
from .snapshot_replay import replay_snapshot
from .source_inspect import inspect_modeling_source, inspect_training_script
from .source_lookup import SIDES, fetch_source
from .static_model import compute_static_ledger
from .uncertainty import analyze_uncertainty, check_release_sensitivity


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


def _model_config_args(command):
    command.add_argument("--model-config", type=Path, help="Original model config.json, distinct from trainer --config")
    command.add_argument("--config-source", type=Path, help="Imported configuration module outside the model directory")
    command.add_argument("--config-section", help="Explicit nested model configuration, e.g. text_config")


def _decoder_args(command):
    command.add_argument("--base-model-config", type=Path, help="Base JSON before decoder overrides")
    command.add_argument("--module-source", type=Path, action="append", default=[],
                         help="Local Python dependency or decoder factory source (repeatable)")
    command.add_argument("--train-script", type=Path, help="Source for decoder construction and head selection")


def _source_args(args):
    return dict(model_config=args.model_config, config_section=args.config_section, config_source=args.config_source,
                base_model_config=args.base_model_config, trainer=args.train_script, module_sources=args.module_source)


def _model_input(command):
    _model_config_args(command)
    _decoder_args(command)
    command.add_argument("--require-graph-review", action="store_true",
                         help="Require an agent-reviewed base graph with matching evidence")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-graph", type=Path, help="Global model IR, with symbolic B for batch search")
    source.add_argument("--model-source", type=Path, help="Supported torch.nn source, read without importing")
    command.add_argument("--signature", type=Path, help="Input signature and explicit training loss for --model-source")


def _model_graph(args):
    if args.model_graph:
        if args.signature or args.train_script or args.module_source or args.base_model_config:
            raise ValueError("--signature requires --model-source")
        graph = _read(args.model_graph)
        if args.require_graph_review and "agent_review" not in graph:
            raise ValueError("Run review-graph and supply its bound output")
        return graph
    return _training_source_context(args).graph


def _training_source_context(args):
    from .prediction import prepare_prediction_context
    if not args.signature:
        raise ValueError("--model-source requires --signature with a loss")
    return prepare_prediction_context(
        model_source=args.model_source, signature=_source_signature(args), **_source_args(args))


def _source_signature(args):
    from .decoder_source import bind_signature
    signature = _read(args.signature)
    if not getattr(args, "facts", None):
        return signature
    root = (args.evidence_root or args.facts.parent).resolve()
    return bind_signature(signature, verify_facts(_read(args.facts), root), root)


def main(argv=None, *, include_benchmarks=True) -> int:
    parser = argparse.ArgumentParser(prog="mempred", description="Model-agnostic source-driven GPU/NPU memory predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    batch = sub.add_parser("review-batch", help="Prepare, review and seal a resumable set of workloads")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--evidence-root", type=Path, required=True)
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--responses", type=Path, help="Answers and revisions for the latest queue")
    batch.add_argument("--seal", action="store_true", help="Seal cases with completed, unblocked reviews")
    batch.add_argument("--diagnostic", action="store_true", help="Export blocked cases as diagnostic only")
    p_ins = sub.add_parser("inspect-source", help="Extract AST facts from modeling_*.py and/or train script")
    _model_config_args(p_ins)
    p_ins.add_argument("--model-source", type=Path, default=None)
    p_ins.add_argument("--module-source", type=Path, action="append", default=[],
                       help="Additional module source for split factory definitions (repeatable)")
    p_ins.add_argument("--base-model-config", type=Path,
                       help="Full original JSON when --model-config supplies overrides")
    p_ins.add_argument("--weight-dtype", help="Parameter construction dtype, overriding the model JSON")
    p_ins.add_argument("--train-script", type=Path, default=None)
    p_ins.add_argument("--out", type=Path, default=None, help="Write UTF-8 JSON report to path instead of stdout")

    p_fetch = sub.add_parser("fetch-source", help="Retrieve one public, versioned Python source and record the attempt")
    p_fetch.add_argument("--side", choices=SIDES, required=True)
    p_fetch.add_argument("--url", required=True)
    p_fetch.add_argument("--out", type=Path, required=True, help="New evidence subdirectory")

    p_facts = sub.add_parser("extract-facts", help="Extract locked plan fields and unresolved source questions")
    p_facts.add_argument("--config", help="Resolved trainer JSON relative to evidence root")
    p_facts.add_argument("--input-manifest", help="Original relative-path to SHA-256 JSON under evidence root")
    p_facts.add_argument("--trainer", help="Python trainer relative to evidence root")
    p_facts.add_argument("--entry", help="Top-level trainer function to inspect")
    p_facts.add_argument("--zero-grad-owner", help="Verified defining class of the trainer's zero_grad method")
    p_facts.add_argument("--source", action="append", default=[], help="Framework source relative to evidence root")
    p_facts.add_argument("--evidence-root", type=Path, default=Path.cwd())
    p_facts.add_argument("--out", type=Path, required=True)
    p_graph = sub.add_parser("extract-graph", help="Lower supported modules and text decoders without import")
    _model_config_args(p_graph)
    _decoder_args(p_graph)
    p_graph.add_argument("--model-source", type=Path, required=True)
    p_graph.add_argument("--signature", type=Path, required=True)
    p_graph.add_argument("--out", type=Path, required=True)
    p_graph.add_argument("--training", action="store_true", help="Include the signature's external loss")
    patch = sub.add_parser("patch-graph", help="Apply scoped JSON edits to an unbound symbolic graph")
    patch.add_argument("--model-graph", type=Path, required=True)
    patch.add_argument("--patch", type=Path, required=True)
    patch.add_argument("--out", type=Path, required=True)
    p_review = sub.add_parser("review-graph", help="Prepare or bind a source review of the actual symbolic graph")
    p_review.add_argument("--model-graph", type=Path, required=True)
    p_review.add_argument("--draft", type=Path, help="Original graph before agent edits")
    p_review.add_argument("--draft-plan", type=Path, help="Original training plan before agent edits")
    p_review.add_argument("--decisions", type=Path, help="Completed worksheet. Omit to generate a new worksheet.")
    p_review.add_argument("--reuse-review", type=Path, help="Previous bound graph for incremental review")
    p_review.add_argument("--options", type=Path, help="Review the applied options of an already bound graph")
    p_review.add_argument("--rank", type=int, help="Review this candidate rank without changing the bound base plan")
    p_review.add_argument("--global-batch", type=int)
    p_review.add_argument("--framework-spec", type=Path)
    p_review.add_argument("--plan", type=Path, required=True)
    p_review.add_argument("--runtime-spec", type=Path)
    p_review.add_argument("--facts", type=Path, required=True)
    p_review.add_argument("--evidence-root", type=Path, required=True)
    p_review.add_argument("--out", type=Path, required=True)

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
    p_static.add_argument("--out", type=Path, default=None, help="Write UTF-8 JSON ledger to path instead of stdout")

    search = sub.add_parser("search", help="Rank training configurations by worst per-card allocated peak")
    _model_input(search)
    search.add_argument("--plan", type=Path, help="Base training plan (default: BF16 PyTorch 2.10 FSDP2)")
    search.add_argument("--cards", type=int, help="Card count, required unless supplied by --plan")
    search.add_argument("--global-batch", type=int, help="Fixed examples per optimizer step")
    spaces = search.add_mutually_exclusive_group()
    spaces.add_argument("--space", type=Path, help="JSON mapping of tunable axes to allowed values")
    spaces.add_argument("--auto", action="store_true", help="Explore compatible graph and topology alternatives")
    search.add_argument("--allow-offload", action="store_true", help="Include CPU offload in automatic search")
    search.add_argument("--capacity-gib", type=float, help="Per-card logical allocated budget in GiB")
    search.add_argument("--host-capacity-gib", type=float, help="Combined host budget for all ranks in GiB")
    search.add_argument("--capabilities", type=Path, help="JSON allowlists of supported axis values")
    search.add_argument("--no-prune", action="store_true", help="Simulate all legal candidates for comparison")
    search.add_argument("--export-dir", type=Path, help="New directory for reusable recommendation inputs")
    search.add_argument("--review-dir", type=Path, help="Prepare or continue a rank-by-rank review-batch before ranking")
    search.add_argument("--review-responses", type=Path, help="Answers for the latest search review queue")
    add_prediction_inputs(search)
    search.add_argument("--budget", type=int, help="Stop after this many successful candidate evaluations")
    search.add_argument("--resume-from", type=Path, help="Reuse a matching search report, with cumulative budget")
    search.add_argument("--stop-on-unresolved", action="store_true", help="Save and pause at the first missing rule")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--out", type=Path, required=True, help="New JSON report, including the winning graph and plan")

    p_pred = sub.add_parser("predict", help="Run full static + graph/off-graph peak prediction")
    _model_input(p_pred)
    modes = p_pred.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Diagnostic only: omit alternative simulations")
    modes.add_argument("--peak-only", action="store_true", help="Seal primary simulation without sensitivity trials")
    modes.add_argument("--all-ranks", action="store_true",
                       help="Write an unsealed all-rank diagnostic summary to OUT/ranks.json")
    p_pred.add_argument("--options", type=Path, help="One configuration (a search history choice)")
    p_pred.add_argument("--global-batch", type=int, help="Fixed examples per update when applying options")
    p_pred.add_argument("--plan", type=Path, required=True)
    p_pred.add_argument("--out", type=Path, required=True)
    p_pred.add_argument("--weights-dir", type=Path, default=None)
    p_pred.add_argument("--runtime-spec", type=Path, default=None)
    p_pred.add_argument("--source-lookup", type=Path, help="Per-side implementation lookup records")
    p_pred.add_argument("--config")
    p_pred.add_argument("--trainer")
    p_pred.add_argument("--entry")
    p_pred.add_argument("--zero-grad-owner", help="Defining class for the trainer's zero_grad method")
    p_pred.add_argument("--source", action="append", default=[])
    p_pred.add_argument("--input-manifest")
    for command in (p_facts, p_pred):
        command.add_argument("--case-index", help="Original JSON case list under evidence root")
        command.add_argument("--case-id")
        command.add_argument("--env-profiles", help="Environment profile mapping under evidence root")
    window = sub.add_parser("source-window", help="Recover unseen lines from a verified original Python file")
    window.add_argument("--facts", type=Path, required=True)
    window.add_argument("--evidence-root", type=Path, required=True)
    window.add_argument("--source", required=True)
    window.add_argument("--lines", nargs=2, type=int, required=True)
    window.add_argument("--seen", nargs=2, type=int, action="append", default=[])
    window.add_argument("--excerpt", type=Path, help="Numbered terminal output, including any truncation markers")
    window.add_argument("--out", type=Path, required=True)
    p_base = sub.add_parser("framework-baselines", help="Show reusable placement presets and source checks")
    p_hw = sub.add_parser("hardware-capabilities", help="Inspect device rules and evidence")
    query = sub.add_parser("query-matmul-workspace", help="Query ACLNN workspace on a matching Ascend host")
    query.add_argument("--summary", type=Path, required=True)
    selection = query.add_mutually_exclusive_group(required=True)
    selection.add_argument("--node", help="One bias-free linear backward site")
    selection.add_argument("--all-linear", action="store_true",
                           help="Batch eligible ND linear calls into a reusable --hardware-profile")
    query.add_argument("--device", type=int, required=True)
    query.add_argument("--math-type", type=int, required=True)
    query.add_argument("--query-tool", type=Path, required=True, help="Locally compiled trusted metadata probe")
    query.add_argument("--out", type=Path, required=True)
    p_hw.add_argument("--hardware", help="Device family or model, e.g. A3 or 910B2")
    probe = sub.add_parser("probe-hardware", help="Read one logical Ascend device's model and HBM capacity")
    probe.add_argument("--device", type=int, default=0)
    probe.add_argument("--cann", help="Explicit installed CANN release")
    probe.add_argument("--out", type=Path, required=True)
    p_base.add_argument("--framework", choices=tuple(STRATEGIES))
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
    p_sens.add_argument("--check-releases", action="store_true",
                        help="Review storage release timing for both preset schedules and explicit event programs")
    p_sens.add_argument("--warn-threshold-pct", type=float, default=5.0,
                        help="Peak delta percentage threshold for high_risk release warnings (default: 5.0)")
    p_sens.add_argument("--out", type=Path, required=True)
    for command in (p_ins_fw, p_check, p_bind, p_sens):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--runtime-spec", type=Path)
    for command in (p_pred, p_check, p_ins_fw, p_bind, p_static, p_sens, p_graph):
        command.add_argument("--evidence-root", type=Path)
        command.add_argument("--facts", type=Path)
    for command in (p_pred, p_check, p_bind, p_sens):
        command.add_argument("--framework-spec", type=Path, required=command is p_bind)
    for command in (p_pred, p_static, p_sens, p_review):
        add_hardware_options(command)

    p_replay = sub.add_parser("replay-snapshot", help="Safely replay an Ascend/PyTorch allocator snapshot pickle")
    p_replay.add_argument("path", type=Path)
    p_replay.add_argument("--device", type=int, default=None)
    p_replay.add_argument("--release", choices=["free_requested", "free_completed"], default=None)

    if include_benchmarks:
        p_held = sub.add_parser("benchmark-heldout", help="Run 12-case dense Ascend 910B2 held-out benchmark")
        p_held.add_argument("--out", type=Path, default=Path("outputs/heldout-dense-benchmark"))

        p_pub = sub.add_parser("benchmark-public", help="Run public ResNet50 Ascend & 4L Transformer benchmarks")
        p_pub.add_argument("--out", type=Path, default=Path("outputs/public-benchmarks"))
        p_pub.add_argument("--cache-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "review-batch":
        from .review_batch import _read as read_batch, review_batch
        try:
            result = review_batch(read_batch(args.manifest), args.evidence_root, args.out,
                                  responses=read_batch(args.responses) if args.responses else None,
                                  seal=args.seal, diagnostic=args.diagnostic)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(dict(counts=result["counts"], questions=len(result["questions"]),
                              invalid=len(result["invalid"]), queue=str(args.out / "queue.json"))))
        return 1 if result["counts"].get("error") or result["invalid"] else 0
    if getattr(args, "require_graph_review", False) and not args.model_graph:
        parser.error("--require-graph-review requires the bound --model-graph")
    if getattr(args, "config_source", None) and not args.model_config:
        parser.error("--config-source requires --model-config")
    if getattr(args, "config_section", None) is not None and not args.model_config:
        parser.error("--config-section requires --model-config")
    if getattr(args, "model_config", None) and not args.model_source:
        parser.error("--model-config requires --model-source")

    if args.cmd == "query-matmul-workspace":
        from .matmul_workspace import query_profile, query_record, validate_cache
        from subprocess import TimeoutExpired
        try:
            summary = _read(args.summary)
            if args.all_linear:
                profile, skipped = query_profile(summary, args.query_tool, args.device, args.math_type)
                validate_cache(profile)
                _write_new(args.out, profile)
                print(f"{len(profile['aclnn_matmul']['queries'])} distinct ACLNN queries, "
                      f"{len(skipped)} skipped linear sites")
                for name, reason in skipped:
                    print(f"{name}: {reason}", file=sys.stderr)
            else:
                _write_new(args.out, query_record(summary, args.node, args.query_tool,
                                                  args.device, args.math_type))
        except (KeyError, TypeError, OSError, ValueError, TimeoutExpired) as exc:
            parser.error(str(exc))
        return 0
    if args.cmd in ("hardware-capabilities", "probe-hardware"):
        try:
            if args.cmd == "hardware-capabilities":
                print(json.dumps(hardware_capabilities(args.hardware), indent=2))
            else:
                profile = probe_device(args.device, args.cann)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                _write_new(args.out, profile)
                print(json.dumps(profile, indent=2))
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    if args.cmd == "framework-baselines":
        print(json.dumps(describe_baselines([args.framework] if args.framework else None), indent=2))
        return 0

    if args.cmd == "search":
        try:
            if args.out.exists():
                parser.error(f"Output already exists: {args.out}")
            if args.export_dir and args.export_dir.exists():
                parser.error(f"Output already exists: {args.export_dir}")
            evidence = prediction_inputs(args)
            fixed = evidence["training_requirements"] or {}
            source_context = _training_source_context(args) if args.model_source else None
            if args.review_dir and source_context and not args.facts:
                root = evidence["evidence_root"].resolve()
                paths = [path.relative_to(root).as_posix() for path, _ in source_context.model_files]
                evidence["facts"] = extract_facts(root, config=args.config, trainer=args.trainer, entry=args.entry,
                                                   sources=list(dict.fromkeys([*args.source, *paths])))
            raw = source_context.graph if source_context else _model_graph(args)
            graph, plan, total, notes = resolve_workload(
                raw, _read(args.plan) if args.plan else None, args.cards or fixed.get("world_size"),
                args.global_batch if args.global_batch is not None else fixed.get("global_batch"),
                evidence["evidence_root"], args.config, args.trainer, args.entry, facts=evidence["facts"])
            if source_context:
                source_context.check()
            report = search_configurations(
                graph, plan, cards=args.cards, global_batch=total, allow_offload=args.allow_offload,
                source_context=source_context, review_dir=args.review_dir,
                review_responses=_read(args.review_responses) if args.review_responses else None,
                **evidence,
                space="auto" if args.auto else _read(args.space) if args.space else None,
                host_capacity_bytes=int(args.host_capacity_gib * GIB) if args.host_capacity_gib is not None else None,
                capabilities=_read(args.capabilities) if args.capabilities else None, prune=not args.no_prune,
                capacity_bytes=int(args.capacity_gib * GIB) if args.capacity_gib is not None else None,
                budget=args.budget, top_k=args.top_k, stop_on_unresolved=args.stop_on_unresolved,
                resume_from=_read(args.resume_from) if args.resume_from else None,
            )
            if source_context:
                source_context.check()
            report["assumptions"].extend(notes)
            if args.export_dir:
                export_solutions(report, args.export_dir)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            _write_new(args.out, report)
        except (OSError, SyntaxError, ValueError, OverflowError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(f"Evaluated {report['evaluated']}, rejected {report['rejected']}, pruned {report['pruned']}, unresolved {report['unresolved']}, remaining {report['remaining']}")
        print(f"Search report: {args.out} ({report['stop_reason']})")
        if args.review_dir and report["review_batch"]["cases"]:
            batch = report["review_batch"]
            print(f"Review: {batch['counts']}, questions={batch['questions']}, "
                  f"invalid={len(batch['invalid'])}, queue={args.review_dir / 'work/queue.json'}")
        if report["screening_only"]:
            print("Draft graph: preliminary screening only. Review the source graph before using results.")
        if report["review_required_ids"]:
            print(f"Excluded {report['review_required']} trials pending review. "
                  f"Inspect review_required_ids and history[].review_blockers.", file=sys.stderr)
        if report["capacity_bytes"] is not None:
            print(f"Allocated budget per device: {report['capacity_bytes']/GIB:.4f} GiB")
        if report["stop_reason"] == "unresolved_pause":
            pending = report["history"][report["unresolved_ids"][0]]
            print(f"Paused at #{pending['id']}: {pending['unresolved']}", file=sys.stderr)
            return 2
        best = report["best"]
        if best is None:
            if report["review_required"]:
                print("No eligible recommendation. Complete candidate review and rerun.", file=sys.stderr)
                return 2
            print("No feasible configuration among evaluated candidates.", file=sys.stderr)
            return 1
        for name, number in report["recommendations"].items():
            print(name, "unavailable" if number is None else
                  f"#{number} {report['history'][number]['peak_bytes'] / GIB:.5f} GiB")
        for framework, number in report["framework_best_ids"].items():
            label = f"{framework} {report['framework_versions'][framework]}"
            if number is None:
                print(label, "no feasible candidate evaluated")
            else:
                row = report["history"][number]
                print(label, row["sharding_strategy"], f"#{number} {row['peak_bytes'] / GIB:.5f} GiB")
        print(f"Best evaluated peak: {best['peak_bytes'] / GIB:.5f} GiB on ranks {best['worst_ranks']} "
              f"at {best['trigger']['op']}")
        print(f"Cards {report['cards']}, global batch {report['global_batch']}, microbatch {best['micro_batch']}, "
              f"accumulation {best['grad_accum_steps']}, framework {best['framework']} {best['framework_version']}, "
              f"strategy {best['sharding_strategy']}, "
              f"shard size {best['plan']['fsdp_size']}, "
              f"checkpointed blocks {sum(b['checkpoint'] for b in best['graph']['blocks'])}")
        print(f"Parameter CPU offload: {best['plan']['cpu_offload_params']}, "
              f"activation offload: {best['plan']['activation_offload']}")
        for note in report["assumptions"] + best["unknown_items"]:
            print(f"  - {note}")
        return 0

    if args.cmd == "fetch-source":
        try:
            record = fetch_source(args.side, args.url, args.out)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(record, indent=2))
        return 1 if "error" in record else 0

    if args.cmd in ("extract-facts", "extract-graph", "patch-graph", "review-graph", "inspect-framework", "check-framework", "source-window",
                    "bind-review", "predict", "static", "sensitivity"):
        try:
            if args.cmd == "patch-graph":
                from .graph_patch import patch_graph
                _write_new(args.out, patch_graph(_read(args.model_graph), _read(args.patch)))
                return 0
            if args.cmd == "extract-graph":
                graph = (_training_source_context(args).graph if args.training else
                         symbolic_graph_from_source(args.model_source, _source_signature(args), **_source_args(args)))
                _write_new(args.out, graph)
                return 0
            path = getattr(args, "facts", None)
            root = args.evidence_root or (path.parent if path else Path.cwd())
            facts = verify_facts(_read(path), root) if path else None
            if args.cmd == "source-window":
                if not args.source.endswith(".py") or args.source not in facts["files"]:
                    parser.error("Use an indexed Python source from --facts")
                recovered = source_window(_file(root, args.source), facts["files"][args.source],
                                          *args.lines, seen=args.seen,
                                          excerpt=args.excerpt.read_text(encoding="utf-8-sig") if args.excerpt else None)
                _write_new(args.out, recovered)
                print(f"Recovered {recovered['missing_count']} lines from {args.source}")
                return 0
            if args.cmd in ("predict", "extract-facts") and (
                    args.cmd == "extract-facts" or args.config or args.trainer or args.source or args.case_index
                    or args.input_manifest or args.entry or args.case_id or args.env_profiles or args.zero_grad_owner):
                if path:
                    parser.error("Use --facts or original source inputs, not both")
                if not (args.source or args.config or args.trainer or args.case_index):
                    parser.error("Provide --case-index, --config, --source or --trainer")
                facts = extract_facts(root, config=args.config, trainer=args.trainer,
                                      entry=args.entry, sources=args.source, zero_grad_owner=getattr(args, "zero_grad_owner", None),
                                      input_manifest=args.input_manifest, case_index=args.case_index,
                                      case_id=args.case_id, env_profiles=args.env_profiles)
                if args.cmd == "extract-facts":
                    _write_new(args.out, facts)
                    print(json.dumps({"locked": facts["locked"], "review": facts["review"]}, indent=2))
                    return 0
            plan = _load_plan_with_runtime_spec(args.plan, args.runtime_spec, facts)
            if hasattr(args, "hardware"):
                plan = bind_hardware(plan, hardware_options(args))
            if args.cmd == "review-graph":
                from .graph_review import review_candidate, review_graph
                from .prediction import prepare_candidate, prepare_prediction_context
                graph = _read(args.model_graph)
                if args.rank is not None and not args.options:
                    parser.error("--rank requires --options for candidate review")
                if args.reuse_review and args.decisions:
                    parser.error("Reuse previous decisions only while generating the worksheet")
                context = prepare_prediction_context(graph, plan, facts=facts, evidence_root=root,
                    global_batch=args.global_batch, framework_spec=(
                        FrameworkSpec.from_json(args.framework_spec, root) if args.framework_spec else None))
                if args.options:
                    if args.draft or args.draft_plan or args.reuse_review:
                        parser.error("Candidate review uses the bound base graph as its draft")
                    point = prepare_candidate(context, _read(args.options), rank=plan.rank if args.rank is None else args.rank)
                    output = review_candidate(point, decisions=_read(args.decisions) if args.decisions else None)
                    _write_new(args.out, output)
                    return 0
                output = review_graph(graph, context.plan, facts, root,
                                      draft=_read(args.draft) if args.draft else None,
                                      draft_plan=_load_plan_with_runtime_spec(args.draft_plan, None, facts)
                                      if args.draft_plan else None,
                                      previous=_read(args.reuse_review) if args.reuse_review else None,
                                      decisions=_read(args.decisions) if args.decisions else None)
                _write_new(args.out, output)
                return 0
            if args.cmd == "inspect-framework":
                template = inspect_framework(plan, root, list(dict.fromkeys([*(facts or {}).get("files", {}), *args.source])))
                _write_new(args.out, template)
                return 0
            spec = (FrameworkSpec.from_json(args.framework_spec, root if facts else args.evidence_root)
                    if getattr(args, "framework_spec", None) else None)
            if args.cmd == "bind-review":
                _write_new(args.out, spec.bind_review(plan).data)
                return 0
            if args.cmd == "sensitivity":
                graph_obj = ModelGraphSpec.from_json(args.model_graph)
                if args.check_releases:
                    analysis = check_release_sensitivity(
                        graph_obj,
                        plan,
                        spec,
                        facts=facts,
                        evidence_root=root,
                        warn_threshold_pct=args.warn_threshold_pct,
                    )
                    _write_new(args.out, analysis)
                    flagged = [c for c in analysis["checks"] if c.get("high_risk")]
                    print(json.dumps({"high_risk_count": analysis["high_risk_count"], "flagged": flagged[:5],
                                      "joint_high_risk_count": analysis["joint_high_risk_count"],
                                      "joint": analysis["joint_checks"][:5]}, indent=2))
                else:
                    analysis = analyze_uncertainty(graph_obj, plan,
                                                   _read(args.alternatives) if args.alternatives else None, framework_spec=spec,
                                                   facts=facts, evidence_root=root)
                    _write_new(args.out, analysis)
                return 0
            if args.cmd == "check-framework":
                audit = review_framework(plan, spec, facts or {}, root)
                print(json.dumps(audit, indent=2))
                return 0
        except (OSError, SyntaxError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))

    if args.cmd == "inspect-source":
        if (args.module_source or args.base_model_config or args.weight_dtype is not None) and not args.model_config:
            parser.error("Parameter inventory options require --model-config and --model-source")
        if args.model_source is None and args.train_script is None:
            parser.error("inspect-source requires at least one of --model-source or --train-script")
        if args.out and args.out.exists() and any(
                p and p.exists() and args.out.samefile(p)
                for p in (args.model_source, args.model_config, args.config_source, args.train_script,
                          args.base_model_config, *args.module_source)):
            parser.error("--out would overwrite a source input")
        payload = {}
        if args.model_source is not None:
            try:
                payload["model_source"] = inspect_modeling_source(
                    args.model_source, model_config=args.model_config, config_section=args.config_section,
                    config_source=args.config_source, trainer=args.train_script, module_sources=args.module_source,
                    base_model_config=args.base_model_config, weight_dtype=args.weight_dtype).to_dict()
            except (OSError, SyntaxError, ValueError) as exc:
                parser.error(str(exc))
        if args.train_script is not None:
            payload["training_script"] = inspect_training_script(args.train_script).to_dict()
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text, end="")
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
        from .execution_policy import resolve_execution
        from .source_placement import bind_nested_groups, flat_groups
        notes = []
        manifest = bind_nested_groups(manifest, plan, facts, notes)
        manifest, plan, _ = flat_groups(manifest, plan, facts, notes)
        plan = resolve_execution(plan, manifest, facts, root, notes)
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
        payload = {"summary": summary, "assumptions": notes,
                   "hardware": hardware_report(resolve_backend(plan, facts)), **raw_out}
        if facts is not None:
            payload["facts"] = facts
        if args.compact:
            payload.pop("group_bytes", None)
            payload.pop("entries", None)
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text, end="")
        return 0

    if args.cmd == "predict":
        try:
            from .prediction import prepare_prediction_context
            source = dict(model_source=args.model_source, signature=_source_signature(args),
                          **_source_args(args)) if args.model_source and args.signature else {}
            context = prepare_prediction_context(
                None if source else _model_graph(args), plan, **source, facts=facts, evidence_root=root,
                framework_spec=spec, global_batch=args.global_batch,
                source_lookup=_read(args.source_lookup) if args.source_lookup else None)
            raw_graph = context.graph
            graph_spec = ModelGraphSpec.from_dict(raw_graph)
        except (OSError, SyntaxError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        if args.weights_dir:
            chk = verify_manifest_against_safetensors(graph_spec.manifest, args.weights_dir)
            if not chk["ok"]:
                print(json.dumps({"error": "safetensors_mismatch", "safetensors_check": chk}, indent=2, ensure_ascii=False), file=sys.stderr)
                return 2
        try:
            if args.all_ranks:
                from .prediction import predict
                from .graph_review import review_blockers
                report = predict(context, _read(args.options) if args.options else None,
                                 include_ep_upper_bound=True)
                report["purpose"] = "diagnostic"
                pending = {}
                for row in report.get("ranks", []):
                    review = row["evidence"].get("graph_review", {})
                    reasons = review_blockers(review)
                    if reasons or review.get("status") == "draft":
                        pending[str(row["rank"])] = reasons or ["draft"]
                report["review_blockers"] = pending
                args.out.mkdir(parents=True, exist_ok=True)
                _write_new(args.out/"ranks.json", report)
                if report["status"] != "estimated":
                    print(report["unresolved"], file=sys.stderr)
                    return 1
                for row in report["ranks"]:
                    print(f"Rank {row['rank']} device {row['physical_device']} stage {row['stage']} "
                          f"peak {row['peak_bytes']/GIB:.5f} GiB at {row['trigger']['op']}")
                if "ep_routing" in report:
                    print(f"EP routing: {report['ep_routing']}")
                upper = report.get("ep_upper_bound")
                if upper and upper["status"] == "estimated":
                    print(f"Independent EP row upper bounds: modeled peak {upper['peak_bytes']/GIB:.5f} GiB "
                          f"on ranks {upper['worst_ranks']}. Excludes unmodeled allocations.")
                elif upper:
                    print(f"EP upper bound unresolved: {upper['unresolved']}", file=sys.stderr)
                print(f"Diagnostic only. Highest ranks {report['worst_ranks']}, "
                      f"spread {report['rank_spread_bytes']} bytes. Report {args.out/'ranks.json'}")
                if pending:
                    print(f"Pending review: {pending}", file=sys.stderr)
                return 1 if pending and args.require_graph_review else 0
            result = predict_rank(context, _read(args.options) if args.options else None, rank=plan.rank,
                                  quick=args.quick, sensitivity=not args.peak_only)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        audit = result.framework_profile["audit"]
        print(f"Framework:    {result.framework_profile['framework']}")
        if "allocated_headroom_bytes" in audit["hardware"]:
            print(f"Allocated headroom: {audit['hardware']['allocated_headroom_bytes']/GIB:.4f} GiB")
        for note in audit["assumptions"]:
            print(f"Assumption:   {note}")
        for row in audit["review_queue"][:5]:
            impact = "unknown" if row["delta_bytes"] is None else f"{row['delta_bytes']:+,} B"
            print(f"Review:       {row['name']} ({row.get('window', 'unresolved')}, delta={impact})")
        try:
            paths = write_prediction_bundle(result, args.out, diagnostic=args.quick)
        except ValueError as exc:
            parser.error(str(exc))
        pk = result.steady_peak
        print(f"Model:        {graph_spec.manifest.name} (framework={plan.framework_profile})")
        print(f"Static Base:  {result.static_ledger.resident_steady_bytes / GIB:.4f} GiB")
        print(f"Steady Peak:  {pk['peak_bytes'] / GIB:.4f} GiB @ event {pk['event_id']} ({pk['op']}, {pk['phase']})")
        print(f"Cold Peak:    {result.cold_peak['peak_bytes'] / GIB:.4f} GiB @ {result.cold_peak['op']}")
        audit_warnings = result.framework_profile.get("audit", {}).get("warnings", [])
        if audit_warnings:
            print(f"Warnings:     {len(audit_warnings)}")
            for w in audit_warnings[:5]:
                print(f"  - {w}")
        print(f"Artifacts:    {paths}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
