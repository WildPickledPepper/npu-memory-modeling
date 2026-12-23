"""Turn an evaluated frontier into rank-scoped review jobs, never imported peak values."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .framework_spec import _digest
from .graph_review import verify_review
from .review_batch import _read, _save, review_batch


def _defaults(ctx):
    if not (ctx.facts or {}).get("files"):
        raise ValueError("Batch review requires indexed model sources. Supply --facts or --source.")
    if ctx.framework_spec or ctx.framework_factory or ctx.source_lookup:
        raise ValueError("Review custom programs and external lookups in their original prediction context")
    data = dict(plan={k: v for k, v in ctx.plan.to_dict().items() if k in ctx.plan.__dataclass_fields__},
                facts=ctx.facts, global_batch=ctx.global_batch)
    if ctx.framework_sources:
        data["framework_sources"] = ctx.framework_sources
    if ctx.source_recipe and "agent_review" not in ctx.graph:
        source = deepcopy(ctx.source_recipe)
        for key in ("model_source", "model_config", "config_source"):
            if key in source:
                source[key] = Path(source[key]).resolve().relative_to(ctx.evidence_root).as_posix()
        source["module_sources"] = [Path(p).resolve().relative_to(ctx.evidence_root).as_posix()
                                    for p in source["module_sources"]]
        data["source"] = source
    else:
        data["graph"] = ctx.graph
    return data


def review_frontier(ctx, report, directory, responses=None):
    """One immutable batch per set of trials. Recheck receipts before re-ranking."""
    directory = Path(directory)
    jobs, groups, skipped = [], {}, {}
    for index in report["review_required_ids"]:
        row = report["history"][index]
        for rank, blockers in row["review_blockers"].items():
            if set(blockers) - {"draft", "recheck_candidate"}:
                skipped[str(index)] = "Resolve the blocked base review before rechecking this candidate"
                continue
            job = dict(id=f"trial{index}_rank{rank}", candidate_rank=int(rank), options=row["choice"])
            jobs.append(job)
            groups.setdefault(index, []).append(job)
    info = dict(cases=len(jobs), skipped=skipped, approved_ids=[], counts={}, questions=0)
    if not jobs:
        if responses is not None:
            raise ValueError("No candidate review jobs for these responses")
        return {}, info
    manifest = dict(defaults=_defaults(ctx), cases=jobs)
    path = directory / "manifest.json"
    if path.exists():
        if _digest(_read(path)) != _digest(manifest):
            raise ValueError("Search review inputs changed. Use a new review directory.")
    else:
        if responses is not None or (directory.exists() and any(directory.iterdir())):
            raise ValueError("Start a search review in an empty directory before submitting responses")
        _save(path, manifest)
    work = directory / "work"
    queue = review_batch(manifest, ctx.evidence_root, work, responses=responses)
    info.update(counts=queue["counts"], questions=len(queue["questions"]), invalid=queue["invalid"],
                case_status={k: v["status"] for k, v in queue["cases"].items()},
                target_baselines={k: v["target_baseline"] for k, v in queue["cases"].items()
                                  if "target_baseline" in v},
                shared_checks_saved=queue["shared_checks_saved"], queue=queue["queue"],
                blockers={k: v["blockers"] for k, v in queue["cases"].items() if v.get("blockers")},
                errors={k: v["error"] for k, v in queue["cases"].items() if "error" in v})
    contexts = {}
    draft_digest = _digest({k: v for k, v in ctx.graph.items() if k != "agent_review"})
    for index, trials in groups.items():
        if str(index) in skipped or any(queue["cases"][t["id"]]["status"] not in ("ready", "prediction")
                                        for t in trials):
            continue
        bound = None
        for trial in trials:
            graph = _read(work / "cases" / trial["id"] / "reviewed.json")
            verify_review(graph, ctx.plan, ctx.facts, ctx.evidence_root)
            receipt = graph.pop("agent_review")
            if _digest(graph) != draft_digest:
                raise ValueError("Batch graph differs from the search graph")
            if bound is None:
                bound = receipt
            elif receipt["sha256"] != bound["sha256"]:
                raise ValueError("Ranks disagree on the base review")
            else:
                bound.setdefault("candidates", {}).update(receipt.get("candidates", {}))
        choice = report["history"][index]["choice"]
        # Only review metadata changed. Reuse the already checked source and graph prefixes.
        contexts[_digest(choice)] = replace(ctx, graph={**ctx.graph, "agent_review": bound})
        info["approved_ids"].append(index)
    return contexts, info
