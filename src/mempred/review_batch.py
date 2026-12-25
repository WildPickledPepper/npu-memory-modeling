"""Resumable source review. The caller supplies judgments, never simulation results."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
import uuid

from .facts import extract_facts
from .framework_spec import FrameworkSpec, _digest, _file
from .graph_patch import patch_graph
from .graph_review import OPERATOR_REVIEWS, candidate_review_facts, review_candidate, review_graph, _validate_answers
from .prediction import prepare_candidate, prepare_prediction_context, predict_rank
from .report import write_prediction_bundle
from .review_evidence import hints


def _unique(fields):
    result = {}
    for name, value in fields:
        if name in result:
            raise ValueError(f"Duplicate JSON field {name}")
        result[name] = value
    return result


def _read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"), object_pairs_hook=_unique)


def _save(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    pending = Path(temp.name)
    try:
        for attempt in range(6):
            try:
                pending.replace(path)
                return
            except PermissionError:
                # Windows indexers may briefly hold a read handle without delete sharing.
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        pending.unlink(missing_ok=True)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _engine():
    pkg = Path(__file__).parent
    return _digest({p.relative_to(pkg).as_posix(): _sha(p) for p in pkg.rglob("*.py")})


@contextmanager
def _stage(timing, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        timing[name] = round(timing.get(name, 0) + time.perf_counter() - start, 6)


def _object(root, value):
    if isinstance(value, str):
        value = _read(_file(root, value))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object or its evidence-relative file")
    return value


def _load(root, job, timing):
    with _stage(timing, "facts_s"):
        if "facts" in job:
            facts = _object(root, job["facts"])
        else:
            request = dict(job["extract"])
            source = job.get("source", {})
            paths = [source[k] for k in ("model_source", "model_config", "base_model_config",
                                         "config_source", "trainer") if source.get(k)]
            request["sources"] = list(dict.fromkeys([*request.get("sources", []), *paths,
                                                     *source.get("module_sources", [])]))
            facts = extract_facts(root, **request)
        plan = _object(root, job["plan"])
        options = _object(root, job.get("options", {}))
        spec = (FrameworkSpec.from_json(_file(root, job["framework_spec"]), root)
                if job.get("framework_spec") else None)
        kw = dict(facts=facts, evidence_root=root, framework_spec=spec, global_batch=job.get("global_batch"),
                  framework_sources=job.get("framework_sources"))
    with _stage(timing, "graph_s"):
        if "source" in job:
            args = dict(job["source"])
            allowed = {"model_source", "signature", "model_config", "base_model_config", "config_source",
                       "trainer", "config_section", "module_sources"}
            if set(args) - allowed or not {"model_source", "signature"} <= args.keys():
                raise ValueError("Invalid source arguments")
            args["signature"] = _object(root, args["signature"])
            args["module_sources"] = [_file(root, name) for name in args.get("module_sources", [])]
            for key in ("model_source", "model_config", "base_model_config", "config_source", "trainer"):
                if key in args:
                    args[key] = _file(root, args[key])
            ctx = prepare_prediction_context(plan=plan, **args, **kw)
        else:
            ctx = prepare_prediction_context(_object(root, job["graph"]), plan, **kw)
        if "agent_review" in ctx.graph and "candidate_rank" not in job:
            raise ValueError("Start with an unbound draft, never a prior answer")
        if "candidate_rank" in job:
            rank = job["candidate_rank"]
            if type(rank) is not int or not 0 <= rank < ctx.plan.world_size:
                raise ValueError("Invalid search candidate rank")
    return ctx, kw, plan, options


def _session(out, manifest, root):
    if set(manifest) - {"cases", "defaults"} or not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("Supply a nonempty cases array and optional defaults")
    jobs = {}
    for item in manifest["cases"]:
        job = {**manifest.get("defaults", {}), **item}
        key = str(job["id"])
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key) or key.casefold() in jobs
                or type(job["id"]) not in (str, int) or Path(key).is_reserved()):
            raise ValueError(f"Invalid or duplicate case id {key}")
        if (set(job) - {"id", "plan", "facts", "extract", "source", "graph", "options", "framework_spec",
                        "global_batch", "candidate_rank", "framework_sources"}
                or "plan" not in job or len({"facts", "extract"} & job.keys()) != 1
                or len({"graph", "source"} & job.keys()) != 1):
            raise ValueError(f"{key}: supply a plan, facts or extract, and graph or source")
        jobs[key.casefold()] = dict(job, id=key)
    binding = _digest([manifest, str(root), _engine()])
    path = out / "session.json"
    if path.exists():
        state = _read(path)
        if state["binding"] != binding:
            raise ValueError("Manifest, evidence root or engine changed. Start a fresh review batch.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Select a fresh review directory")
        state = dict(binding=binding, batch=uuid.uuid4().hex, started=time.time(),
                     answers={}, revisions={}, frozen={}, sealed={}, attempts=[], inputs={}, cache={})
        _save(path, state)
    return state, list(jobs.values())


def _submit(out, state, response):
    queue = _read(out / "queue.json")
    if (set(response) - {"queue", "answers", "revisions", "reopen"}
            or response.get("queue") != state.get("queue") or queue["queue"] != state["queue"]
            or _digest({k: v for k, v in queue.items() if k != "queue"}) != queue["queue"]):
        raise ValueError("Stale or changed queue. Use the latest question IDs.")
    answers = response.get("answers", {})
    edits = response.get("revisions", {})
    if not isinstance(answers, dict) or not isinstance(edits, dict):
        raise ValueError("Expected answers and revisions keyed by ID")
    affected = set(edits)
    for qid in response.get("reopen", []):
        if qid not in state["answers"] or qid not in queue["answered"]:
            raise ValueError("Can only reopen an active answer")
        affected.update(target[0] for target in queue["answered"][qid])
        del state["answers"][qid]
    for qid, answer in answers.items():
        if qid not in queue["questions"] or not isinstance(answer, dict) or "reused_from" in answer:
            raise ValueError(f"Unknown, reused or already answered question {qid}")
        if answer.get("status") == "pending":
            continue
        affected.update(target[0] for target in queue["questions"][qid]["targets"])
        state["answers"][qid] = answer
    for key, patch in edits.items():
        if key not in queue["cases"] or key in state["sealed"]:
            raise ValueError(f"Unknown or sealed case {key}")
        if queue["cases"][key].get("search_candidate"):
            raise ValueError("Revise the search input and start a fresh batch before ranking changed workloads")
        if (not isinstance(patch, dict) or not patch or set(patch) - {"edits", "graph", "plan"}
                or "edits" in patch and "graph" in patch):
            raise ValueError(f"Invalid revision for {key}")
        if not isinstance(patch.get("plan", {}), dict) or not isinstance(patch.get("graph", {}), dict):
            raise ValueError("Expected a plan or graph object")
        if patch.get("plan", {}).keys() & {"device_id", "rank", "rank_devices", "rank_order",
                                          "world_size", "num_steps", "grad_accum_steps"}:
            raise ValueError("Change workload coordinates in a new manifest")
        state["revisions"][key] = patch
    return affected


def _topic(key):
    if key.startswith(("override/pp_schedule", "override/pp_size")):
        return "pp_schedule"
    if key.startswith(("custom/", "autograd/", "replacement/")):
        return "storage"
    if key.startswith(("missing_", "override/", "wrapping", "vocabulary")):
        return "placement"
    if key.startswith("tile_loop/"):
        return "tile_loop"
    return key


def _inputs(root, job, facts, framework_sources):
    files = dict(facts["files"])
    for target in framework_sources.values():
        files.update(target["files"])
    source = job.get("source", {})
    paths = [job.get(k) for k in ("graph", "plan", "options", "facts", "framework_spec")]
    paths.extend(source.get(k) for k in ("model_source", "model_config", "base_model_config",
                                         "trainer", "config_source", "signature"))
    paths.extend(source.get("module_sources", []))
    for path in paths:
        if isinstance(path, str) and path not in files:
            files[path] = _sha(_file(root, path))
    return files


def _unchanged(root, state, key, checked):
    for name, digest in state["inputs"][key].items():
        if name not in checked:
            checked[name] = _sha(_file(root, name))
        if checked[name] != digest:
            raise ValueError(f"Changed input {name}. Start a fresh review batch.")


def _restore(queue, old, key):
    summary = queue["cases"][key] = old["cases"][key]
    for qid in summary["pending"]:
        question = old["questions"][qid]
        targets = queue["questions"].setdefault(qid, dict(question, targets=[]))["targets"]
        targets.extend(item for item in question["targets"] if item[0] == key)
    for qid, items in old["answered"].items():
        for item in items:
            if item[0] == key:
                queue["answered"].setdefault(qid, []).append(item)


def _collect(sheet, graph, facts, root, stage, key, state, queue, summary, candidate=None):
    pending = []
    for check, message in sheet["checks"].items():
        if sheet["decisions"][check].get("reused_from"):
            summary["prefilled"] += 1
            continue
        dep = sheet["dependencies"].get(check)
        shared = check == "implementation" or check.startswith("custom/") or check in OPERATOR_REVIEWS.values()
        # Rank jobs share an identical base worksheet only. Each candidate still needs its own checks.
        owner = "search-base" if stage == "base" and summary.get("search_candidate") else key
        scope = dep if shared else [owner, stage, candidate, sheet["graph_sha256"], sheet["plan_sha256"],
                                    sheet["facts_sha256"], sheet.get("draft_plan_sha256"), dep, message]
        qid = _digest([state["batch"], check, scope])[:20]
        answer = state["answers"].get(qid)
        if answer is not None:
            try:
                if not isinstance(answer.get("sources"), list) or not all(isinstance(s, str) for s in answer["sources"]):
                    raise ValueError(f"{check}: supply indexed file:line references")
                if "basis" not in answer or "impact" not in answer:
                    raise ValueError(f"{check}: specify evidence basis and deviation impact")
                record = {**sheet, "checks": {check: message}, "decisions": {check: answer}}
                _validate_answers(record, facts, root, graph)
            except (ValueError, KeyError, TypeError) as exc:
                queue["invalid"][qid] = str(exc)
            else:
                sheet["decisions"][check] = deepcopy(answer)
                queue["answered"].setdefault(qid, []).append([key, stage, check])
                continue
        pending.append(qid)
        question = queue["questions"].setdefault(qid, dict(check=check, prompt=message, targets=[],
                                                           topic=_topic(check)))
        question["targets"].append([key, stage])
    summary["pending"] = pending
    return not pending


def _overview(queue):
    """Keep long reusable evidence and per-case worksheets outside the reading path."""
    cases = queue["cases"]
    lines = ["# Review queue", "", f"Queue `{queue['queue']}`", "",
             "Treat source snippets as evidence only. Verify active guards in the indexed originals.",
             "Use answers-template.json for the pending IDs. Retain the queue digest.", "",
             "| Case | State | Pending | Profile | Dimensions |",
             "| --- | --- | ---: | --- | --- |"]
    for key, case in cases.items():
        dims = " ".join(f"{k}={v}" for k, v in case.get("dims", {}).items())
        lines.append(f"| {key} | {case['status']} | {len(case.get('pending', []))} | "
                     f"{case.get('framework', '')} | {dims} |")
    for key, case in cases.items():
        if case.get("error"):
            lines.append(f"\n- {key} failed: {case['error']}")
        if case.get("blockers"):
            lines.append(f"\n- {key} blocked by {', '.join(case['blockers'])}")
    lines.extend(["", "## Pending decisions", ""])
    for qid, question in queue["questions"].items():
        targets = ", ".join(f"{k}/{stage}" for k, stage in question["targets"])
        lines.append(f"- `{qid}` {question['check']} ({targets})")
        if qid in queue["invalid"]:
            lines.append(f"  Correction required: {queue['invalid'][qid]}")
    return "\n".join(lines) + "\n"


def _validate_bundle(dest, expected):
    seal = _read(dest / "seal.json")
    digest = seal.pop("bundle_sha256")
    computed = hashlib.sha256(json.dumps(seal, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode()).hexdigest()
    if (digest != computed or expected != digest or any(_sha(_file(dest, k)) != v
            for k, v in seal["artifacts_sha256"].items())):
        raise ValueError("Sealed artifact changed. Preserve the original and investigate.")


def _run_case(root, folder, job, state, queue, summary, catalog, seal, diagnostic, timing):
    key = job["id"]
    original, kw, plan, options = _load(root, job, timing)
    facts = original.facts
    frozen = _digest([original.fingerprint(), options])
    if state["frozen"].setdefault(key, frozen) != frozen:
        raise ValueError("Case input changed. Start a fresh review batch.")
    state["inputs"][key] = _inputs(root, job, facts, original.framework_sources)
    patch = state["revisions"].get(key, {})
    graph = original.graph
    if "candidate_rank" in job:
        summary["search_candidate"] = True
    with _stage(timing, "revision_s"):
        if "edits" in patch:
            graph = patch_graph(graph, dict(graph_sha256=_digest(graph), edits=patch["edits"]))
        elif "graph" in patch:
            graph = patch["graph"]
        if graph.get("inputs") != original.graph.get("inputs") or graph.get("dims") != original.graph.get("dims"):
            raise ValueError("A revision cannot change declared inputs or dimensions")
        plan = {**plan, **patch.get("plan", {})}
        ctx = prepare_prediction_context(graph, plan, **kw) if patch else original
        rank = job.get("candidate_rank", ctx.plan.rank)
        review_args = dict(draft=original.graph, draft_plan=original.plan)
        device = ctx.plan.rank_devices[rank] if ctx.plan.rank_devices else ctx.plan.device_id
        summary.update(dims=graph.get("dims"), rank=rank, device=device,
                       framework=ctx.plan.framework_profile, options=options)
        summary["locked"] = {k: v["value"] for k, v in facts["locked"].items()}
        summary["config"] = facts["request"].get("config")
        summary["source_sites"] = [n for n in graph["manifest"].get("notes", [])
                                   if n.startswith(("decoder_forward_sites=", "shape_guard="))]
        summary["unknown"] = len(graph.get("unknown_items", []))
        summary["fact_gaps"] = len(facts.get("review", []))
        summary["plan_fields"] = {k: getattr(ctx.plan, k) for k in (
            "tp_size", "ep_size", "pp_size", "cp_size", "fsdp_size", "grad_accum_steps",
            "cpu_offload_params", "activation_offload", "bwd_prefetch", "compute_dtype")}
    with _stage(timing, "evidence_s"):
        summary["hints"] = hints(facts, graph, root, catalog)
        _save(folder / "facts.json", facts)
        _save(folder / "draft.json", original.graph)
        _save(folder / "graph.json", graph)
        _save(folder / "plan.json", ctx.plan.to_dict())
    with _stage(timing, "review_s"):
        if "agent_review" in graph:
            sheet = graph["agent_review"]["worksheet"]
            done = True
        else:
            sheet = review_graph(graph, ctx.plan, facts, root, **review_args)
            done = _collect(sheet, graph, facts, root, "base", key, state, queue, summary)
        _save(folder / "base.json", sheet)
        state["cache"][key] = {name: _sha(folder / name) for name in
                               ("base.json", "graph.json", "facts.json", "draft.json", "plan.json")}
        if not done:
            summary["status"] = "base"
            return
        bound = graph if "agent_review" in graph else review_graph(
            graph, ctx.plan, facts, root, decisions=sheet, **review_args)

    def materialize():
        reviewed = prepare_prediction_context(bound, plan, **kw)
        if original.source_recipe and not patch:
            reviewed = replace(reviewed, source_recipe=original.source_recipe, model_files=original.model_files)
        point = prepare_candidate(reviewed, options, rank=rank)
        return point, point._ranks[0].inputs[3]["audit"]["graph_review"]

    with _stage(timing, "candidate_s"):
        point, audit = materialize()
        if audit["status"] == "recheck_candidate":
            request = review_candidate(point)
            effective = point.graph.to_dict()
            review_facts = candidate_review_facts(point.context, point.graph, point.plan, point._ranks[0].facts)
            target = request["worksheet"].get("target_baseline")
            if target:
                summary.update(framework=point.plan.framework_profile, target_baseline=target["key"],
                               evidence_mode=target["evidence_mode"], config=review_facts["request"].get("config"),
                               locked={k: v["value"] for k, v in review_facts["locked"].items()},
                               hints=hints(review_facts, effective, root, catalog),
                               plan_fields={k: getattr(point.plan, k) for k in summary["plan_fields"]})
                _save(folder / "candidate_facts.json", review_facts)
                state["cache"][key]["candidate_facts.json"] = _sha(folder / "candidate_facts.json")
            _save(folder / "effective.json", dict(graph=effective, plan=point.plan.to_dict()))
            done = _collect(request["worksheet"], effective, review_facts, root, "candidate", key,
                            state, queue, summary, request["binding"])
            _save(folder / "candidate.json", request)
            state["cache"][key].update({name: _sha(folder / name)
                                        for name in ("candidate.json", "effective.json")})
            if not done:
                summary["status"] = "candidate"
                return
            bound = review_candidate(point, decisions=request)
            point, audit = materialize()
        _save(folder / "reviewed.json", bound)
        summary.update(blockers=audit["blockers"], unresolved=list(audit["unresolved"]))
        blocked = bool(audit["blockers"])
        summary["status"] = "blocked" if blocked else "ready"
    if not (diagnostic if blocked else seal):
        return
    purpose = "diagnostic" if blocked else "prediction"
    with _stage(timing, "predict_s"):
        result = predict_rank(point, rank=rank, quick=blocked, sensitivity=False)
    with _stage(timing, "export_s"):
        tmp = Path(tempfile.mkdtemp(dir=folder, prefix="bundle-"))
        write_prediction_bundle(result, tmp, diagnostic=blocked)
        receipt = _read(tmp / "seal.json")
        if receipt["purpose"] != purpose or receipt["rank"] != rank:
            raise ValueError("Unexpected bundle purpose or rank")
        _validate_bundle(tmp, receipt["bundle_sha256"])
        final = dict(status=purpose, bundle=receipt["bundle_sha256"], reviewed=_sha(folder / "reviewed.json"),
                     binding=state["binding"], batch=state["batch"], case=key, frozen=frozen)
        _save(tmp / "case.json", final)
        tmp.rename(folder / purpose)
        state["sealed"][key] = final
        summary.update(state["sealed"][key])


def _template(queue):
    answers = {}
    for qid, question in queue["questions"].items():
        check = question["check"]
        entry = dict(status="pending", basis="", impact="", sources=[], note="")
        if check.startswith("replacement/"):
            entry.update(saved="", temporaries="", workspace="")
        if check in ("override/fwd_prefetch", "override/bwd_prefetch"):
            entry.update(scope="", registration_order="")
        if check == "conditional/image":
            entry["scenario"] = ""
        answers[qid] = entry
    return dict(queue=queue["queue"], answers=answers)


def _partial(folder, key, root, state, old, queue, summary):
    """Validate a partial reply without rebuilding a graph that still needs more decisions."""
    prior = old["cases"][key]
    sheet = _read(folder / "base.json")
    current = dict(prior)
    done = _collect(sheet, _read(folder / "graph.json"), _read(folder / "facts.json"),
                    root, "base", key, state, queue, current)
    if done:
        raise ValueError("Expected an incomplete set of decisions")
    summary.update(current)
    _save(folder / "base.json", sheet)
    state["cache"][key]["base.json"] = _sha(folder / "base.json")


def review_batch(manifest, root, out, *, responses=None, seal=False, diagnostic=False):
    """Advance to the next human/agent decision. No source import or target execution."""
    started = time.time()
    root, out = Path(root).resolve(), Path(out).resolve()
    state, jobs = _session(out, manifest, root)
    old = _read(out / "queue.json") if state.get("queue") else {}
    if old and _digest({k: v for k, v in old.items() if k != "queue"}) != state["queue"]:
        raise ValueError("Changed review queue")
    affected = _submit(out, state, responses) if responses is not None else set()
    revised = (responses or {}).get("revisions", {})
    queue = dict(batch=state["batch"], cases={}, questions={}, answered={}, invalid={})
    catalog = _read(out / "evidence.json") if old else {}
    if old and _digest(catalog) != state["catalog"]:
        raise ValueError("Evidence catalog changed")
    checked = {}
    attempt = dict(started=started, cases={}, wait_since_previous_s=round(max(0, started -
                   state["attempts"][-1]["finished"]), 4) if state["attempts"] else 0)
    for job in jobs:
        key = job["id"]
        summary = queue["cases"][key] = dict(prefilled=0)
        timing = attempt["cases"][key] = {}
        folder = out / "cases" / key
        if not folder.resolve().is_relative_to(out):
            raise ValueError("Invalid work directory")
        try:
            partial = False
            with _stage(timing, "verify_s"):
                if key in state["inputs"]:
                    _unchanged(root, state, key, checked)
                finished = [p for p in ("prediction", "diagnostic") if (folder / p).exists()]
                if finished or key in state["sealed"]:
                    if len(finished) != 1:
                        raise ValueError("Missing or ambiguous finalization")
                    dest = folder / finished[0]
                    saved = _read(dest / "case.json")
                    if (saved != state["sealed"].get(key, saved) or saved["status"] != finished[0]
                            or saved["binding"] != state["binding"] or saved["batch"] != state["batch"]
                            or saved["case"] != key or saved["frozen"] != state["frozen"][key]
                            or _sha(folder / "reviewed.json") != saved["reviewed"]):
                        raise ValueError("Sealed review changed")
                    _validate_bundle(dest, saved["bundle"])
                    state["sealed"][key] = saved
                    summary.update(saved, resumed=True)
                    continue
                prior = old.get("cases", {}).get(key, {})
                if prior.get("status") in ("base", "candidate") and key not in revised:
                    if any(_sha(folder / k) != v for k, v in state["cache"][key].items()):
                        raise ValueError("Prepared inputs changed. Use a revision instead of editing the working files.")
                    if key not in affected and not any(q in old["invalid"] for q in prior["pending"]):
                        _restore(queue, old, key)
                        continue
                    if (prior["status"] == "base" and not (responses or {}).get("reopen")
                            and any(q not in state["answers"] for q in prior["pending"])):
                        partial = True
            if partial:
                with _stage(timing, "partial_s"):
                    _partial(folder, key, root, state, old, queue, summary)
                continue
            _run_case(root, folder, job, state, queue, summary, catalog, seal, diagnostic, timing)
        except (ValueError, KeyError, TypeError, OSError, AssertionError, SyntaxError) as exc:
            summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
    for qid in queue["invalid"]:
        state["answers"].pop(qid, None)
    queue["counts"] = dict(Counter(case["status"] for case in queue["cases"].values()))
    queue["shared_checks_saved"] = sum(len(q["targets"]) - 1 for q in queue["questions"].values())
    queue["queue"] = _digest(queue)
    state["queue"] = queue["queue"]
    state["catalog"] = _digest(catalog)
    _save(out / "evidence.json", catalog)
    _save(out / "queue.json", queue)
    _save(out / "answers-template.json", _template(queue))
    (out / "review.md").write_text(_overview(queue), encoding="utf-8", newline="\n")
    attempt.update(finished=time.time(), counts=queue["counts"], questions=len(queue["questions"]))
    state["attempts"].append(attempt)
    _save(out / "session.json", state)
    _save(out / "timing.json", state["attempts"])
    return queue
