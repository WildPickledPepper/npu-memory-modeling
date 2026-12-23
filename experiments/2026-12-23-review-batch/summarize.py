"""Report paired accuracy, abstentions and batch effort after independent replay."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from control import LOCK, load, require, sha, snapshot
from verify import CONTROL


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(r["id"]) for r in rows] == list(range(1, 145)), "Expected all 144 verified cases")
    return rows


def metrics(rows, key):
    if not rows:
        return None
    errors = [abs(int(r[key]) - int(r["snapshot_step3_B"])) for r in rows]
    pct = [100*e/int(r["snapshot_step3_B"]) for r, e in zip(rows, errors)]
    return dict(n=len(rows), mape_pct=round(mean(pct), 6), mae_GiB=round(mean(errors)/2**30, 6),
                median_pct=round(median(pct), 6), max_pct=round(max(pct), 6),
                within_1=sum(x <= 1 for x in pct),
                over_5=[int(r["id"]) for r, x in zip(rows, pct) if x > 5])


def paired(rows):
    valid = [r for r in rows if r["purpose"] == "prediction"]
    report = {k: metrics(valid, k+"_B") for k in ("r14", "automatic", "reviewed")}
    for key in ("r14_B", "automatic_B"):
        changes = dict(better=[], worse=[], unchanged=0)
        for r in valid:
            truth = int(r["snapshot_step3_B"])
            delta = abs(int(r["reviewed_B"])-truth) - abs(int(r[key])-truth)
            if delta:
                changes["better" if delta < 0 else "worse"].append(int(r["id"]))
            else:
                changes["unchanged"] += 1
        report["vs_"+key[:-2]] = changes
    return report


def effort(folder, rows):
    from mempred.review_batch import _collect
    work = folder/"work"
    session = load(work/"session.json")
    attempts = session["attempts"]
    active, prefilled, checks = set(), 0, 0
    for row in rows:
        key = row["id"]
        if row["purpose"] == "failure":
            continue
        case = work/"cases"/key
        require(session["sealed"][key]["bundle"] == row["bundle_sha256"], "Changed seal")
        sheets = [("base", load(case/"base.json"), None)]
        if row["candidate"] == "True":
            request = load(case/"candidate.json")
            sheets.append(("candidate", request["worksheet"], request["binding"]))
        for stage, sheet, binding in sheets:
            # Reconstruct the final IDs only. Edits can leave obsolete answers in the session.
            queue, info = {"questions": {}}, {"prefilled": 0}
            _collect(sheet, None, None, None, stage, key, dict(batch=session["batch"], answers={}),
                     queue, info, binding)
            prefilled += info["prefilled"]
            checks += len(sheet["decisions"])
            for qid, item in queue["questions"].items():
                require(session["answers"][qid] == sheet["decisions"][item["check"]], "Answer changed")
                active.add(qid)
    replies = [json.loads(f.read_bytes().decode("utf-8-sig")) for f in folder.glob("reply*.json")]
    submitted = [qid for reply in replies for qid, a in reply.get("answers", {}).items()
                 if a["status"] != "pending"]
    require(active <= set(submitted), "Missing reply")
    start = attempts[0]["started"]
    seals = [float(r["sealed_at"]) for r in rows if r["purpose"] != "failure"]
    require(start <= min(seals) <= max(seals) <= attempts[-1]["finished"], "Invalid time")
    return dict(calls=len(attempts), initial_questions=attempts[0]["questions"],
                final_checks=checks, distinct_answers=len(active), candidate_reuse=prefilled,
                merged=checks-prefilled-len(active), obsolete=len(set(submitted)-active),
                repeated=len(submitted)-len(set(submitted)),
                candidates=sum(r.get("candidate") == "True" for r in rows),
                graph_changes=[int(r["id"]) for r in rows if r.get("graph_revised") == "True"],
                plan_changes=[int(r["id"]) for r in rows if r.get("plan_revised") == "True"],
                first_s=round(min(seals)-start, 3), elapsed_s=round(max(seals)-start, 3),
                tool_s=round(sum(a["finished"]-a["started"] for a in attempts), 3),
                between_calls_s=round(sum(a["wait_since_previous_s"] for a in attempts), 3)), start


def write_timing(root, dest, groups):
    stages = ("verify_s", "facts_s", "graph_s", "revision_s", "evidence_s", "partial_s",
              "review_s", "candidate_s", "predict_s", "export_s")
    with (dest/"timing.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ["group", "call", "gap_s", "tool_s", "questions_left", "graphs", "candidates", *stages]
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for group in groups:
            for i, call in enumerate(load(root/group/"work/timing.json"), 1):
                cases = call["cases"].values()
                writer.writerow(dict(group=group, call=i, gap_s=call["wait_since_previous_s"],
                                     tool_s=round(call["finished"]-call["started"], 6),
                                     questions_left=call["questions"],
                                     graphs=sum("graph_s" in c for c in cases),
                                     candidates=sum("candidate_s" in c for c in cases),
                                     **{s: round(sum(c.get(s, 0) for c in cases), 6) for s in stages}))


def summarize(root, dest, previous):
    groups = snapshot(root)
    require(sha(root/"control.json") == CONTROL, "Changed control")
    rows = read_rows(dest/"comparison.csv")
    prior = read_rows(previous/"comparison.csv")
    old = load(previous/"summary.json")
    require(sha(previous/"comparison.csv") == old["files"]["comparison.csv"], "R14 changed")
    for r, earlier in zip(rows, prior):
        require(all(r[k] == earlier[k] for k in ("id", "group", "rank", "physical_device", "step",
                                                  "cards", "snapshot_step3_B")), "Unpaired records")
        require(earlier["purpose"] == "prediction", "Missing R14 prediction")
        r["r14_B"] = earlier["reviewed_B"]
    starts, records = [], {}
    for group in groups:
        subset = [r for r in rows if r["group"] == group]
        batch, start = effort(root/group, subset)
        starts.append(start)
        records[group] = dict(**batch, paired=paired(subset), r14_elapsed_s=old["groups"][group]["elapsed_s"],
                              r14_first_s=old["groups"][group]["first_completion_s"])
    formal = [r for r in rows if r["purpose"] == "prediction"]
    diagnostics = [r for r in rows if r["purpose"] == "diagnostic"]
    totals = {k: round(sum(batch[k] for batch in records.values()), 3) for k in
              ("calls", "initial_questions", "final_checks", "distinct_answers", "candidate_reuse",
               "merged", "obsolete", "repeated", "candidates", "tool_s", "between_calls_s")}
    seals = [float(r["sealed_at"]) for r in rows if r["purpose"] != "failure"]
    return dict(lock_sha256=LOCK, control_sha256=CONTROL, comparison_sha256=sha(dest/"comparison.csv"),
                formal=len(formal), diagnostic_ids=[int(r["id"]) for r in diagnostics],
                failed_ids=[int(r["id"]) for r in rows if r["purpose"] == "failure"],
                paired=paired(rows), automatic_all=metrics(rows, "automatic_B"),
                diagnostic_only=metrics(diagnostics, "diagnostic_B"),
                r14_wall_s=old["wall_s"], wall_s=round(max(seals)-min(starts), 3),
                first_s=round(min(seals)-min(starts), 3),
                median_predict_s=median(float(r["predict_s"]) for r in formal),
                totals=totals, groups=records)


if __name__ == "__main__":
    root, dest, previous = map(Path, sys.argv[1:])
    report = summarize(root.resolve(), dest, previous)
    with (dest/"summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    write_timing(root, dest, report["groups"])
    print({k: v for k, v in report.items() if k != "groups"})
