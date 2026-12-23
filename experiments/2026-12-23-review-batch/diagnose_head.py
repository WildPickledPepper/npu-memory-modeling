"""Post-run attribution of the output projection backward. No prediction inputs are changed."""
import csv
from pathlib import Path
import runpy
import sys

from control import load, require, sha


ROOT = Path(__file__).resolve().parents[2]
REPLAY = runpy.run_path(str(ROOT/"experiments/2026-12-17-cann-impact/replay.py"))


def inspect(row):
    path = ROOT/"outputs/sampling"/row["sampling_relative_path"]
    require(sha(path) == row["sha256"], "Snapshot digest mismatch")
    device = int(row["trace_device"])
    ref = REPLAY["replay_snapshot"](path, device, "free_requested")
    with path.open("rb") as f:
        snap = REPLAY["SafeSnapshotUnpickler"](f).load()
    trace = snap["device_traces"][device]
    changes = list(REPLAY["deltas"](trace))
    pos = next(k for k, (i, n) in enumerate(changes)
               if n > 0 and REPLAY["aten"](trace[i]) == "matmul_backward")
    head = changes[pos:pos+6]
    require(all(REPLAY["aten"](trace[i]) == "matmul_backward" for i, _ in head), "Unexpected stack")
    for a, b in ((1, 2), (4, 5)):
        i, size = head[a]
        j, freed = head[b]
        require(size > 0 and size == -freed and trace[i]["addr"] == trace[j]["addr"], "Temporary lifetime")
    active = {}
    start = ref["start_allocated_bytes"]
    live = peak = without_first = without_both = start
    for i, n in changes:
        addr = trace[i]["addr"]
        if n > 0:
            require(addr not in active, "Double allocation")
            active[addr] = i
        else:
            require(trace[active.pop(addr)]["size"] == -n, "Release mismatch or initial block freed")
        live += n
        peak = max(peak, live)
        if i == head[1][0]:
            at_head = live
            weights = sum(trace[j]["size"] for j in active.values()
                          if "alloc_all_gather_outputs" in REPLAY["_format_stack"](trace[j]))
        # Each transient occupies exactly one replay position.
        if i != head[1][0]:
            without_first = max(without_first, live)
            if i != head[4][0]:
                without_both = max(without_both, live)
    require(peak == ref["peak_allocated_bytes"] and live == ref["end_allocated_bytes"], "Replay mismatch")
    initial = [b for seg in snap["segments"] if seg["device"] == device for b in seg["blocks"]
               if b["state"] == "active_allocated" and b["address"] not in active]
    require(sum(b["size"] for b in initial) == start == int(row["base_bytes"]), "Baseline mismatch")
    return dict(case=row["case"], rank=row["rank"], physical_device=row["physical_device"],
                step=row["window"], snapshot_sha256=row["sha256"], baseline_B=start,
                baseline_requested_B=sum(b["requested_size"] for b in initial),
                head_event=head[1][0], head_live_B=at_head, gathered_B=weights,
                grad_weight_B=head[0][1], first_temp_B=head[1][1], grad_input_B=head[3][1],
                second_temp_B=head[4][1], peak_event=ref["peak_event_index"], peak_B=peak,
                without_first_B=without_first, without_both_B=without_both)


def main(dest):
    with (ROOT/"evidence/2026-12-16-sampling/captures.csv").open(encoding="utf-8-sig") as f:
        rows = [inspect(r) for r in csv.DictReader(f) if r["batch"] == "parallel/one"
                and (r["case"] == "q-noreshard2" or (r["case"] == "q-full2" and r["rank"] == "0"))]
    require(len(rows) == 5 and {r["rank"] for r in rows if r["case"] == "q-noreshard2"} == set("0123"),
            "Missing rank or control")
    raw = ROOT/"outputs/r15/g03/work/cases/38/diagnostic"
    seal = load(raw/"seal.json")
    for name in ("event_table.csv", "prediction_summary.json"):
        require(sha(raw/name) == seal["artifacts_sha256"][name], "Changed diagnostic")
    summary = load(raw/"prediction_summary.json")
    with (raw/"event_table.csv").open(encoding="utf-8-sig") as f:
        event, = [r for r in csv.DictReader(f) if r["step"] == "3" and r["op"] == "lm_head.lm_head.backward"]
    ws, = [r for r in summary["framework_profile"]["audit"]["peak_impact"]
           if r["name"] == event["op"] + ".op_workspace"]
    sig = ws["signature"]
    batch, seq, width = sig["inputs"][0]
    vocab, hidden = sig["params"][0]
    target, = [r for r in rows if r["case"] == "q-noreshard2" and r["rank"] == "0"]
    require(summary["rank"] == 0 and summary["device_id"] == int(target["physical_device"])
            and target["step"] == "3" and target["head_event"] == target["peak_event"], "Scope mismatch")
    require(width == hidden and sig["dtype"] == "bf16" and target["grad_weight_B"] == vocab*width*2
            and target["grad_input_B"] == batch*seq*width*2 and ws["bytes"] == 0, "Check projection identity")
    require(target["gathered_B"] == summary["model_summary"]["device_parameter_elements"]*2,
            "Check full-weight residency")
    target.update(predicted_head_B=int(event["peak_bytes"]), predicted_peak_B=summary["steady_peak"]["peak_bytes"],
                  predicted_baseline_B=summary["static_ledger"]["resident_steady_bytes"])
    target["other_head_delta_B"] = (target["head_live_B"] - target["predicted_head_B"]
                                    - target["first_temp_B"] - target["baseline_B"] + target["predicted_baseline_B"])
    with dest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(target), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
