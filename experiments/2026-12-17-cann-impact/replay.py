"""Post-run sensitivity analysis of allocator-visible temporaries, never a prediction input."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred.snapshot_replay import SafeSnapshotUnpickler, _format_stack, replay_snapshot

GIB = 2**30
OUTPUT = ROOT / "evidence" / Path(__file__).parent.name


def aten(event):
    for frame in event.get("frames", []):
        symbol = frame["name"]
        if symbol.startswith("at::_ops::") and symbol.count("::") >= 3:
            return symbol.split("::")[2]
    return ""


def deltas(trace):
    """Keep original event positions. Ignore segment events and workspace snapshot markers."""
    markers = Counter()
    for i, event in enumerate(trace):
        action = event["action"]
        if action not in ("workspace_snapshot", "alloc", "free_requested"):
            continue
        key = (event["addr"], event["size"])
        if action == "workspace_snapshot":
            markers[key] += 1
        elif action == "alloc" and markers[key] and not event.get("frames"):
            markers[key] -= 1
        else:
            yield i, event["size"] if action == "alloc" else -event["size"]


def analyze(row, env, focus):
    path = ROOT / "outputs/sampling" / row["sampling_relative_path"]
    device = int(row["trace_device"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Snapshot digest mismatch for {row['case']}")
    reference = replay_snapshot(path, device, "free_requested")
    trace = SafeSnapshotUnpickler(io.BytesIO(raw)).load()["device_traces"][device]
    changes = list(deltas(trace))
    # Each candidate spans one allocation event, so only that point changes.
    # Same operator name and adjacency are evidence of a short lifetime, not its origin.
    short = set()
    embedding = set()
    for pos, (i, size) in enumerate(changes[:-1]):
        nxt, release = changes[pos + 1]
        if size <= 0 or release != -size or trace[i]["addr"] != trace[nxt]["addr"]:
            continue
        name = aten(trace[i])
        if not name or name != aten(trace[nxt]):
            continue
        short.add(i)
        if pos and name == "embedding_dense_backward":
            prev, value = changes[pos - 1]
            if value > 0 and aten(trace[prev]) == name and trace[prev]["addr"] != trace[i]["addr"]:
                embedding.add(i)

    live = start = reference["start_allocated_bytes"]
    peak = reduced = broad = start
    trigger = alt_trigger = -1
    candidates = []
    for i, delta in changes:
        live += delta
        if live > peak:
            peak, trigger = live, i
        if i in short:
            candidates.append((live, i, delta, aten(trace[i])))
        else:
            broad = max(broad, live)
        if i not in embedding and live > reduced:
            reduced, alt_trigger = live, i
    if (peak != reference["peak_allocated_bytes"] or live != reference["end_allocated_bytes"]
            or not start <= broad <= reduced <= peak):
        raise ValueError(f"Inconsistent replay for {row['case']}")

    ident = {k: row[k] for k in ("batch", "case", "model", "rank", "physical_device", "trace_device",
                                 "hardware", "world_size", "torch_npu_transformers", "sequence", "checkpoint")}
    ident["cann"] = env.get("cann", "unknown")
    biggest = max(((n, i, v) for v, i, n, _ in candidates if i in embedding), default=(0, -1, ""))
    result = dict(
        **ident, focus_40_50_GiB=focus, measured_bytes=row["max_allocated_bytes"], replay_bytes=peak,
        baseline_bytes=start, measured_minus_replay_bytes=int(row["max_allocated_bytes"]) - peak,
        peak_index=trigger, peak_stack=reference["trigger_stack"], matched_pairs=len(embedding),
        largest_embedding_candidate_bytes=biggest[0], largest_index=biggest[1], live_at_largest_bytes=biggest[2],
        replayed_without_candidates_bytes=reduced, peak_reduction_bytes=peak - reduced,
        alternative_index=alt_trigger, alternative_trigger=_format_stack(trace[alt_trigger]) if alt_trigger >= 0 else "",
        broad_candidate_count=len(short), broad_peak_reduction_bytes=peak - broad, source_sha256=row["sha256"],
    )
    details = []
    if focus:
        active = {}
        for i, delta in changes:
            if i > trigger:
                break
            address = trace[i]["addr"]
            if delta > 0:
                active[address] = i
            else:
                active.pop(address, None)
        groups = Counter((_format_stack(trace[i]), trace[i]["size"]) for i in active.values())
        for (stack, size), count in sorted(groups.items(), key=lambda item: -item[0][1] * item[1]):
            details.append(dict(**ident, peak_index=trigger, stack=stack, count=count, block_bytes=size,
                                total_bytes=count * size))
    return result, details


def write(name, records):
    with (OUTPUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    inputs = ROOT / "outputs/pre-run-inputs-144"
    cases = {(x["batch"], x["case"]): x for x in json.loads((inputs / "index/cases_144.json").read_bytes())}
    profiles = json.loads((inputs / "04_env_specs/env_profiles.json").read_bytes())
    results, details = [], []
    with (ROOT / "evidence/2026-12-16-sampling/captures.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            case = cases.get((row["batch"], row["case"]))
            if not case or not row["max_allocated_bytes"]:
                continue
            focus = 40 <= int(row["max_allocated_bytes"]) / GIB <= 50
            if not focus and row["rank"] != "0":
                continue
            result, blocks = analyze(row, profiles[case["env_profile"]], focus)
            results.append(result)
            details.extend(blocks)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write("replay.csv", results)
    write("peak_live.csv", details)
    cohort = [r for r in results if r["rank"] == "0"]
    print("Rank 0 cases", len(cohort), "focus captures", sum(r["focus_40_50_GiB"] for r in results))
    for field in ("peak_reduction_bytes", "broad_peak_reduction_bytes"):
        print(field, "changed", sum(r[field] > 0 for r in cohort), "over 1 GiB", sum(r[field] > GIB for r in cohort))


if __name__ == "__main__":
    main()
