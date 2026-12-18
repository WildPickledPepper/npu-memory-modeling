"""Replay hypothetical references without changing the sealed event schedule."""
from collections import defaultdict
import json


def preset_variants(graph, rows):
    """Each trial changes one family of physical lifetimes, never resident state."""
    stop = {}
    next_alloc = {}
    previous = end = following = None
    for row in reversed(rows):
        i = row["event_id"]
        window = row["step"], row["microbatch"], row["phase"]
        if window != previous:
            end, following = i, None
        previous = window
        stop[i] = end
        next_alloc[i] = following
        if row["alloc_bytes"]:
            following = i

    changes = defaultdict(list)
    casts = {bid: event.event_id for event in graph.events
             if event.op.startswith("fsdp.foreach_reduce.") and event.op.endswith(".to_dtype")
             for bid in event.reads}
    for blk in graph.blocks:
        if blk.resident:
            continue
        last = blk.last_event
        cast = casts.get(blk.block_id)
        if cast is not None and blk.name.startswith("fsdp.reduce_scatter."):
            if cast == last:
                changes["retain_shards_until_callback"].append((last, stop[last], blk.nbytes))
            elif rows[last]["op"].startswith("fsdp.drop_all_reduce_state."):
                changes["drop_shards_at_cast"].append((cast, last, -blk.nbytes))
            continue
        # For other physical releases test one extra allocation of overlap,
        # not a fictitious whole-step retention of every transient tensor.
        if blk.category in {"comm_buffer", "full_grad", "gathered_weight", "optimizer_temp",
                            "staging", "grad_shard", "activation", "checkpoint"}:
            if next_alloc[last] is not None:
                changes["retain_through_next_allocation." + blk.category].append(
                    (last, next_alloc[last], blk.nbytes))

    for name, spans in changes.items():
        changes_at = defaultdict(int)
        for start, end, amount in spans:
            changes_at[start+1] += amount
            changes_at[end+1] -= amount
        live = 0
        variant = []
        for i, row in enumerate(rows):
            live += changes_at[i]
            variant.append({**row, "peak_bytes": row["peak_bytes"] + live} if live else row)
        yield name, len(spans), variant


def joint_impacts(baseline, variant, sites, release, base_sites):
    """Substitute event-local allocations only where the changed lifetime overlaps."""
    def key(s):
        return s["name"], s["bytes"], s["alternative_bytes"], json.dumps(s.get("signature"), sort_keys=True)

    by_key = {key(s): s for s in base_sites}
    windows = {"steady": baseline.steady_peak, "cold": baseline.cold_peak}
    for label, pk in windows.items():
        step = pk["step"]
        base_peak = pk["peak_bytes"]
        rows = [r for r in variant if r["step"] == step]
        best = max(rows, key=lambda r: r["peak_bytes"])
        for item in sites:
            alt = item["alternative_bytes"]
            if alt is None or alt == item["bytes"]:
                continue
            old = by_key.get(key(item))
            if old is None or label not in old["windows"]:
                continue
            active = [i for i in item["events"] if variant[i]["step"] == step]
            original = [i for i in old["events"] if baseline.event_table[i]["step"] == step]
            if not active or len(active) != len(original):
                continue
            if all(variant[i]["peak_bytes"] == baseline.event_table[j]["peak_bytes"]
                   for i, j in zip(active, original)):
                continue
            hit = max((variant[i] for i in active), key=lambda r: r["peak_bytes"])
            alternate = hit["peak_bytes"] + alt - item["bytes"]
            competitor = best
            if alt < item["bytes"] and best["event_id"] in active:
                changed = set(active)
                competitor = max((r for r in rows if r["event_id"] not in changed),
                                 key=lambda r: r["peak_bytes"], default=None)
            wins = (competitor is None or (alternate, -hit["event_id"]) >
                    (competitor["peak_bytes"], -competitor["event_id"]))
            trigger = hit if wins else competitor
            total = alternate if wins else competitor["peak_bytes"]
            yield dict(name=f"{release} + {item['name']}", release=release, allocation=item["name"],
                       stress_test=release.startswith("retain_through_next_allocation."),
                       window=label, event_id=hit["event_id"], peak_bytes=total,
                       delta_bytes=total-base_peak, release_only_delta_bytes=best["peak_bytes"]-base_peak,
                       allocation_only_delta_bytes=old["windows"][label]["peak_delta_bytes"],
                       headroom_bytes=best["peak_bytes"]-hit["peak_bytes"],
                       op=trigger["op"], phase=trigger["phase"],
                       trigger_changed=(trigger["op"], trigger["phase"]) != (pk["op"], pk["phase"]))
