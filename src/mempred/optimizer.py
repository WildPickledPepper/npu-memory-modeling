"""Deterministic minimax search. The predictor owns all execution details."""
from copy import deepcopy
from dataclasses import dataclass
import heapq
from itertools import count
import math
from typing import Callable


class InvalidConfiguration(ValueError):
    """A known constraint rules out this point."""


class UnmodeledConfiguration(ValueError):
    """A legal implementation may exist but the predictor cannot score it."""


@dataclass(frozen=True)
class DeferredPeak:
    """Optional two-stage prediction. Only proven lower bounds may skip simulate."""
    metadata: dict
    simulate: Callable[[], dict]


def _bytes(value):
    if type(value) is not int or value < 0:
        raise TypeError("Expected a nonnegative integer byte count")
    return value


def _record(row, values, *, preliminary=False):
    reserved = {"rejected", "unresolved", "pruned_above_bytes", "within_capacity", "peak_delta_from_parent_bytes"}
    if preliminary:
        reserved.add("peak_bytes")
    if not isinstance(values, dict) or (reserved | row.keys()) & values.keys():
        raise TypeError("Predictor output must be a dictionary of new prediction fields")
    row.update(values)


def optimize_configurations(fixed, space, predict, *, budget=None, capacity_bytes=None, top_k=5,
                            prune=True, attempt_limit=None, priority_fn=None, linked=None, seeds=()):
    """Call predict(config) on distinct combinations of the declared axes.

    fixed and space are disjoint. Return peak bytes (maximum over ranks and
    events), a dict with peak_bytes, or DeferredPeak for safe early pruning.
    Raise InvalidConfiguration or UnmodeledConfiguration for individual
    points. Other errors propagate. Optional uses_offload and cost_proxy
    enable secondary recommendations. The first value per axis is the seed.
    """
    if not isinstance(fixed, dict) or not isinstance(space, dict) or fixed.keys() & space.keys():
        raise ValueError("Fixed requirements and search axes must be disjoint dictionaries")
    for name, value in (("budget", budget), ("capacity_bytes", capacity_bytes),
                        ("attempt_limit", attempt_limit), ("top_k", top_k)):
        if (value is not None or name == "top_k") and (type(value) is not int or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
    axes = {}
    for k, values in space.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{k} requires a non-empty list")
        axes[k] = []
        for v in values:
            if not any(type(v) is type(x) and v == x for x in axes[k]):
                axes[k].append(v)
    keys = list(axes)
    size = math.prod(map(len, axes.values()))
    queue = []
    serial = count()
    seen = set()
    queued = {}

    def enqueue(point, priority, parent=None, axis=None, exposed=0):
        if point in seen or (point in queued and priority >= queued[point]):
            return
        queued[point] = priority
        heapq.heappush(queue, (priority, next(serial), point, parent, axis, exposed))

    initial = (0,) * len(keys)
    enqueue(initial, 0)
    for axis, neighbor, priority in seeds:
        enqueue(neighbor, priority, None, axis)
    history = []
    winners = []
    best_score = no_host_score = None
    scores = {}
    evaluated = 0
    pruned = 0
    unresolved = 0
    attempt_limit = attempt_limit or size
    while queue and (budget is None or evaluated < budget) and len(history) < attempt_limit:
        _, _, point, parent, axis, exposed = heapq.heappop(queue)
        if point in seen:
            continue
        seen.add(point)
        choice = {key: axes[key][i] for key, i in zip(keys, point)}
        row = dict(id=len(history), choice=choice, parent=parent, changed_axis=axis, targeted_bytes=exposed)
        try:
            result = predict(deepcopy({**fixed, **choice}))
            bound = 0
            if isinstance(result, DeferredPeak):
                _record(row, result.metadata, preliminary=True)
                bound = _bytes(row.get("lower_bound_bytes", 0))
            offload = row.get("uses_offload")
            # A bound must rule out ALL requested results. Keep ties for secondary ranking.
            cutoff = capacity_bytes
            if cutoff is None and best_score and len(winners) == top_k and (offload is True or no_host_score):
                cutoff = max(best_score[0] * 11 // 10, winners[-1][0][0], 0 if offload else no_host_score[0])
            if prune and best_score and cutoff is not None and bound > cutoff:
                row["pruned_above_bytes"] = cutoff
                pruned += 1
            else:
                if isinstance(result, DeferredPeak):
                    result = result.simulate()
                if isinstance(result, int):
                    result = {"peak_bytes": result}
                if _bytes(result["peak_bytes"]) < bound:
                    raise AssertionError("Declared lower bound exceeds predicted peak")
                _record(row, result)
        except UnmodeledConfiguration as exc:
            row["unresolved"] = str(exc)
            unresolved += 1
        except InvalidConfiguration as exc:
            row["rejected"] = str(exc)
        else:
            if "peak_bytes" in row:
                evaluated += 1
                if parent is not None and "peak_bytes" in history[parent]:
                    row["peak_delta_from_parent_bytes"] = row["peak_bytes"] - history[parent]["peak_bytes"]
                row["within_capacity"] = capacity_bytes is None or row["peak_bytes"] <= capacity_bytes
                score = (row["peak_bytes"], row.get("cpu_resident_bytes_per_rank_max", 0),
                         row.get("grad_accum_steps", 1), point)
                scores[row["id"]] = score
                if row["within_capacity"]:
                    if best_score is None or score < best_score:
                        best_score = score
                    if row.get("uses_offload") is False and (no_host_score is None or score < no_host_score):
                        no_host_score = score
                    winners.append((score, row["id"]))
                    winners.sort()
                    del winners[top_k:]
        history.append(row)

        def schedule(key, neighbor):
            if "peak_bytes" not in row:
                priority, weight = math.inf, 0
            elif priority_fn is None:
                priority, weight = row["peak_bytes"], 0
            else:
                value = axes[key][neighbor[keys.index(key)]]
                priority, weight = priority_fn(row, key, choice[key], value)
            enqueue(neighbor, priority, row["id"], key, weight)

        if linked and "peak_bytes" in row:
            for changed, neighbor in linked(choice):
                schedule(changed, neighbor)
        # Cross invalid or unmodeled points to reach valid coupled changes.
        for j, key in enumerate(keys):
            for i in range(len(axes[key])):
                if i != point[j]:
                    schedule(key, point[:j] + (i,) + point[j + 1:])
    exhausted = len(history) == size
    report = {
        "objective": "minimize maximum logical allocated bytes across all ranks and events",
        "attempt_limit": attempt_limit,
        "stop_reason": (("unresolved" if unresolved else "complete") if exhausted else
                        "simulation_budget" if evaluated == budget else "attempt_limit"),
        "capacity_bytes": capacity_bytes, "budget": budget, "axes": axes, "space_size": size, "evaluated": evaluated,
        "pruned": pruned, "rejected": len(history) - evaluated - pruned - unresolved,
        "unresolved": unresolved, "remaining": size - len(history), "complete": exhausted and not unresolved,
        "top_ids": [i for _, i in winners], "history": history,
        "best": None, "minimum_evaluated_id": None,
    }
    if scores:
        minimum = min(scores, key=scores.get)
        report["minimum_evaluated_id"] = minimum
        report["minimum_evaluated_peak_bytes"] = scores[minimum][0]
    recommendations = dict(minimum=None, no_offload=None, balanced=None)
    if winners:
        limit = capacity_bytes or best_score[0] * 11 // 10
        feasible = [i for i in scores if scores[i][0] <= limit]
        balanced = None
        if all("cost_proxy" in history[i] for i in feasible):
            balanced = min(feasible, key=lambda i: (sum(history[i]["cost_proxy"].values()),
                                                     bool(history[i].get("uses_offload")), scores[i]))
        no_host = min((i for i in scores if scores[i] == no_host_score), default=None)
        recommendations.update(minimum=winners[0][1], no_offload=no_host, balanced=balanced)
        report["balanced_limit_bytes"] = limit
    report["recommendations"] = recommendations
    report["solutions"] = {}
    for i in dict.fromkeys(recommendations.values()):
        if i is not None:
            row = history[i]
            report["solutions"][str(i)] = {**row, "config": {**fixed, **row["choice"]}}
    if winners:
        report["best"] = report["solutions"][str(winners[0][1])]
    return report
