"""Deterministic minimax search. The predictor owns all execution details."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import heapq
import json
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
    reserved = {"rejected", "unresolved", "pruned_above_bytes", "within_capacity",
                "prefiltered", "peak_delta_from_parent_bytes"}
    if preliminary:
        reserved.add("peak_bytes")
    if not isinstance(values, dict) or (reserved | row.keys()) & values.keys():
        raise TypeError("Predictor output must be a dictionary of new prediction fields")
    row.update(values)


def _digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class _Feedback:
    """Estimate savings from pairs differing in exactly one coordinate."""

    def __init__(self):
        self.peaks = {}
        self.changes = {}
        self.by_start = {}

    def observe(self, point, peak, widths):
        self.peaks[point] = peak
        for j, width in enumerate(widths):
            for other in range(width):
                if other == point[j]:
                    continue
                previous = self.peaks.get(point[:j] + (other,) + point[j+1:])
                if previous is None:
                    continue
                for a, b, delta in ((other, point[j], previous - peak), (point[j], other, peak - previous)):
                    for table, key in ((self.changes, (j, a, b)), (self.by_start, (j, a))):
                        total, n = table.get(key, (0, 0))
                        table[key] = total + delta, n + 1

    def priority(self, j, old, new, peak, prior):
        total, n = self.changes.get((j, old, new), (0, 0))
        if prior is not None:
            # One prior observation. An unproductive change loses weight,
            # but remains reachable and can never cause bound pruning.
            return (prior + n * peak - total) // (n + 1) if n else prior
        if not n:
            # Explore untouched axes ahead of repeatedly neutral moves.
            total, n = self.by_start.get((j, old), (0, 0))
            if not n:
                return peak
            total //= 2
        return peak - total // n + int(total == 0)


class _Branch:
    """One independent frontier. Only the scheduler compares branches."""

    def __init__(self, name):
        self.name = name
        self.queue = []
        self.seeds = []
        self.feedback = _Feedback()
        self.minima = []
        self.eligible_minimum = None
        self.attempts = 0

    def observe(self, point, peak, widths):
        self.feedback.observe(point, peak, widths)
        self.minima.append(min(peak, self.minima[-1]) if self.minima else peak)

    def score(self, best):
        # Normalized signals, used only for ordering. Seed priorities are
        # ordinal, so only a generated neighbor can estimate further savings.
        current = self.minima[-1]
        earlier = self.minima[-4] if len(self.minima) >= 4 else self.minima[0]
        _, priority, _, _, parent, _, _ = self.queue[0]
        quality = (best + 1) / (current + 1)
        decline = (earlier - current) / max(1, earlier)
        potential = 0
        if parent is not None and math.isfinite(priority):
            potential = max(0, current - max(0, priority)) / max(1, current)
        return 0.6 * quality + 0.2 * decline + 0.2 * potential


def _select_branch(branches, seen, quota, evaluated):
    ready = []
    for branch in branches:
        for queue in (branch.queue, branch.seeds):
            while queue and queue[0][3] in seen:
                heapq.heappop(queue)
        if branch.queue:
            ready.append(branch)
    if not ready:
        return None, None
    if len(branches) == 1:
        return ready[0], None
    # Do not spend the entire attempt limit on one blocked branch. Give an
    # invalid starting point a chance to reach its first valid neighbor.
    progressing = [b for b in ready if b.attempts - len(b.minima) <= evaluated]
    viable = [b for b in ready if not b.queue[0][0]]
    ready = [b for b in progressing if not b.queue[0][0] or not b.minima] or viable or ready
    least = min(ready, key=lambda b: (len(b.minima), b.attempts))
    if quota is None or len(least.minima) < quota:
        return least, "round_robin" if quota is None else "base"
    # Reserve one in four additional simulations for a less tried branch.
    if (evaluated - quota * len(branches)) % 4 == 3:
        return least, "explore"
    best = min(b.minima[-1] for b in branches if b.minima)
    return max(ready, key=lambda b: (b.score(best), -len(b.minima), -b.attempts)), "adaptive"


def optimize_configurations(fixed, space, predict, *, budget=None, capacity_bytes=None, top_k=5,
                            prune=True, attempt_limit=None, priority_fn=None, linked=None, seeds=(),
                            is_valid=None, resume_from=None, stop_on_unresolved=False,
                            resolve=None, mechanism_key=None, context_id=None, group_by=None,
                            partition_by=None, omit_values=None, review_pending=None):
    """Minimize the peak returned by predict(config) over a discrete space.

    fixed and space are disjoint. Return peak bytes (maximum over ranks and
    events), a dict with peak_bytes, or DeferredPeak for safe early pruning.
    Raise InvalidConfiguration or UnmodeledConfiguration for individual
    points. Optional uses_offload and cost_proxy enable secondary rankings.

    is_valid(config) may return False or a rejection reason before prediction.
    group_by names a prediction field whose feasible group minima must also
    survive pruning. Provide it in DeferredPeak metadata for early pruning.
    partition_by splits a search axis into independently guided queues with
    a shared simulation budget. Each queue must be reachable from its seeds.
    omit_values names axis values that mean "inherit" by omitting that key
    from the actual prediction input, including saved choices and retries.
    Predictions with recommendation_eligible=False still guide exploration,
    but cannot set pruning thresholds or win any ranking.
    review_pending(history, pending_ids) may return rechecked rows by ID after
    exploration. Their numerical objective must be unchanged.
    resolve(config, error) may supply a predictor for the missing mechanism.
    It is reused only within this run and only for an explicit mechanism_key.
    For an external agent, pause on unresolved and resume with the saved
    report and a predictor extended for the missing points. Budgets are
    cumulative. Change context_id whenever previously scored behavior changes.
    """
    if not isinstance(fixed, dict) or not isinstance(space, dict) or fixed.keys() & space.keys():
        raise ValueError("Fixed requirements and search axes must be disjoint dictionaries")
    for name, value in (("budget", budget), ("capacity_bytes", capacity_bytes),
                        ("attempt_limit", attempt_limit), ("top_k", top_k)):
        if (value is not None or name == "top_k") and (type(value) is not int or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
    if type(stop_on_unresolved) is not bool:
        raise ValueError("stop_on_unresolved must be a boolean")
    if review_pending and resume_from is not None:
        raise ValueError("Continue the review batch instead of resuming an earlier ranking")
    axes = {}
    for k, values in space.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{k} requires a non-empty list")
        axes[k] = []
        for v in values:
            if not any(type(v) is type(x) and v == x for x in axes[k]):
                axes[k].append(v)
    keys = list(axes)
    if omit_values is None:
        omit_values = {}
    if not isinstance(omit_values, dict) or omit_values.keys() - axes.keys():
        raise ValueError("omit_values requires declared search axes")
    key_index = {key: j for j, key in enumerate(keys)}
    widths = tuple(map(len, axes.values()))
    size = math.prod(widths)
    if partition_by is not None and partition_by not in axes:
        raise ValueError("partition_by must name a search axis")
    split = key_index[partition_by] if partition_by is not None else None
    branches = [_Branch(name) for name in (axes[partition_by] if split is not None else [None])]
    quota = None if budget is None else max(1, 2 * budget // (5 * len(branches)))

    def branch_at(point):
        return branches[point[split] if split is not None else 0]

    serial = count()
    seen = set()
    queued = {}
    # Include axis order because it controls deterministic tie breaking.
    try:
        inputs = [1, fixed, list(axes.items()), capacity_bytes, top_k, prune, is_valid is not None, context_id]
        if group_by is not None:
            inputs.append(group_by)
        if split is not None:
            inputs.append({"partition_by": partition_by, "scheduler": 1})
        if omit_values:
            inputs.append({"omit_values": omit_values})
        signature = _digest(inputs)
    except (ValueError, TypeError):
        signature = None  # Opaque Python values can be searched in memory only.
    if mechanism_key is not None and resolve is None:
        raise ValueError("mechanism_key requires resolve")
    invalid = {}
    predictors = {}
    predict_calls = resolutions = reused = 0

    def choice_at(point):
        return {k: axes[k][i] for k, i in zip(keys, point)
                if k not in omit_values or type(axes[k][i]) is not type(omit_values[k])
                or axes[k][i] != omit_values[k]}

    def check(point):
        if is_valid is None or point in queued:
            return
        verdict = is_valid(deepcopy({**fixed, **choice_at(point)}))
        if verdict is False or (isinstance(verdict, str) and verdict):
            invalid[point] = verdict or "Infeasible configuration"
        elif verdict is not True and verdict is not None and verdict != "":
            raise TypeError("is_valid must return a boolean, None, or rejection string")

    def enqueue(point, priority, parent=None, axis=None, exposed=0):
        if point in seen or point in invalid or (point in queued and priority >= queued[point]):
            return
        check(point)
        if point in invalid:
            priority = math.inf
        # Keep invalid points as a last resort to cross disconnected regions.
        queued[point] = priority
        heapq.heappush(branch_at(point).queue, (point in invalid, priority, next(serial), point, parent, axis, exposed))

    history = []
    winners = []
    best_score = no_host_score = None
    scores = {}
    pending_scores = {}
    group_scores = {}
    evaluated = pruned = unresolved = 0
    paused_on_unresolved = False

    def register_evaluated(row, point):
        nonlocal evaluated
        evaluated += 1
        rid = row["id"]
        parent = row.get("parent")
        if parent is not None and "peak_bytes" in history[parent]:
            row["peak_delta_from_parent_bytes"] = row["peak_bytes"] - history[parent]["peak_bytes"]
        branch = branch_at(point)
        branch.observe(point, row["peak_bytes"], widths)
        row["within_capacity"] = capacity_bytes is None or row["peak_bytes"] <= capacity_bytes
        score = (row["peak_bytes"], row.get("cpu_resident_bytes_per_rank_max", 0),
                 row.get("grad_accum_steps", 1), point)
        if row.get("recommendation_eligible", True) is not True:
            pending_scores[rid] = score
            return
        rank_evaluated(row, branch, score)

    def rank_evaluated(row, branch, score):
        nonlocal best_score, no_host_score
        rid = row["id"]
        if branch.eligible_minimum is None or row["peak_bytes"] < branch.eligible_minimum:
            branch.eligible_minimum = row["peak_bytes"]
        scores[rid] = score
        if row["within_capacity"]:
            if group_by is not None:
                group = row[group_by]
                if group not in group_scores or score < group_scores[group][0]:
                    group_scores[group] = (score, rid)
            if best_score is None or score < best_score:
                best_score = score
            if row.get("uses_offload") is False and (no_host_score is None or score < no_host_score):
                no_host_score = score
            winners.append((score, rid))
            winners.sort()
            del winners[top_k:]

    def expand_from(row, point):
        branch = branch_at(point)

        def schedule(key, neighbor):
            if branch_at(neighbor) is not branch or neighbor in seen or neighbor in invalid:
                return
            j = key_index[key]
            weight = 0
            if "peak_bytes" not in row:
                priority = math.inf
            else:
                prior = None
                if priority_fn:
                    prior, weight = priority_fn(row, key, axes[key][point[j]], axes[key][neighbor[j]])
                if neighbor[:j] == point[:j] and neighbor[j+1:] == point[j+1:]:
                    priority = branch.feedback.priority(j, point[j], neighbor[j], row["peak_bytes"], prior)
                else:
                    priority = prior if prior is not None else row["peak_bytes"]
            enqueue(neighbor, priority, row["id"], key, weight)

        if linked and "peak_bytes" in row:
            for changed, neighbor in linked({**omit_values, **row["choice"]}):
                schedule(changed, neighbor)
        for j, key in enumerate(keys):
            if j == split:
                continue
            for i in range(widths[j]):
                if i != point[j]:
                    schedule(key, point[:j] + (i,) + point[j + 1:])

    def seed(point, priority, axis=None):
        # Trial ordering applies during coverage only. Ordinary expansion
        # can still give the same point a prediction-based priority.
        if len(branches) > 1:
            enqueue(point, math.inf, axis=axis)
            if point not in invalid:
                heapq.heappush(branch_at(point).seeds, (False, priority, next(serial), point, None, axis, 0))
        else:
            enqueue(point, priority, axis=axis)

    origin = (0,) * len(keys)
    seed(origin, 0)
    for axis, neighbor, priority in seeds:
        seed(neighbor, priority, axis)
    if split is not None:
        for i in range(1, len(branches)):
            seed(origin[:split] + (i,) + origin[split+1:], 0, partition_by)

    attempt_limit = attempt_limit or size
    if resume_from is not None:
        if not isinstance(resume_from, dict) or signature is None or resume_from.get("search_id") != signature:
            raise ValueError("resume_from requires a report for the same workload, axes and constraints")
        previous = resume_from.get("history")
        if not isinstance(previous, list) or _digest(previous) != resume_from.get("history_sha256"):
            raise ValueError("Invalid or modified resume history")
        if budget is not None and budget < sum("peak_bytes" in r for r in previous):
            raise ValueError("The cumulative budget is smaller than the saved evaluation count")
        if attempt_limit < len(previous):
            raise ValueError("The attempt limit is smaller than the saved history")
        # Rebuild the frontier in visit order to restore feedback and tie breaks.
        # JSON changes tuples to lists, so restore choices from axis indices.
        ids = {}
        for prior in previous:
            point = tuple(prior["point"])
            parent = ids.get(prior["parent"])
            if "unresolved" in prior:
                enqueue(point, -math.inf, parent, prior["changed_axis"], prior["targeted_bytes"])
                continue
            check(point)
            if (point in invalid) != bool(prior.get("prefiltered")):
                raise ValueError("Feasibility changed since the saved search")
            seen.add(point)
            branch_at(point).attempts += 1
            ids[prior["id"]] = len(history)
            row = dict(deepcopy(prior), id=len(history), choice=choice_at(point), parent=parent, point=point)
            if "peak_bytes" in row:
                register_evaluated(row, point)
                reused += 1
            elif "pruned_above_bytes" in row:
                pruned += 1
            history.append(row)
            expand_from(row, point)

    def evaluate(row, predictor, config):
        nonlocal predict_calls, pruned
        predict_calls += 1
        result = predictor(deepcopy(config))
        bound = 0
        if isinstance(result, DeferredPeak):
            _record(row, result.metadata, preliminary=True)
            bound = _bytes(row.get("lower_bound_bytes", 0))
        offload = row.get("uses_offload")
        # A bound must rule out ALL requested results. Keep ties for secondary ranking.
        cutoff = capacity_bytes
        if cutoff is None and best_score and len(winners) == top_k and (offload is True or no_host_score):
            cutoff = max(best_score[0] * 11 // 10, winners[-1][0][0], 0 if offload else no_host_score[0])
            if group_by is not None:
                incumbent = group_scores.get(row.get(group_by))
                cutoff = max(cutoff, incumbent[0][0]) if incumbent else None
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

    def evaluate_with_resolution(row, config):
        nonlocal resolutions
        key = mechanism_key(deepcopy(config)) if mechanism_key else None
        if resolve is None:
            evaluate(row, predict, config)
            return
        attempt = row.copy()
        try:
            evaluate(attempt, predictors.get(key, predict), config)
        except UnmodeledConfiguration as exc:
            if resolve is None or key in predictors:
                raise
            replacement = resolve(deepcopy(config), exc)
            if replacement is None:
                raise
            if not callable(replacement):
                raise TypeError("resolve must return a predictor or None")
            resolutions += 1
            # Retry once with fresh metadata. Never reuse another point's peak.
            evaluate(row, replacement, config)
            if key is not None:
                predictors[key] = replacement
        else:
            row.update(attempt)

    while (budget is None or evaluated < budget) and len(history) < attempt_limit:
        branch, phase = _select_branch(branches, seen, quota, evaluated)
        if branch is None:
            break
        take_seed = branch.seeds and phase != "adaptive" and branch.queue[0][1] != -math.inf
        _, _, _, point, parent, axis, exposed = heapq.heappop(branch.seeds if take_seed else branch.queue)
        branch.attempts += 1
        seen.add(point)
        choice = choice_at(point)
        config = {**fixed, **choice}
        row = dict(id=len(history), choice=choice, parent=parent, changed_axis=axis,
                   targeted_bytes=exposed, point=point)
        if phase:
            row["allocation_phase"] = phase
        if point in invalid:
            row.update(rejected=invalid[point], prefiltered=True)
        else:
            try:
                evaluate_with_resolution(row, config)
            except UnmodeledConfiguration as exc:
                row["unresolved"] = str(exc)
                unresolved += 1
                paused_on_unresolved = stop_on_unresolved
            except InvalidConfiguration as exc:
                row["rejected"] = str(exc)
            else:
                if "peak_bytes" in row:
                    register_evaluated(row, point)
        history.append(row)
        if paused_on_unresolved:
            break
        expand_from(row, point)
    if review_pending:
        signature = None  # Review receipts must be validated again on each run.
        updates = review_pending(history, sorted(pending_scores, key=pending_scores.get))
        for rid, checked in updates.items():
            if rid not in pending_scores or checked.get("peak_bytes") != history[rid]["peak_bytes"]:
                raise ValueError("Review changed the objective. Start a fresh search with revised inputs.")
            row = history[rid]
            predict_calls += 1
            row.update(checked)
            if row.get("recommendation_eligible") is True:
                rank_evaluated(row, branch_at(row["point"]), pending_scores.pop(rid))
    exhausted = len(history) == size
    stop_reason = ("unresolved_pause" if paused_on_unresolved else
                   ("unresolved" if unresolved else "review_required" if pending_scores else "complete") if exhausted else
                   "simulation_budget" if evaluated == budget else "attempt_limit")
    report = {
        "objective": "minimize maximum logical allocated bytes across all ranks and events",
        "attempt_limit": attempt_limit,
        "stop_reason": stop_reason,
        "capacity_bytes": capacity_bytes, "budget": budget, "axes": axes, "space_size": size, "evaluated": evaluated,
        "pruned": pruned, "rejected": len(history) - evaluated - pruned - unresolved,
        "unresolved": unresolved, "remaining": size - len(history),
        "complete": exhausted and not unresolved and not pending_scores,
        "review_required_ids": sorted(pending_scores, key=pending_scores.get),
        "top_ids": [i for _, i in winners], "unresolved_ids": [r["id"] for r in history if "unresolved" in r],
        "history": history, "search_id": signature,
        "predict_calls": predict_calls, "reused": reused, "resolutions": resolutions,
        "prefiltered": sum(bool(r.get("prefiltered")) for r in history),
        "screened": len(invalid),
        "feedback": [
            {"axis": keys[j], "from_index": a, "to_index": b, "pairs": n, "mean_saving_bytes": total // n,
             **({partition_by: branch.name} if split is not None else {})}
            for branch in branches
            for (j, a, b), (total, n) in sorted(branch.feedback.changes.items()) if a < b
        ],
        "best": None, "minimum_evaluated_id": None,
    }
    if split is not None:
        report["allocation"] = {
            "axis": partition_by, "base_quota": quota,
            "branches": [{"name": b.name, "evaluated": len(b.minima), "attempted": b.attempts,
                          "minimum_evaluated_peak_bytes": b.eligible_minimum}
                         for b in branches],
        }
    if signature is not None:
        try:
            report["history_sha256"] = _digest(history)
        except (ValueError, TypeError):
            report["search_id"] = None
    if scores:
        minimum = min(scores, key=scores.get)
        report["minimum_evaluated_id"] = minimum
        report["minimum_evaluated_peak_bytes"] = scores[minimum][0]
    if group_by is not None:
        report["group_minimum_ids"] = {group: rid for group, (_, rid) in group_scores.items()}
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
    for i in dict.fromkeys([*recommendations.values(), *report.get("group_minimum_ids", {}).values()]):
        if i is not None:
            row = history[i]
            report["solutions"][str(i)] = {**row, "config": {**fixed, **row["choice"]}}
    if winners:
        report["best"] = report["solutions"][str(winners[0][1])]
    return report
