"""Search is independent of model, hardware and graph representation."""
from itertools import product
import json

import pytest

from mempred import DeferredPeak, InvalidConfiguration, UnmodeledConfiguration, optimize_configurations


def test_pending_peaks_guide_search_but_never_set_cutoffs_or_win_rankings():
    def predict(c):
        peak = c["x"]
        return DeferredPeak(dict(framework="a", lower_bound_bytes=peak, uses_offload=False),
                            lambda: dict(peak_bytes=peak, recommendation_eligible=peak > 1,
                                         cost_proxy={"cost": peak}))

    args = dict(space={"framework": ["a"], "x": [1, 40, 50]}, fixed={}, predict=predict, top_k=1,
                group_by="framework", partition_by="framework")
    first = optimize_configurations(**args, budget=1)
    assert first["best"] is first["minimum_evaluated_id"] is None
    assert first["group_minimum_ids"] == {} and not first["top_ids"]
    assert first["allocation"]["branches"][0]["minimum_evaluated_peak_bytes"] is None
    r = optimize_configurations(**args, resume_from=json.loads(json.dumps(first)))
    assert r["evaluated"] == 2 and r["pruned"] == 1 and r["feedback"]
    assert r["review_required_ids"] == [0] and not r["complete"]
    assert r["best"]["peak_bytes"] == 40 and r["minimum_evaluated_id"] == 1
    assert r["allocation"]["branches"][0]["minimum_evaluated_peak_bytes"] == 40
    assert set(r["recommendations"].values()) == {1}
    assert r["group_minimum_ids"] == {"a": 1} and r["top_ids"] == [1]
    assert set(r["solutions"]) == {"1"}


def test_partition_budget_and_independent_feedback():
    space = {"framework": list("abcd"), "x": list(range(100))}

    def predict(c):
        return {"peak_bytes": (10 + c["x"] if c["framework"] == "a" else 500 - c["x"]),
                "framework": c["framework"]}

    args = dict(partition_by="framework", group_by="framework", budget=100)
    r = optimize_configurations({}, space, predict, **args)
    assert r["allocation"]["base_quota"] == 10
    assert [t["framework"] for t in r["history"][:40]] == list("abcd") * 10
    counts = {b["name"]: b["evaluated"] for b in r["allocation"]["branches"]}
    assert sum(counts.values()) == 100 and min(counts.values()) > 10
    assert counts["a"] > max(counts[k] for k in "bcd")
    assert {p["axis"] for p in r["feedback"]} == {"x"}
    assert {p["framework"]: p["mean_saving_bytes"] for p in r["feedback"]
            if (p["from_index"], p["to_index"]) == (0, 1)} == {"a": -1, "b": 1, "c": 1, "d": 1}
    assert set(r["group_minimum_ids"]) == set("abcd")


@pytest.mark.parametrize("signal", ["decline", "potential"])
def test_partition_scheduler_uses_more_than_best_peak(signal):
    space = {"family": ["flat", "promising"], "x": list(range(10))}

    def predict(c):
        if signal == "decline" and c["family"] == "promising" and c["x"] == 0:
            return 200
        return 100

    def priority(row, key, old, new):
        promising = signal == "potential" and row["choice"]["family"] == "promising"
        return (50 if promising else 100), 0

    r = optimize_configurations({}, space, predict, partition_by="family", priority_fn=priority, budget=10)
    assert r["allocation"]["base_quota"] == 2
    assert r["history"][4]["allocation_phase"] == "adaptive"
    assert r["history"][4]["choice"]["family"] == "promising"


def test_partition_resume_and_exhaustion_with_rejections():
    space = {"family": ["small", "large"], "x": list(range(20))}
    args = dict(partition_by="family", is_valid=lambda c: c["family"] == "large" or c["x"] == 0)
    predict = lambda c: 10 + c["x"]
    start = optimize_configurations({}, space, predict, **args, budget=3)
    r = optimize_configurations({}, space, predict, **args, budget=15, resume_from=json.loads(json.dumps(start)))
    assert r["reused"] == 3 and r["predict_calls"] == 12
    assert [b["evaluated"] for b in r["allocation"]["branches"]] == [1, 14]
    full = optimize_configurations({}, space, predict, **args, resume_from=r)
    assert full["complete"] and full["evaluated"] == 21 and full["rejected"] == 19
    assert sum(b["attempted"] for b in full["allocation"]["branches"]) == 40


def test_partition_can_cross_invalid_origin_without_starving_other_branches():
    def predict(c):
        if c["family"] == "missing":
            raise UnmodeledConfiguration("not yet modeled")
        return 10 if c["family"] == "delayed" else 100

    space = {"family": ["missing", "delayed", "available"], "x": list(range(100))}
    r = optimize_configurations({}, space, predict, budget=9, attempt_limit=30, partition_by="family",
                                is_valid=lambda c: c["family"] != "delayed" or c["x"] != 0)
    assert r["evaluated"] == 9 and r["unresolved"] and r["prefiltered"]
    assert r["best"]["choice"]["family"] == "delayed"
    assert r["allocation"]["branches"][2]["evaluated"] >= 1


def test_adaptive_trials_follow_feedback_ahead_of_untried_seeds():
    space = {"family": ["first", "second"], "x": [0, 1, 2]}
    r = optimize_configurations({}, space, lambda c: 100, budget=3, partition_by="family",
                                priority_fn=lambda row, key, old, new: (100 - new, 0),
                                seeds=[("x", (0, 1), 1), ("x", (1, 1), 1)])
    assert r["history"][2]["choice"]["x"] == 2
    assert r["history"][2]["allocation_phase"] == "adaptive"


def test_group_minimum_survives_global_pruning_and_resume():
    def predict(choice):
        peak = choice["cost"]
        return DeferredPeak(dict(framework="a" if peak < 50 else "b", lower_bound_bytes=peak,
                                 uses_offload=False), lambda: peak)

    space = {"cost": [10, 100, 80, 200]}
    args = dict(group_by="framework", top_k=1)
    start = optimize_configurations({}, space, predict, budget=2, **args)
    result = optimize_configurations({}, space, predict, resume_from=start, **args)
    assert result["best"]["peak_bytes"] == 10
    assert result["reused"] == 2 and result["pruned"] == 1
    assert {k: result["solutions"][str(i)]["peak_bytes"] for k, i in
            result["group_minimum_ids"].items()} == {"a": 10, "b": 80}


def test_single_input_fixed_requirements_and_unique_points():
    fixed = {"model": "example", "task": {"scope": "full"}, "batch": 32}
    space = {"placement": ["left", "right", "left"], "degree": [1, 2, 4]}
    calls = []

    def predict(config):
        assert config["task"].pop("scope") == "full" and config["batch"] == 32
        point = config["placement"], config["degree"]
        calls.append(point)
        if point == ("left", 2):
            raise InvalidConfiguration("incompatible")
        return max(100 // config["degree"], 10 if point[0] == "right" else 80)

    report = optimize_configurations(fixed, space, predict)
    assert sorted(calls) == sorted(product(["left", "right"], [1, 2, 4]))
    assert report["complete"] and report["rejected"] == 1
    assert report["best"]["config"] == {**fixed, "placement": "right", "degree": 4}
    assert report["best"]["peak_bytes"] == 25
    assert report["recommendations"]["balanced"] is None
    assert report["recommendations"]["no_offload"] is None
    with pytest.raises(ValueError, match="disjoint"):
        optimize_configurations(fixed, {"batch": [4]}, predict)


def test_unknown_does_not_claim_optimality_or_hide_neighbors():
    def predict(config):
        if config["a"] != config["b"]:
            raise UnmodeledConfiguration("missing rule")
        return 200 if config["a"] else 400

    report = optimize_configurations({}, {"a": [False, True], "b": [False, True]}, predict)
    assert report["best"]["peak_bytes"] == 200
    assert report["remaining"] == 0 and report["unresolved"] == 2 and report["rejected"] == 0
    assert report["stop_reason"] == "unresolved" and not report["complete"]


def test_strict_bound_protects_secondary_recommendations_and_ties():
    calls = []

    def predict(config):
        index = config["i"]
        peak = [100, 210, 110, 100, 400][index]

        def simulate():
            calls.append(index)
            return {"peak_bytes": peak, "cost_proxy": {"cost": abs(index - 2)}}

        return DeferredPeak({"uses_offload": index != 1, "lower_bound_bytes": peak}, simulate)

    result = optimize_configurations({}, {"i": list(range(5))}, predict, top_k=1)
    assert calls == [0, 1, 2, 3]
    assert result["pruned"] == 1 and result["complete"]
    assert result["recommendations"] == {"minimum": 0, "no_offload": 1, "balanced": 2}


def test_predictor_errors_propagate():
    def broken(config):
        raise ValueError("internal error")

    with pytest.raises(ValueError, match="internal error"):
        optimize_configurations({}, {}, broken)
    with pytest.raises(TypeError):
        optimize_configurations({}, {}, lambda _: -1)
    with pytest.raises(TypeError, match="new prediction fields"):
        optimize_configurations({}, {}, lambda _: {"peak_bytes": 1, "choice": {}})


def test_prefilter_uses_fixed_fields_and_keeps_disconnected_islands():
    calls = []

    def predict(config):
        calls.append(config)
        return 100 - config["x"]

    report = optimize_configurations(
        {"total": 2}, {"x": [0, 1, 2], "y": [0, 1, 2]}, predict,
        is_valid=lambda c: c["x"] + c["y"] == c["total"] or "bad sum")
    assert report["complete"] and report["best"]["choice"] == {"x": 2, "y": 0}
    assert len(calls) == report["predict_calls"] == 3
    assert report["screened"] == report["prefiltered"] == report["rejected"] == 6
    assert all(x.get("rejected", "bad sum") == "bad sum" for x in report["history"])


@pytest.mark.parametrize("greybox", [False, True])
def test_feedback_deprioritizes_a_failed_change_in_another_context(greybox):
    def predict(c):
        return 1000 - 200 * c["b"] - 100 * c["c"]

    def priority(row, key, old, new):
        saving = {"a": 120, "b": 110, "c": 100}[key] if new else 0
        return row["peak_bytes"] - saving, saving

    report = optimize_configurations({}, dict.fromkeys("abc", [0, 1]), predict, budget=4,
                                     priority_fn=priority if greybox else None)
    assert [r["changed_axis"] for r in report["history"]] == [None, "a", "b", "c"]
    assert report["best"]["peak_bytes"] == 700
    assert {f["axis"]: f["mean_saving_bytes"] for f in report["feedback"]} == {"a": 0, "b": 200, "c": 100}


def test_reusable_resolution_is_scoped_and_recomputes_every_point():
    calls = []
    resolutions = []

    def predict(config):
        def simulate():
            raise UnmodeledConfiguration("missing decomposition")
        return DeferredPeak({"source": "old"}, simulate)

    def resolve(config, error):
        family = config["family"]
        resolutions.append(family)
        assert str(error) == "missing decomposition"

        def replacement(c):
            assert c["family"] == family
            calls.append(c)
            return {"source": family, "peak_bytes": family * 100 + c["width"]}
        return replacement

    r = optimize_configurations({}, {"family": [2, 1], "width": [3, 1, 2]}, predict,
                                resolve=resolve, mechanism_key=lambda c: c["family"])
    assert sorted(resolutions) == [1, 2] and len(calls) == r["evaluated"] == 6
    assert r["best"]["peak_bytes"] == 101 and r["predict_calls"] == 8
    assert all(row["source"] == row["choice"]["family"] for row in r["history"])


def test_resume_after_external_resolution_retries_only_missing_points():
    fixed = {"cards": 4}
    space = {"runtime": ["known", "custom"], "layers": [(), ("a",)]}
    calls = []

    def first(config):
        if config["runtime"] == "custom":
            raise UnmodeledConfiguration("unknown runtime")
        return 100

    pause = optimize_configurations(fixed, space, first, stop_on_unresolved=True)
    assert pause["stop_reason"] == "unresolved_pause" and pause["unresolved_ids"] == [1]
    saved = json.loads(json.dumps(pause))

    def predict(config):
        calls.append(config)
        return 100 if config["runtime"] == "known" else 50 + len(config["layers"])

    resumed = optimize_configurations(fixed, space, predict, resume_from=saved)
    assert resumed["complete"] and resumed["reused"] == 1 and len(calls) == 3
    assert calls[0]["runtime"] == "custom" and calls[0]["layers"] == ()
    assert resumed["best"]["peak_bytes"] == 50
    assert saved == json.loads(json.dumps(pause))
    with pytest.raises(ValueError, match="same workload"):
        optimize_configurations({"cards": 8}, space, predict, resume_from=saved)
    saved["history"][0]["peak_bytes"] = 1
    with pytest.raises(ValueError, match="modified"):
        optimize_configurations(fixed, space, predict, resume_from=saved)


def test_resolution_failure_pauses_without_retry_loop():
    def missing(config):
        raise UnmodeledConfiguration("need rule")

    result = optimize_configurations({}, {}, missing, stop_on_unresolved=True, resolve=lambda c, e: missing)
    assert result["predict_calls"] == 2 and result["unresolved"] == 1 and not result["complete"]


def test_resume_budget_is_cumulative_and_reconstructs_feedback():
    space = dict.fromkeys("abcd", [1, 0, 2])

    def predict(config):
        return 100 + sum(i * v for i, v in enumerate(config.values()))

    partial = optimize_configurations({}, space, predict, budget=9)
    resumed = optimize_configurations({}, space, predict, resume_from=partial, budget=17)
    fresh = optimize_configurations({}, space, predict, budget=17)
    assert resumed["history"] == fresh["history"]
    assert resumed["reused"] == 9 and resumed["predict_calls"] == 8
    with pytest.raises(ValueError, match="cumulative"):
        optimize_configurations({}, space, predict, resume_from=partial, budget=8)


def test_linked_changes_are_not_credited_to_one_axis():
    result = optimize_configurations({}, {"a": [0, 1], "b": [0, 1]}, lambda c: 100 - 50 * c["a"] * c["b"],
                                     linked=lambda c: [("a", (1, 1))], budget=2)
    assert result["best"]["peak_bytes"] == 50
    assert result["feedback"] == []


def test_resume_across_unresolved_and_filtered_points():
    def predict(config):
        if config["x"] == config["y"] == 0:
            raise UnmodeledConfiguration("needs support")
        return 100

    def valid(c):
        return c["x"] == c["y"]

    space = {"x": [0, 1], "y": [0, 1]}
    partial = optimize_configurations({}, space, predict, is_valid=valid)
    result = optimize_configurations({}, space, lambda c: 90, is_valid=valid, resume_from=partial)
    assert result["complete"] and result["reused"] == 1 and result["predict_calls"] == 1
    assert result["best"]["peak_bytes"] == 90 and result["prefiltered"] == 2
    with pytest.raises(ValueError, match="Feasibility"):
        optimize_configurations({}, space, predict, is_valid=lambda c: True, resume_from=partial)
