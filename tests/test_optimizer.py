"""Search is independent of model, hardware and graph representation."""
from itertools import product

import pytest

from mempred import DeferredPeak, InvalidConfiguration, UnmodeledConfiguration, optimize_configurations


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
