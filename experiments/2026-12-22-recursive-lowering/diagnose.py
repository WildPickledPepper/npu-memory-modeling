"""Post-score counterfactuals. Never write into the frozen prediction tree."""
import csv
import json
from pathlib import Path
import runpy
import sys

validate_control = runpy.run_path(str(Path(__file__).with_name("verify.py")))["validate_control"]


def run(root, output):
    validate_control(root)
    from mempred import prepare_prediction_context, prepare_candidate, predict_rank
    from mempred.graph_patch import check_flow
    from mempred import ModelGraphSpec

    rows = []
    for group, number in (("g04", 55), ("g04", 60), ("g10", 136)):
        folder = root / group / str(number)

        def load(key):
            return json.loads((folder / (key + ".json")).read_bytes())

        draft = load("draft")
        final = load("revised")
        if group == "g04":
            before = {b["name"]: b for b in draft["blocks"]}
            after = {b["name"]: b for b in final["blocks"]}
            sites = {k for k in after if k.startswith("layer.") and any(
                n["op"] == "flash_attention" for n in after[k]["ops"])}
            assert sites and all(before[k]["inputs"] == after[k]["inputs"] and
                                 before[k]["outputs"] == after[k]["outputs"] for k in sites)
            assert load("plan") == load("revised_plan") and load("options") == load("used_options")
            for name in sites:
                for key in ("checkpoint", "wrap_unit"):
                    assert before[name].get(key) == after[name].get(key)
            for vision in (False, True):
                for attention in (False, True):
                    graph = load("revised" if vision else "draft")
                    graph["blocks"] = [(after if attention else before)[b["name"]] if b["name"] in sites else b
                                       for b in graph["blocks"]]
                    rows.append((number, f"visual_and_manifest={vision},attention_revision={attention}",
                                 graph, load("plan")))
        else:
            assert {k for k in load("plan") if load("plan")[k] != load("revised_plan")[k]} == {"pp_schedule"}
            for schedule in ("fill_drain", "1f1b"):
                for dropout in (False, True):
                    rows.append((number, f"schedule={schedule},residual_dropout={dropout}",
                                 final if dropout else draft, dict(load("plan"), pp_schedule=schedule)))
        for i, (case, variant, graph, plan) in enumerate(rows[-4:]):
            check_flow(ModelGraphSpec.from_dict(graph))
            ctx = prepare_prediction_context(graph, plan, facts=load("facts"), evidence_root=root/"input")
            point = prepare_candidate(ctx, load("options"), rank=0)
            pred = predict_rank(point, rank=0, quick=True)
            peak = pred.steady_peak
            assert pred.rank == 0 and peak["step"] == 3 and pred.metric_scope == "logical_device_allocated_bytes"
            if i == 0:
                assert peak["peak_bytes"] == json.loads((root/"control"/f"{case}.json").read_bytes())["peak_B"]
            if i == 3:
                assert peak["peak_bytes"] == load("prediction/seal")["steady_peak_bytes"]
            rows[-4+i] = dict(id=case, variant=variant, rank=pred.rank, physical_device=pred.device_id,
                              step=peak["step"], peak_B=peak["peak_bytes"], trigger=peak["op"])
            print(case, variant, round(peak["peak_bytes"]/2**30, 5), peak["op"], flush=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
