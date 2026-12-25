"""Link older drafts to the current source-equivalent inventory without altering their seals."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def identity(graph):
    fields = ("source_sha256", "model_config_sha256", "trainer_sha256")
    notes = dict(n.split("=", 1) for n in graph["manifest"]["notes"] if "=" in n)
    return tuple(notes[k] for k in fields)


def inputs(graph):
    return {x["name"].rsplit(".", 1)[-1].removeprefix("__"):
            tuple(graph["dims"].get(d, d) for d in x["shape"]) for x in graph["inputs"]}


def main(root, out):
    rows = []
    current = {p.parent.name: p.parent for p in (root/"r15").glob("g*/work/cases/*/graph.json")}
    for series in ("r11", "r12", "r13", "r14"):
        for path in sorted((root/series).rglob("revised.json")):
            case = path.parent.name
            old, new = read(path), read(current[case]/"graph.json")
            summary = path.parent/"prediction/prediction_summary.json"
            if not summary.exists():
                summary = path.parent/"diagnostic/prediction_summary.json"
            a, b = read(summary)["plan_summary"], read(current[case]/"plan.json")
            assert identity(old) == identity(new)
            assert all(old["dims"].get(k) == d for k, d in new["dims"].items())
            for key in ("input_ids", "labels"):
                assert inputs(old).get(key) == inputs(new).get(key)
            for key in ("world_size", "fsdp_size", "tp_size", "pp_size", "cp_size", "ep_size", "optimizer",
                        "weight_dtype", "reduce_dtype", "compute_dtype", "sharding_strategy", "grad_accum_steps",
                        "rank", "num_steps", "cpu_offload_params", "activation_offload", "reshard_after_forward",
                        "framework_profile"):
                assert a.get(key) == b.get(key), (case, key)
            rows.append(dict(series=series, case=case, match="model_config_trainer_text_shape_and_parallelism",
                             media_inputs_differ=inputs(old) != inputs(new), schedule_differ=a["pp_schedule"] != b["pp_schedule"],
                             original_purpose=summary.parent.name))
    print(Counter(r["series"] for r in rows), sum(r["media_inputs_differ"] for r in rows),
          sum(r["schedule_differ"] for r in rows))
    with out.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
