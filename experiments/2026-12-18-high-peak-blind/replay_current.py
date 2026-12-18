"""Post-review replay using original model/plan inputs. Never re-seal or replace a blind run."""
import argparse
import csv
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mempred import ModelGraphSpec, TrainingPlan, run_prediction
from mempred.engine import _simulate
from mempred.facts import extract_facts
from mempred.framework_spec import FrameworkSpec, _digest

INPUT = ROOT / "outputs/pre-run-inputs-144"
EVIDENCE = ROOT / "evidence" / Path(__file__).parent.name


def check_views(graph):
    # The original view flattened attention heads to model width even when
    # the following output projection takes a different input width.
    weights = {p.name: p.shape for p in graph.manifest.parameters}
    edits = 0
    blocks = []
    for block in graph.blocks:
        ops = list(block.ops)
        for i, (view, proj) in enumerate(zip(ops, ops[1:])):
            if view.op == "view" and view.id.endswith((".k_rot_expand", ".k_expand")):
                ops[i] = replace(view, op="expand")
                edits += 1
                continue
            if (view.op != "view" or not view.id.endswith(".ctx_v") or proj.op != "linear"
                    or view.outputs[0] != proj.inputs[0] or not proj.params[0].endswith(".o_proj.weight")):
                continue
            shape = view.attrs["shape"]
            width = weights[proj.params[0]][1]
            if shape[-1] != width:
                if width != graph.dims["NH"] * graph.dims["D"] or shape[-1] != graph.dims["H"]:
                    raise ValueError("Unexpected attention width")
                ops[i] = replace(view, attrs={**view.attrs, "shape": [*shape[:-1], width]})
                edits += 1
        if (len(ops) == 2 and ops[0].id == "loss.view_logits" and ops[1].op == "cross_entropy"
                and ops[1].inputs == (ops[0].outputs[0], "labels")
                and any(t.name == "labels" and len(t.shape) == 2 for t in graph.inputs)):
            labels = replace(ops[0], id="loss.view_labels", inputs=("labels",), outputs=("labels_flat",),
                             attrs={"shape": [-1]})
            ops = [ops[0], labels, replace(ops[1], inputs=(ops[0].outputs[0], "labels_flat"))]
            edits += 1
        blocks.append(replace(block, ops=tuple(ops)))
    return replace(graph, blocks=tuple(blocks)), edits


def replay(row):
    work = ROOT / "outputs/skill-eval-r7" / f"g{int(row['group']):02d}" / "work" / row["id"]
    raw = (work / "prediction/prediction_summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["summary_sha256"]:
        raise ValueError("Modified blind result")
    original = json.loads(raw)
    profile = original["framework_profile"]
    graph = ModelGraphSpec.from_json(work / "graph.json")
    if _digest(graph.to_dict()) != profile["audit"]["graph"]["graph_sha256"]:
        raise ValueError("Modified graph")
    plan = TrainingPlan.from_dict({k: v for k, v in original["plan_summary"].items()
                                   if k in TrainingPlan.__dataclass_fields__})
    with TemporaryDirectory() as tmp:
        root = INPUT
        if profile.get("framework_spec"):
            # A program's reviewed question IDs bind the exact original source set.
            # Do not silently transfer reviews to newly discovered source files.
            root = Path(tmp)
            for name, digest in profile["facts"]["files"].items():
                path = (INPUT / name).resolve()
                if not path.is_relative_to(INPUT.resolve()) or not (root / name).resolve().is_relative_to(root.resolve()):
                    raise ValueError("Unexpected input location")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Changed program source")
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
        graph, edits = check_views(graph)
        return dict(**simulate(row, graph, plan, profile, root), corrected_views=edits)


def simulate(row, graph, plan, profile, root):
    facts = extract_facts(root, **profile["facts"]["request"])
    if not profile["facts"]["files"].items() <= facts["files"].items():
        raise ValueError("Original training sources changed")
    program = FrameworkSpec(profile["framework_spec"], root) if profile.get("framework_spec") else None
    options = dict(framework_spec=program, facts=facts, evidence_root=root)
    prediction = run_prediction(graph, plan, **options)
    audit = prediction.framework_profile["audit"]
    pk = prediction.steady_peak
    measured = int(row["measured_bytes"])
    out = dict(id=row["id"], rank=row["rank"], device=row["physical_device"],
               original_bytes=row["steady_bytes"], replay_bytes=pk["peak_bytes"], measured_bytes=measured,
               error_pct=100 * (pk["peak_bytes"]-measured) / measured, op=pk["op"],
               mesh_ndim=prediction.plan_summary.get("fsdp_mesh_ndim"),
               release_checks=len(audit["release_impact"]), joint_checks=len(audit["joint_impact"]),
               conditional_aclnn_bytes=None, conditional_aclnn_op=None)
    if not audit["backend"].get("dispatch") and any(
            t["reason"].startswith("backward_accum_dtype unresolved") and
            t["windows"].get("steady", {}).get("peak_delta_bytes") for t in audit["peak_impact"]):
        variant = replace(plan, backend={**audit["backend"], "dispatch": "aclnn"})
        alternate = _simulate(graph, variant, **options)
        if any(t.get("rule") for t in alternate.framework_profile["audit"]["peak_impact"]):
            out.update(conditional_aclnn_bytes=alternate.steady_peak["peak_bytes"],
                       conditional_aclnn_op=alternate.steady_peak["op"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+")
    args = parser.parse_args()
    with (EVIDENCE / "cases.csv").open(encoding="utf8") as stream:
        cases = [r for r in csv.DictReader(stream) if not args.ids or int(r["id"]) in args.ids]
    if not cases or args.ids and {int(r["id"]) for r in cases} != set(args.ids):
        parser.error("Unknown case")
    with args.out.open("x", encoding="utf8", newline="") as stream:
        for index, row in enumerate(cases):
            result = replay(row)
            if not index:
                writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            print(row["id"], result["replay_bytes"], result["error_pct"], flush=True)


if __name__ == "__main__":
    main()
