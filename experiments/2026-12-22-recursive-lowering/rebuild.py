"""Input-only regression of the current checkout against the frozen R14 workload."""
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

from control import LOCK


def rebuild(root, output, *, predictions=False):
    lock = (root / "lock.json").read_bytes()
    if sha256(lock).hexdigest() != LOCK:
        raise ValueError("Unexpected input snapshot")
    files = json.loads(lock)

    def data(name):
        raw = (root / name).read_bytes()
        if sha256(raw).hexdigest() != files[name]:
            raise ValueError(f"Modified input {name}")
        return raw

    data("inputs.py")
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src"), str(root)]
    import inputs
    from mempred import prepare_candidate, prepare_prediction_context, predict_rank
    from mempred.graph_review import review_graph
    from mempred.framework_spec import _digest

    def fingerprint():
        src = Path(__file__).resolve().parents[2]
        files = {p.relative_to(src).as_posix(): sha256(p.read_bytes()).hexdigest()
                 for p in (src / "src/mempred").rglob("*.py")}
        return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()

    engine = fingerprint()
    rows = []
    for group, ids in json.loads(data("groups.json")).items():
        for i in ids:
            def read(key):
                return json.loads(data(f"{group}/{i}/{key}.json"))

            case, facts = read("case"), read("facts")
            cfg = json.loads(data("input/" + case["resolved_config_path"]))
            path, _, kw = inputs.inputs(root / "input", case, cfg)
            signature = read("signature")
            for key in ("qhc_implementation", "rmsnorm_implementation", "qhc_residual_injection"):
                signature.pop(key, None)
            ctx = prepare_prediction_context(model_source=path, signature=signature, **kw, plan=read("plan"),
                                             facts=facts, evidence_root=root / "input")
            sheet = review_graph(ctx.graph, ctx.plan, facts, root / "input")
            point = prepare_candidate(ctx, read("options"), rank=0)
            result = predict_rank(point, rank=0, quick=True)
            if (result.steady_peak["step"] != 3 or result.device_id != case["physical_device_ids"][0]
                    or result.rank != 0 or result.metric_scope != "logical_device_allocated_bytes"):
                raise ValueError(f"Wrong scope {i}")
            ops = [op for block in point.graph.blocks for op in block.ops]
            review = [k for k in sheet["checks"] if k.startswith(("missing_", "conflict/", "conditional/"))]
            rows.append(dict(id=i, group=group, graph_sha256=_digest(ctx.graph), nodes=len(ops),
                             aggregate=sum(n.op == "custom_op" for n in ops),
                             scaled=sum(bool(n.attrs.get("attention_scale")) for n in ops),
                             masks=sum(n.op == "index_mask" for n in ops),
                             scan=sum(n.op == "chunk_delta" for n in ops),
                             index_scores=sum(n.op == "index_select_tokens" for n in ops),
                             image_scatter=sum(n.op == "masked_scatter" for n in ops),
                             history=sum(n.op == "ngram_ids" for n in ops),
                             grouped_output=sum(n.op == "group_linear" for n in ops),
                             table_routing=sum(n.op == "lookup_ids" for n in ops),
                             stream_projections=sum(n.op == "stream_projection" for n in ops),
                             vision_parameters=sum(".visual." in p.name for p in point.graph.manifest.parameters),
                             mixer=sum(n.op == "mean_dim" for n in ops),
                             flash=sum(n.op == "flash_attention" for n in ops),
                             tiled=sum(bool(n.attrs.get("tile_schedule")) for n in ops),
                             required_review="|".join(review)))
            if predictions:
                pk = result.steady_peak
                rows[-1].update(engine_sha256=engine, rank=result.rank, physical_device=result.device_id,
                                cards=point.plan.world_size, step=pk["step"], scope=result.metric_scope,
                                draft_B=pk["peak_bytes"], phase=pk["phase"], trigger=pk["op"])
        print(group, len(rows), flush=True)
    if sorted(r["id"] for r in rows) != list(range(1, 145)):
        raise ValueError("Incomplete regression")
    if fingerprint() != engine:
        raise ValueError("Engine changed while generating predictions")
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["id"]))
    print("SHA256", sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", action="store_true")
    args = parser.parse_args()
    rebuild(args.root.resolve(), args.output, predictions=args.predictions)
