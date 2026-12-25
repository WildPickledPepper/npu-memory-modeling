"""Collect anonymous physical operands from the local forward shape pass."""
import json
from math import prod
from pathlib import Path
import sys

from inventory import sources, plan_for, ModelGraphSpec, lower_parallel
from mempred import engine
from mempred.operator_workspace import descriptor

KINDS = set("contiguous repeat_kv softmax cast mean_last rsqrt square mul silu_mul weight_mul "
            "relu silu gelu sigmoid linear layer_norm rmsnorm slice cat topk expand mean_dim sum_dim "
            "conv1d conv3d dropout divide_sum add gather_last scalar_pointwise".split())


def collect(root):
    counts, products = {}, {}
    original = engine.emit_forward

    def inspect(ctx, node, **kwargs):
        state = original(ctx, node, **kwargs)
        if node.op == "matmul":
            x, y = (ctx.tensors[n] for n in node.inputs)
            products[x.shape, x.stride, y.shape, y.stride, bool(node.attrs.get("transpose_b")), x.dtype] = None
        if node.op in KINDS:
            if node.op == "linear" and len(node.params) != 2:
                return state
            if node.op == "scalar_pointwise" and not node.attrs.get("attention_scale"):
                return state
            sig = descriptor(ctx, node, "forward")
            if sig:
                counts[sig] = counts.get(sig, 0)+1
        return state

    engine.emit_forward = inspect
    try:
        for series, raw, fields in sources(root):
            if series not in ("r15", "six-skill-r1", "search"):
                continue
            if series == "search":
                for block in raw["blocks"]:
                    for node in block["ops"]:
                        if node["op"] == "view" and node["id"].endswith(".ctx_v"):
                            node["op"] = "reshape"
            plan = plan_for(fields)
            graph = lower_parallel(ModelGraphSpec.from_dict(raw), plan)[0]
            engine._infer_pp_tensor_specs(graph, plan)
    finally:
        engine.emit_forward = original
    selected = []
    for sig in sorted(counts, key=counts.get, reverse=True):
        op, _, args, attrs = json.loads(sig)
        if (not args or any(dt not in ("fp32", "bf16", "int64") or not shape or min(shape) < 1
                            or prod(shape) > 2**27 or sum((n-1)*s for s,n in zip(strides, shape)) >= 2**28
                            for shape, strides, dt, _ in args)):
            continue
        if op == "expand" and prod(attrs["shape"]) > 2**27:
            continue
        if op == "repeat_kv" and prod(args[0][0])*attrs["num_heads"]//attrs["num_kv_heads"] > 2**27:
            continue
        if op == "dropout" and not attrs.get("p"):
            continue
        if op == "rmsnorm" and attrs.get("upcast_dtype") != "fp32":
            continue
        selected.append([op, args, attrs])
    return list(products), selected


if __name__ == "__main__":
    products, selected = collect(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    for name, payload in (("products-input", products), ("sites", selected)):
        (out/f"{name}.json").write_text(json.dumps(payload)+"\n", encoding="utf8", newline="\n")
