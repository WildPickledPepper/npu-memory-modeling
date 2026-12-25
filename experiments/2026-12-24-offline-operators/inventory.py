"""Read only local graph/plan descriptions, excluding measured training data."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mempred import ModelGraphSpec, TrainingPlan
from mempred.parallel import lower_parallel
from mempred.engine import _infer_pp_tensor_specs
from mempred.matmul_workspace import _calls
from mempred.static_model import effective_shape_after_tp_ep


def read(path):
    return json.loads(path.read_bytes())


def sources(root):
    for series in ("r11", "r12", "r13", "r14"):
        for path in sorted((root / series).glob("**/revised.json")):
            yield series, read(path), read(path.with_name("revised_plan.json"))
    for series in ("r15", "six-skill-r1"):
        for path in sorted((root / series).glob("*/work/cases/*/graph.json")):
            effective = path.with_name("effective.json")
            if effective.exists():
                data = read(effective)
                yield series, data["graph"], data["plan"]
            else:
                yield series, read(path), read(path.with_name("plan.json"))
    for path in sorted(root.glob("*search*/*/graph.json")):
        yield "search", read(path), read(path.with_name("plan.json"))
    for path in sorted((root / "config-search").glob("*-graph.json")):
        yield "search", read(path), read(path.with_name(path.name.replace("-graph", "-plan")))


def plan_for(raw):
    return TrainingPlan.from_dict({k: v for k, v in raw.items() if k in TrainingPlan.__dataclass_fields__})


def main(root, out):
    graphs, ops, frames, optimizers, exceptions = (Counter() for _ in range(5))
    calls = set()
    for series, raw, plan in sources(root):
        graphs[series] += 1
        frames[plan.get("framework_profile", TrainingPlan.framework_profile)] += 1
        optimizers[plan.get("optimizer", TrainingPlan.optimizer)] += 1
        if series == "search":
            for b in raw["blocks"]:
                for node in b["ops"]:
                    if node["op"] == "view" and node["id"].endswith(".ctx_v"):
                        node["op"] = "reshape"
        graph = ModelGraphSpec.from_dict(raw)
        ops.update({op.op for block in graph.blocks for op in block.ops})
        if series not in ("r15", "six-skill-r1", "search"):
            continue
        try:
            plan = plan_for(plan)
            local = lower_parallel(graph, plan)[0]
            shapes = _infer_pp_tensor_specs(local, plan)
        except (ValueError, KeyError, AssertionError) as exc:
            exceptions[type(exc).__name__] += 1
            print(series, str(exc)[:120])
            continue
        for block in local.blocks:
            for n in block.ops:
                if n.op != "linear" or len(n.params) != 1 or "_sp_tokens" in n.attrs:
                    continue
                shape, dtype, grad = shapes[n.inputs[0]]
                w = effective_shape_after_tp_ep(local.manifest.resolve_owner_param(n.params[0]), plan)[0]
                for phase in ("forward", "backward"):
                    if dtype != plan.compute_dtype:
                        continue
                    signature = dict(hardware="910B4", cann="9.2.1", torch_npu="2.10.0.post7",
                                     layout="ND", op="linear", dtype=dtype, input_dtypes=[dtype],
                                     params=[w], inputs=[shape], grad_targets=["w"], input_grad=grad,
                                     dispatch="aclnn", phase=phase)
                    calls.update(_calls(signature, 0))
    data = dict(graphs=graphs, operators=ops, frameworks=frames, optimizers=optimizers,
                linear_descriptors=len(calls), shape_errors=exceptions)
    print(data)
    out.mkdir(exist_ok=True, parents=True)
    (out/"inventory.json").write_text(json.dumps(data, sort_keys=True, indent=2)+"\n", newline="\n")
    (out/"linear.txt").write_text("".join(" ".join(map(str, c))+"\n" for c in sorted(calls)), newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
