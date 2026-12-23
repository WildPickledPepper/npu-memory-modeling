"""Bind indexed local attention source to matching, non-fused graph edges."""
import ast
import json
from dataclasses import replace
from pathlib import Path

from .framework_spec import _digest, _file
from .ir import OpNode
from .source_integrity import read_complete


def _flag(args, name):
    values = []
    for i, item in enumerate(args):
        if item == name:
            values.append(args[i + 1] if i + 1 < len(args) else "")
        elif isinstance(item, str) and item.startswith(name + "="):
            values.append(item.split("=", 1)[-1])
    return values[0] if len(values) == 1 else "" if values else None


def _dropout_site(source):
    classes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
               and n.name == "DotProductAttention"]
    if len(classes) != 1:
        return None
    methods = {m.name: m for m in classes[0].body if isinstance(m, ast.FunctionDef)}
    if not {"__init__", "forward"} <= methods.keys():
        return None
    if not any(isinstance(n, ast.Assign) and len(n.targets) == 1
               and ast.unparse(n.targets[0]) == "self.attention_dropout"
               and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "torch.nn.Dropout"
               and "attention_dropout" in ast.unparse(n.value)
               for n in ast.walk(methods["__init__"])):
        return None

    def writes(stmt, method):
        return (isinstance(stmt, (ast.Assign, ast.AnnAssign)) and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) == method
                and [ast.unparse(t) for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])]
                == ["attention_probs"])

    def applies(body):
        if len(body) == 1 and isinstance(body[0], ast.With):
            body = body[0].body
        return (len(body) == 1 and writes(body[0], "self.attention_dropout")
                and [ast.unparse(a) for a in body[0].value.args] == ["attention_probs"])

    body = methods["forward"].body
    for i, stmt in enumerate(body[:-1]):
        if not writes(stmt, "self.scale_mask_softmax"):
            continue
        nxt = body[i + 1]
        if applies([nxt]) or (isinstance(nxt, ast.If) and applies(nxt.body) and applies(nxt.orelse)):
            return nxt.lineno
    return None


def attention_contract(graph, plan, facts, root, audit):
    if plan.inference_only or not facts or not any(n.op == "softmax" for b in graph.blocks for n in b.ops):
        return None
    runtime = plan.resolved_runtime_spec().framework.lower()
    if "megatron" not in runtime and "mindspeed" not in runtime:
        return None
    indexed = facts["files"]
    config = facts["request"].get("config")
    sources = [k for k in indexed if k.split("/")[-1] == "dot_product_attention.py"]
    if config not in indexed or len(sources) != 1:
        return None
    root = root or Path.cwd()
    cfg = json.loads(read_complete(_file(root, config), indexed[config]))
    args = cfg.get("args")
    if (not isinstance(args, list) or "--use-mcore-models" not in args
            or _flag(args, "--transformer-impl") != "local"
            or any(k in args for k in ("--use-flash-attn", "--use-flash-attention", "--spec"))):
        return None
    file = sources[0]
    site = _dropout_site(read_complete(_file(root, file), indexed[file]))
    if not site:
        return None
    raw = _flag(args, "--attention-dropout")
    if raw is None:
        raw = cfg.get("attention_dropout")
    try:
        prob = float(raw) if raw is not None else None
        if isinstance(raw, bool) or prob is not None and not 0 <= prob <= 1:
            raise ValueError
    except (ValueError, TypeError):
        audit["warnings"].append("Invalid or conflicting attention dropout. Verify its effective probability.")
        return None
    matches = []
    overrides = []
    for b in graph.blocks:
        for prev, softmax, drop, ctx in zip(b.ops, b.ops[1:], b.ops[2:], b.ops[3:]):
            if (prev.op not in ("matmul", "bmm") or softmax.op != "softmax" or drop.op != "dropout"
                    or ctx.op not in ("matmul", "bmm") or prev.outputs != softmax.inputs
                    or softmax.outputs != drop.inputs or ctx.inputs[:1] != drop.outputs):
                continue
            supplied = drop.attrs.get("p")
            if (prob is None and (supplied in (0, 1) or drop.attrs.get("training") is False)
                    or prob is not None and (supplied != prob or drop.attrs.get("training") is False)):
                overrides.append(drop.id)
        if prob == 0:
            continue
        for prev, softmax, ctx in zip(b.ops, b.ops[1:], b.ops[2:]):
            if (softmax.op != "softmax" or prev.op not in ("matmul", "bmm") or ctx.op not in ("matmul", "bmm")
                    or prev.outputs != softmax.inputs or len(softmax.outputs) != 1
                    or ctx.inputs[:1] != softmax.outputs or softmax.outputs[0] in b.outputs
                    or sum(n.inputs.count(softmax.outputs[0]) for n in b.ops) != 1):
                continue
            matches.append(softmax.id)
    if not matches and not overrides:
        return None
    if overrides:
        audit["warnings"].append(f"{file}:{site}: graph dropout conflicts with indexed training inputs "
                                 "or disables dropout without evidence. Recheck the effective probability.")
    audit["assumptions"].append(f"{file}:{site}: applying local attention dropout to {len(matches)+len(overrides)} "
                                "matmul-softmax-matmul paths. Verify runtime patches.")
    if prob is None:
        audit["assumptions"].append("Attention dropout probability unavailable. Assuming 0 < p < 1 "
                                    "for training. Check the no-dropout peak alternative.")
    return dict(file=file, line=site, probability=prob, after=matches, overrides=overrides)


def apply_attention(graph, contract):
    if not contract:
        return graph
    sites = set(contract["after"])
    overrides = set(contract.get("overrides", ()))
    names = {key for b in graph.blocks for node in b.ops for key in (node.id, *node.inputs, *node.outputs)}
    blocks = []
    for b in graph.blocks:
        ops = []
        for node in b.ops:
            if node.id in overrides:
                attrs = dict(node.attrs)
                for key in ("training", "p", "assume_active"):
                    attrs.pop(key, None)
                attrs.update(dict(p=contract["probability"]) if contract["probability"] is not None
                             else dict(assume_active=True))
                ops.append(replace(node, attrs=attrs))
                continue
            if node.id not in sites:
                ops.append(node)
                continue
            op_id = node.id + ".source_dropout"
            name = op_id + ".input"
            if op_id in names or name in names:
                raise ValueError(f"{op_id}: duplicate generated dropout name")
            attrs = (dict(p=contract["probability"]) if contract["probability"] is not None
                     else dict(assume_active=True))
            ops.append(replace(node, outputs=(name,)))
            ops.append(OpNode(op_id, "dropout", inputs=(name,), outputs=node.outputs, attrs=attrs))
        blocks.append(replace(b, ops=tuple(ops)))
    return replace(graph, blocks=tuple(blocks))


def resolve_attention(graph, plan, facts, root, audit):
    contract = attention_contract(graph, plan, facts, root, audit)
    if contract:
        graph = apply_attention(graph, contract)
        audit["attention_source"] = contract
        audit["graph"]["effective_graph_sha256"] = _digest(graph.to_dict())
    return graph
