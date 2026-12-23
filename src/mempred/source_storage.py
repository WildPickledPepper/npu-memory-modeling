"""Derive internal saved tensors for recognized eager operator implementations."""
import ast
from dataclasses import replace
import json

from .framework_spec import _digest, _file
from .source_integrity import active_tree, read_complete


def _implementation(tree):
    """Use operation structure, not the model name or a particular layer number."""
    norms, chunk = set(), None
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        calls = {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
        if fn.name == "forward" and {"self._norm", "x.float", "output.type_as"} <= calls:
            norms.add("upcast")
        if {"self.norm_key", "self.norm_query", "self.norm_conv", "self._short_conv"} <= calls:
            norms.add("gated_conv")
        if {"self.hc_norm", "self.input_mix_weight_up", "self.input_mix_weight_down", "torch.sigmoid"} <= calls:
            norms.add("mix")
        if {"torch.linalg.solve_triangular", "F.pad", "torch.zeros_like"} <= calls:
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
            if {"v_new", "k_cumdecay", "intra_chunk_attn", "pairwise_decay", "last_recurrent_state"} <= names:
                for arg, val in zip(reversed(fn.args.args), reversed(fn.args.defaults)):
                    if arg.arg == "chunk_size" and isinstance(val, ast.Constant) and type(val.value) is int:
                        if val.value > 0:
                            chunk = (fn.name, val.value)
    if chunk and not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                         and n.func.id == chunk[0] and not any(k.arg == "chunk_size" for k in n.keywords)
                         for n in ast.walk(tree)):
        chunk = None
    return norms, chunk[1] if chunk else None


def _delta_tensors(batch, seq, cfg, chunk):
    """Eager triangular solves and recurrent scan. Count views only once."""
    heads, key, value = (cfg.get(k) for k in ("linear_num_value_heads", "linear_key_head_dim",
                                              "linear_value_head_dim"))
    if not all(type(n) is int and n > 0 for n in (heads, key, value, chunk)):
        return []
    count = (seq + chunk - 1) // chunk
    tiles = [batch, heads, count, chunk]
    saved = []
    for width, names in ((key, ("query", "key", "k_beta", "k_cumdecay", "query_decay", "key_decay")),
                         (value, ("value", "new_values", "v_new")),
                         (chunk, ("pairwise_decay", "ut_system", "intra_chunk_attn", "qk", "kk"))):
        saved.extend((name, tiles + [width], "fp32") for name in names)
    saved.append(("state_inputs", [batch, heads, count, key, value], "fp32"))
    return saved


def _linear_grouped_grad(model, implementation):
    """Recognize a view returned to a contiguous linear weight, not a stacked copy."""
    calls = {ast.unparse(n.args[2]) for n in ast.walk(model) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "grouped_matmul" and len(n.args) == 3 and not n.keywords}
    if not calls:
        return set()
    for fn in ast.walk(implementation):
        if not isinstance(fn, ast.FunctionDef) or fn.name != "backward":
            continue
        if not any(isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)
                   and len(n.value.elts) > 1 and ast.unparse(n.value.elts[1]) == "grad_weight"
                   for n in fn.body):
            continue
        for statement in fn.body:
            if (isinstance(statement, ast.If) and ast.unparse(statement.test) == "ctx.weights_layout == 'linear'"
                    and any(ast.unparse(s) == "grad_weight = grad_weight.transpose(1, 2)" for s in statement.body)):
                return {c[5:] for c in calls if c.startswith("self.")}
    return set()


def _saved(node, weights, batch, seq, cfg, norms, chunk):
    if (node.op != "custom_op" or len(node.attrs.get("outputs", ())) != 1
            or node.attrs.get("save_outputs") or node.attrs.get("backward_temps")
            or not node.attrs.get("save_inputs")):
        return []
    output = node.attrs["outputs"][0]
    if not output.get("requires_grad", True) or output["shape"][:2] != [batch, seq]:
        return []
    params = {k.rsplit(".", 2)[-2]: weights[k].shape for k in node.params if k.endswith(".weight")}
    saved = []
    if "upcast" in norms and cfg.get("rmsnorm_implementation", "eager") == "eager":
        if "gated_conv" in norms and {"norm_key", "norm_query", "norm_conv", "conv1d"} <= params.keys():
            norm_names = ("norm_key", "norm_query", "norm_conv")
        elif ("mix" in norms and cfg.get("qhc_implementation") == "eager"
              and {"hc_norm", "input_mix_weight_up", "input_mix_weight_down"} <= params.keys()):
            norm_names = ("hc_norm",)
        else:
            norm_names = ()
        for key in norm_names:
            if len(params[key]) != 1:
                return []
            shape = [batch, seq, params[key][0]]
            saved.extend([(key + ".input_float", shape, "fp32"), (key + ".normalized", shape, "fp32"),
                          (key + ".cast", shape, "compute")])
            if key == "hc_norm":
                saved.append(("mix_sigmoid", shape, "compute"))
    if (chunk and cfg.get("gdn_implementation") == "eager" and "conv1d" in params
            and any(k.endswith(".A_log") for k in node.params) and len(node.inputs) == 4):
        delta = _delta_tensors(batch, seq, cfg, chunk)
        if delta and output["shape"][-1] == cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]:
            saved.extend(delta)
            if cfg.get("causal_conv1d_implementation") == "eager":
                width = params["conv1d"][0]
                saved.extend((k, [batch, seq, width], "compute") for k in ("conv", "silu"))
    return saved


def resolve_storage(graph, plan, facts, root, audit):
    if (not facts or plan.inference_only or plan.tp_size > 1 or plan.cp_size > 1
            or plan.compute_dtype not in ("bf16", "fp16") or not {"B", "S"} <= graph.dims.keys()
            or not any(n.op in ("custom_op", "grouped_matmul") and n.params for b in graph.blocks for n in b.ops)):
        return graph
    files = facts["files"]
    notes = dict(n.split("=", 1) for n in graph.manifest.notes if "=" in n)
    paths = [k for k, h in files.items() if h == notes.get("source_sha256") and k.endswith(".py")]
    if len(paths) != 1:
        return graph

    def read(name):
        return read_complete(_file(root, name), files[name])

    model = active_tree(read(paths[0]))
    norms, chunk = _implementation(model)
    kernels = [k for k in files if k.endswith("/ops/npu/grouped_matmul.py")]
    if not chunk and not {"mix", "gated_conv"}.intersection(norms) and not kernels:
        return graph
    cfg = {}
    for kind in ("base_config_sha256", "model_config_sha256"):
        for path, digest in files.items():
            if digest == notes.get(kind) and path.endswith(".json"):
                data = json.loads(read(path))
                cfg.update(data.get("text_config", data))
    from .decoder_source import indexed_settings
    cfg.update(indexed_settings(facts, root)[0])
    copy_grads = set()
    if (len(kernels) == 1 and plan.ep_size == 1 and plan.trainable_scope == "full"
            and str(cfg.get("use_grouped_expert_matmul")).lower() == "true"
            and cfg.get("hidden_act") == "silu" and "backend:torch_npu" in facts.get("derived", {})
            and plan.resolved_runtime_spec().framework == "fsdpturbo"):
        copy_grads = _linear_grouped_grad(model, active_tree(read(kernels[0])))
    weights = graph.manifest.param_map()
    sites = {}
    copies = []
    blocks = []
    for block in graph.blocks:
        ops = []
        for node in block.ops:
            if (node.op == "grouped_matmul" and len(node.params) == 1
                    and node.params[0].rsplit(".", 1)[-1] in copy_grads
                    and weights[node.params[0]].is_expert
                    and len(weights[node.params[0]].shape) == 3
                    and min(weights[node.params[0]].shape[-2:]) > 1
                    and "copy_transposed_grad" not in node.attrs):
                node = replace(node, attrs=dict(node.attrs, copy_transposed_grad=True))
                copies.append(node.id)
            saved = _saved(node, weights, graph.dims["B"], graph.dims["S"], cfg, norms, chunk)
            if saved:
                specs = [dict(name=f"{node.id}.saved.{name}", shape=shape, dtype=dtype, requires_grad=False)
                         for name, shape, dtype in saved]
                node = replace(node, attrs=dict(node.attrs, outputs=[*node.attrs["outputs"], *specs],
                                                save_outputs=[s["name"] for s in specs]))
                sites[node.id] = len(specs)
            ops.append(node)
        blocks.append(replace(block, ops=tuple(ops)))
    if not sites and not copies:
        return graph
    result = replace(graph, blocks=tuple(blocks))
    audit["operator_storage"] = dict(file=paths[0], sha256=files[paths[0]], sites=sites, chunk_size=chunk)
    if copies:
        audit["operator_storage"].update(grad_copies=copies, kernel=kernels[0], kernel_sha256=files[kernels[0]])
        audit["assumptions"].append("Linear grouped weights assumed contiguous. AccumulateGrad copies the "
                                    "transposed gradient view before the parameter hook.")
    audit["assumptions"].append("Source-derived eager saved tensors grouped by operator. "
                                "Assume no fused replacement, export or cache. Internal release order, "
                                "kernel scratch and backward temporaries remain approximate.")
    audit["graph"]["effective_graph_sha256"] = _digest(result.to_dict())
    return result
