"""Source-gated primitives for sink attention, stream mixing and table routing."""
import ast


def contracts(tree, cfg, config_tree, depth):
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    methods = [ast.unparse(f) for c in classes for f in c.body
               if isinstance(f, ast.FunctionDef) and f.name == "forward"]
    config = ast.unparse(config_tree) if config_tree else ""
    layers, experts = cfg.get("layer_types"), cfg.get("mlp_layer_types")
    if (not layers and cfg.get("compress_ratios") and "0: 'sliding_attention'" in config
            and "for r in legacy_compress_ratios" in config):
        layers = ["sliding_attention" if v == 0 else None for v in cfg["compress_ratios"]]
    if (not experts and type(cfg.get("num_hash_layers")) is int and
            "['hash_moe'] * min(n, n_hash)" in config):
        experts = ["hash_moe" if i < cfg["num_hash_layers"] else "moe" for i in range(depth)]

    def contains(*parts):
        return any(all(p in method for p in parts) for method in methods)

    sink = (contains("self.kv_norm(self.kv_proj(", "self.q_b_norm(", "s_aux=self.sinks",
                     "self.o_a_proj(grouped)", "self.o_b_proj(")
            and contains("torch.bmm(", "self.n_groups")
            and any("module.sinks.reshape(" in ast.unparse(f) and "combined_logits.max(" in ast.unparse(f)
                    and "probs[..., :-1]" in ast.unparse(f) for f in functions))
    mix = (contains("self.attn_hc(", "self.ffn_hc(", "comb.to(dtype).transpose(-1, -2)")
           and contains("self.hc_sinkhorn_iters - 1", "comb.sum(dim=-2", "self.fn.float()", "self.scale.unbind(")
           and contains("self.hc_fn.float()", "self.hc_base.float()", "self.hc_scale.float()"))
    hashed = (contains("self.tid2eid[", "scores.gather(", "self.routed_scaling_factor")
              and any("self.tid2eid = nn.Buffer(torch.zeros(config.vocab_size, self.top_k, dtype=torch.long)"
                      in ast.unparse(c) for c in classes))
    return dict(sliding={i for i, layer in enumerate(layers or []) if sink and layer == "sliding_attention"},
                hash={i for i, layer in enumerate(experts or []) if hashed and layer == "hash_moe"},
                mix=mix)


def attention(dec, p, x):
    heads, groups = dec.n, dec.cfg.get("o_groups")
    d = dec.width(p+"kv_proj")
    if (type(groups) is not int or groups < 1 or heads % groups or dec.width(p+"q_b_proj") != heads*d
            or dec.params[p+"sinks"]["shape"] != [heads]
            or dec.params[p+"o_a_proj.weight"]["shape"][1] != heads*d//groups):
        raise ValueError("Review grouped attention projections and sinks")
    q = dec.norm(p+"q_a_norm", dec.linear(p, "q_a_proj", x))
    q = dec.heads("q", dec.linear(p, "q_b_proj", q), heads, d)
    q = dec.emit("q_b_norm", "rmsnorm", q, upcast_dtype="fp32")
    rotation = dict(workspace_path="rotary", rotary_dim=dec.cfg.get("qk_rope_head_dim") or d)
    q = dec.emit("q_rotary", "scalar_pointwise", q, **rotation)
    kv = dec.norm(p+"kv_norm", dec.linear(p, "kv_proj", x))
    kv = dec.emit("kv_rotary", "scalar_pointwise", dec.heads("kv", kv, 1, d), **rotation)
    # expand(..., 1, groups, ...) -> reshape retains a stride-zero head axis for a single KV head.
    k, v = [dec.emit(tag, "expand", kv, shape=["B", heads, "S", d]) for tag in ("k_repeat", "v_repeat")]
    scores = dec.emit("scores", "matmul", q, k, transpose_b=True)
    scores = dec.emit("scaled_scores", "scalar_pointwise", scores, attention_scale=True)
    scores = dec.emit("sink_logits", "append_sink", scores, params=[p+"sinks"])
    scores = dec.emit("stable_scores", "subtract_max", scores)
    probs = dec.emit("probabilities", "softmax", scores, upcast_dtype=None)
    probs = dec.emit("token_scores", "slice", probs, dim=-1, end="S", scatter_backward=True)
    if dec.cfg.get("attention_dropout"):
        probs = dec.emit("dropout", "dropout", probs, p=dec.cfg["attention_dropout"])
    y = dec.emit("context", "matmul", probs, v)
    y = dec.emit("inverse_rotary", "scalar_pointwise", y, **rotation)
    y = dec.emit("transpose", "transpose", y, dim0=1, dim1=2)
    y = dec.emit("grouped", "reshape", y, shape=["B", "S", groups, heads*d//groups])
    y = dec.emit("o_a_proj", "group_linear", y, params=[p+"o_a_proj.weight"], groups=groups)
    y = dec.emit("output_view", "reshape", y, shape=["B", "S", dec.width(p+"o_a_proj")])
    dec.unknown.append("Sliding sink attention uses a dense eager score matrix. Check masking, rotary, "
                       "batched matrix layout copies and native kernels.")
    return dec.linear(p, "o_b_proj", y)


def mix(dec, tag, x, weights, streams, inject):
    suffix = ".fn" if inject else ".hc_fn"
    owners = [k.removesuffix(suffix) for k in weights if k.endswith(suffix)]
    if len(owners) != 1:
        return None
    prefix = owners[0] + ("." if inject else ".hc_")
    params = [prefix + k for k in ("fn", "base", "scale")]
    if set(params) != set(weights):
        return None
    count = dec.cfg.get("hc_sinkhorn_iters")
    if inject and (type(count) is not int or not 1 <= count <= 256):
        raise ValueError("Review stream normalization iteration count")

    def op(key, kind, *inputs, **attrs):
        return dec.emit(tag+"."+key, kind, *inputs, **attrs)

    fp = op("float", "cast", x, dtype="fp32")
    z = op("input_norm", "rmsnorm", fp)
    row = op("projection", "stream_projection", z, params=params, streams=streams, inject=inject)
    pre = dec.split(tag+".pre", row, 0, streams) if inject else row
    pre = op("pre_eps", "scalar_pointwise", op("pre_gate", "sigmoid", pre), identity_grad=True,
             workspace_path="epsilon")
    pre = op("pre_view", "view", pre, shape=["B", "S", streams, 1])
    pending = None
    if inject:
        post = dec.split(tag+".post", row, streams, 2*streams)
        post = op("post_scale", "scalar_pointwise", op("post_gate", "sigmoid", post), workspace_path="scale")
        comb = dec.split(tag+".combine", row, 2*streams, (2+streams)*streams)
        comb = op("matrix", "view", comb, shape=["B", "S", streams, streams])
        comb = op("eps", "scalar_pointwise", op("softmax", "softmax", comb), identity_grad=True,
                  workspace_path="epsilon")
        for i in range(2*count-1):
            comb = op(f"normalize.{i}", "divide_sum", comb, dim=-2 if i % 2 == 0 else -1)
        pending = post, comb
    fp = op("streams", "view", fp, shape=["B", "S", streams, dec.h])
    y = op("collapse", "sum_dim", op("weighted", "mul", pre, fp), dim=2)
    dec.unknown.append("Verify stream projection parameter casts, normalized mixture precision and reduction scratch.")
    return dec.emit(tag, "cast", y, dtype="compute"), pending


def inject(dec, tag, x, y, pending, streams):
    def op(key, kind, *inputs, **attrs):
        return dec.emit(tag+"."+key, kind, *inputs, **attrs)
    post, comb = pending
    post = op("cast_post", "cast", post, dtype="compute")
    post = op("gate", "view", post, shape=["B", "S", streams, 1])
    y = op("features", "reshape", y, shape=["B", "S", 1, dec.h])
    y = op("inject", "mul", post, y)
    comb = op("cast_comb", "cast", comb, dtype="compute")
    comb = op("transpose", "transpose", comb, dim0=-1, dim1=-2)
    x = op("streams", "view", x, shape=["B", "S", streams, dec.h])
    mixed = op("matmul", "matmul", comb, x)
    return op("flatten", "view", op("add", "add", y, mixed), shape=["B", "S", streams*dec.h])


def storage(ctx, node, module, pfx, weights, buffers):
    from .ops import TensorState
    x = ctx.tensors[node.inputs[0]]
    shape, dtype = x.shape, x.dtype
    saved = []
    inputs = [x.block_id, *weights, *buffers]

    def temp(key, dims, dt, *ids):
        return ctx.g.temp(pfx+"."+key, ctx.nbytes(dims, dt), module=module, inputs=ids, shape=dims, dtype=dt)

    if node.op == "group_linear":
        groups = node.attrs["groups"]
        rows, width = ctx.effective_param_shape(node.params[0])
        if groups < 1 or shape[-2:] != (groups, width) or rows % groups:
            raise ValueError(f"{pfx}: invalid grouped projection")
        shape = (*shape[:-1], rows//groups)
        saved = [x.block_id]
    elif node.op == "stream_projection":
        streams, inject = node.attrs["streams"], node.attrs["inject"]
        width = streams*(streams+2) if inject else streams
        expected = [(width, shape[-1]), (width,), (3 if inject else 1,)]
        if [ctx.effective_param_shape(p) for p in node.params] != expected or dtype != "fp32":
            raise ValueError(f"{pfx}: invalid stream projection")
        shape = (*shape[:-1], width)
        cast = None
        if ctx.plan.compute_dtype != "fp32":
            cast = temp("weight_float", expected[0], "fp32", *weights)
        projected = temp("linear", shape, dtype, x.block_id, cast, *weights)
        scaled = temp("scale", shape, dtype, projected, *weights)
        saved = [x.block_id, cast, projected]
        inputs = [scaled, *weights]
    elif node.op == "append_sink":
        if len(shape) != 4 or ctx.effective_param_shape(node.params[0]) != (shape[1],):
            raise ValueError(f"{pfx}: expected one sink per head")
        shape = (*shape[:-1], shape[-1]+1)
    elif node.op == "subtract_max":
        tail = (*shape[:-1], 1)
        values, indices = ctx.g.emit(pfx+".max", module=module, inputs=inputs, outputs=[
            (pfx+".values", "activation", ctx.nbytes(tail, dtype), tail, dtype),
            (pfx+".indices", "activation", ctx.nbytes(tail, "int64"), tail, "int64")])
        inputs.append(values)
        saved = [indices]
    elif node.op == "divide_sum":
        axis = node.attrs["dim"]
        if not -len(shape) <= axis < len(shape):
            raise ValueError(f"{pfx}: invalid normalization axis")
        tail = list(shape)
        tail[axis] = 1
        denom = temp("eps", tuple(tail), dtype, temp("sum", tuple(tail), dtype, x.block_id))
        inputs.append(denom)
        saved = [x.block_id, denom]
    elif node.op == "lookup_ids":
        if len(shape) != 2 or dtype not in ("int32", "int64") or node.attrs["top"] <= 0:
            raise ValueError(f"{pfx}: expected token IDs and a positive routing width")
        shape, dtype = (*shape, node.attrs["top"]), "int64"
    elif node.op == "gather_last":
        ids = ctx.tensors[node.inputs[1]]
        if ids.shape[:-1] != shape[:-1] or ids.dtype != "int64":
            raise ValueError(f"{pfx}: incompatible score indices")
        inputs.append(ids.block_id)
        shape = ids.shape
        saved = [x.block_id, ids.block_id]
    elif node.op == "sqrt_softplus":
        inputs = [temp("softplus", shape, dtype, x.block_id)]
        saved = [x.block_id]
    else:
        raise ValueError(f"{pfx}: unsupported grouped primitive")
    bid = ctx.g.temp(pfx, ctx.nbytes(shape, dtype), module=module, inputs=inputs, shape=shape, dtype=dtype)
    ctx.tensors[node.outputs[0]] = TensorState(bid, shape, dtype, node.op != "lookup_ids" and
                                              (x.requires_grad or bool(node.params)))
    if node.op == "sqrt_softplus":
        saved.append(bid)
    return [i for i in saved if i is not None]
