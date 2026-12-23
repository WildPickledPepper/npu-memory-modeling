"""Forward-only score and selection storage for two source-identified sparse indexers."""


def lower(dec, p, inputs, params, top):
    method = dec.sparse.get("score")
    if not method:
        return None
    base = p + "indexer."
    names = {k.removeprefix(base) for k in params}
    if method == "weighted":
        if len(inputs) != 2 or names != {"wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias",
                                      "weights_proj.weight"}:
            return None
        heads = dec.width(base + "weights_proj")
        width = dec.width(base + "wk")
        if dec.width(base + "wq_b") != width * heads:
            raise ValueError("Indexer projection width does not match head count")
        attrs = dict(heads=heads, width=width, top=top)
    else:
        if names != {"index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"}:
            return None
        heads, width = dec.cfg.get("indexer_n_heads"), dec.cfg.get("indexer_head_dim")
        if not all(type(x) is int and x > 0 for x in (heads, width)):
            return None
        if dec.width(base + "index_qk_proj") != (heads+1)*width:
            raise ValueError("Indexer projection does not contain one key and all query heads")
        attrs = dict(heads=heads, width=width, top=top, group=dec.sparse["group"],
                     budget=dec.sparse["budget"])
    dec.unknown.append("No-grad index selection assumes dense candidate rows, no cache or packed prefix, "
                       "and no fused indexer. Check preprocessing and transient normalization storage.")
    return dec.emit("indexer", "index_select_tokens", *inputs, params=params, method=method, **attrs)


def forward(ctx, node, module, pfx, weights):
    from .ops import TensorState
    x = ctx.tensors[node.inputs[0]]
    b, s, _ = x.shape
    a = node.attrs
    h, d, top = a["heads"], a["width"], a["top"]
    if not all(type(i) is int and i > 0 for i in (h, d, top)):
        raise ValueError(f"{pfx}: invalid index dimensions")
    if any(ctx.param_map[k].trainable for k in node.params):
        raise ValueError(f"{pfx}: expected frozen index parameters")

    def temp(tag, shape, *ids, dtype="fp32"):
        return ctx.g.temp(pfx + "." + tag, ctx.nbytes(shape, dtype), module=module, inputs=ids,
                          shape=shape, dtype=dtype)

    qshape = (b, s, h, d)
    if a["method"] == "compressed":
        group, budget = a["group"], a["budget"]
        if min(group, budget) < 1 or top != budget + group - 1 or budget % group:
            raise ValueError(f"{pfx}: invalid grouped selection or unfinished tail")
        length = (s + group - 1) // group
        count = min(length, budget // group)
        packed = temp("qk", (b, s, (h+1)*d), x.block_id, *weights, dtype=x.dtype)
        q = temp("rotated_query", qshape, packed, dtype=x.dtype)
        window = temp("window", (b, length+1, group, d), packed, dtype=x.dtype)
        means = temp("key_mean", (b, length, d), window)
        k = temp("rotated_key", (b, length, d), means, dtype=x.dtype)
    elif a["method"] == "weighted" and len(node.inputs) == 2:
        length, count = s, top
        if top > length:
            raise ValueError(f"{pfx}: top-k exceeds key sequence")
        residual = ctx.tensors[node.inputs[1]]
        if residual.shape[:2] != (b, s) or residual.shape[-1] != ctx.effective_param_shape(
                next(p for p in node.params if p.endswith(".wq_b.weight")))[1]:
            raise ValueError(f"{pfx}: wrong input to query projection")
        q = temp("query", qshape, residual.block_id, *weights, dtype=x.dtype)
        k = temp("key", (b, length, d), x.block_id, *weights, dtype=x.dtype)
    else:
        raise ValueError(f"{pfx}: unknown indexer path")
    qf = temp("query_float", qshape, q)
    kf = temp("key_float", (b, length, d), k)
    shape = (b, s, h, length)
    scores = temp("scores", shape, qf, kf)
    if a["method"] == "weighted":
        scores = temp("scale", shape, scores)
    scores = temp("relu", shape, scores)
    if a["method"] == "weighted":
        gate = temp("head_weights", (b, s, h), x.block_id, *weights)
        reduced = temp("weighted_scores", (b, s, length), scores, gate)
        reduced = temp("masked_scores", (b, s, length), reduced)
    else:
        reduced = temp("sum_heads", (b, s, length), scores)
        reduced = temp("scale", (b, s, length), reduced)
    selected = (b, s, count)
    _, ids = ctx.g.emit(pfx + ".topk", module=module, inputs=[reduced], outputs=[
        (pfx + ".values", "activation", ctx.nbytes(selected, "fp32"), selected, "fp32"),
        (pfx + ".indices", "activation", ctx.nbytes(selected, "int64"), selected, "int64")])
    if a["method"] == "compressed":
        ids = temp("expand_groups", (b, s, count*group), ids, dtype="int64")
        if count*group < budget:
            ids = temp("pad", (b, s, budget), ids, dtype="int64")
        if group > 1:
            tail = temp("tail", (b, s, group-1), dtype="int64")
            ids = temp("append", (b, s, top), ids, tail, dtype="int64")
    output = temp("tokens", (b, s, top), ids, dtype="int32")
    ctx.tensors[node.outputs[0]] = TensorState(output, (b, s, top), "int32", False)
