"""Storage program for the eager, no-cache, unit-lower-triangular delta scan."""
import ast


def scan_contract(tree, cfg):
    from .source_storage import _implementation
    if any(cfg.get(key, "eager") != "eager" for key in (
            "gdn_implementation", "causal_conv1d_implementation", "rmsnormgated_implementation")):
        return None
    chunk = _implementation(tree)[1]
    if not chunk:
        return None
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    scans = [f for f in functions.values() if sum(
        isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.linalg.solve_triangular"
        and {k.arg: ast.unparse(k.value) for k in n.keywords} == {"upper": "False", "unitriangular": "True"}
        for n in ast.walk(f)) == 2]
    if len(scans) != 1:
        return None
    scan = scans[0]
    defaults = dict(zip((a.arg for a in reversed(scan.args.args)), reversed(scan.args.defaults)))
    if ast.unparse(defaults.get("chunk_size", ast.Constant(None))) != str(chunk):
        return None
    methods = [fn for cls in classes.values() for fn in cls.body if isinstance(fn, ast.FunctionDef)
               and fn.name == "forward" and "self.in_proj_qkv" in ast.unparse(fn)]
    if len(methods) != 1:
        return None
    fn = methods[0]
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    sites = [n for n in calls if ast.unparse(n.func) == scan.name]
    if (len(sites) != 1 or len(sites[0].args) != 3
            or any(k.arg == "chunk_size" for k in sites[0].keywords)
            or not any(k.arg == "use_qk_l2norm_in_kernel" and ast.unparse(k.value) == "True"
                       for k in sites[0].keywords)):
        return None
    names = {ast.unparse(n.func) for n in calls}
    if not {"self.in_proj_z", "self.in_proj_b", "self.in_proj_a", "self.norm", "self.out_proj",
            "F.softplus", "b.sigmoid", "torch.split"} <= names:
        return None
    conv = functions.get("causal_conv1d_fn")
    if conv is None or "F.conv1d" not in ast.unparse(conv) or "groups=hidden_size" not in ast.unparse(conv):
        return None
    if "causal_conv1d_fn" not in names and not ("causal_conv1d_forward" in names
            and "causal_conv1d_forward" in functions and
            "causal_conv1d_fn(" in ast.unparse(functions["causal_conv1d_forward"])):
        return None
    owner = next(c for c in classes.values() if fn in c.body)
    norms = [n.value for n in ast.walk(owner) if isinstance(n, ast.Assign)
             and any(ast.unparse(t) == "self.norm" for t in n.targets) and isinstance(n.value, ast.Call)]
    if len(norms) != 1:
        return None
    norm = classes.get(ast.unparse(norms[0].func))
    if norm is None or not all(key in ast.unparse(norm) for key in (
            "torch.rsqrt", "hidden_states.to(input_dtype)", "gate.to(torch.float32)")):
        return None
    activation = next((ast.unparse(k.value) for k in norms[0].keywords if k.arg == "activation"), None)
    if activation == "config.output_gate_type or config.hidden_act":
        gate = cfg.get("output_gate_type") or cfg.get("hidden_act")
    elif activation is None and "self.activation = 'silu'" in ast.unparse(norm):
        gate = "silu"
    else:
        return None
    if gate not in ("silu", "swish", "sigmoid") or cfg.get("hidden_act") not in ("silu", "swish"):
        return None
    return dict(chunk_size=chunk, gate="sigmoid" if gate == "sigmoid" else "silu",
                line=sites[0].lineno, helper=scan.lineno, dispatch_guard=bool(scan.decorator_list))


def lower(dec, p, inputs, contract):
    """Expose projections, grouped causal convolution, decay and gated RMS normalization."""
    qkv, z, beta, a = inputs
    heads, kh, d, v = (dec.cfg.get(k) for k in (
        "linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim", "linear_value_head_dim"))
    if not all(type(i) is int and i > 0 for i in (heads, kh, d, v)) or heads % kh:
        raise ValueError("Invalid grouped delta head dimensions")
    keys, values = kh*d, heads*v
    conv = dec.params[p + "conv1d.weight"]["shape"]
    if (conv[:2] != [keys*2 + values, 1] or len(conv) != 3 or dec.width(p+"in_proj_qkv") != conv[0]
            or dec.width(p+"in_proj_z") != values or dec.width(p+"norm") != v
            or any(dec.width(p+"in_proj_"+slot) != heads for slot in ("a", "b"))
            or any(dec.params[p+slot]["shape"] != [heads] for slot in ("dt_bias", "A_log"))):
        raise ValueError("Delta scan projection, convolution or gate width mismatch")

    def op(key, kind, *args, **attrs):
        return dec.emit("delta." + key, kind, *args, **attrs)

    weights = [p + "conv1d.weight"]
    if p + "conv1d.bias" in dec.params:
        weights.append(p + "conv1d.bias")
    x = op("channels", "transpose", qkv, dim0=1, dim1=2)
    x = op("conv", "conv1d", x, params=weights, padding=conv[-1]-1, groups=conv[0])
    if conv[-1] > 1:
        x = op("trim", "slice", x, dim=-1, end="S", scatter_backward=True)
    x = op("tokens", "transpose", op("activation", "silu", x), dim0=1, dim1=2)
    op("split", "split", x, dim=-1, sizes=[keys, keys, values], expected_extent=conv[0])
    features = [dec.group + ".delta." + tag for tag in "qkv"]
    dec.ops[-1]["outputs"] = features
    parts = []
    for (tag, count, width), feature in zip((("q", kh, d), ("k", kh, d), ("v", heads, v)), features):
        parts.append(op(tag + "_view", "view", feature, shape=["B", "S", count, width]))
    beta = op("beta", "sigmoid", beta)
    a = op("input_float", "cast", a, dtype="fp32")
    decay = op("decay", "delta_decay", a, params=[p + "dt_bias", p + "A_log"])
    y = op("scan", "chunk_delta", *parts, beta, decay, chunk_size=contract["chunk_size"])
    shape = ["B", "S", heads, v]
    fp = op("norm_float", "cast", y, dtype="fp32")
    var = op("variance", "mean_last", op("square", "square", fp))
    inv = op("inverse", "rsqrt", op("eps", "scalar_pointwise", var, identity_grad=True, workspace_path="epsilon"))
    norm = op("normalized", "mul", fp, inv)
    norm = op("norm_weight", "weight_mul", op("normalized_cast", "cast", norm, dtype="compute"),
              params=[p + "norm.weight"])
    gate = op("gate_view", "view", z, shape=shape)
    gate = op("gate", contract["gate"], op("gate_float", "cast", gate, dtype="fp32"))
    product = op("gated", "mul", op("weight_float", "cast", norm, dtype="fp32"), gate)
    y = op("out", "cast", product, dtype="compute")
    return op("flatten", "view", y, shape=["B", "S", values])


def forward(ctx, node, module, pfx):
    from .ops import TensorState
    q, k, v, beta, decay = (ctx.tensors[n] for n in node.inputs)
    c = node.attrs["chunk_size"]
    if (type(c) is not int or c <= 0 or len(q.shape) != 4 or len(v.shape) != 4
            or q.shape != k.shape or q.shape[:2] != v.shape[:2] or v.shape[2] % q.shape[2]
            or beta.shape != v.shape[:3] or decay.shape != beta.shape or decay.dtype != "fp32"):
        raise ValueError(f"{pfx}: invalid delta scan inputs")
    b, s, h, dv = v.shape
    dk = q.shape[-1]
    count = (s+c-1)//c
    if not 1 <= count <= 4096:
        raise ValueError(f"{pfx}: unsupported chunk count {count}")
    tiles = (b, h, count, c)
    key, val, matrix = tiles+(dk,), tiles+(dv,), tiles+(c,)
    state = (b, h, dk, dv)
    saved, stages = [], {}

    def alloc(name, shape, *inputs, keep=None, dtype="fp32"):
        bid = ctx.g.temp(pfx + "." + name, ctx.nbytes(shape, dtype), inputs=inputs, module=module,
                         shape=shape, dtype=dtype)
        if keep is not None and not ctx.plan.inference_only:
            saved.append(bid)
            stages.setdefault(keep, []).append(bid)
        return bid

    qk = []
    for tag, t in (("query", q), ("key", k)):
        source = t.block_id
        if t.shape[2] != h:
            source = alloc(tag + ".repeat", (b, s, h, dk), source, dtype=t.dtype)
        raw = alloc(tag + ".float", (b, h, s, dk), source, keep="norm")
        inv = alloc(tag + ".inv_norm", (b, h, s, 1), raw, keep="norm")
        norm = alloc(tag + ".normalized", (b, h, s, dk), raw, inv)
        qk.append(alloc(tag + ".padded", key, norm, keep="pair"))
    query, keys = qk
    values = alloc("value.padded", val, v.block_id, keep="beta")
    weights = alloc("beta.padded", tiles, beta.block_id, keep="beta")
    vb = alloc("v_beta", val, weights, values)
    kb = alloc("k_beta", key, weights, keys, keep="pair")
    mask = alloc("causal", (c, c), keep="pair", dtype="bool")
    cum = alloc("cum_decay", tiles, decay.block_id)
    diff = alloc("decay_diff", matrix, cum)
    pair = alloc("pairwise_decay", matrix, alloc("masked", matrix, diff, mask), keep="pair")
    kk = alloc("kk", matrix, kb, keys, keep="pair")
    system = alloc("system", matrix, kk, pair, keep="solve")
    qk = alloc("qk", matrix, query, keys, keep="pair")
    local = alloc("intra_chunk", matrix, qk, pair, keep="scan")
    decay_kb = alloc("decayed_k_beta", key, kb, alloc("kb_exp", tiles, cum, keep="pair"))
    new_values = alloc("solve_value", val, system, vb, keep="solve")
    gains = alloc("solve_key", key, system, decay_kb, keep="solve")
    current = alloc("state.0", state, keep=0)
    output = alloc("output", val, new_values)
    scaled_q = alloc("scaled_query", key, query, alloc("q_exp", tiles, cum, keep="pair"),
                     keep="scan" if count > 1 else None)
    scaled_k = alloc("scaled_key", key, keys, alloc("k_exp", tiles, cum, keep="pair"), keep="scan")
    carry = alloc("carry", (b, h, count), cum, keep="scan")
    for i in range(count):
        tile = (b, h, c, dv)
        product = alloc(f"predict.{i}", tile, gains, current)
        update = alloc(f"update.{i}", tile, new_values, product, keep=i)
        inter = alloc(f"inter.{i}", tile, scaled_q, current)
        within = alloc(f"within.{i}", tile, local, update)
        ctx.g.emit(f"{pfx}.write.{i}", inputs=[output, inter, within], module=module)
        old = alloc(f"decayed.{i}", state, current, carry)
        change = alloc(f"change.{i}", state, scaled_k, update)
        current = alloc(f"state.{i+1}", state, old, change, keep=i+1 if i+1 < count else None)
    bid = alloc("trim_cast", v.shape, output, dtype=v.dtype)
    ctx.tensors[node.outputs[0]] = TensorState(bid, v.shape, v.dtype,
                                             any(t.requires_grad for t in (q, k, v, beta, decay)))
    return saved, dict(stages=stages, count=count)


def backward(ctx, state, module, grad):
    node = state.node
    stages, count = state.extra["stages"], state.extra["count"]
    q, _, v, _, _ = (ctx.tensors[n] for n in node.inputs)
    b, _, heads, width = v.shape
    shape = (b, heads, q.shape[-1], width)
    carry = None
    for i in reversed(range(count)):
        inputs = [grad, carry, *stages[i], *stages["scan"]]
        carry = ctx.g.temp(f"{node.id}.backward.state.{i}", ctx.nbytes(shape, "fp32"), module=module,
                           shape=shape, dtype="fp32", inputs=inputs)
    for phase in ("solve", "pair", "beta", "norm"):
        ctx.g.emit(f"{node.id}.backward.{phase}", module=module, inputs=[grad, carry, *stages[phase]])
    for name in node.inputs:
        t = ctx.tensors[name]
        if t.requires_grad:
            dx = ctx.g.temp(f"{node.id}.backward.{name}", ctx.nbytes(t.shape, t.dtype), module=module,
                            inputs=[grad, carry], shape=t.shape, dtype=t.dtype)
            ctx.accumulate_tensor_grad(name, dx, module)
