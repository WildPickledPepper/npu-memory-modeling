"""Hashed token history, projected feature gate and depthwise convolution."""
import ast
import re


def supported(tree, cfg):
    if cfg.get("rmsnorm_implementation", "eager") != "eager":
        return False
    from .source_storage import _implementation
    if not {"upcast", "gated_conv"} <= _implementation(tree)[0]:
        return False
    hashes = gates = False
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        code = ast.unparse(cls)
        if all(k in code for k in ("self.ngram_embedding(", "torch.bitwise_xor", "torch.remainder",
                                   "self.ngram_heads_offsets", "self.ngram_heads_vocab_sizes",
                                   "self.layer_multipliers", "self._shift_right_ignore_eos")):
            hashes = True
        if all(k in code for k in ("self.norm_key(self.key_proj(", "self.norm_query(", "self.norm_conv(",
                                   "self.value_proj(", "torch.sigmoid(gate)", "gate.abs().clamp_min(",
                                   "gate.sign()", "conv_dilation = config.ngram_size", "dilation=conv_dilation",
                                   "causal_conv1d_fn(", "activation='silu'", "self._short_conv(")):
            gates = True
    return hashes and gates


def local_rows(name, rows, layout):
    if not layout:
        return rows
    patterns = layout["patterns"]
    if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
        raise ValueError("Invalid host vocabulary owners")
    if not any(re.fullmatch(re.escape(p).replace(r"\{\*\}", r"\d+"), name.removesuffix(".weight"))
               for p in patterns):
        raise ValueError("Host embedding is outside the declared vocabulary owners")
    size = layout["size"]
    if type(size) is not int or size < 1 or rows % size:
        raise ValueError("Host vocabulary requires an explicit rank-local uneven partition")
    return rows // size


def lower(dec, p, x, streams):
    n, heads = dec.cfg["ngram_size"], dec.cfg["heads_per_ngram"]
    if type(n) is not int or not 2 <= n <= 64 or type(heads) is not int or heads < 1:
        raise ValueError("Invalid token history size")
    total = (n-1)*heads
    emb = p + "ple_embedding."
    weight = emb + "ngram_embedding.weight"
    rows, feature = dec.params[weight]["shape"]
    h = dec.h
    conv = dec.params[p + "conv1d.weight"]["shape"]
    if (len(conv) != 3 or conv[:2] != [streams*h, 1] or
            dec.params[p+"key_proj.weight"]["shape"] != [streams*h, feature*total] or
            dec.params[p+"value_proj.weight"]["shape"] != [h, feature*total]):
        raise ValueError("Incompatible hashed embedding, grouped convolution or projection")

    def op(key, kind, *inputs, **attrs):
        return dec.emit("ple." + key, kind, *inputs, **attrs)

    def norm(key, t):
        return dec.grouped_norm("ple." + key, t, p + key + ".weight", streams)

    dec.blocks[-1]["inputs"].append("input_ids")
    buffers = []
    for name, size in (("layer_multipliers", n), ("ngram_heads_vocab_sizes", total),
                       ("ngram_heads_offsets", total)):
        buffers.append(emb + name)
        dec.buffers.append(dict(name=buffers[-1], shape=[size], module_group=dec.group, dtype="int64"))
    ids = op("hash", "ngram_ids", "input_ids", order=n, heads=heads)
    dec.ops[-1]["buffers"] = buffers
    lookup = op("lookup", "embedding", ids, params=[weight])
    if dec.weights[weight]["host_only"]:
        dec.weights[weight]["shape"] = [local_rows(weight, rows, dec.sig.get("host_vocab_layout")), feature]
        dec.unknown.append("Host vocabulary lookup assumes returned rows on device. Check rank partition, "
                           "prefetch, deduplication, sparse row gradients and transfer buffers.")
    z = op("rows", "view", lookup, shape=["B", "S", feature*total])
    key = norm("norm_key", dec.linear(p, "key_proj", z, "ple.key_proj"))
    value = dec.linear(p, "value_proj", z, "ple.value_proj")
    query = norm("norm_query", x)
    product = op("product", "mul", key, query)
    product = op("groups", "view", product, shape=["B", "S", streams, h])
    reduced = op("sum", "sum_dim", product, dim=-1)
    raw = op("scale", "scalar_pointwise", reduced, workspace_path="scale")
    gate = op("gate", "sigmoid", op("root", "signed_sqrt", raw))
    gate = op("gate_view", "view", gate, shape=["B", "S", streams, 1])
    value = op("shared", "view", value, shape=["B", "S", 1, h])
    value = op("gated", "mul", gate, value)
    flat = op("flatten", "view", value, shape=["B", "S", streams*h])
    z = norm("norm_conv", flat)
    channels = op("channels", "transpose", z, dim0=1, dim1=2)
    z = op("conv", "conv1d", channels, params=[p + "conv1d.weight"], padding=(conv[-1]-1)*n,
           groups=streams*h, dilation=n)
    if conv[-1] > 1:
        z = op("trim", "slice", z, dim=-1, end="S", scatter_backward=True)
    z = op("tokens", "transpose", op("activation", "silu", z), dim0=1, dim1=2)
    dec.unknown.append("Hashed rows use no cached history. Check padding mask copies, packed input boundaries "
                       "and index temporaries before accepting the lookup schedule.")
    return op("local", "add", flat, z)


def hash_rows(ctx, node, pfx, module, buffers):
    from .ops import TensorState
    ids = ctx.tensors[node.inputs[0]]
    b, s = ids.shape
    n, h = node.attrs["order"], node.attrs["heads"]
    if ids.dtype not in ("int32", "int64") or type(n) is not int or not 2 <= n <= 64 or type(h) is not int or h < 1:
        raise ValueError("Invalid n-gram index input")

    def alloc(key, shape, *inputs):
        return ctx.g.temp(pfx + "." + key, ctx.nbytes(shape, "int64"), inputs=inputs, module=module,
                          dtype="int64", shape=shape)
    history = (b, s+n-1)
    shifted = [alloc("history", history, ids.block_id)]
    for i in range(1, n):
        shifted.append(alloc(f"shift.{i}", history, shifted[0]))
    blocks = []
    for order in range(2, n+1):
        mixed = alloc(f"mix.{order}", history, *shifted[:order], *buffers)
        remainder = alloc(f"remainder.{order}", (*history, h), mixed, *buffers)
        blocks.append(alloc(f"offset.{order}", (*history, h), remainder, *buffers))
    width = h*(n-1)
    bid = alloc("concat", (*history, width), *blocks)
    ctx.tensors[node.outputs[0]] = TensorState(bid, (b, s, width), "int64", False,
                                               (history[1]*width, width, 1), (n-1)*width)
