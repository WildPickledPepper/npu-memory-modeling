"""A2 workspace contracts for composite calls and non-contiguous layouts."""
from math import prod

from .schema import dtype_width
from .tensor_layout import contiguous
from .workspace_model import BASE, MIB, align


VERSION = "a2-910b4-9.2.1-v2"


def role(op, attrs, node_id, decoder):
    """Recover older decoder tags only for graphs carrying decoder source evidence."""
    if op == "scalar_pointwise":
        if attrs.get("attention_scale"):
            return "scale"
        if attrs.get("workspace_path"):
            hint = attrs["workspace_path"]
            return hint if hint in ("rotary", "scale", "epsilon", "masked_scores", "blocked") else None
        if not decoder:
            return None
        tag = node_id.rsplit(".", 1)[-1]
        if tag in ("q_rotary", "k_rotary", "kv_rotary", "inverse_rotary", "q_rope", "k_rope"):
            return "rotary"
        if tag in ("eps", "pre_eps"):
            return "epsilon"
        if tag in ("scale", "inject_scale", "injection", "route_weights", "post_scale"):
            return "scale"
        if tag in ("masked_scores", "blocked"):
            return tag
        return None
    if op == "custom_op":
        outputs = attrs.get("outputs", [])
        if outputs and all(x.get("requires_grad") is False for x in outputs):
            if len(outputs) == 1 and (attrs.get("workspace_path") == "causal_mask"
                                     or decoder and outputs[0]["name"] == "causal_mask"):
                return "causal_mask"
            if decoder and len(outputs) == 9 and [x["name"].split(".")[-1] for x in outputs[:3]] == [
                    "attn_mask", "rotary_cos", "rotary_sin"]:
                return "mask_rope"
        return None
    return op


def operation(ctx, node):
    return role(node.op, node.attrs, node.id, ctx.decoder_source)


def _rotated_shape(node, shape):
    dim = node.attrs.get("rotary_dim", shape[-1])
    if type(dim) is not int or not 0 < dim <= shape[-1] or dim % 2:
        return None
    return (*shape[:-1], dim)


def rotary(ctx, node, module, prefix):
    """Materialize two products and rotate-half. Coefficients have no gradient."""
    from .ops import TensorState
    x = ctx.tensors[node.inputs[0]]
    if len(x.shape) != 4 or len(node.outputs) != 1:
        return None
    part = _rotated_shape(node, x.shape)
    if part is None:
        return None
    coeffs = [ctx.tensors[n] for n in node.inputs[1:]]
    if any(t.requires_grad for t in coeffs):
        return None
    ids = [t.block_id for t in coeffs]
    name = prefix + node.id
    def temp(tag, shape, inputs):
        return ctx.g.temp(name + tag, ctx.nbytes(shape, x.dtype), inputs=inputs, module=module,
                          shape=shape, dtype=x.dtype)
    left = temp(".cos_product", part, [x.block_id, *ids[:1]])
    neg = temp(".neg_half", (*part[:-1], part[-1]//2), [x.block_id])
    rotation = temp(".rotate_half", part, [neg, x.block_id])
    right = temp(".sin_product", part, [rotation, *ids[1:2]])
    out = temp("" if part == x.shape else ".rotated", part, [left, right])
    if part != x.shape:
        out = temp("", x.shape, [out, x.block_id])
    ctx.tensors[node.outputs[0]] = TensorState(out, x.shape, x.dtype, x.requires_grad)
    return [i for i in ids[:2] if i is not None]


def rotary_grad(ctx, node, module, dy, saved):
    x = ctx.tensors[node.inputs[0]]
    if not x.requires_grad:
        return
    part = _rotated_shape(node, x.shape)
    def tmp(tag, *ins, shape=part):
        return ctx.g.temp(node.id + ".backward." + tag, ctx.nbytes(shape, x.dtype),
                          inputs=ins, module=module, shape=shape, dtype=x.dtype)
    left = tmp("cos_product", dy, *saved[:1])
    right = tmp("sin_product", dy, *saved[1:])
    rotated = tmp("rotate_half", right)
    grad = tmp("add", left, rotated)
    if part != x.shape:
        grad = tmp("merge", grad, dy, shape=x.shape)
    ctx.accumulate_tensor_grad(node.inputs[0], grad, module)


def _shape_cost(ctx, node, kind, phase):
    """Model the sampled sub-operation only. A tuple identifies the consuming event."""
    fwd = phase == "forward"
    attrs = node.attrs
    if kind in ("causal_mask", "mask_rope"):
        out = attrs["outputs"][0]
        if fwd and len(out["shape"]) == 4 and out["shape"][-1] == out["shape"][-2]:
            return [("", 512, "mask comparison and selection")]
        return None
    if not node.inputs or ctx.plan.compute_dtype != "bf16":
        return None
    x = ctx.tensors[node.inputs[0]]
    shape = x.shape
    if not shape:
        return None
    rows, width = prod(shape[:-1]), shape[-1]
    length = prod(shape)
    size = length * dtype_width(x.dtype)
    dense = contiguous(shape, x.stride)
    if kind == "cross_entropy" and attrs.get("upcast_dtype", "fp32") == "fp32":
        if attrs.get("vocab_parallel"):
            if fwd:
                return [(".max", align(4*rows)+512, "local maximum"),
                        (".target", BASE+1024+align(rows*4), "target index"),
                        (".sum", 1024, "local exponential sum")]
            return [(".local_softmax_grad_inplace", BASE+1024+align(rows*4), "target scatter")]
        if fwd:
            return [(".log_softmax.forward", 512, "log softmax"), (".nll_loss.forward", 1536, "NLL")]
        return [(".nll_loss.backward", 512+4*rows if rows >= 128 else 512, "NLL gradient"),
                ("log_softmax.backward", 0, "log softmax gradient")]
    if kind == "chunked_cross_entropy":
        return tile_costs(ctx, node, phase)
    if kind == "embedding" and fwd and ctx.manifest.resolve_owner_param(node.params[0]).host_only:
        # Flattening a strided slice and preparing unique row indices. The host
        # parameter itself is not an NPU allocation.
        return [("", BASE+align(length*8)*2, "unique and inverse indices")]
    if kind == "embedding" and fwd and x.dtype == "int64":
        return [("", 0 if dense else align(size)+1536, "dense index lookup")]
    if kind == "matmul" and len(shape) == 4 and len(node.inputs) == 2:
        y = ctx.tensors[node.inputs[1]]
        if y.shape[:2] != shape[:2] or y.dtype != "bf16" or x.dtype != "bf16":
            return None
        packed = [align(ctx.nbytes(t.shape, t.dtype))+2048 for t in (x, y)
                  if not contiguous(t.shape, t.stride)]
        if packed and not attrs.get("transpose_a") and not attrs.get("transpose_b"):
            return [("", sum(packed), "batched non-dense packing")]
    if kind == "flash_attention":
        if (len(shape) != 4 or len(node.inputs) not in (3, 4) or x.dtype != "bf16"
                or attrs.get("layout", "BNSD") != "BNSD" or attrs.get("keep_prob", 1.0) != 1.0
                or width not in (64, 128, 256) or shape[2] > 4096):
            return None
        # Scale only the variable part of the isolated BNSD attention path.
        from .workspace_model import estimate
        ref = estimate("flash_attention", phase, min(2048, shape[2]), 64)
        if ref is not None:
            variable = max(0, ref-BASE)
            return [("", BASE+align(variable*prod(shape)//(4*min(2048, shape[2])*64)),
                     "BNSD attention reference")]
    if kind == "rotary" and len(shape) == 4 and (part := _rotated_shape(node, shape)):
        # Eager rotate-half consists of negating a half-view, concatenating it,
        # multiplying by the two broadcast coefficients and summing the terms.
        pack = fwd and not contiguous(part, x.stride)
        return [(".rotate_half", 1536, "strided half-copy"),
                (".cos_product", align(ctx.nbytes(part, x.dtype))+2048 if pack else 0, "ND product")]
    if kind in ("epsilon", "scale", "blocked", "masked_scores"):
        if kind == "masked_scores" and len(node.inputs) != 2:
            return None
        scratch = 0 if dense else align(size)+2048
        if kind == "masked_scores" and ctx.tensors[node.inputs[1]].dtype == "bool":
            scratch = 1024
        return [("", scratch, kind)]
    if kind == "rmsnorm":
        if attrs.get("upcast_dtype") == "fp32":
            if fwd:
                costs = [(".square", 1536, "FP32 square"), (".rstd", 1024, "mean")]
                if not dense:
                    costs.append((".to_fp32", align(size)+512, "cast packing"))
                return costs
            return [("", 4*length + 512, "FP32 broadcast gradient")]
        if not node.params and x.dtype == "fp32":
            return [("", 1536 if fwd else size+512, "unweighted RMS")]
        if attrs.get("implementation") in (None, "npu_rms_norm"):
            return [("", BASE+(256 if fwd else 1280), "fused RMS")]
    if kind == "silu_mul" and len(node.inputs) == 2:
        return [(".silu" if fwd else "", 0 if dense else align(size)+512, "eager SiLU and product")]
    if kind == "mul" and len(node.inputs) == 2:
        result = ctx.tensors[node.outputs[0]]
        if fwd:
            return [("", 0, "elementwise multiply")]
        return [(f".sum_to_size.{i}", 1024, "broadcast reduction")
                for i, n in enumerate(node.inputs) if ctx.tensors[n].requires_grad
                and ctx.tensors[n].shape != result.shape] or [("", 0, "dense multiply gradient")]
    if kind in ("weight_mul", "sigmoid", "square", "rsqrt", "delta_decay", "signed_sqrt"):
        if kind == "delta_decay":
            return [(".softplus" if fwd else "", 0 if fwd else 1024, "decay and bias")]
        if kind == "signed_sqrt":
            return [(".sqrt" if fwd else "", 0 if fwd else 4*size+1024, "sqrt derivative")]
        uses_power = (kind == "square" and fwd) or (kind == "rsqrt" and not fwd)
        return [("", 1536 if uses_power or not dense else 0, "pointwise")]
    if kind in ("contiguous", "reshape", "split", "repeat_kv"):
        if kind == "split":
            return [(".cat", 0, "concatenate dense gradients")] if not fwd else None
        if kind == "repeat_kv":
            return [("", 1024 if not fwd else 0 if dense else align(size)+2048, "head expansion")]
        return [("", 1536 if not dense else 0, "copy strided view")]
    if kind == "dropout" and attrs.get("assume_active"):
        return [("", 1024 if fwd else 0, "active dropout")]
    if kind == "softmax" and x.dtype in ("bf16", "fp32"):
        return [(".softmax" if fwd else ".softmax.backward",
                 (512 if fwd else 0) + (align(size)+2048 if not dense else 0), "softmax")]
    if kind == "divide_sum":
        return [(".sum" if fwd else "", 1024 if fwd else size+512, "normalize by sum")]
    if kind == "subtract_max":
        return [(".max" if fwd else "", align(4*rows)+512+(0 if fwd else BASE+512), "max and scatter")]
    if kind == "append_sink":
        return [("", align(rows*2)+ (512 if fwd else 1536), "sink broadcast")]
    if kind == "gather_rows" and len(node.inputs) == 2:
        n = prod(ctx.tensors[node.inputs[1]].shape)
        return [("", 512 if fwd else BASE + 1536 + 3*align(n*4), "row gather and index-add")]
    if kind == "gather_last":
        return [("", BASE+1024+align(4*prod(ctx.tensors[node.inputs[1]].shape)), "gather and scatter")]
    if kind in ("lookup_ids", "index_mask"):
        return [("", BASE+512 if kind == "lookup_ids" else align(4*rows)+512, "index operations")]
    if kind == "ngram_ids":
        return [(".history", align(8*length)+512, "shifted index rows")]
    if kind == "masked_scatter":
        return [("" if fwd else ".backward.2", BASE + (length+1024 if fwd else 5*length+2048),
                 "masked scatter and select")]
    if kind == "bilinear_grid" and len(shape) == 2:
        return [("", 0, "floor and coefficient conversion")]
    if kind == "stream_projection":
        return [(".linear" if fwd else "", 0 if fwd else 24*width+1024, "projection and scale")]
    if kind == "group_linear" and len(shape) == 4:
        return [("", size + 2048 if fwd else size + align(2*prod(ctx.tensors[node.outputs[0]].shape))+2560,
                 "batched projection packing")]
    if kind == "index_select_tokens" and attrs.get("method") in ("weighted", "compressed"):
        count = attrs["top"] if attrs["method"] == "weighted" else min(
            attrs["budget"]//attrs["group"], (shape[1]+attrs["group"]-1)//attrs["group"])
        return [(".topk", BASE + align(rows*(128+8*count)) + 3072, "index selection")]
    if kind == "chunk_delta" and attrs.get("chunk_size") == 64:
        b, seq, heads, d = ctx.tensors[node.inputs[2]].shape
        if fwd:
            return [(".query.inv_norm", 1024, "query reduction"), (".key.inv_norm", 1024, "key reduction"),
                    (".cum_decay", align(4*b*heads*seq), "decay scan")]
        return [(".backward.pair", 32768, "chunk pair reduction"),
                (".backward.norm", 4*b*heads*seq*d+512, "broadcast gradient")]
    return None


def tile_costs(ctx, node, phase):
    """Project full and tail tiles independently. Cube calls on one stream are sequential."""
    attrs = node.attrs
    x = ctx.tensors[node.inputs[0]]
    if len(node.params) != 1 or x.dtype != "bf16":
        return None
    vocab, hidden = ctx.effective_param_shape(node.params[0])
    tokens = prod(x.shape[:-1])
    rule = attrs.get("tile_schedule")
    fwd = phase == "forward"
    if rule:
        if rule.get("axis") != "vocab":
            return None
        tokens = rule.get("valid_tokens", tokens)
        width, extent = rule["tile_vocab"], vocab
    else:
        width, extent = attrs.get("tile_tokens", 128), tokens
    cache = ctx.g.backend.config.get("aclnn_matmul", {}).get("queries", {})
    peaks = []
    for part in sorted({min(width, extent), extent % width} - {0}):
        m, n = (tokens, part) if rule else (part, vocab)
        # The batch-one ND path is a proxy for the contiguous matrix call.
        projection = cache.get(f"bf16 0 2 {n} {hidden} 1 {m} {hidden}")
        if projection is None:
            projection = 20*MIB+512 if m >= 1024 and min(hidden, n) >= 1024 else 0
        candidates = [projection] if fwd or rule and not rule.get("store_logits") else []
        if not fwd:
            candidates += [cache.get(f"bf16 0 1 {m} {hidden} {m} {n}", projection),
                           cache.get(f"bf16 0 0 {n} {hidden} 1 {m} {n}", projection)]
        if not rule:
            candidates.append(1536 if fwd else align(4*m)+512)
        peaks.append(max(candidates))
    if not rule:
        return [("chunked_cce."+phase, max(peaks), "sequential token tile")]
    slots = [(f".{phase}.slots", peaks[-1], "full projection tile")]
    if extent % width and (fwd or not rule.get("store_logits")):
        slots.append((f".{phase}.tail", peaks[0], "tail projection tile"))
    return slots


def projection(ctx, node, phase):
    """Grouped MMs and the embedding branch use the pre-existing scratch interface."""
    if not node.inputs or not node.params or ctx.plan.compute_dtype != "bf16":
        return None
    x = ctx.tensors[node.inputs[0]]
    w = ctx.effective_param_shape(node.params[0])
    if node.op == "embedding" and len(w) == 2 and x.dtype == "int64":
        if node.attrs.get("sparse") or node.attrs.get("scale_grad_by_freq"):
            return None
        rows = prod(x.shape)
        vocab, h = w
        small = rows < 512 or (rows + vocab)*h*2 < 100*2**20
        if small:
            return BASE + 4*h*(vocab+rows) + 3584 + min(12*rows, 14848)
        return BASE + 320*h + 3072 + 12*rows
    if node.op == "grouped_matmul" and len(w) == 3 and len(x.shape) == 2:
        if node.attrs.get("implementation") not in (None, "aclnnGroupedMatmulV5"):
            return None
        if not ctx.manifest.resolve_owner_param(node.params[0]).is_expert or w[-1] != x.shape[-1]:
            return None
        # GMM forward, dX and dW have separate calls. The dW workspace
        # does not include a subsequent contiguous gradient conversion.
        return BASE + 512
    return None


def schedule(ctx, node, phase, start):
    """Bind each temporary to its actual local event. A partial match cannot claim coverage."""
    kind = operation(ctx, node)
    costs = _shape_cost(ctx, node, kind, phase)
    if not costs:
        return False
    graph = ctx.g
    window = [event for event in graph.events[start:] if event.source == "in_graph"
              and not event.op.startswith(("bwd.acc.", "grad.accumulate_tied."))]
    grouped = {}
    for suffix, size, reason in costs:
        matches = [e for e in window if e.op.endswith(suffix)] if suffix else [e for e in window if e.writes]
        if not matches:
            return False
        if not suffix and len(matches) > 1 and size:
            return False
        eid = matches[0].event_id
        if eid not in grouped or size > grouped[eid][0]:
            grouped[eid] = size, reason
    for eid, (size, reason) in grouped.items():
        label = f"{node.id}.{phase}.{reason}.workspace"
        graph.scratch(eid, label, size)
        graph.backend.record(label, eid, size, 0, VERSION + " conditional " + reason)
    graph.backend.workspace_audit.mark(node.op, phase, "conditional")
    return True
