"""Offline, opt-in empirical workspace rules. All quantities are bytes per invocation."""
from collections import Counter
from math import prod

from .tensor_layout import contiguous

VERSION = "a2-910b4-9.2.1-v1"
TARGET = dict(hardware="910B4", cann="9.2.1", torch_npu="2.10.0.post7",
              dispatch="aclnn", cube_math_type=0)
MIB = 1 << 20
BASE = 16 * MIB

# These are execution contracts. A composite or custom path must retain its own
# temporaries, even if no additional allocator-visible workspace is known.
FAMILIES = {
    "layout": "view transpose permute flatten reshape slice expand split contiguous clone cat",
    "collective": "ep_all_to_all parallel_gather cp_exchange sp_reduce_scatter",
    "projection": "linear matmul bmm grouped_matmul group_linear stream_projection",
    "vision": "conv1d conv2d conv3d batch_norm2d adaptive_avg_pool2d max_pool2d bilinear_grid masked_scatter",
    "pointwise": "add mul weight_mul square scalar_pointwise rsqrt cast gelu silu sigmoid relu silu_mul dropout",
    "reduction": "sum_dim mean_last mean_dim layer_norm rmsnorm subtract_max divide_sum softmax",
    "attention": "flash_attention repeat_kv append_sink index_mask index_select_tokens",
    "routing": "embedding lookup_ids gather_last gather_rows ngram_ids topk token_mask",
    "loss": "cross_entropy chunked_cross_entropy square_mean_loss",
    "sequence": "chunk_delta delta_decay sqrt_softplus signed_sqrt",
    "program": "autograd custom_op",
}
FAMILY = {op: family for family, names in FAMILIES.items() for op in names.split()}


def align(size):
    return (size + 511) // 512 * 512


def _interpolate(n, steps, values):
    """Interpolate within one fixed implementation family, never across chip versions."""
    for i, (lo, hi) in enumerate(zip(steps, steps[1:])):
        if lo <= n <= hi:
            return align((values[i]*(hi-n) + values[i+1]*(n-lo)) // (hi-lo))
    return None


def estimate(op, phase, rows, width, *, k=None, vocab=None):
    """BF16 shape laws for the sampled branches, with FP32 router logits and CE."""
    fwd = phase == "forward"
    limit = 96**2 if op in ("batch_norm2d", "max_pool2d", "adaptive_avg_pool2d") else 4096
    if not 1 <= rows <= limit or not 1 <= width <= 262144:
        return None
    size = 2 * rows * width
    if op in ("grad_add_tn", "grad_add_nt"):
        return align(size) + 2048
    if op in ("relu", "silu", "sigmoid", "gelu", "clone", "grad_add_nn", "add", "mul",
              "scalar_pointwise", "split", "slice", "cat", "matmul", "bmm",
              "cast", "copy", "grad_cast", "divide", "inplace_add", "token_mask", "silu_mul"):
        return 0
    if op == "flash_attention":
        steps = (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048)
        values = ((16876544, 17040384, 17564672, 20448256, 24642560, 30409728, 46662656, 69207040,
                   63964160, 63964160) if fwd else
                  (16913408, 17172480, 34998272, 38537216, 118622208, 119015424, 98830336, 108204032,
                   109842432, 111480832))
        return _interpolate(rows, steps, values)
    if op in ("conv2d", "conv3d"):
        values = {("conv2d", True): (19456, 52224, 191488, 429056, 764928, 1731584),
                  ("conv2d", False): (47616, 80384, 266752, 586240, 1036800, 2331136),
                  ("conv3d", True): (16822272, 16939008, 17418240, 18225152, 19359744, 22611968),
                  ("conv3d", False): (69632, 235520, 911360, 2045952, 3639296, 25241600)}
        return _interpolate(rows, (64, 128, 256, 384, 512, 768), values[op, fwd])
    if op == "npu_swiglu":
        return BASE
    if op == "chunk_delta_pair":
        return 0 if fwd else 32768 if rows == 64 else 1024
    if op == "chunked_ce_reference":
        return 1536 if fwd else width*1024 + 2560
    if op == "cross_entropy":
        op = "nll_loss"
    if op in ("softmax", "log_softmax"):
        return 512 if fwd else 0
    if op == "nll_loss":
        return 1536 if fwd else 512 + 4*rows if rows >= 128 else 512
    if op == "embedding" and vocab and width % 128 == 0 and rows % 64 == 0:
        if fwd:
            return 0
        if rows < 512 or (rows + vocab) * width * 2 < 100*MIB:
            return BASE + 4*width*(vocab + rows) + 3584 + min(12*rows, 14848)
        return BASE + 320*width + 3072 + 12*rows
    if op in ("batch_norm2d", "max_pool2d", "adaptive_avg_pool2d"):
        if op == "batch_norm2d":
            return 3072 if fwd else 512
        if op == "max_pool2d":
            return BASE + 512
        return 1024 if fwd else size + 512
    if rows < 32 or rows % 32 or width % 32 or width > 8192:
        return None
    if op == "topk" and k in (2, 4, 6, 8) and k <= width:
        if not fwd:
            return BASE + 1024 + rows*k*4
        return 2048 + rows*32 if k == 8 else BASE + 3072 + rows*(128 + 8*k)
    if op == "gather_last" and k in (4, 8):
        return BASE + 1024 + rows*k*4
    if op == "gather_rows" and k == 2:
        return 512 if fwd else BASE + 1536 + 3*align(rows*8)
    if op == "square":
        return 1536 if fwd else 0
    if op == "rsqrt":
        return 0 if fwd else 1536
    if op == "contiguous":
        return 1536 if fwd else 0
    if op in ("mean_dim", "mean_last", "divide_sum"):
        return 1024 if fwd else size + 512
    if op in ("dropout", "sum_dim"):
        return 1024 if fwd else 0
    if op in ("weight_mul", "repeat_kv", "expand", "delta_decay"):
        return 0 if fwd else 1024
    if op in ("sqrt_softplus", "signed_sqrt"):
        return 0 if fwd else 4*size + 1024
    if op == "rmsnorm_eager":
        return 1536 if fwd else 2*size + 512
    if op == "rmsnorm":
        return BASE + 256 if fwd else BASE + (1024 if width <= 512 else 1280)
    if op == "subtract_max":
        return 512 + 4*rows if fwd else BASE + 1024 + 4*rows
    if op == "lookup_ids":
        return BASE + 512
    if op == "masked_scatter":
        return BASE + rows*width + 1024 if fwd else BASE + 5*rows*width + 2048
    if op == "grouped_matmul":
        return BASE + 512
    if op == "square_mean_loss":
        return (1536 if rows*width <= 32768 else 12288) if fwd else size + 512
    if op == "append_sink":
        return 8*rows + (512 if fwd else 1536)
    if op == "group_linear":
        return 8*rows*width + (2048 if fwd else 2560 + 512*rows)
    if op == "ngram_ids":
        return 8*rows + 512
    if op == "bilinear_grid":
        return 0
    if op == "index_mask":
        return 512 + (4*rows if rows >= 128 else 0)
    if op == "stream_projection":
        return 0 if fwd else max(13312, 24*width + 1024)
    if op == "index_select_tokens":
        return estimate("topk", phase, rows, width, k=4) if fwd else None
    if op == "layer_norm":
        return 512 + align(rows*4) if fwd else BASE + (256 if width < 1024 else 320)*width
    if op == "conv1d":
        # Depthwise 4-tap convolution with three elements of padding.
        return (4*rows + 132)*width + 1024 if fwd else (6*rows + 216)*width + 1024
    return None


def grad_add(shape, dtype, layouts):
    if (dtype != "bf16" or len(shape) != 2 or layouts not in ("TN", "NT", "NN")
            or not 32 <= shape[0] <= 262144 or shape[0] % 32 or shape[1] % 32
            or not 128 <= shape[1] <= 4096):
        return None
    return 0 if layouts == "NN" else align(prod(shape)*2) + 2048


def modeled(ctx, node, phase):
    """Resolve only identified operator variants. Unknown dispatch never implies zero."""
    if not node.inputs or ctx.plan.compute_dtype != "bf16":
        return None
    op, a = node.op, node.attrs
    x = ctx.tensors[node.inputs[0]]
    if not x.shape or x.storage_offset:
        return None
    shape = x.shape
    rows, width = prod(shape[:-1]), shape[-1]
    if op in ("conv1d", "conv2d", "conv3d") and node.params:
        w = ctx.effective_param_shape(node.params[0])
        if (op == "conv1d" and x.dtype == "bf16" and len(shape) == 3 and len(node.params) == 1
                and shape[0] == 1 and w == (shape[1], 1, 4) and a.get("groups") == shape[1]
                and a.get("padding") == 3 and a.get("stride", 1) == a.get("dilation", 1) == 1
                and contiguous(shape, x.stride)):
            return estimate(op, phase, shape[-1], shape[1])
        if (op in ("conv2d", "conv3d") and x.dtype == "bf16" and len(node.params) == 1
                and shape[-1] == shape[-2] and contiguous(shape, x.stride) and not a
                and ((op == "conv2d" and shape[:-2] == (2, 16) and w == (32, 16, 3, 3))
                     or (op == "conv3d" and shape[:-2] == (2, 16, 4) and w == (32, 16, 2, 2, 2)))):
            return estimate(op, phase, shape[-1]*8, 32)
        return None
    if op == "flash_attention":
        if (len(shape) == 4 and shape[:2] == (1, 4) and width == 64 and len(node.inputs) == 3
                and a.get("layout") == "BNSD" and a.get("scale") == 0.125 and a.get("keep_prob") == 1.0
                and all(ctx.tensors[n].shape == shape and ctx.tensors[n].dtype == "bf16"
                        and contiguous(shape, ctx.tensors[n].stride) for n in node.inputs)):
            return estimate(op, phase, shape[2], width)
        return None
    if op == "custom_op" and a.get("implementation") == "npu_swiglu" and len(shape) == 2 and x.dtype == "bf16":
        return estimate("npu_swiglu", phase, rows, width)
    if op in ("matmul", "bmm"):
        y = ctx.tensors[node.inputs[1]]
        if (not a and x.dtype == y.dtype == "bf16" and contiguous(shape, x.stride)
                and contiguous(y.shape, y.stride) and not y.storage_offset
                and ((len(shape) == 2 and y.shape == (width, 64) and rows <= 2048 and width <= 4096)
                     or (len(shape) == 3 and shape[0] == 2 and width == 64 and shape[1] <= 2048
                         and y.shape[:2] == (2, 64) and y.shape[-1] <= 4096))):
            return 0
        return None
    if op == "cross_entropy":
        return None  # charged separately to log_softmax and nll_loss
    if op == "scalar_pointwise" and not (a.get("attention_scale") or a.get("implementation") == "mul_scalar"):
        return None
    if op == "token_mask" and x.dtype in ("int32", "int64"):
        return 0
    if op == "index_mask" and shape[-1] == 4 and x.dtype == "int64":
        return estimate(op, phase, shape[-2], shape[-2])
    if op == "lookup_ids" and a.get("top") == 4:
        return estimate(op, phase, prod(shape), 128)
    if op == "delta_decay" and x.dtype == "fp32":
        return estimate(op, phase, rows, width)
    if op == "cast" and x.dtype in ("fp32", "bf16") and contiguous(shape, x.stride):
        return 0 if a.get("dtype") in ("fp32", "bf16", "compute") else None
    if op in ("slice", "split", "cat", "reshape", "flatten"):
        if op == "cat" and len(node.inputs) == 2 and a.get("dim") == -1 and all(
                ctx.tensors[n].shape == shape and ctx.tensors[n].dtype == "bf16" and
                contiguous(shape, ctx.tensors[n].stride) for n in node.inputs):
            return 0
        if op == "slice" and phase == "backward" and a.get("scatter_backward"):
            return 0 if contiguous(shape, x.stride) else None
        if op == "split" and phase == "backward" and len(node.outputs) == 2:
            return 0
        if op in ("reshape", "flatten") and shape and len(shape) == 2 and x.stride == (1, rows):
            return 1536 if phase == "forward" else 0
        return None
    if op == "repeat_kv" and a.get("num_heads") == 2*a.get("num_kv_heads", 0) and x.dtype == "bf16":
        return 0 if phase == "forward" else 1024
    if op == "expand" and phase == "backward" and len(shape) == 2:
        return 1024
    if op == "bilinear_grid" and x.dtype == "fp32" and width == 4:
        return 0
    if op == "ngram_ids" and a.get("order") == 2 and a.get("heads") == 1:
        return estimate(op, phase, prod(shape), 128)
    if op == "stream_projection" and x.dtype == "fp32" and not a.get("inject") and a.get("streams") == 4:
        return estimate(op, phase, rows, width)
    if op == "append_sink" and len(shape) == 4 and shape[:2] == (1, 4):
        return estimate(op, phase, shape[-2], width)
    if op == "group_linear" and len(shape) == 3 and shape[1] == 4:
        return estimate(op, phase, shape[0], width)
    if op == "contiguous":
        if len(shape) == 2 and x.stride == (1, rows) and x.dtype == "bf16":
            return estimate(op, phase, rows, width)
        return None
    if not contiguous(shape, x.stride):
        return None
    if op == "embedding":
        if x.dtype != "int64" or any(a.get(k) for k in ("sparse", "scale_grad_by_freq", "padding_idx")):
            return None
        v, h = ctx.effective_param_shape(node.params[0])
        return estimate(op, phase, prod(shape), h, vocab=v)
    if op == "topk":
        return estimate(op, phase, rows, width, k=a.get("k")) if x.dtype == "fp32" else None
    if op == "softmax" and x.dtype in ("bf16", "fp32") and 32 <= width <= 4096:
        return 512 if phase == "forward" else 0
    if x.dtype != "bf16":
        return None
    if op == "rmsnorm":
        if a.get("upcast_dtype") == "fp32":
            op = "rmsnorm_eager"
        elif a.get("implementation") != "npu_rms_norm":
            return None
    if op == "dropout" and (a.get("p") != 0.1 or ctx.plan.inference_only or a.get("training") is False):
        return None
    if op in ("mean_dim", "sum_dim", "divide_sum") and a.get("dim") not in (-1, len(shape)-1):
        return None
    if op in ("add", "mul", "silu_mul"):
        y = ctx.tensors[node.inputs[1]]
        if (x.shape != y.shape or y.dtype != x.dtype or y.storage_offset
                or not contiguous(y.shape, y.stride) or a.get("inplace")):
            return None
    if op == "grouped_matmul":
        w = ctx.effective_param_shape(node.params[0])
        if (a.get("implementation") != "aclnnGroupedMatmulV5" or len(w) != 3
                or w[0] not in (2, 4) or a.get("out_dim") != 128 or len(shape) != 2):
            return None
    if op in ("batch_norm2d", "adaptive_avg_pool2d", "max_pool2d"):
        if len(shape) != 4 or shape[:2] != (2, 16) or shape[2] != shape[3] or not 8 <= width <= 96:
            return None
        if op == "adaptive_avg_pool2d" and tuple(a.get("output_size", (1, 1))) != (1, 1):
            return None
        if op == "max_pool2d" and (a.get("kernel_size"), a.get("padding"), a.get("stride")) != (2, 0, 2):
            return None
        rows, width = prod(shape)//32, 32
    if op == "gather_last":
        return estimate(op, phase, rows, width, k=ctx.tensors[node.inputs[1]].shape[-1])
    if op == "gather_rows":
        return estimate(op, phase, rows, width, k=ctx.tensors[node.inputs[1]].shape[-1])
    if op in ("expand", "repeat_kv", "lookup_ids", "token_mask", "cast", "index_select_tokens",
              "stream_projection", "append_sink", "group_linear", "bilinear_grid", "index_mask"):
        return None
    return estimate(op, phase, rows, width)


class WorkspaceAudit:
    """Count local invocations after lowering, including checkpoint replays."""
    def __init__(self, version=VERSION):
        self.version = version
        self.counts = Counter()
        self.framework = Counter()

    def mark(self, op, phase, status):
        self.counts[op, phase, status] += 1

    def report(self):
        return dict(version=self.version, operators=[
            dict(op=op, phase=phase, family=FAMILY.get(op, "framework"), status=status, calls=count)
            for (op, phase, status), count in sorted(self.counts.items())],
            framework=dict(sorted(self.framework.items())))


def framework_events(g, plan):
    """Supplement the explicit communication and optimizer allocations already emitted."""
    audit = g.backend.workspace_audit
    for event in g.events:
        if event.source != "off_graph":
            continue
        name = event.op
        if name.startswith(("adam._multi_tensor_adam_update", "adamw._foreach_sqrt_and_update")):
            kind, size = "adamw_foreach", 512
        elif name == "adamw_fused.step" and plan.resolved_runtime_spec().framework.lower() == "pytorch":
            kind, size = "adamw_fused", BASE+512
        elif (g.backend.contracts and name == "adamw_fused.step"
              and plan.resolved_runtime_spec().framework.lower() in ("mindspeed", "megatron_core", "fsdpturbo")
              and not plan.amsgrad and plan.moment_dtype in ("bf16", "fp32")):
            # One active fused bucket, using the PyTorch fused path only as a reference.
            g.scratch(event.event_id, name + ".workspace", BASE+512)
            audit.mark(name, "optimizer", "conditional")
            g.backend.assumptions["Fused optimizer uses isolated torch fused AdamW workspace as a proxy. "
                                  "Verify the runtime patch and overlap between optimizer buckets."] = None
            continue
        elif name in ("adamw.single_tensor_step", "adam._single_tensor_adam_flat"):
            kind, size = "adamw_single", 0
        elif name.endswith(".step") and not name.startswith("cpu."):
            audit.mark(name, "optimizer", "unknown")
            continue
        else:
            kind = name.split(".")[0].split(":")[0]
            audit.framework[kind] += 1
            continue
        if plan.amsgrad or plan.moment_dtype not in ("bf16", "fp32"):
            audit.mark(kind, "optimizer", "unknown")
            continue
        g.scratch(event.event_id, kind + ".workspace", size)
        audit.mark(kind, "optimizer", "empirical")
