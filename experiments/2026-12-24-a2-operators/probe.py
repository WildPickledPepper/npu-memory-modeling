"""Isolated, synthetic A2 workload. Send stdout and stderr to one private log."""
import argparse
import json
import os

import torch
import torch.nn.functional as F
import torch_npu as npu


def tensor(*shape, dtype=torch.bfloat16, grad=True):
    return torch.ones(shape, device=DEVICE, dtype=dtype, requires_grad=grad)


def ids(*shape):
    return tensor(*shape, dtype=torch.long, grad=False)


def marker(tag, **fields):
    os.write(1, ("\n@@WS" + json.dumps(dict(tag=tag, **fields)) + "@@\n").encode())


def measure(name, phase, fn):
    torch.npu.synchronize()
    torch.npu.memory._record_memory_history(enabled="all", context="all", stacks="python",
                                            max_entries=4096)
    marker("begin", name=name, phase=phase)
    try:
        result = fn()
        torch.npu.synchronize()
        trace = torch.npu.memory._snapshot()["device_traces"][DEVICE.index]
        keys = {}
        events = []
        for e in trace:
            if e["action"] in ("alloc", "free_requested"):
                i = keys.setdefault(e["addr"], len(keys))
                events.append([i, e["size"] if e["action"] == "alloc" else -e["size"]])
        marker("end", events=events)
        return result
    except Exception as exc:
        marker("error", reason=str(exc).splitlines()[0][:150])
        return None
    finally:
        torch.npu.memory._record_memory_history(enabled=None)


def case(name, fn, *args):
    marker("args", name=name, inputs=[[list(t.shape), list(t.stride()), str(t.dtype), t.requires_grad]
                                     for t in args])
    result = measure(name, "forward", lambda: fn(*args))
    if result is None:
        return
    tensors = result if isinstance(result, (tuple, list)) else (result,)
    targets = tuple(x for x in tensors if x.requires_grad)
    if targets:
        grads = tuple(torch.ones_like(x, memory_format=torch.contiguous_format) for x in targets)
        inputs = tuple(x for x in args if x.requires_grad)
        measure(name, "backward", lambda: torch.autograd.grad(targets, inputs, grads))


def survey():
    x = tensor(32, 128)
    y = tensor(32, 128)
    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a):
            ctx.save_for_backward(a)
            return a.square()

        @staticmethod
        def backward(ctx, grad):
            return 2 * ctx.saved_tensors[0] * grad

    case("autograd", Square.apply, x)
    case("custom_op", lambda a: npu.npu_swiglu(a, dim=-1), x)
    for name, fn in {
        "relu": F.relu, "silu": F.silu, "gelu": F.gelu, "sigmoid": torch.sigmoid,
        "rsqrt": torch.rsqrt, "square": torch.square, "scalar_pointwise": lambda a: a * 0.125,
        "sqrt_softplus": lambda a: F.softplus(a).sqrt(),
        "cast": lambda a: a.float(), "clone": torch.clone, "signed_sqrt": lambda a: a.sign()*a.abs().clamp(min=1e-6).sqrt(),
        "dropout": lambda a: F.dropout(a, 0.1), "mean_last": lambda a: a.mean(-1, keepdim=True),
        "sum_dim": lambda a: a.sum(0), "mean_dim": lambda a: a.mean(0),
        "softmax": lambda a: a.softmax(-1), "subtract_max": lambda a: a-a.max(-1, keepdim=True).values,
        "divide_sum": lambda a: a/(a.sum(-1, keepdim=True)+1e-6), "square_mean_loss": lambda a: a.square().mean(),
        "view": lambda a: a.view(16, 256), "reshape": lambda a: a.t().reshape(16, 256),
        "slice": lambda a: a[:, :64], "expand": lambda a: a.expand(2, -1, -1),
        "transpose": lambda a: a.t(), "permute": lambda a: a.permute(1, 0),
        "flatten": torch.flatten, "contiguous": lambda a: a.t().contiguous(),
        "topk": lambda a: a.topk(4), "split": lambda a: a.split(64, dim=-1),
    }.items():
        case(name, fn, x)
    case("mul", torch.mul, x, y)
    case("add", torch.add, x, y)
    case("silu_mul", lambda a, b: F.silu(a)*b, x, y)
    case("cat", lambda a, b: torch.cat((a, b), -1), x, y)
    case("weight_mul", torch.mul, x, tensor(128))
    case("linear", F.linear, x, tensor(256, 128))
    case("matmul", torch.matmul, x, tensor(128, 64))
    case("bmm", torch.bmm, tensor(4, 32, 128), tensor(4, 128, 64))
    case("group_linear", lambda a, b: torch.einsum("bgh,ghd->bgd", a, b),
         tensor(32, 4, 128), tensor(4, 128, 64))
    case("stream_projection", lambda a, b, c, d: F.linear(a, b.float())*d + c,
         tensor(32, 128, dtype=torch.float32), tensor(4, 128), tensor(4), tensor(1))
    case("append_sink", lambda a, b: torch.cat((a, b.view(1, 4, 1, 1).expand(1, 4, 32, 1)), -1),
         tensor(1, 4, 32, 32), tensor(4))
    case("rmsnorm", lambda a, w: npu.npu_rms_norm(a, w)[0], x, tensor(128))
    case("layer_norm", lambda a, w, b: F.layer_norm(a, (128,), w, b), x, tensor(128), tensor(128))
    case("embedding", F.embedding, ids(32), tensor(1024, 128))
    case("gather_rows", lambda a, b: a.index_select(0, b), x, ids(64))
    case("gather_last", lambda a, b: a.gather(-1, b), x, ids(32, 4))
    case("lookup_ids", lambda a, b: b[a], ids(2, 32), ids(128, 4))
    case("token_mask", lambda a: (a == 1).unsqueeze(-1), ids(2, 32))
    mask = torch.arange(32, device=DEVICE)[:, None] < 8
    case("masked_scatter", torch.masked_scatter, x, mask, tensor(8, 128))
    case("index_mask", lambda i: torch.zeros(1, 32, 32, device=DEVICE, dtype=torch.bool).scatter_(
        -1, i, True).unsqueeze(1), ids(1, 32, 4))
    case("index_select_tokens", lambda q, k: (q.float() @ k.float().transpose(-1, -2)).relu().sum(
        1).topk(4).indices.int(), tensor(1, 4, 32, 64, grad=False), tensor(1, 1, 32, 64, grad=False))
    case("repeat_kv", lambda a: a[:, :, None].expand(1, 4, 2, 32, 64).reshape(1, 8, 32, 64),
         tensor(1, 4, 32, 64))
    case("ngram_ids", lambda a: ((a*31+a.roll(1, 1)) % 127).unsqueeze(-1), ids(1, 32))
    case("bilinear_grid", lambda a: (a.floor().long(), (a-a.floor()).unsqueeze(-1)),
         tensor(32, 4, dtype=torch.float32, grad=False))
    case("delta_decay", lambda a, b, c: -b.exp()*F.softplus(a+c),
         tensor(32, 128, dtype=torch.float32), tensor(128, dtype=torch.float32), tensor(128, dtype=torch.float32))
    case("chunk_delta", lambda q, k, v, g: ((q @ k.transpose(-1, -2)) *
         (g[..., None]-g[..., None, :]).exp().tril()) @ v,
         *(tensor(1, 2, 32, 64, dtype=torch.float32) for _ in range(3)), tensor(1, 2, 32, dtype=torch.float32))
    case("conv1d", F.conv1d, tensor(2, 16, 32), tensor(32, 16, 3))
    case("conv2d", F.conv2d, tensor(2, 16, 16, 16), tensor(32, 16, 3, 3))
    case("conv3d", F.conv3d, tensor(2, 16, 4, 16, 16), tensor(32, 16, 2, 2, 2))
    spatial = tensor(2, 16, 16, 16)
    case("batch_norm2d", lambda a, w, b: F.batch_norm(a, None, None, w, b, training=True),
         spatial, tensor(16), tensor(16))
    case("max_pool2d", lambda a: F.max_pool2d(a, 2), spatial)
    case("adaptive_avg_pool2d", lambda a: F.adaptive_avg_pool2d(a, (1, 1)), spatial)
    case("cross_entropy", lambda a, b: F.cross_entropy(a.float(), b), x, ids(32))
    case("chunked_cross_entropy", lambda a, w, b: torch.stack([
        F.cross_entropy(F.linear(z, w).float(), labels) for z, labels in zip(a.chunk(2), b.chunk(2))]).mean(),
        x, tensor(256, 128), ids(32))
    case("flash_attention", lambda q, k, v: npu.npu_fusion_attention(
        q, k, v, 4, "BNSD", scale=0.125, keep_prob=1.0)[0], *(tensor(1, 4, 128, 64) for _ in range(3)))
    groups = torch.tensor([16, 16], device=DEVICE, dtype=torch.int64)
    def grouped(a, w, kind=0):
        return npu.npu_grouped_matmul([a], [w], group_list=groups, split_item=2 if not kind else 3,
                                      group_type=kind, group_list_type=1)[0]
    weight, dy = tensor(2, 128, 64, grad=False), tensor(32, 64, grad=False)
    measure("grouped_matmul", "forward", lambda: grouped(x.detach(), weight))
    measure("grouped_matmul", "backward", lambda: (grouped(dy, weight.transpose(1, 2)),
                                                  grouped(x.detach().t(), dy, 2)))
    for foreach in (True, False):
        p = tensor(32, 128)
        opt = torch.optim.AdamW([p], lr=1e-4, foreach=foreach, fused=False)
        p.grad = torch.ones_like(p)
        opt.step()
        measure("adamw_foreach" if foreach else "adamw_single", "optimizer", opt.step)


def tied():
    for v, h in ((1024, 128), (151936, 1024), (151936, 2048), (248320, 2048)):
        a = tensor(h, v, grad=False).t()
        b = tensor(v, h, grad=False)
        for layout, left, right in (("tn", a, b), ("nt", b, a), ("nn", b, torch.ones_like(b))):
            case(f"grad_add.{layout}.{v}.{h}", torch.add, left, right)
        del a, b, left, right


def exchanges():
    import torch.distributed as dist
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 2
    small = tensor(32, 128, grad=False)
    big = tensor(64, 128, grad=False)
    peer = torch.empty_like(big)
    gather = lambda: dist.all_gather_into_tensor(big, small)
    scatter = lambda: dist.reduce_scatter_tensor(small, big)
    exchange = lambda: dist.all_to_all_single(peer, big)
    for run in (gather, scatter, exchange):
        run()
    for name, fwd, bwd in (("parallel_gather", gather, scatter), ("sp_reduce_scatter", scatter, gather),
                           ("cp_exchange", exchange, exchange), ("ep_all_to_all", exchange, exchange)):
        measure(name, "forward", fwd)
        measure(name, "backward", bwd)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--exchanges", action="store_true")
    args = parser.parse_args()
    DEVICE = torch.device("npu", args.device)
    torch.npu.set_device(DEVICE)
    marker("env", hardware=torch.npu.get_device_name(DEVICE), torch=torch.__version__,
           torch_npu=npu.__version__, hf32=torch.npu.matmul.allow_hf32)
    if args.exchanges:
        exchanges()
        marker("done")
        raise SystemExit(0)
    survey()
    tied()
    for v, h in ((151936, 1024), (248320, 2048), (151936, 4096)):
        table = tensor(v, h)
        for b, m in ((1, 512), (1, 1024), (1, 2048), (1, 4096), (2, 512), (4, 512), (2, 2048)):
            case(f"embedding.{v}.{h}.{b}.{m}", F.embedding, ids(b, m), table)
        del table
    for b, s in ((1, 512), (2, 512), (1, 1024)):
        z = tensor(b, s, 6144)
        case(f"conv1d.{b}.{s}", lambda a, w: F.conv1d(a, w, padding=3, groups=6144),
             z.transpose(1, 2).detach().requires_grad_(), tensor(6144, 1, 4))
    for b, h, s in ((1, 16, 512), (2, 16, 512), (4, 16, 512), (1, 16, 2048),
                    (2, 16, 2048), (1, 16, 4096), (1, 32, 512), (2, 32, 512), (1, 32, 2048),
                    (1, 8, 512), (2, 8, 512), (1, 8, 1024)):
        case(f"softmax.{b}.{h}.{s}", lambda a: a.softmax(-1, dtype=torch.float32), tensor(b, h, s, s))
    marker("done")
