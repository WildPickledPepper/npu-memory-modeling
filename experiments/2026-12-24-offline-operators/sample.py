"""Shape sweep for isolated workspace development. Requires the adjacent A2 probe on PYTHONPATH."""
import argparse
import torch
import torch.nn.functional as F
import torch_npu as npu
import probe


def sweep(m, h):
    def case(name, fn, *args):
        probe.case(f"{name}.{m}.{h}", fn, *args)

    def t(*shape, **kwargs):
        return probe.tensor(*shape, **kwargs)

    x, y = t(m, h), t(m, h)
    for op, fn in {
        "softmax": lambda a: a.softmax(-1), "relu": F.relu, "sigmoid": torch.sigmoid,
        "silu": F.silu, "gelu": F.gelu, "clone": torch.clone, "square": torch.square,
        "cast": lambda a: a.float(), "rsqrt": torch.rsqrt, "scalar_pointwise": lambda a: a*0.25,
        "mean_last": lambda a: a.mean(-1, keepdim=True), "sum_dim": lambda a: a.sum(-1),
        "mean_dim": lambda a: a.mean(-1), "dropout": lambda a: F.dropout(a, p=0.1),
        "sqrt_softplus": lambda a: F.softplus(a).sqrt(),
        "signed_sqrt": lambda a: a.sign()*a.abs().clamp(min=1e-6).sqrt(),
        "subtract_max": lambda a: a-a.max(-1, keepdim=True).values,
        "divide_sum": lambda a: a/(a.sum(-1, keepdim=True)+1e-6),
        "square_mean_loss": lambda a: a.square().mean(), "split": lambda a: a.chunk(2, -1),
        "slice": lambda a: a[:, :h//2], "expand": lambda a: a.expand(2, -1, -1),
        "custom_op": lambda a: npu.npu_swiglu(a, dim=-1),
    }.items():
        case(op, fn, x)
    case("contiguous", lambda a: a.contiguous(), x.t().detach().requires_grad_())
    case("add", torch.add, x, y)
    case("grad_add_tn", torch.add, t(h, m, grad=False).t(), y.detach())
    case("grad_add_nt", torch.add, y.detach(), t(h, m, grad=False).t())
    case("grad_add_nn", torch.add, x.detach(), y.detach())
    case("mul", torch.mul, x, y)
    case("cat", lambda a, b: torch.cat((a, b), -1), x, y)
    case("silu_mul", lambda a, b: F.silu(a)*b, x, y)
    case("weight_mul", torch.mul, x, t(h))
    case("layer_norm", lambda a, w, b: F.layer_norm(a, (h,), w, b), x, t(h), t(h))
    case("rmsnorm", lambda a, w: npu.npu_rms_norm(a, w)[0], x, t(h))
    case("rmsnorm_eager", lambda a, w: (a.float()*(a.float().square().mean(
        -1, keepdim=True)+1e-6).rsqrt()).to(a.dtype)*w, x, t(h))
    case("log_softmax", lambda a: a.log_softmax(-1), x.float().detach().requires_grad_())
    case("nll_loss", F.nll_loss, x.float().detach().requires_grad_(), probe.ids(m))
    case("cross_entropy", lambda a, b: F.cross_entropy(a.float(), b), x, probe.ids(m))
    case("matmul", torch.matmul, x, t(h, 64))
    case("bmm", torch.bmm, t(2, m, 64), t(2, 64, h))
    case("gather_rows", lambda a, i: a.index_select(0, i), x, probe.ids(2*m))
    case("gather_last", lambda a, i: a.gather(-1, i), x, probe.ids(m, 4))
    case("token_mask", lambda i: i.eq(1).unsqueeze(-1), probe.ids(1, m))
    case("index_mask", lambda i: torch.zeros(1, m, m, device=x.device, dtype=torch.bool).scatter_(
        -1, i, True).unsqueeze(1), probe.ids(1, m, 4))
    case("lookup_ids", lambda i, table: table[i], probe.ids(1, m), probe.ids(h, 4))
    case("topk", lambda a: a.topk(4), x.float().detach().requires_grad_())
    case("topk8", lambda a: a.topk(8), x.float().detach().requires_grad_())
    case("repeat_kv", lambda a: a[:, :, None].expand(1, 2, 2, m, 64).reshape(1, 4, m, 64),
         t(1, 2, m, 64))
    case("conv1d", lambda a, w: F.conv1d(a, w, padding=3, groups=h), t(1, h, m), t(h, 1, 4))
    case("flash_attention", lambda a, b, c: npu.npu_fusion_attention(
        a, b, c, 4, "BNSD", scale=0.125, keep_prob=1.0)[0], *(t(1, 4, m, 64) for _ in range(3)))
    for n in (2, 4):
        rows = torch.tensor([m//n]*n, dtype=torch.int64, device=x.device)
        def gmm(a, w, kind=0):
            return npu.npu_grouped_matmul([a], [w], group_list=rows, split_item=3 if kind else 2,
                                          group_type=kind, group_list_type=1)[0]
        w, dy = t(n, h, 128, grad=False), t(m, 128, grad=False)
        case(f"grouped_matmul{n}", gmm, x.detach(), w)
        case(f"grouped_dx{n}", gmm, dy, w.transpose(1, 2))
        case(f"grouped_dw{n}", lambda a, b: gmm(a, b, 2), x.detach().t(), dy)
    for mode in ("foreach", "single", "fused"):
        p = t(m, h)
        opt = torch.optim.AdamW([p], lr=1e-4, foreach=mode == "foreach", fused=mode == "fused")
        p.grad = torch.ones_like(p)
        opt.step()
        probe.measure(f"adamw_{mode}.{m}.{h}", "optimizer", opt.step)
    for op, fn in {"copy": lambda a: a.clone(), "divide": lambda a: a/4,
                   "grad_cast": lambda a: a.float(), "inplace_add": lambda a: a.add_(y.detach())}.items():
        case(op, fn, x.detach())


def extra(m, h):
    t = probe.tensor
    def case(name, fn, *args):
        probe.case(f"{name}.{m}.{h}", fn, *args)
    x = t(m, h)
    case("grad_add_tn", torch.add, t(h, m, grad=False).t(), x.detach())
    case("softmax_fp32", lambda a: a.softmax(-1, dtype=torch.float32), x)
    case("gather_last", lambda a, i: a.gather(-1, i), x, probe.ids(m, 8))
    case("masked_scatter", torch.masked_scatter, x, torch.arange(m, device=x.device)[:, None] < m//2, t(m//2, h))
    case("group_linear", lambda a, b: torch.einsum("bgh,ghd->bgd", a, b), t(m, 4, h), t(4, h, 64))
    case("append_sink", lambda a, b: torch.cat((a, b.view(1, 4, 1, 1).expand(1, 4, m, 1)), -1),
         t(1, 4, m, m), t(4))
    case("stream_projection", lambda a, b, c, d: F.linear(a, b.float())*d + c,
         t(m, h, dtype=torch.float32), t(4, h), t(4), t(1))
    case("delta_decay", lambda a, b, c: -b.exp()*F.softplus(a+c),
         t(m, h, dtype=torch.float32), t(h, dtype=torch.float32), t(h, dtype=torch.float32))
    case("chunk_delta", lambda q, k, v, g: ((q @ k.transpose(-1, -2)) *
         (g[..., None]-g[..., None, :]).exp().tril()) @ v,
         *(t(1, 2, m, 64, dtype=torch.float32) for _ in range(3)), t(1, 2, m, dtype=torch.float32))
    case("index_select_tokens", lambda q, k: (q.float() @ k.float().transpose(-1, -2)).relu().sum(
        1).topk(4).indices.int(), t(1, 4, m, 64, grad=False), t(1, 1, m, 64, grad=False))
    case("ngram_ids", lambda a: ((a*31+a.roll(1, 1)) % 127).unsqueeze(-1), probe.ids(1, m))
    case("bilinear_grid", lambda a: (a.floor().long(), (a-a.floor()).unsqueeze(-1)), t(m, 4, dtype=torch.float32, grad=False))
    case("chunked_cross_entropy", lambda a, w, b: torch.stack([
        F.cross_entropy(F.linear(z, w).float(), labels) for z, labels in zip(a.chunk(2), b.chunk(2))]).mean(),
        x, t(256, h), probe.ids(m))
    d = max(8, m//8)
    spatial = t(2, 16, d, d)
    case("conv2d", F.conv2d, spatial, t(32, 16, 3, 3))
    case("conv3d", F.conv3d, t(2, 16, 4, d, d), t(32, 16, 2, 2, 2))
    case("batch_norm2d", lambda a, w, b: F.batch_norm(a, None, None, w, b, training=True),
         spatial, t(16), t(16))
    case("max_pool2d", lambda a: F.max_pool2d(a, 2), spatial)
    case("adaptive_avg_pool2d", lambda a: F.adaptive_avg_pool2d(a, (1, 1)), spatial)
    for k in (2, 4, 6, 8):
        case(f"router{k}", lambda a: a.topk(k), t(m, 128, dtype=torch.float32))
    for mode in ("foreach", "single", "fused"):
        ps = [t(m, h, dtype=torch.float32) for _ in range(3)]
        opt = torch.optim.AdamW(ps, lr=1e-4, foreach=mode == "foreach", fused=mode == "fused")
        for p in ps:
            p.grad = torch.ones_like(p)
        opt.step()
        probe.measure(f"adamw_{mode}_fp32.{m}.{h}", "optimizer", opt.step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    probe.DEVICE = torch.device("npu", args.device)
    torch.npu.set_device(probe.DEVICE)
    probe.marker("env", hardware=torch.npu.get_device_name(probe.DEVICE), torch=torch.__version__,
                 torch_npu=npu.__version__, hf32=torch.npu.matmul.allow_hf32)
    if args.final:
        for shape in ((160, 640), (896, 1792), (1792, 3584)):
            sweep(*shape)
        for shape in ((320, 640), (576, 1792)):
            extra(*shape)
        for m, h, v in ((320, 1792, 49152), (896, 1408, 65536), (1792, 3584, 32768)):
            probe.case(f"embedding.{m}.{h}.{v}", F.embedding, probe.ids(1, m), probe.tensor(v, h))
        probe.marker("done")
        raise SystemExit(0)
    if args.holdout:
        for shape in ((96, 384), (640, 1280), (1280, 2560)):
            sweep(*shape)
        for shape in ((192, 768), (640, 1280)):
            extra(*shape)
        for m, h, v in ((192, 1536, 65536), (640, 1280, 98304), (1280, 2560, 65536)):
            probe.case(f"embedding.{m}.{h}.{v}", F.embedding, probe.ids(1, m), probe.tensor(v, h))
        probe.marker("done")
        raise SystemExit(0)
    if args.extra:
        for shape in ((64, 256), (128, 512), (256, 1024), (512, 2048), (768, 4096), (384, 1536)):
            extra(*shape)
        probe.marker("done")
        raise SystemExit(0)
    for shape in [(32, 128), (128, 256), (256, 1024), (512, 2048), (1024, 4096),
                  (2048, 1024), (64, 512), (384, 1536), (768, 3072), (1536, 2048)]:
        sweep(*shape)
    for m, h, v in [(128, 768, 16384), (256, 1024, 32768), (512, 1536, 65536),
                    (1024, 3072, 16384), (2048, 2048, 32768), (4096, 512, 65536),
                    (384, 1280, 49152), (768, 2560, 24576), (1536, 768, 98304)]:
        probe.case(f"embedding.{m}.{h}.{v}", F.embedding, probe.ids(1, m), probe.tensor(v, h))
    probe.marker("done")
