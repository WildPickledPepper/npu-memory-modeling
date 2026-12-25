"""Offline six-rank FSDP2 training. One fresh torchrun per configuration."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time


MODELS = {"B": "Qwen3-8B", "C": "Qwen3.5-2B-text", "D": "DeepSeek-V2-Lite"}
CASES = {
    # micro batch, sequence, checkpoint, reshard, accumulation
    "B01": (1, 512, True, True, 1),
    "B02": (2, 512, True, True, 1),
    "B03": (1, 2048, True, True, 1),
    "C01": (1, 512, True, True, 1),
    "C02": (2, 512, True, True, 1),
    "C03": (1, 1024, True, True, 1),
    "D01": (1, 128, True, True, 1),
    "D02": (1, 256, True, True, 1),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    devices = list(map(int, args.devices.split(",")))
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if len(set(devices)) != 6 or len(devices) != 6 or int(os.environ["WORLD_SIZE"]) != 6 or rank != local:
        raise ValueError("Expected six distinct devices on one host")
    b, s, ckpt, reshard, ga = CASES[args.case]
    import torch
    import torch_npu
    import transformers
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    family = args.case[0]
    cls = getattr(transformers, {"B": "Qwen3ForCausalLM", "C": "Qwen3_5ForCausalLM",
                                 "D": "DeepseekV2ForCausalLM"}[family])

    if torch.npu.device_count() != 6:
        raise RuntimeError("Expose only the six selected cards")
    torch.npu.set_device(local)
    device = torch.device("npu", local)
    dist.init_process_group("hccl")
    output = args.out / args.case
    output.mkdir(parents=True, exist_ok=True)
    try:
        torch.manual_seed(1224)
        kwargs = {"experts_implementation": "eager"} if family == "D" else {}
        model, info = cls.from_pretrained(
            args.weights, local_files_only=True, use_safetensors=True, output_loading_info=True,
            dtype=torch.bfloat16, attn_implementation="eager", **kwargs)
        for key in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys"):
            if info.get(key):
                raise ValueError(f"{key}: {str(info[key])[:240]}")
        model.train()
        model.config.use_cache = False
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        if tied != (family == "C"):
            raise ValueError("Check embedding ownership")
        count = sum(p.numel() for p in model.parameters())
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        mesh = init_device_mesh("npu", (6,))
        opts = dict(mesh=mesh, reshard_after_forward=reshard,
                    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
        # Move each child separately so full weights never have to fit on one NPU.
        if not tied:
            fully_shard(model.model.embed_tokens.to(device), **opts)
            fully_shard(model.lm_head.to(device), **opts)
        else:
            model.model.embed_tokens.to(device)
            model.tie_weights()
        for layer in model.model.layers:
            fully_shard(layer.to(device), **opts)
        model.model.rotary_emb.to(device)
        fully_shard(model.model.norm.to(device), **opts)
        if any(p.device.type != "npu" for p in model.parameters()):
            raise ValueError("Unplaced parameter")
        fully_shard(model, **opts)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=True, fused=False)
        config = dict(case=args.case, model=MODELS[family], tied=tied, parameters=count, rank=rank, local=local,
                      physical_device=devices[local], world_size=6, micro_batch=b, sequence=s, ga=ga,
                      checkpoint=ckpt, reshard_after_forward=reshard, global_batch=6*b*ga,
                      torch=torch.__version__, torch_npu=torch_npu.__version__, transformers=transformers.__version__,
                      hardware=torch.npu.get_device_name(local), dtype="bf16", reduce_dtype="fp32",
                      config_sha256=hashlib.sha256((args.weights/"config.json").read_bytes()).hexdigest(),
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if not rank:
            print("ready", args.case, count, flush=True)
        torch.npu.synchronize()
        dist.barrier()
        with (output/f"rank{rank}.jsonl").open("x", encoding="utf-8") as stream:
            for step in range(1, 4):
                opt.zero_grad(set_to_none=True)
                torch.npu.synchronize()
                trace = args.snapshot and step == 3
                if trace:
                    torch.npu.memory._record_memory_history(enabled="all", context="all", stacks="all",
                                                            max_entries=900000)
                record = dict(config, step=step, base_B=torch.npu.memory_allocated(), snapshot=trace, phases=[])
                start = time.monotonic()

                def finish(phase, micro):
                    torch.npu.synchronize()
                    record["phases"].append(dict(phase=phase, micro=micro,
                        allocated_B=torch.npu.max_memory_allocated(), reserved_B=torch.npu.max_memory_reserved(),
                        end_B=torch.npu.memory_allocated()))
                    torch.npu.reset_peak_memory_stats()

                torch.npu.reset_peak_memory_stats()
                losses = []
                for micro in range(ga):
                    rng = torch.Generator().manual_seed(1224 + (step-1)*6*ga*b + (micro*6+rank)*b)
                    data = torch.randint(model.config.vocab_size, (b, s+1), generator=rng).to(device)
                    x, y = data[:, :-1].contiguous(), data[:, 1:].contiguous()
                    del data
                    logits = model(input_ids=x, use_cache=False).logits
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten()) / ga
                    del logits
                    finish("forward", micro)
                    loss.backward()
                    finish("backward", micro)
                    losses.append(loss.item())
                    del x, y, loss
                opt.step()
                finish("optimizer", None)
                opt.zero_grad(set_to_none=True)
                finish("zero_grad", None)
                record.update(seconds=time.monotonic()-start, loss=sum(losses))
                if not math.isfinite(record["loss"]):
                    raise ValueError("Nonfinite loss")
                if trace:
                    torch.npu.memory._dump_snapshot(str(output/f"rank{rank}.pickle"))
                    torch.npu.memory._record_memory_history(enabled=None)
                print(json.dumps(record), file=stream, flush=True)
                if rank == 0:
                    print(args.case, step, record["loss"], record["seconds"], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
