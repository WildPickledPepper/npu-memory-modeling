"""Single-host torchrun entry point for exported dense Qwen3 jobs. No implicit downloads."""
import argparse
import json
import os
from pathlib import Path


def validate(job, config, world_size, tokens, steps):
    for k in ("model_type", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "hidden_size", "intermediate_size", "vocab_size", "hidden_act",
              "tie_word_embeddings", "attention_bias", "attention_dropout", "use_sliding_window"):
        if config.get(k, False) != job["model_config"].get(k, False):
            raise ValueError(f"Checkpoint does not match search input: {k}")
    if world_size != job["cards"] or world_size < 1:
        raise ValueError("Launch one local process per requested card")
    for key in ("micro_batch", "grad_accum_steps", "sequence", "global_batch"):
        if type(job[key]) is not int or job[key] < 1:
            raise ValueError(f"Invalid {key}")
    if job["fsdp_size"] <= 0 or world_size % job["fsdp_size"]:
        raise ValueError("Invalid FSDP shard size")
    if job["global_batch"] != world_size * job["micro_batch"] * job["grad_accum_steps"]:
        raise ValueError("Global batch mismatch")
    if job["sequence"] > config["max_position_embeddings"] or job["loss_tile_tokens"] < 0:
        raise ValueError("Invalid sequence or tile size")
    if not set(job["checkpoint_layers"]).issubset(range(config["num_hidden_layers"])):
        raise ValueError("Invalid checkpoint layer")
    if steps < 1 or tokens < steps * job["global_batch"] * (job["sequence"] + 1):
        raise ValueError("Insufficient int64 token IDs for the requested updates")


def train(job, args, count, *, observe=None):
    import torch
    import torch_npu  # noqa: F401 - register NPU and HCCL
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    from torch.utils.checkpoint import checkpoint
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3Model, Qwen3RotaryEmbedding

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    shard = job["fsdp_size"]
    shape = (shard,) if shard == job["cards"] else (job["cards"] // shard, shard)
    mesh = init_device_mesh("npu", shape)
    options = dict(mesh=mesh, reshard_after_forward=job["reshard_after_forward"],
                   mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    if job["cpu_offload_params"]:
        options["offload_policy"] = CPUOffloadPolicy()
    config = Qwen3Config.from_pretrained(args.weights, local_files_only=True)
    config._attn_implementation = "eager"
    config.use_cache = False
    index = args.weights / "model.safetensors.index.json"
    shards = json.loads(index.read_bytes())["weight_map"] if index.exists() else {}

    def load_unit(module, prefix):
        # Materialize one unit at a time before sharding. Never put the full model on a card.
        state = {}
        for key, param in module.named_parameters():
            name = prefix + key
            path = (args.weights / shards.get(name, "model.safetensors")).resolve()
            if not path.is_relative_to(args.weights.resolve()):
                raise ValueError("Invalid checkpoint shard path")
            with safe_open(path, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
                if tensor.shape != param.shape:
                    raise ValueError(f"Unexpected weight shape: {name}")
                state[key] = tensor.to(device=device, dtype=torch.bfloat16)
        module.load_state_dict(state, assign=True)

    class Objective(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        def part(self, hidden, labels):
            return torch.nn.functional.cross_entropy(self.projection(hidden).float(), labels, reduction="sum")

        def forward(self, hidden, labels):
            x, y = hidden.flatten(0, 1), labels.flatten()
            tile = job["loss_tile_tokens"]
            if not tile:
                return self.part(x, y) / y.numel()
            loss = sum(checkpoint(self.part, a, b, use_reentrant=False)
                       for a, b in zip(x.split(tile), y.split(tile)))
            return loss / y.numel()

    class Trainer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Qwen3Model(config)
            self.objective = Objective()

        def forward(self, ids, labels):
            hidden = self.model(input_ids=ids, use_cache=False).last_hidden_state
            return self.objective(hidden, labels)

    with torch.device("meta"):
        trainer = Trainer()
    model = trainer.model
    model.rotary_emb = Qwen3RotaryEmbedding(config=config, device=device)
    load_unit(model.embed_tokens, "model.embed_tokens.")
    fully_shard(model.embed_tokens, **options)
    for i, layer in enumerate(model.layers):
        load_unit(layer, f"model.layers.{i}.")
        fully_shard(layer, **options)
        if i in job["checkpoint_layers"]:
            model.layers[i] = checkpoint_wrapper(layer)
    load_unit(model.norm, "model.norm.")
    fully_shard(model.norm, **options)
    load_unit(trainer.objective.projection, "lm_head.")
    fully_shard(trainer.objective, **options)
    fully_shard(trainer, **options)
    trainer.train()
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=args.lr, fused=True)
    tokens = torch.from_file(str(args.tokens), size=count, dtype=torch.int64)
    micro, ga = job["micro_batch"], job["grad_accum_steps"]
    samples = tokens[:args.steps * job["global_batch"] * (job["sequence"] + 1)].view(
        args.steps, ga, job["cards"], micro, job["sequence"] + 1)
    for step in range(args.steps):
        if observe is not None:
            observe("begin", step + 1)
        optimizer.zero_grad(set_to_none=True)
        for m in range(ga):
            data = samples[step, m, rank].to(device)
            loss = trainer(data[:, :-1].contiguous(), data[:, 1:].contiguous()) / ga
            loss.backward()
        optimizer.step()
        if observe is not None:
            observe("end", step + 1)
    if args.save is not None:
        dcp.save({"model": trainer.state_dict(), "optimizer": optimizer.state_dict()},
                 checkpoint_id=args.save)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    job = json.loads(args.job.read_bytes())
    size = args.tokens.stat().st_size
    if size % 8 or args.lr <= 0 or args.save.exists():
        parser.error("Check int64 file alignment, learning rate and unused checkpoint output path")
    world = int(os.getenv("WORLD_SIZE", job["cards"] if args.check_only else 1))
    if int(os.getenv("LOCAL_WORLD_SIZE", world)) != world:
        parser.error("Only single-node training is supported")
    validate(job, json.loads((args.weights / "config.json").read_bytes()), world, size // 8, args.steps)
    if args.check_only:
        print("Configuration and input dimensions checked. Weights and runtime were not loaded.")
    else:
        train(job, args, size // 8)
