"""Build registered parameters with torch on meta. Offline, no trainer or local model imports."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")


def load(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def construct(raw, device="meta"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    if raw["model_type"] == "kimi_k2":
        from transformers import DeepseekV3Config
        cfg = DeepseekV3Config(**{k: v for k, v in raw.items() if k != "model_type"})
    else:
        cfg = AutoConfig.for_model(**raw)
    cfg.use_cache = False
    opts = dict(dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager")
    with torch.device(device):
        if cfg.model_type == "glm4v_moe_text":
            from transformers.models.glm4v_moe.modeling_glm4v_moe import Glm4vMoeTextModel
            net = torch.nn.Module()
            net.model = Glm4vMoeTextModel._from_config(cfg, **opts)
            net.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, dtype=torch.bfloat16, bias=False)
            return net
        factory = AutoModelForImageTextToText if cfg.model_type == "qwen4_moe" else AutoModelForCausalLM
        return factory.from_config(cfg, trust_remote_code=False, **opts)


def snapshot(model, device="meta"):
    first, entries = {}, {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if param.device.type != device:
            raise ValueError(f"Parameter allocated on {param.device}: {name}")
        alias = first.setdefault(id(param), name)
        dtype = {torch.bfloat16: "bf16", torch.float32: "fp32", torch.float16: "fp16"}.get(param.dtype, str(param.dtype))
        entries[name] = dict(shape=list(param.shape), dtype=dtype, tied_to=alias if alias != name else None)
    if not entries:
        raise ValueError("No parameters")
    return entries


def effective_config(inputs, case):
    path = inputs / case["model_config_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["model_config_sha256"]:
        raise ValueError("Configuration hash mismatch")
    raw = load(path)
    if case["model_family"] == "Qwen4":
        original, = (inputs / "02_model_configs_and_sources/configs").glob("*raw_disk*.json")
        base = load(original)
        if base["model_type"] != raw["model_type"]:
            raise ValueError("Wrong base model")
        for key in ("vision_config", "text_config"):
            base[key].update(raw[key])
        raw = base
    return raw


def cpu_control(raw):
    # Exercise the same initialization route on CPU without allocating full weights.
    tiny = dict(raw, hidden_size=64, vocab_size=128, num_hidden_layers=1,
                num_attention_heads=4, head_dim=32, qk_rope_head_dim=16, o_groups=2,
                o_lora_rank=16, q_lora_rank=16, n_routed_experts=8, moe_intermediate_size=32,
                index_n_heads=4, index_head_dim=16, index_topk=16)
    cpu = snapshot(construct(tiny, "cpu"), "cpu")
    meta = snapshot(construct(tiny))
    if cpu != meta:
        raise ValueError("Reduced DeepSeek V4 CPU and meta manifests differ")
    return {"parameters": len(cpu), "dtypes": sorted({r["dtype"] for r in cpu.values()})}


def run(args):
    cases = load(args.inputs / "index/cases_144.json")
    tfroot = Path(transformers.__file__).parent
    args.out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        version = "transformers_" + transformers.__version__
        candidates = [s for s in c["model_source_paths"] if version in Path(s).parts and "/models/" in s]
        if not candidates or (args.ids and c["id"] not in args.ids):
            continue
        source = args.inputs / candidates[0]
        raw = effective_config(args.inputs, c)
        rel = Path(*source.parts[source.parts.index(version)+1:])
        sources = {}
        for path in (rel, rel.with_name(rel.name.replace("modeling_", "configuration_"))):
            local = source.with_name(path.name)
            sources[path.name] = fingerprint(local) == fingerprint(tfroot / path) if local.exists() and (tfroot/path).exists() else None
        info = dict(id=c["id"], torch=torch.__version__, transformers=transformers.__version__,
                    sources=sources, model=c["model_name"], config_sha256=c["model_config_sha256"])
        info["effective_config_sha256"] = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
        try:
            if raw["model_type"] == "deepseek_v4":
                info["reduced_cpu_control"] = cpu_control(raw)
            net = construct(raw)
            info.update(model_class=type(net).__name__, parameters=snapshot(net))
            del net
            print(c["id"], len(info["parameters"]), sources, flush=True)
        except Exception:
            info["error"] = traceback.format_exc()
            print(c["id"], info["error"].splitlines()[-1][:200], flush=True)
        (args.out / f"{c['id']}.json").write_text(json.dumps(info, sort_keys=True), encoding="utf8")
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--package-dir", type=Path)
    parser.add_argument("--ids", nargs="+", type=int)
    args = parser.parse_args()
    if args.package_dir:
        sys.path.insert(0, str(args.package_dir.resolve()))
    import torch
    import transformers
    run(args)
