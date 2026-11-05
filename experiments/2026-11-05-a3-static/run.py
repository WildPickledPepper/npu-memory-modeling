"""Prepare and launch the 16-device A3 static-memory experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import yaml


UPSTREAM = "ade52cf3fd027bc998dc43d328d44243d1de5603"
CASES = {
    "qwen8": ("examples/fsdp2/qwen3/pretrain_qwen3_8b_4k_fsdp2_A3.yaml", "qwen3", 1, 1),
    "gptoss20": ("tests/poc/gpt_oss/pretrain_gpt_oss_20b_4k_fsdp2_A3.yaml", "gpt_oss", 4, 4),
    "qwen30": ("examples/fsdp2/qwen3_moe/pretrain_qwen3_30b_4k_fsdp2_A3.yaml", "qwen3_moe", 1, 1),
    "v4flash4": ("tests/pipeline/st/deepseek4-flash/pretrain_deepseek4_flash_1k_fsdp2.yaml", "deepseek_v4", 1, 1),
}
WORLD_SIZE = 16


def prepare_model(source, target, model_type):
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["model_type"] != model_type:
        raise ValueError(f"Expected {model_type}, got {config['model_type']}")
    if model_type == "deepseek_v4":
        if config["num_hidden_layers"] != 43 or config.get("compress_ratios", [])[:4] != [0, 0, 4, 128]:
            raise ValueError("Use the original DeepSeek-V4-Flash config with 43 layers and [0, 0, 4, 128].")
        config.update(
            num_hidden_layers=4, compress_ratios=[0, 0, 4, 128],
            num_nextn_predict_layers=0,
        )
        for key in ("layer_types", "mlp_layer_types"):
            if isinstance(config.get(key), list):
                config[key] = config[key][:4]
    config.pop("quantization_config", None)
    config.update(use_cache=False)
    config["torch_dtype"] = "float32"
    config["dtype"] = "float32"
    target.mkdir()
    for pattern in ("tokenizer*", "special_tokens_map.json", "added_tokens.json", "vocab*", "merges.txt", "chat_template*"):
        for asset in source.glob(pattern):
            if asset.is_file():
                shutil.copyfile(asset, target / asset.name)
    if not any((target / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        raise ValueError("No tokenizer assets found in the source directory.")
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def make_data(path):
    rng = random.Random(42)
    subjects = ("The researcher", "A student", "The engineer", "A librarian", "The analyst")
    verbs = ("reviews", "describes", "compares", "records", "organizes")
    objects = ("a collection of books", "the measurements", "the observations", "a short report", "the sample results")
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for index in range(512):
            text = " ".join(
                f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} for experiment {index}."
                for _ in range(160)
            )
            out.write(json.dumps({"text": text}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local official config and tokenizer directory.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory under outputs/.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Separate profiler run on ranks 0 and 15.")
    args = parser.parse_args()
    upstream, source, out = (path.resolve() for path in (args.upstream, args.model, args.out))
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        parser.error(f"MindSpeed-LLM must be checked out at {UPSTREAM}.")
    if not args.prepare_only and sys.platform != "linux":
        parser.error("Training requires Linux and A3. Use --prepare-only to check configuration locally.")
    upstream_yaml, model_type, ep_size, ep_fsdp_size = CASES[args.case]
    config = yaml.safe_load((upstream / upstream_yaml).read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    model_dir = out / "model"
    prepare_model(source, model_dir, model_type)
    data_path = out / "train.jsonl"
    make_data(data_path)
    config["model"].update(
        model_name_or_path=str(model_dir), tokenizer_name_or_path=str(model_dir),
        trust_remote_code=False, train_from_scratch=True, init_model_with_meta_device=True,
    )
    config["data"].update(
        dataset={"file_name": str(data_path)}, cutoff_len=1024,
        data_manager_type="mg", overwrite_cache=True, preprocessing_num_workers=1,
    )
    config["parallel"].update(
        fsdp_size=WORLD_SIZE, tp_size=1, cp_size=1, ep_size=ep_size, ep_fsdp_size=ep_fsdp_size,
        param_dtype="bf16", reduce_dtype="fp32", recompute=True,
        recompute_modules=["model.layers.{*}"],
    )
    if args.case == "v4flash4":
        for key in ("fsdp_modules", "ep_modules", "ep_fsdp_modules"):
            config["parallel"][key] = [name for name in config["parallel"][key] if not name.startswith("mtp.")]
    config["training"].update(
        stage="pt", per_device_train_batch_size=1, gradient_accumulation_steps=1,
        seed=42, disable_shuffling=True, dataloader_num_workers=1, dataloader_drop_last=True,
        output_dir=str(out / "trainer"), optimizer="adamw", max_steps=8, save_steps=0,
        save_epochs=0, save_hf_weights=False, logging_steps=1, profile=args.profile,
        profile_step_start=5, profile_step_end=8, profile_ranks=[0, 15],
        profile_with_memory=True, profile_save_path=str(out / "profile"),
    )
    config_path = out / "resolved.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata = {
        "case": args.case, "upstream_commit": revision, "upstream_yaml": upstream_yaml,
        "logical_devices": WORLD_SIZE, "data_seed": 42, "warmup_steps": 5, "measured_steps": [6, 7, 8],
        "profile": args.profile, "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "model_config_sha256": hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(config_path, flush=True)
    if args.prepare_only:
        return
    env = os.environ.copy()
    env.update(A3_SAMPLE_DIR=str(out), A3_PROFILE_ONLY="1" if args.profile else "0")
    sample = Path(__file__).resolve().with_name("sample.py")
    command = [
        "bash", "-c",
        'set -e; source examples/fsdp2/env_config.sh; '
        'exec "$1" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 "$2" "$3"',
        "a3-static", sys.executable, str(sample), str(config_path),
    ]
    with (out / "train.log").open("w", encoding="utf-8") as log:
        result = subprocess.Popen(
            command, cwd=upstream, env=env, text=True, encoding="utf-8",
            errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        for line in result.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        exit_code = result.wait()
    if exit_code:
        sys.exit(exit_code)
    if not args.profile:
        expected = {
            (step, phase)
            for step in metadata["measured_steps"]
            for phase in ("before_forward", "after_backward", "after_optimizer", "after_zero_grad")
        }
        for rank in range(WORLD_SIZE):
            with (out / f"rank-{rank:02d}.jsonl").open(encoding="utf-8") as file:
                rows = [json.loads(line) for line in file]
            observed = [(row["step"], row["phase"]) for row in rows if row["event"] == "sample"]
            if set(observed) != expected or len(observed) != len(expected):
                raise RuntimeError(f"Incomplete or duplicate samples for rank {rank}: {observed}")


if __name__ == "__main__":
    main()
