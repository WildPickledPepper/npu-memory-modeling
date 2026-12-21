"""Resolve training inputs before generating counterfactual plans."""
import ast
import json
from pathlib import Path

from .config import TrainingPlan
from .facts import apply_facts, extract_facts, scalar
from .ir import ModelGraphSpec


def _training_values(cfg, root, trainer, entry, notes):
    """Resolve literal workload options without importing the training program."""
    aliases = {"per_device_train_batch_size": "micro_batch_size", "seq_length": "seq_len",
               "max_seq_length": "seq_len", "gradient_accumulation_steps": "grad_accum_steps"}
    fields = {"micro_batch_size", "global_batch_size", "seq_len", "trainable_scope",
              "grad_accum_steps", "bf16", "fp16", "use_lora"}
    values = {}

    def put(name, value):
        key = aliases.get(name, name)
        if key not in fields:
            return
        if type(value) not in (int, bool, str):
            notes.append(f"Unresolved training option {name}. Verify before deployment.")
            return
        if values.setdefault(key, value) != value:
            raise ValueError(f"Conflicting training requirement: {key}")

    for key, value in cfg.items():
        put(key, value)
    if trainer:
        body = ast.parse((root / trainer).read_bytes()).body
        for part in entry.split(".") if entry else ():
            body = next(n.body for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        env = {}
        for stmt in body:
            if isinstance(stmt, (ast.Return, ast.Raise, ast.If, ast.For, ast.While, ast.With, ast.Try, ast.Match)):
                break
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
                continue
            expr = stmt.value
            if isinstance(expr, ast.Call) and ast.unparse(expr.func).split(".")[-1] == "TrainingArguments":
                for kw in expr.keywords:
                    put(kw.arg, scalar(kw.value, env))
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [getattr(stmt, "target", None)]
            for target in targets:
                if isinstance(target, ast.Name):
                    env[target.id] = scalar(expr, env)
                    put(target.id, env[target.id])
    return {**cfg, **values}


def resolve_workload(graph, plan, cards, total, root, config, trainer, entry):
    if not (config or trainer):
        if entry:
            raise ValueError("--entry requires training source")
        return graph, TrainingPlan.from_dict(plan) if plan is not None else None, total, []
    facts = extract_facts(root, config=config, trainer=trainer, entry=entry)
    cfg = json.loads((root / config).read_text(encoding="utf-8-sig")) if config else {}
    raw = apply_facts(plan or {}, facts)
    notes = list(facts["review"])
    cfg = _training_values(cfg, root, trainer or cfg.get("train_script_path"), entry, notes)
    for key in ("fp16", "bf16"):
        if cfg.get(key) is True and raw.setdefault("compute_dtype", key) != key:
            raise ValueError(f"Conflicting training precision: {key}")
    if cfg.get("peft_config") or cfg.get("use_lora"):
        if raw.get("trainable_scope", cfg.get("trainable_scope")) != "lora":
            raise ValueError("Supply a matching LoRA plan for parameter-efficient training")
    for field in ("trainable_scope", "framework_profile", "sharding_strategy", "inference_only",
                  "lora_rank", "lora_target_patterns", "quant_bits", "grad_sync_mode", "grad_accum_steps"):
        if field in cfg and raw.setdefault(field, cfg[field]) != cfg[field]:
            raise ValueError(f"Conflicting training requirement: {field}")
    if "optimizer" in cfg and "optimizer" not in raw:
        raise ValueError("Unresolved optimizer, supply a matching training plan")
    if "world_size" not in raw and cards is None:
        raise ValueError("Specify the card count")
    raw.setdefault("world_size", cards)
    if "framework_profile" not in raw:
        raw["framework_profile"] = "pytorch_2.10_fsdp2"
        notes.append("Assuming PyTorch 2.10 FSDP2 for missing framework profile.")
    if raw["framework_profile"] == "pytorch_2.10_fsdp2":
        parallel = raw.get("tp_size", 1) * raw.get("pp_size", 1) * raw.get("cp_size", 1)
        if parallel <= 0:
            raise ValueError("Invalid parallel size")
        raw.setdefault("fsdp_size", raw["world_size"] // parallel)
    derived = facts["derived"]
    for key, name in (("seq_len", "S"), ("micro_batch_size", "B")):
        if key in cfg:
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f"Invalid {key}")
            derived.setdefault(f"graph:{name}", {"value": cfg[key]})
    cli = derived.get("cli:num_microbatches", {})
    if cli:
        if derived.get("graph:B", {}).get("value", cli["micro_batch_size"]) != cli["micro_batch_size"]:
            raise ValueError("Conflicting microbatch in CLI arguments and configuration")
        derived.setdefault("graph:B", {"value": cli["micro_batch_size"]})
    dims = dict(graph.get("dims", {}))
    for name in ("S", "B", "H", "V"):
        fact = derived.get(f"graph:{name}")
        if fact and dims.get(name) != fact["value"]:
            if name not in ("S", "B") or not any(name in x["shape"] for x in graph["inputs"]):
                raise ValueError(f"Training input conflicts with graph dimension {name}")
            dims[name] = fact["value"]
    updated = {**graph, "dims": dims}
    if ModelGraphSpec.from_dict(updated).manifest != ModelGraphSpec.from_dict(graph).manifest:
        raise ValueError("Training input would change model parameters")
    cli_total = cli["value"] * cli["dp_size"] * cli["micro_batch_size"] if cli else None
    for value in (cfg.get("global_batch_size"), cli_total):
        if value is not None:
            if total is not None and total != value:
                raise ValueError("Conflicting global batch")
            total = value
    resolved = TrainingPlan.from_dict(raw)
    if total is not None and "grad_accum_steps" in raw and "B" in dims:
        dp = resolved.world_size // (resolved.tp_size * resolved.cp_size * resolved.pp_size)
        if total != dims["B"] * dp * resolved.grad_accum_steps:
            raise ValueError("Training accumulation conflicts with global batch")
    for field in ("trainable_scope", "optimizer", "compute_dtype", "weight_dtype", "grad_accum_steps"):
        if field not in raw:
            notes.append(f"Starting plan default {field}={getattr(resolved, field)}")
    return updated, resolved, total, notes


def export_solutions(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    exports = dict(report["recommendations"])
    exports.update({f"framework_{name}": number for name, number in report.get("framework_best_ids", {}).items()})
    for name, number in exports.items():
        if number is None:
            continue
        solution = report["solutions"][str(number)]
        folder = directory / name
        folder.mkdir()
        for key in ("graph", "plan"):
            (folder / f"{key}.json").write_text(json.dumps(solution[key], ensure_ascii=False, indent=2)
                                               + "\n", encoding="utf-8", newline="\n")
