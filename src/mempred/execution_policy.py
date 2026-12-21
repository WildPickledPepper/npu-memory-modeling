"""Resolve execution-local policies after checking the original plan and program binding."""
import ast
from dataclasses import replace
import json
import re
from pathlib import Path

from .framework_spec import _file
from .source_integrity import read_complete


def _expert_dtype(source):
    # A policy passed through **config inside the expert wrapper, not the outer plan.
    tree = ast.parse(source)
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != "expert_fully_shard_modules":
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "fully_shard_fn"]
        if not calls or not all(any(k.arg is None and isinstance(k.value, ast.Name)
                                    and k.value.id == "config" for k in c.keywords) for c in calls):
            continue
        assignments = [n.value for n in fn.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "config" for t in n.targets)]
        if len(assignments) != 1 or not isinstance(assignments[0], ast.Dict):
            continue
        for key, policy in zip(assignments[0].keys, assignments[0].values):
            if (isinstance(key, ast.Constant) and key.value == "mp_policy"
                    and isinstance(policy, ast.Call) and ast.unparse(policy.func).split(".")[-1] == "MixedPrecisionPolicy"):
                for kw in policy.keywords:
                    if kw.arg == "reduce_dtype":
                        dtype = {"torch.float32": "fp32", "torch.bfloat16": "bf16",
                                 "torch.float16": "fp16"}.get(ast.unparse(kw.value))
                        if dtype:
                            return dtype, policy.lineno


def _ddp_view(source):
    values = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in ("DDP", "DistributedDataParallel"):
            arg = next((k.value for k in node.keywords if k.arg == "gradient_as_bucket_view"), None)
            if isinstance(arg, ast.Constant) and type(arg.value) is bool:
                values.add(arg.value)
            elif arg is None and not any(k.arg is None for k in node.keywords) and len(node.args) == 1:
                values.add(False)
            else:
                return None
    return next(iter(values)) if len(values) == 1 else None


def _main_grad(args):
    if not isinstance(args, list) or "--use-mcore-models" not in args or "--bf16" not in args:
        return None
    if "--grad-reduce-in-bf16" in args:
        return "bf16"
    for i, arg in enumerate(args):
        if arg == "--main-grads-dtype":
            return args[i + 1] if i + 1 < len(args) else None
        if isinstance(arg, str) and arg.startswith("--main-grads-dtype="):
            return arg.split("=", 1)[1]
    return "fp32"


def _bucket_options(args, notes):
    if not isinstance(args, list) or "--use-mcore-models" not in args:
        return {}
    sizes = []
    for i, arg in enumerate(args):
        if arg == "--ddp-bucket-size":
            sizes.append(args[i + 1] if i + 1 < len(args) else None)
        elif isinstance(arg, str) and arg.startswith("--ddp-bucket-size="):
            sizes.append(arg.split("=", 1)[1])
    if not sizes:
        return {}
    if len(sizes) != 1 or not str(sizes[0]).isdecimal() or int(sizes[0]) < 1:
        notes.append("Conflicting or invalid --ddp-bucket-size. Bucket layout not inferred.")
        return {}
    if "--overlap-grad-reduce" not in args:
        notes.append("Verify whether bucket splitting is active without --overlap-grad-reduce.")
        return {}
    notes.append("Assuming MCore --ddp-bucket-size in elements, overlapped in reverse parameter order.")
    return dict(grad_bucket_elements=int(sizes[0]), overlap_grad_reduce=True)


def resolve_execution(plan, manifest, facts, root, notes):
    """Keep inferred choices separate from the signed inputs. Read only hash-checked files."""
    facts = facts or {}
    files, request = facts.get("files", {}), facts.get("request", {})

    def read(name):
        return read_complete(_file(root or Path.cwd(), name), files[name])

    rs = plan.resolved_runtime_spec()
    config = request.get("config")
    if (config in files and plan.effective_persistent_grad_buffer
            and ("megatron" in rs.framework.lower() or "mindspeed" in rs.framework.lower())
            and re.search(r"(?<![0-9.])0\.12\.1(?![0-9.])", rs.version)):
        args = json.loads(read(config)).get("args")
        dtype = _main_grad(args)
        if plan.main_grad_dtype is None and dtype in ("fp32", "bf16"):
            plan = replace(plan, main_grad_dtype=dtype)
            notes.append(f"Assuming Megatron Core 0.12.1 main_grad_dtype={dtype} from {config} CLI. "
                         "Local patches and independent bucket padding unverified.")
        if plan.grad_bucket_elements is None and not plan.inference_only:
            options = _bucket_options(args, notes)
            if options:
                plan = replace(plan, **options)
    if plan.framework_profile == "pytorch_2.x_ddp" and plan.gradient_as_bucket_view is None:
        trainer = request.get("trainer")
        view = _ddp_view(read(trainer)) if trainer in files else None
        if view is not None and plan.runtime_spec is None:
            plan = replace(plan, gradient_as_bucket_view=view)
            notes.append(f"Assuming DDP gradient_as_bucket_view={view} from {trainer}.")
        else:
            notes.append(f"DDP gradient_as_bucket_view={not rs.separate_param_grad_copy} from runtime settings.")
    if plan.ep_size > 1 and "fsdpturbo" in re.sub(r"[-_ ]", "", rs.framework.lower()):
        policies = {}
        for name in files:
            if Path(name).name == "expert_fully_shard_parallel.py":
                found = _expert_dtype(read(name))
                if found:
                    policies[found[0]] = f"{name}:{found[1]}"
        if len(policies) == 1:
            dtype, source = next(iter(policies.items()))
            groups = {}
            for p in manifest.parameters:
                if not p.tied_to and not p.host_only:
                    groups.setdefault(p.module_group, set()).add(p.is_expert)
            mapping = dict(plan.unit_reduce_dtypes or {})
            for group, flags in groups.items():
                if flags == {True}:
                    if mapping.setdefault(group, dtype) != dtype:
                        raise ValueError(f"{group}: unit_reduce_dtypes conflicts with {source}")
                elif True in flags:
                    notes.append(f"{group}: mixed expert/dense group, split before applying {source}.")
            if mapping:
                plan = replace(plan, unit_reduce_dtypes=mapping)
                notes.append(f"Assuming expert wrapper active for expert-only units. reduce_dtype={dtype} from {source}.")
        else:
            notes.append("Expert reduction policy missing or ambiguous. Check unit_reduce_dtypes.")
    if plan.unit_reduce_dtypes:
        missing = set(plan.unit_reduce_dtypes) - {p.module_group for p in manifest.parameters}
        if missing:
            raise ValueError(f"Unknown reduction units: {sorted(missing)}")
    return plan
