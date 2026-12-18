"""Conservative source evidence for the mesh passed to native fully_shard."""
import ast
from dataclasses import replace


def _name(call):
    return ast.unparse(call.func).split(".")[-1]


def _keyword(call, name):
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _nodes(body):
    todo = list(body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            todo.extend(node.body if node.test.value else node.orelse)
            continue
        yield node
        todo.extend(ast.iter_child_nodes(node))


def _meshes(body, sites, derived):
    # Keep bindings local to a training entry. Do not guess across reassignments.
    scopes = [body] + [fn.body for fn in body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and fn.name in ("main", "train", "train_step", "training_step")]
    for scope in scopes:
        nodes = list(_nodes(scope))
        bindings = {}
        for n in nodes:
            if isinstance(n, ast.Assign):
                for target in n.targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = n.value if target.id not in bindings else None

        def value(expr):
            if isinstance(expr, ast.Name):
                return bindings.get(expr.id)
            return expr

        for call in nodes:
            if not isinstance(call, ast.Call):
                continue
            if _name(call) == "FSDPTurbo" and call.args:
                cfg = value(call.args[0])
                for factory, field in (("FSDPTurboConfig", "distributed"), ("DistributedConfig", "fsdp_plan")):
                    if isinstance(cfg, ast.Call) and _name(cfg) == factory:
                        cfg = value(_keyword(cfg, field))
                if not isinstance(cfg, ast.Call) or _name(cfg) != "FSDPPlanConfig":
                    continue
                impl = _keyword(cfg, "fsdp_implementation")
                uses = [s for s in sites if s["call"] == "fully_shard_parallel_modules.dp_fsdp"]
                creations = [s for s in sites if s["call"] == "add_sub_device_mesh.dp_fsdp"]
                flat = derived.get("dp_fsdp.flatten")
                if (isinstance(impl, ast.Constant) and impl.value == "native" and flat
                        and len(uses) == len(creations) == 1):
                    yield (1 if flat["value"] else 2,
                           f"{cfg.lineno} -> {flat['source']} -> {uses[0]['file']}:{uses[0]['line']}")
                continue
            if _name(call) != "fully_shard":
                continue
            mesh = _keyword(call, "mesh")
            for kw in call.keywords:
                opts = value(kw.value)
                if kw.arg is None and isinstance(opts, ast.Call) and _name(opts) == "dict":
                    mesh = _keyword(opts, "mesh") or mesh
                if kw.arg is None and isinstance(opts, ast.Dict):
                    mesh = next((v for k, v in zip(opts.keys, opts.values)
                                 if isinstance(k, ast.Constant) and k.value == "mesh"), mesh)
            mesh = value(mesh)
            if isinstance(mesh, ast.Call) and _name(mesh) == "init_device_mesh":
                shape = _keyword(mesh, "mesh_shape") or (mesh.args[1] if len(mesh.args) > 1 else None)
                shape = value(shape)
                if isinstance(shape, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in shape.elts):
                    yield len(shape.elts), call.lineno


def infer_mesh(trainer, body, sites, derived, review):
    candidates = [(dim, f"{trainer}:{line}") for dim, line in _meshes(body, sites, derived)]
    dims = {dim for dim, _ in candidates}
    if len(dims) == 1 and dims <= {1, 2}:
        derived["fsdp_mesh_ndim"] = dict(value=candidates[0][0], source=candidates[0][1])
    elif dims:
        review.append("Ambiguous fully_shard mesh dimensions; trace each active wrapper separately")


def resolve_mesh(plan, facts):
    inferred = (facts or {}).get("derived", {}).get("fsdp_mesh_ndim")
    if not inferred or plan.framework_profile != "pytorch_2.10_fsdp2":
        return plan
    if plan.fsdp_mesh_ndim is not None and plan.fsdp_mesh_ndim != inferred["value"]:
        raise ValueError(f"fsdp_mesh_ndim conflicts with {inferred['source']}")
    return replace(plan, fsdp_mesh_ndim=inferred["value"])
