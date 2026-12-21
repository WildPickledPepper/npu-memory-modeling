"""Conservative source evidence for the mesh passed to native fully_shard."""
import ast
from dataclasses import replace
from pathlib import PurePosixPath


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


def indexed_mesh_sites(name, tree):
    """Trace a wrapper passing a replica-dependent submesh to fully_shard_parallel_modules."""
    for cls in (s for s in tree.body if isinstance(s, ast.ClassDef)):
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        getter = methods.get("get_hsdp_device_mesh")
        if getter and len(getter.body) == 1 and isinstance(getter.body[0], ast.If):
            branch = getter.body[0]
            if (ast.unparse(branch.test) == "self.device_mesh.get_group('dp_replicate').size() > 1"
                    and len(branch.body) == len(branch.orelse) == 1
                    and ast.unparse(branch.body[0]) == "return self.device_mesh['dp_replicate', 'dp_shard_cp']"
                    and ast.unparse(branch.orelse[0]) == "return self.device_mesh['dp_shard_cp']"):
                yield (name, getter.lineno, "selector", cls.name)
        if "__call__" not in methods:
            continue
        for stmt in methods["__call__"].body:
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                continue
            fn = methods.get(_name(stmt.value))
            if not fn or ast.unparse(stmt.value.func) != f"self.{fn.name}":
                continue
            for line in fn.body:
                call = getattr(line, "value", None)
                if (isinstance(call, ast.Call) and _name(call) == "fully_shard_parallel_modules"
                        and len(call.args) >= 2 and ast.unparse(call.args[1]) == "self.parallel_state.get_hsdp_device_mesh()"):
                    yield (name, call.lineno, "wrapper", cls.name)


def infer_wrapper_mesh(trainer_tree, sites, derived):
    if not sites or "fsdp_mesh_ndim" in derived:
        return
    uses = {ast.unparse(n.func) for n in ast.walk(trainer_tree) if isinstance(n, ast.Call)}
    bindings = {n.value.func.id for n in ast.walk(trainer_tree) if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and any(ast.unparse(t) in uses for t in n.targets)}
    pairs = [(f"{file}:{line}", f"{other}:{pos}") for file, line, kind, cls in sites
             if kind == "wrapper" and cls in bindings
             for other, pos, tag, _ in sites if tag == "selector"
             and PurePosixPath(file).parent == PurePosixPath(other).parent]
    if len(pairs) == 1:
        derived["mesh:replica_axis"] = dict(value="when_replicated", source=" -> ".join(pairs[0]))


def resolve_mesh(plan, facts):
    derived = (facts or {}).get("derived", {})
    inferred = derived.get("fsdp_mesh_ndim")
    policy = derived.get("mesh:replica_axis")
    if not inferred and policy and policy["value"] == "when_replicated":
        inferred = dict(value=2 if plan.dp_replicas > 1 else 1, source=policy["source"])
    if not inferred or plan.framework_profile != "pytorch_2.10_fsdp2":
        return plan
    if plan.fsdp_mesh_ndim is not None and plan.fsdp_mesh_ndim != inferred["value"]:
        raise ValueError(f"fsdp_mesh_ndim conflicts with {inferred['source']}")
    return replace(plan, fsdp_mesh_ndim=inferred["value"])
