"""Verified trainer choices and implementation-dependent storage layouts."""
from __future__ import annotations

import ast
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import re

from .optimizer import UnmodeledConfiguration
from .runtime_spec import ResidentBufferSpec, RuntimeSpec
from .schema import dtype_width
from .source_lifecycle import _reference


def _entry_calls(body, mode, bindings):
    """Follow only the active top-level path through an entry and its mode guards."""
    for stmt in body:
        if isinstance(stmt, ast.If):
            decision = _mode(stmt.test, mode)
            if isinstance(stmt.test, ast.UnaryOp) and isinstance(stmt.test.op, ast.Not):
                name = ast.unparse(stmt.test.operand)
                if name in bindings:
                    decision = not bindings[name]
            if decision is not None and (yield from _entry_calls(
                    stmt.body if decision else stmt.orelse, mode, bindings)):
                return True
            if decision is None:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        bindings.pop(node.id, None)
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            bindings.pop(name, None)
            if isinstance(stmt.value, ast.Constant):
                bindings[name] = bool(stmt.value.value)
        if isinstance(stmt, (ast.Assign, ast.Return, ast.Expr)) and isinstance(stmt.value, ast.Call):
            yield stmt.value
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True


def _mode(test, mode):
    if isinstance(test, ast.Constant) and type(test.value) is bool:
        return test.value
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name)
            and test.left.id == "mode" and isinstance(mode, str)):
        return None
    rhs = test.comparators[0]
    if isinstance(rhs, ast.Constant) and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
        return (mode == rhs.value) == isinstance(test.ops[0], ast.Eq)
    if (isinstance(rhs, (ast.Tuple, ast.List)) and all(isinstance(n, ast.Constant) for n in rhs.elts)
            and isinstance(test.ops[0], (ast.In, ast.NotIn))):
        return (mode in [n.value for n in rhs.elts]) == isinstance(test.ops[0], ast.In)
    return None


def _selected(body, mode):
    """Only take a statically selected branch, stopping at early returns."""
    for stmt in body:
        if isinstance(stmt, ast.If):
            active = _mode(stmt.test, mode)
            if active is None:
                return
            if (yield from _selected(stmt.body if active else stmt.orelse, mode)):
                return True
        else:
            yield stmt
            if isinstance(stmt, (ast.Return, ast.Raise)):
                return True


def _fsdp_wrap(fn, imports, mode):
    body = list(_selected(fn.body, mode))
    aliases = {a.asname or a.name for stmt in [*imports, *body] if isinstance(stmt, ast.ImportFrom)
               and stmt.module == "torch.distributed.fsdp" for a in stmt.names
               if a.name == "FullyShardedDataParallel"}
    if not aliases or not fn.args.args:
        return None
    owner = fn.args.args[0].arg
    bindings = {}

    def resolve(expr):
        if isinstance(expr, ast.Name):
            return bindings.get(expr.id, expr)
        if isinstance(expr, ast.IfExp):
            decision = _mode(expr.test, mode)
            if decision is not None:
                return resolve(expr.body if decision else expr.orelse)
        return expr

    def options(call, target):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func) in aliases
                and len(call.args) == 1 and ast.unparse(call.args[0]) == target):
            return None
        values = {}
        for kw in call.keywords:
            if kw.arg:
                values[kw.arg] = resolve(kw.value)
            else:
                extra = resolve(kw.value)
                if not isinstance(extra, ast.Call) or ast.unparse(extra.func) != "dict" or extra.args:
                    return None
                values.update({arg.arg: resolve(arg.value) for arg in extra.keywords})
        if set(values) - {"mixed_precision", "device_id", "sharding_strategy", "use_orig_params"}:
            return None
        strategy = values.get("sharding_strategy")
        if (not isinstance(strategy, ast.Attribute) or ast.unparse(strategy.value) != "ShardingStrategy"
                or strategy.attr not in ("FULL_SHARD", "SHARD_GRAD_OP")):
            return None
        orig = values.get("use_orig_params", ast.Constant(False))
        if not isinstance(orig, ast.Constant) or type(orig.value) is not bool:
            return None
        return strategy.attr, orig.value

    child = root = prefix = None
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            bindings[stmt.targets[0].id] = resolve(stmt.value)
        if isinstance(stmt, ast.For):
            loop = stmt.iter
            if (child or not isinstance(loop, ast.Call) or ast.unparse(loop.func) != "enumerate"
                    or len(loop.args) != 1 or loop.keywords or not isinstance(stmt.target, ast.Tuple)
                    or len(stmt.target.elts) != 2 or len(stmt.body) != 1):
                return None
            path = ast.unparse(loop.args[0])
            idx, item = map(ast.unparse, stmt.target.elts)
            line = stmt.body[0]
            if (not path.startswith(owner + ".") or not isinstance(line, ast.Assign)
                    or ast.unparse(line.targets[0]) != f"{path}[{idx}]"):
                return None
            prefix = path[len(owner) + 1:]
            child = options(line.value, item)
        if isinstance(stmt, ast.Return):
            root = options(resolve(stmt.value), owner)
    if child and child == root and prefix:
        return dict(path=prefix, strategy=root[0], use_orig_params=root[1])


@lru_cache(maxsize=32)
def _root_retention(source):
    fn = ast.parse(source).body[0]
    assignments = [s for s in fn.body if isinstance(s, ast.Assign)
                   and ast.unparse(s.targets[0]) == "free_unsharded_flat_param"]
    return (len(assignments) == 1 and ast.unparse(assignments[0].value) ==
            "not state._is_root and handle._sharding_strategy in RESHARD_AFTER_FORWARD_HANDLE_STRATEGIES"
            and any(ast.unparse(s) == "_reshard(state, handle, free_unsharded_flat_param)" for s in fn.body))


def _one_file(files, basename):
    matches = [name for name in files if Path(name).name == basename]
    return matches[0] if len(matches) == 1 else None


def _original_alignment(tree):
    """Follow the original-parameter flag through the handle into the size helper."""
    functions = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "_get_aligned_numel"]
    handles = [s for s in tree.body if isinstance(s, ast.ClassDef) and s.name == "FlatParamHandle"]
    if len(functions) != 1 or len(handles) != 1:
        return None
    helper, handle = functions[0], handles[0]
    assignments = {ast.unparse(s.targets[0]): s.value for s in helper.body if isinstance(s, ast.Assign)}
    size = assignments.get("ALIGNMENT")
    if (not isinstance(size, ast.Constant) or type(size.value) is not int or size.value < 1
            or "aligned_numel" not in assignments
            or ast.unparse(assignments["aligned_numel"]) != "ALIGNMENT // unsharded_dtype_size"
            or not any(ast.unparse(s) == "return aligned_numel" for s in helper.body)):
        return None
    init = next((m for m in handle.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
    if (init and any(ast.unparse(s) == "align_addresses = use_orig_params" for s in init.body)
            and any(isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "self._aligned_numel"
                    and isinstance(s.value, ast.IfExp) and ast.unparse(s.value.test) == "align_addresses"
                    and isinstance(s.value.body, ast.Call) and ast.unparse(s.value.body.func) == helper.name
                    for s in init.body)):
        return size.value, helper, init


def fsdp1_evidence(trainer, tree, mode, files, read, version):
    if not trainer or not tree or not isinstance(mode, str):
        return None
    matches = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or "mode" not in [a.arg for a in fn.args.args]:
            continue
        # Require a call from the selected training entry, not just a definition.
        position = [a.arg for a in fn.args.args].index("mode")
        calls = [call for caller in tree.body if isinstance(caller, ast.FunctionDef) and caller.name == "main"
                 for call in _entry_calls(caller.body, mode, {}) if ast.unparse(call.func) == fn.name
                 and len(call.args) > position and ast.unparse(call.args[position]) == "mode"]
        if len(calls) != 1:
            continue
        result = _fsdp_wrap(fn, tree.body, mode)
        if result:
            matches.append((fn, result))
    if len(matches) != 1:
        return None
    fn, result = matches[0]
    evidence = [_reference(trainer, fn)]
    runtime = _one_file(files, "_runtime_utils.py")
    if runtime:
        funcs = [s for s in ast.parse(read(runtime)).body
                 if isinstance(s, ast.FunctionDef) and s.name == "_post_forward_reshard"]
        if len(funcs) == 1 and _root_retention(ast.unparse(funcs[0])):
            result["retain_root"] = True
            evidence.append(_reference(runtime, funcs[0]))
        flat = Path(runtime).with_name("_flat_param.py").as_posix()
        if result["use_orig_params"] and flat in files:
            alignment = _original_alignment(ast.parse(read(flat)))
            if alignment:
                result["alignment_bytes"] = alignment[0]
                evidence.extend(_reference(flat, fn) for fn in alignment[1:])
    result.update(evidence=evidence, version=version, mode=mode)
    return dict(value=result, source=f"{trainer}:{fn.lineno}")


def placement_defaults(raw, report):
    """Select a supported source branch before interpreting loose strategy labels."""
    facts = (report or {}).get("derived", {})
    rule = facts.get("placement:fsdp1", {}).get("value")
    bucket = facts.get("placement:zero_bucket", {}).get("value")
    if bucket and rule:
        raise ValueError("Conflicting FSDP1 and ZeRO implementations in the same workload")
    if bucket and "framework_profile" not in raw:
        strategy = f"zero{bucket['stage']}"
        if raw.get("sharding_strategy", strategy) == strategy:
            return dict(raw, framework_profile=f"deepspeed_{strategy}")
    if not rule or raw.get("framework_profile") not in (None, "pytorch_2.10_fsdp1"):
        return raw
    if not rule.get("retain_root") or not str(rule["version"]).startswith("2.10."):
        return raw
    result = dict(raw)
    result.setdefault("framework_profile", "pytorch_2.10_fsdp1")
    locked = report.get("locked", {})
    if "fsdp_size" not in result and "fsdp_size" not in locked:
        world = result.get("world_size", locked.get("world_size", {}).get("value"))
        if world and all(result.get(k, locked.get(k, {}).get("value", 1)) == 1
                         for k in ("tp_size", "pp_size", "cp_size")):
            result["fsdp_size"] = world
    if result.get("sharding_strategy") in (None, "zero2", "zero3"):
        result["sharding_strategy"] = "fsdp1"
    result.setdefault("reshard_after_forward", rule["strategy"] == "FULL_SHARD")
    return result


def flat_groups(manifest, plan, facts, notes):
    """Group non-child owners into the outer handle before both ledger and event generation."""
    source = (facts or {}).get("derived", {}).get("placement:fsdp1", {}).get("value")
    if not source or plan.framework_profile != "pytorch_2.10_fsdp1":
        return manifest, plan, {}
    if not source.get("retain_root") or not str(source["version"]).startswith("2.10."):
        notes.append("FSDP1 wrapper identified. Check runtime version and root retention before grouping.")
        return manifest, plan, {}
    if plan.pp_size > 1 or plan.wrap_units or plan.pp_stage_groups:
        notes.append("Fixed pipeline or wrap layout supplied. Check FSDP1 flat handles manually.")
        return manifest, plan, {}
    root = plan.fsdp_root_unit or "root"
    prefix = source["path"]
    matcher = re.compile(re.escape(prefix) + r"\.(\d+)\.")
    owners = {}
    for param in manifest.parameters:
        if param.host_only or param.tied_to:
            continue
        match = matcher.match(param.name)
        target = prefix + "." + match[1] if match else root
        if owners.setdefault(param.module_group, target) != target:
            raise UnmodeledConfiguration("A wrap unit crosses FSDP1 parent/child boundaries. Split it in the graph.")
    if root not in owners.values() or len(set(owners.values())) < 2 or matcher.match(root + "."):
        raise UnmodeledConfiguration(f"Check FSDP1 child names under {prefix} and root ownership")
    if plan.unit_reduce_dtypes and any(owners.get(k, k) != k for k in plan.unit_reduce_dtypes):
        raise UnmodeledConfiguration("Rebind per-unit reduction precision to the new flat handles")
    def rebind(p):
        return replace(p, module_group=owners.get(p.module_group, p.module_group))
    manifest = replace(manifest, parameters=tuple(map(rebind, manifest.parameters)),
                       buffers=tuple(map(rebind, manifest.buffers)))
    plan = replace(plan, fsdp_root_unit=root)
    notes.append(f"Source wraps each {prefix} child and its parent. Use one flat handle for remaining owners.")
    if plan.reshard_after_forward != (source["strategy"] == "FULL_SHARD"):
        notes.append(f"Plan overrides the source's {source['strategy']} reshard behavior.")
    if source.get("alignment_bytes"):
        alignment, remainder = divmod(source["alignment_bytes"], dtype_width(plan.compute_dtype))
        if remainder or not alignment or plan.fsdp_flat_alignment not in (None, alignment):
            raise ValueError("FSDP1 flat parameter alignment conflicts with the indexed helper")
        plan = replace(plan, fsdp_flat_alignment=alignment)
        notes.append("Assume manifest order matches original parameter registration order within each flat handle.")
    elif source["use_orig_params"]:
        notes.append("Verify inter-parameter alignment and registration order for use_orig_params=True.")
    return manifest, plan, owners


def bind_nested_groups(manifest, plan, facts, notes):
    """Split a coarse generated group only where indexed registrations identify child owners."""
    source = (facts or {}).get("derived", {}).get("execution:lifecycle", {}).get("value", {})
    patterns = source.get("patterns", ())
    if (plan.framework_profile != "pytorch_2.10_fsdp2" or not patterns
            or not any(n.startswith("decoder_forward_sites=") for n in manifest.notes)):
        return manifest
    rules = []
    for child in patterns:
        parents = [p for p in patterns if child.startswith(p + ".")]
        if parents:
            parent = min(parents, key=len)
            path = r"\.".join(r"\d+" if part == "{*}" else re.escape(part) for part in child.split("."))
            rules.append((re.compile(path + r"\."), len(parent.split("."))))
    if not rules:
        return manifest

    def suffix(p):
        return max((".".join(p.name.split(".")[start:len(match[0].strip(".").split("."))])
                    for rx, start in rules if (match := rx.match(p.name))), key=len, default="")

    coarse = {p.module_group for p in manifest.parameters if not p.host_only and not p.tied_to and not suffix(p)}
    moves = {p.name: f"{p.module_group}.{key}" for p in manifest.parameters
             if not p.host_only and not p.tied_to and p.module_group in coarse and (key := suffix(p))}
    if not moves:
        return manifest
    if (plan.wrap_units or plan.pp_stage_groups or plan.unit_reduce_dtypes
            or set(moves.values()).intersection(manifest.module_groups())):
        raise UnmodeledConfiguration("Review nested framework registrations against explicit group bindings")
    params = tuple(replace(p, module_group=moves.get(p.tied_to or p.name, p.module_group))
                   for p in manifest.parameters)
    notes.append(f"Split {len(set(moves.values()))} registered child groups. "
                 "Check nested hook timing within the enclosing computation block.")
    return replace(manifest, parameters=params)


def fsdp2_root_evidence(trainer, tree, mode, files, read):
    """Recognize a tied pair excluded from child wraps, followed by a parent wrap."""
    matches = []
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    callers = [call for fn in functions if fn.name == "main" for call in _entry_calls(fn.body, mode, {})]
    for fn in functions:
        if fn.name != "main" and not any(ast.unparse(c.func) == fn.name for c in callers):
            continue
        for i, guard in enumerate(fn.body):
            if (not isinstance(guard, ast.If) or guard.orelse or len(guard.body) != 1
                    or not isinstance(guard.test, ast.UnaryOp) or not isinstance(guard.test.op, ast.Not)
                    or not ast.unparse(guard.test.operand).endswith(".tie_word_embeddings")):
                continue
            add = guard.body[0]
            if not isinstance(add, ast.Expr) or not isinstance(add.value, ast.Call):
                continue
            call = add.value
            if not isinstance(call.func, ast.Attribute) or len(call.args) != 1:
                continue
            group = ast.unparse(call.func.value)
            tail = fn.body[i+1:]
            refs = [_reference(trainer, guard)]
            if call.func.attr == "extend" and isinstance(call.args[0], (ast.List, ast.Tuple)):
                if not any(isinstance(s, ast.ImportFrom) and s.module == "torch.distributed.fsdp"
                           and any(a.name == "fully_shard" for a in s.names) for s in [*tree.body, *fn.body[:i]]):
                    continue
                if any(isinstance(s, (ast.Return, ast.Raise)) for s in _selected(fn.body[:i], mode)):
                    continue
                if len(tail) < 2 or not isinstance(tail[0], ast.For) or ast.unparse(tail[0].iter) != group:
                    continue
                loop, parent = tail[:2]
                if not isinstance(parent, ast.Expr) or not isinstance(parent.value, ast.Call):
                    continue
                root = parent.value
                if (ast.unparse(root.func) != "fully_shard" or len(root.args) != 1 or len(loop.body) != 1
                        or not isinstance(loop.body[0], ast.Expr) or not isinstance(loop.body[0].value, ast.Call)):
                    continue
                owner = ast.unparse(root.args[0])
                child = loop.body[0].value
                if (ast.unparse(child.func) != "fully_shard" or len(child.args) != 1
                        or ast.unparse(child.args[0]) != ast.unparse(loop.target)):
                    continue
                paths = [ast.unparse(v) for v in call.args[0].elts]
                if not all(v.startswith(owner + ".") for v in paths):
                    continue
                paths = [v[len(owner)+1:] for v in paths]
                options = list(root.keywords)
                unpack = [k.value for k in options if k.arg is None]
                if unpack:
                    if len(unpack) != 1 or not isinstance(unpack[0], ast.Name):
                        continue
                    opts = unpack[0].id
                    configs = [s.value for s in fn.body[:i] if isinstance(s, ast.Assign)
                               and ast.unparse(s.targets[0]) == opts]
                    if (len(configs) != 1 or not isinstance(configs[0], ast.Call)
                            or ast.unparse(configs[0].func) != "dict" or configs[0].args
                            or any(k.arg is None for k in configs[0].keywords)):
                        continue
                    if any((isinstance(n, ast.Subscript) and ast.unparse(n.value) == opts
                            and isinstance(n.ctx, ast.Store) and ast.unparse(n.slice) == "'reshard_after_forward'")
                           or (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                               and ast.unparse(n.func.value) == opts)
                           for s in fn.body[:i] for n in ast.walk(s)):
                        continue
                    options.extend(configs[0].keywords)
                flags = [k.value for k in options if k.arg == "reshard_after_forward"]
                if len(flags) > 1 or any(k.arg == "ignored_params" for k in options):
                    continue
                flag = flags[0] if flags else None
                if flag is None or isinstance(flag, ast.Constant) and flag.value is None:
                    reshard = False
                else:
                    reshard = _mode(flag, mode)
                if reshard is None:
                    continue
                refs.extend(_reference(trainer, n) for n in (flag, loop, parent) if n is not None)
            elif call.func.attr == "update" and isinstance(call.args[0], ast.Dict):
                if not any(isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                           and ast.unparse(s.value.func) == "FSDPTurbo" for s in tail):
                    continue
                paths = [k.value for k in call.args[0].keys if isinstance(k, ast.Constant)]
                plans = [s.value for s in tail if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                         and ast.unparse(s.value.func) == "FSDPPlanConfig"]
                if len(plans) != 1:
                    continue
                options = {k.arg: ast.unparse(k.value) for k in plans[0].keywords}
                if options.get("apply_modules") != group or options.get("fsdp_implementation") != "'native'":
                    continue
                wrapper = _one_file(files, "fully_shard_parallel.py")
                state = _one_file(files, "_fsdp_state.py")
                if not wrapper or not state:
                    continue
                funcs = [n for n in ast.parse(read(wrapper)).body if isinstance(n, ast.FunctionDef)
                         and n.name == "fully_shard_parallel_modules"]
                if (len(funcs) != 1 or "fully_shard_fn(model, **config)" not in map(ast.unparse, funcs[0].body)
                        or "reshard_after_forward" in ast.unparse(funcs[0])
                        or b"self._fsdp_param_group and self._auto_reshard_after_forward" not in read(state)):
                    continue
                reshard = False
                refs.extend((_reference(trainer, plans[0]), _reference(wrapper, funcs[0])))
            else:
                continue
            if len(paths) == 2 and all(isinstance(p, str) and p for p in paths):
                matches.append(dict(paths=paths, reshard=reshard, evidence=refs))
    if len(matches) == 1:
        return dict(value=matches[0], source=trainer)


def bind_fsdp2_root(graph, plan, facts, notes):
    rule = (facts or {}).get("derived", {}).get("placement:fsdp2_root", {}).get("value")
    if not rule or plan.framework_profile != "pytorch_2.10_fsdp2" or plan.pp_size > 1:
        return plan
    manifest = graph.manifest
    paths = set(rule["paths"])
    owners = {manifest.resolve_owner_param(p.name).module_group for p in manifest.parameters
              if p.tied_to and {p.name.rpartition(".")[0], p.tied_to.rpartition(".")[0]} == paths}
    if not owners:
        return plan
    if len(owners) != 1:
        raise UnmodeledConfiguration("Combine tied parent parameters into one FSDP2 root group")
    root, = owners
    if any(not p.host_only and p.module_group == root and p.name.rpartition(".")[0] not in paths
           for p in manifest.parameters):
        raise UnmodeledConfiguration("Separate the FSDP2 root from child parameters")
    if plan.fsdp_root_unit not in (None, root) or plan.fsdp_root_reshard_after_forward not in (None, rule["reshard"]):
        raise ValueError("FSDP2 root policy conflicts with the indexed wrapper")
    notes.append(f"Parent wrap owns {root} across model blocks. Root reshard={rule['reshard']}.")
    return replace(plan, fsdp_root_unit=root, fsdp_root_reshard_after_forward=rule["reshard"])


def bind_flat_graph(graph, plan, facts, notes):
    plan = bind_fsdp2_root(graph, plan, facts, notes)
    manifest, plan, owners = flat_groups(graph.manifest, plan, facts, notes)
    if not owners:
        return graph, plan
    blocks = tuple(replace(b, wrap_unit=owners.get(b.wrap_unit, b.wrap_unit)) for b in graph.blocks)
    return replace(graph, manifest=manifest, blocks=blocks), plan


@lru_cache(maxsize=32)
def _bucket_allocation(source):
    fn = ast.parse(source).body[0]
    for guard in fn.body:
        if not isinstance(guard, ast.If) or ast.unparse(guard.test) != "self.contiguous_gradients":
            continue
        for loop in guard.body:
            if not (isinstance(loop, ast.For) and ast.unparse(loop.iter) == "self.ipg_buckets.items()"
                    and isinstance(loop.target, ast.Tuple) and len(loop.target.elts) == 2):
                continue
            dtype, bucket = map(ast.unparse, loop.target.elts)
            sizes = {"self.reduce_bucket_size"}
            for stmt in loop.body:
                if not isinstance(stmt, ast.Assign):
                    continue
                if ast.unparse(stmt.value) == "self.reduce_bucket_size":
                    sizes.add(ast.unparse(stmt.targets[0]))
                call = stmt.value
                if (ast.unparse(stmt.targets[0]) == bucket + ".buffer" and isinstance(call, ast.Call)
                        and ast.unparse(call.func) == "torch.empty" and len(call.args) == 1
                        and ast.unparse(call.args[0]) in sizes and any(
                            k.arg == "dtype" and ast.unparse(k.value) == dtype for k in call.keywords)):
                    return True
    return False


@lru_cache(maxsize=32)
def _temporary_buckets(setup, process, epilogue, clear, dtype):
    """Validate allocation, double-buffer guard, dtype selection and final release together."""
    def straight(source):
        for stmt in ast.parse(source).body[0].body:
            yield ast.unparse(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break

    clear_body = ast.parse(clear).body[0].body
    if len(clear_body) and isinstance(clear_body[0], ast.If) and ast.unparse(clear_body[0].test) == "self.contiguous_gradients":
        clear_body = clear_body[0].body
    if ("self.setup_buckets()" not in straight(process) or "self._release_ipg_buffers()" not in straight(epilogue)
            or not any(isinstance(s, ast.For) and ast.unparse(s.iter) == "self.ipg_buckets.values()"
                       and any(ast.unparse(line) == "bucket.buffer.clear()" for line in s.body) for s in clear_body)
            or "return self.gradient_accumulation_dtype if self.use_grad_accum_attribute else self.dtype" not in straight(dtype)):
        return False
    def allocations(body):
        found = set()
        for loop in body:
            if not isinstance(loop, ast.For) or ast.unparse(loop.iter) != "self.ipg_buckets.items()":
                continue
            for stmt in loop.body:
                if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                    continue
                call = stmt.value
                if (ast.unparse(call.func) == "torch.empty" and len(call.args) == 1
                        and ast.unparse(call.args[0]) == "int(self.reduce_bucket_size)"
                        and any(k.arg == "dtype" and ast.unparse(k.value) == "self._gradient_reduction_buffer_dtype()"
                                for k in call.keywords)):
                    var = ast.unparse(stmt.targets[0])
                    if any(ast.unparse(s) == f"bucket.buffer.append({var})" for s in loop.body):
                        found.add(var)
        return len(found)
    body = ast.parse(setup).body[0].body
    if body and isinstance(body[0], ast.If) and ast.unparse(body[0].test) == "not self.ready_for_gradients":
        body = body[0].body
    for guard in body:
        if isinstance(guard, ast.If) and ast.unparse(guard.test) == "self.contiguous_gradients":
            return allocations(guard.body) == 1 and any(isinstance(s, ast.If)
                and ast.unparse(s.test) == "self.overlap_comm" and allocations(s.body) == 1 for s in guard.body)
    return False


def zero_bucket_evidence(cfg, files, read, version):
    zero = cfg.get("zero_optimization")
    if not isinstance(zero, dict) or zero.get("stage") not in (1, 2, 3):
        return None
    stage = zero["stage"]
    file = _one_file(files, "stage3.py" if stage == 3 else "stage_1_and_2.py")
    if not file:
        return None
    owner = "DeepSpeedZeroOptimizer_Stage3" if stage == 3 else "DeepSpeedZeroOptimizer"
    classes = [s for s in ast.parse(read(file)).body if isinstance(s, ast.ClassDef) and s.name == owner]
    if len(classes) != 1:
        return None
    methods = {m.name: m for m in classes[0].body if isinstance(m, ast.FunctionDef)}
    if stage == 3:
        setup = methods.get("_setup_for_real_optimizer")
        init = methods.get("__init__")
        if not (setup and init and any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                and ast.unparse(s.value.func) == "self._setup_for_real_optimizer" for s in init.body)
                and _bucket_allocation(ast.unparse(setup))):
            return None
        evidence = [_reference(file, init), _reference(file, setup)]
    else:
        names = ("setup_buckets", "process_gradients", "independent_gradient_partition_epilogue",
                 "_release_ipg_buffers", "_gradient_reduction_buffer_dtype")
        if not all(k in methods for k in names) or not _temporary_buckets(*(ast.unparse(methods[k]) for k in names)):
            return None
        setup = methods["setup_buckets"]
        evidence = [_reference(file, methods[k]) for k in names]
        if (cfg.get("data_types") or {}).get("grad_accum_dtype") or zero.get("offload_optimizer"):
            return None
    enabled = zero.get("contiguous_gradients")
    config = Path(file).with_name("config.py").as_posix()
    if enabled is None and config in files:
        defaults = [field for cls in ast.parse(read(config)).body if isinstance(cls, ast.ClassDef)
                    and cls.name == "DeepSpeedZeroConfig" for field in cls.body if isinstance(field, ast.AnnAssign)
                    and ast.unparse(field.target) == "contiguous_gradients" and isinstance(field.value, ast.Constant)]
        if len(defaults) == 1:
            enabled = defaults[0].value.value
            evidence.append(_reference(config, defaults[0]))
    count = zero.get("reduce_bucket_size")
    if type(enabled) is not bool or type(count) is not int or count < 1:
        return None
    mixed = cfg.get("torch_autocast", {}) or {}
    if mixed and (not isinstance(mixed, dict) or mixed.get("enabled")):
        return None
    label = re.match(r"\d+\.\d+\.\d+", str(version))
    return dict(source=f"{file}:{setup.lineno}", value=dict(stage=stage, enabled=enabled, elements=count,
                version=label[0] if label else None, evidence=evidence))


def bind_zero_bucket(plan, facts, notes):
    if not plan.framework_profile.startswith("deepspeed_zero") or plan.inference_only:
        return plan
    rule = (facts or {}).get("derived", {}).get("placement:zero_bucket", {}).get("value")
    if not rule or plan.framework_profile != f"deepspeed_zero{rule['stage']}":
        notes.append("ZeRO IPG storage unverified. Check stage, contiguous gradients, size and communication dtypes.")
        return plan
    version = plan.resolved_runtime_spec().version
    if rule["version"] and re.fullmatch(r"\d+\.\d+\.\d+", version) and rule["version"] != version:
        raise UnmodeledConfiguration(f"ZeRO source {rule['version']} does not match runtime {version}")
    if rule["stage"] < 3:
        if plan.zero_ipg_elements and (not rule["enabled"] or plan.zero_ipg_elements != rule["elements"]):
            raise ValueError("ZeRO IPG bucket conflicts with indexed gradient configuration")
        if not rule["enabled"]:
            return plan
        if (plan.cpu_offload_params or plan.cpu_offload_optimizer or plan.grad_accum_steps > 1
                or plan.grad_dtype != plan.weight_dtype or plan.grad_bucket_elements is not None):
            notes.append("Verify ZeRO IPG lifetime for offload, multi-microbatch or nonstandard gradient storage.")
            return plan
        notes.append("Assume one ZeRO communication dtype and ordinary gradient hooks. "
                     "Model bucket reuse at parameter-group granularity.")
        return replace(plan, zero_ipg_elements=rule["elements"])
    name = "deepspeed.zero3.reduce_bucket"
    overlay = plan.runtime_spec or RuntimeSpec()
    existing = [b for b in overlay.resident_buffers if b.name == name]
    if not rule["enabled"]:
        if existing:
            raise ValueError("ZeRO-3 contiguous gradients disabled but a persistent IPG buffer was supplied")
        return plan
    size = rule["elements"] * dtype_width(plan.reduce_dtype)
    if existing and (len(existing) != 1 or existing[0].nbytes != size or existing[0].dtype != plan.reduce_dtype):
        raise ValueError("Declared ZeRO-3 reduce bucket conflicts with the indexed allocation")
    notes.append("Assume one ZeRO-3 IPG bucket in reduction precision. Verify mixed communication dtypes "
                 "and parameters retained in FP32.")
    if existing:
        return plan
    buffer = ResidentBufferSpec(name, size, dtype=plan.reduce_dtype, reason="contiguous IPG storage from stage3")
    return replace(plan, runtime_spec=replace(overlay, resident_buffers=overlay.resident_buffers + (buffer,)))
