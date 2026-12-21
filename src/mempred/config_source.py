"""Small, non-executing interpreter for configuration classes adjacent to model code."""
import ast
import hashlib
from pathlib import Path

from .facts import _UNKNOWN, scalar
from .model_config import scalar_fields
from .source_integrity import read_complete


def defaults(fn):
    positional = fn.args.posonlyargs + fn.args.args
    return {arg.arg: expr for arg, expr in [
        *zip(reversed(positional), reversed(fn.args.defaults)),
        *zip(fn.args.kwonlyargs, fn.args.kw_defaults)] if expr is not None}


def _assignments(body):
    for node in body:
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            yield node.target, node.value
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            yield node.targets[0], node.value


def _trainer_selection(trainer, config):
    """Recognize an explicit model_type guard forwarding all other JSON values."""
    if not trainer or not isinstance(config.get("model_type"), str):
        return None
    raw = read_complete(trainer)
    choices = []
    for node in ast.walk(ast.parse(raw)):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and scalar(test.comparators[0], {}) == config["model_type"]
                and ast.unparse(test.left) in ("config.get('model_type')", "config['model_type']",
                                               "cfg.get('model_type')", "cfg['model_type']")):
            continue
        root = ast.unparse(test.left).split(".")[0].split("[")[0]
        imported = {a.asname or a.name: a.name for s in node.body if isinstance(s, ast.ImportFrom)
                    for a in s.names}
        for _, expr in _assignments(node.body):
            if not (isinstance(expr, ast.Call) and not expr.args and len(expr.keywords) == 1
                    and expr.keywords[0].arg is None and isinstance(expr.keywords[0].value, ast.DictComp)):
                continue
            comp = expr.keywords[0].value
            gen = comp.generators[0]
            if (len(comp.generators) != 1 or len(gen.ifs) != 1 or not isinstance(gen.target, ast.Tuple)
                    or len(gen.target.elts) != 2 or ast.unparse(gen.iter) != root + ".items()"):
                continue
            k, v = map(ast.unparse, gen.target.elts)
            if (ast.unparse(comp.key) == k and ast.unparse(comp.value) == v
                    and ast.unparse(gen.ifs[0]) == k + " != 'model_type'" and ast.unparse(expr.func) in imported):
                choices.append(dict(file=trainer.name, line=expr.lineno, guard=ast.unparse(test),
                                    class_name=imported[ast.unparse(expr.func)], sha256=hashlib.sha256(raw).hexdigest()))
    return choices[0] if len(choices) == 1 else None


def _config_definition(tree, source_path, config, config_source, selection):
    matches = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.ImportFrom) or not stmt.module or stmt.level > 1:
            continue
        module = stmt.module.split(".")[-1]
        if not module.startswith("configuration_"):
            continue
        path = Path(config_source) if config_source else Path(source_path).with_name(module + ".py")
        if path.name != module + ".py":
            continue
        if not path.is_file() or path.is_symlink():
            continue
        raw = read_complete(path)
        imported = {alias.name for alias in stmt.names}
        for cls in ast.parse(raw, filename=str(path)).body:
            if not isinstance(cls, ast.ClassDef) or cls.name not in imported:
                continue
            tag = next((scalar(v, {}) for k, v in _assignments(cls.body)
                        if ast.unparse(k) == "model_type"), None)
            if (cls.name == selection["class_name"] if selection else
                    tag == config.get("model_type") and tag is not _UNKNOWN):
                matches.append((cls, path.name, hashlib.sha256(raw).hexdigest()))
    if config_source and len(matches) != 1:
        raise ValueError("Expected one imported configuration class matching --config-source and model_type")
    return matches[0] if len(matches) == 1 else None


def resolve_config(tree, source_path, config, config_source=None, trainer=None):
    """Preserve raw JSON separately. Infer only scalar defaults, aliases and local rewrites."""
    fields = dict(scalar_fields(config))
    fields.update({k: [] for k, v in config.items() if isinstance(v, list) and not v})
    selection = _trainer_selection(trainer, config)
    definition = _config_definition(tree, source_path, config, config_source, selection)
    if not definition:
        return fields, None
    cls, name, digest = definition
    trace = dict(file=name, sha256=digest, class_name=cls.name, changes=[], review=[])
    if selection:
        trace["trainer_selection"] = selection
        trace["review"].append(dict(reason="verify_trainer_config_selection", **selection))
        fields.pop("model_type", None)
        config = {k: v for k, v in config.items() if k != "model_type"}
    aliases, declared = {}, set()
    env = {"self." + key: value for key, value in fields.items()}

    def bind(key, value, expr, reason):
        old = env.get(key, _UNKNOWN)
        env[key] = value
        if not key.startswith("self.") or (type(old) is type(value) and old == value):
            return
        entry = dict(field=key[5:], line=expr.lineno, expression=ast.unparse(expr)[:160])
        if value is _UNKNOWN:
            trace["review"].append(dict(reason="unresolved_config_override", **entry))
        else:
            trace["changes"].append(dict(reason=reason, value=value, **entry))

    for target, expr in _assignments(cls.body):
        key = ast.unparse(target)
        if key == "attribute_map" and isinstance(expr, ast.Dict):
            for k, v in zip(expr.keys, expr.values):
                if all(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in (k, v)):
                    aliases[k.value] = (v.value, v)
        if isinstance(target, ast.Name):
            declared.add(key)
            if key not in config and scalar(expr, {}) is not _UNKNOWN:
                bind("self." + key, scalar(expr, {}), expr, "class_default")

    def visit(body):
        for stmt in body:
            if isinstance(stmt, ast.If):
                test = scalar(stmt.test, env)
                # A common compatibility override is (x := kwargs.get("old_name")) is not None.
                cond = stmt.test
                if (isinstance(cond, ast.Compare) and isinstance(cond.left, ast.NamedExpr)
                        and isinstance(cond.left.value, ast.Call) and fn.args.kwarg):
                    call = cond.left.value
                    if (ast.unparse(call.func) == fn.args.kwarg.arg + ".get" and not call.keywords
                            and len(call.args) == 1 and isinstance(call.args[0], ast.Constant)
                            and isinstance(call.args[0].value, str)):
                        key = call.args[0].value
                        target = cond.left.target
                        env[target.id] = fields.get(key, None if key not in config else _UNKNOWN)
                        test = scalar(ast.Compare(left=target, ops=cond.ops, comparators=cond.comparators), env)
                if type(test) is bool:
                    visit(stmt.body if test else stmt.orelse)
                    continue
            for target, expr in _assignments([stmt]):
                if isinstance(target, (ast.Name, ast.Attribute)):
                    key = ast.unparse(target)
                    value = scalar(expr, env)
                    # Empty lists remain empty after normalization by sorted(set(...)).
                    if isinstance(expr, ast.IfExp) and type(scalar(expr.test, env)) is bool:
                        selected = expr.body if scalar(expr.test, env) else expr.orelse
                        if ((isinstance(selected, ast.List) and not selected.elts) or
                                (ast.unparse(selected) == f"sorted(set({key}))" and env.get(key) == [])):
                            value = []
                    bind(key, value, expr, "configuration_assignment")
                    declared.add(key.removeprefix("self."))
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                for n in ast.walk(stmt):
                    if isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del)):
                        bind(ast.unparse(n), _UNKNOWN, n, "unknown_control_flow")

    methods = {fn.name: fn for fn in cls.body if isinstance(fn, ast.FunctionDef)}
    for method in ("__init__", "__post_init__"):
        if method not in methods:
            continue
        fn = methods[method]
        env = {k: v for k, v in env.items() if k.startswith("self.")}
        for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            declared.add(arg.arg)
            env[arg.arg] = fields.get(arg.arg, _UNKNOWN)
        for key, value in defaults(fn).items():
            if key not in config:
                env[key] = scalar(value, {})
        visit(fn.body)

    for alias, (dest, expr) in aliases.items():
        declared.add(alias)
        if alias in fields and dest in fields and fields[alias] != fields[dest]:
            raise ValueError(f"Conflicting config alias {alias} and {dest} in {name}")
        if alias in fields and dest not in fields:
            bind("self." + dest, fields[alias], expr, "attribute_map")
        bind("self." + alias, env.get("self." + dest, _UNKNOWN), expr, "attribute_map")
    trace["declared"] = sorted(declared | set(config))
    return {k[5:]: v for k, v in env.items() if k.startswith("self.") and v is not _UNKNOWN}, trace
