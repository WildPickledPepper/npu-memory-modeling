"""Bind model JSON fields to Python syntax without loading the target package."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from .source_integrity import read_complete


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate model config key: {key}")
        result[key] = value
    return result


def read_model_config(path: Path, section: str | None = None):
    raw = read_complete(path)
    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    return config_subtree(obj, section), hashlib.sha256(raw).hexdigest()


def config_subtree(obj, section):
    if section is not None:
        for key in section.split("."):
            if not key or not isinstance(obj, dict) or key not in obj:
                raise ValueError(f"Missing model config section: {section}")
            obj = obj[key]
    if not isinstance(obj, dict):
        raise ValueError("Expected a model configuration object")
    return obj


def overlay_config(base, overrides):
    """Merge explicit overrides recursively. Arrays replace arrays as a unit."""
    if base.get("model_type") and overrides.get("model_type") not in (None, base["model_type"]):
        raise ValueError("Conflicting model_type in base and override configurations")
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            value = overlay_config(base[key], value)
        merged[key] = value
    return merged


def config_path(node, *, include_root=False):
    """Return literal dotted path, empty for a config root, None for other expressions."""
    parts = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if isinstance(node, ast.Attribute):
            key = node.attr
        elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
        else:
            return None
        if not key or "." in key:
            return None
        parts.append(key)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    if node.id == "self" and parts and parts[-1] in ("config", "cfg"):
        root = "self." + parts.pop()
    elif node.id in ("cfg", "config"):
        root = node.id
    else:
        return None
    if include_root:
        parts.append(root)
    return ".".join(reversed(parts))


def mutates_config(call):
    if isinstance(call.func, ast.Name) and call.func.id in ("setattr", "delattr") and call.args:
        return config_path(call.args[0]) is not None
    return (isinstance(call.func, ast.Attribute)
            and call.func.attr in {"update", "setdefault", "pop", "popitem", "clear", "__setitem__"}
            and config_path(call.func.value) is not None)


def scalar_fields(config, prefix=""):
    for key, value in config.items():
        if not key or "." in key:
            continue
        path = prefix + key
        if isinstance(value, dict):
            yield from scalar_fields(value, path + ".")
        elif type(value) in (int, bool, str, type(None)):
            yield path, value


def inspect_bindings(tree, source, path, config, digest, section=None):
    """Inventory lexical reads and writes. No branch or constructor is assumed active."""
    fields, review = {}, []
    parents = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}

    def location(node):
        scope = []
        p = node
        while p in parents:
            p = parents[p]
            if isinstance(p, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                scope.append(p.name)
        return dict(line=node.lineno, scope=".".join(reversed(scope)), expression=ast.unparse(node)[:180])

    def record(node, key, write=False):
        if not key:
            review.append(dict(reason="dynamic_config_access", **location(node)))
            return
        if key not in fields:
            value = config
            for part in key.split("."):
                if not isinstance(value, dict) or part not in value:
                    fields[key] = dict(present=False, sites=[])
                    break
                value = value[part]
            else:
                # Avoid dumping entire nested JSON objects into a review report.
                fields[key] = dict(present=True, sites=[])
                if isinstance(value, (dict, list)):
                    fields[key].update(kind=type(value).__name__, length=len(value))
                else:
                    fields[key]["value"] = value
        fields[key]["sites"].append(dict(access="write" if write else "read", **location(node)))
        if write:
            review.append(dict(reason="possible_override", field=key, **location(parents.get(node, node))))
        elif not fields[key]["present"]:
            review.append(dict(reason="missing_from_json", field=key, **location(node)))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node and isinstance(node, ast.Attribute):
                if node.attr == "get" or mutates_config(parent):
                    continue
            if isinstance(parent, (ast.Attribute, ast.Subscript)) and node is parent.value:
                if config_path(parent) is not None:
                    continue
            key = config_path(node)
            if key:
                record(node, key, isinstance(node.ctx, (ast.Store, ast.Del)))
            elif key is None and isinstance(node, ast.Subscript) and config_path(node.value) is not None:
                record(node, None)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr") and len(node.args) >= 2:
                base, arg = config_path(node.args[0]), node.args[1]
                write = node.func.id != "getattr"
            elif mutates_config(node):
                review.append(dict(reason="possible_override", **location(node)))
                continue
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
                base, arg, write = config_path(node.func.value), node.args[0], False
            else:
                continue
            if base is not None:
                key = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None
                record(node, ".".join(filter(None, (base, key))) if key and "." not in key else None, write)
    return dict(file=path.name, section=section, config_sha256=digest,
                source_sha256=hashlib.sha256(source).hexdigest(), fields=fields,
                review=sorted(review, key=lambda r: r["line"]), scope="lexical_only")
