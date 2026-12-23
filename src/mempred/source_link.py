"""Link explicitly supplied local Python definitions without importing the program."""
import ast
import json
from copy import deepcopy
from pathlib import Path

from .source_integrity import read_complete, source_tree
from .source_layers import imported_names


def link_modules(entry, tree, sources):
    files = [entry, *sources]
    trees = [tree, *(source_tree(read_complete(p)) for p in sources)]
    definitions = []
    for i, unit in enumerate(trees):
        table = {}
        for n in unit.body:
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)):
                if n.name in table:
                    raise ValueError(f"{files[i].name}:{n.lineno} ambiguous definition {n.name}")
                table[n.name] = f"_dep{i}_{n.name}" if i else n.name
        definitions.append(table)

    def lookup(name, level, src):
        suffix = Path(*name.split(".")).with_suffix(".py")
        if level:
            parent = src.parent
            for _ in range(level - 1):
                parent = parent.parent
            found = [i for i, f in enumerate(files) if f == parent / suffix]
        else:
            found = [i for i, f in enumerate(files) if f.parts[-len(suffix.parts):] == suffix.parts]
        if len(found) > 1:
            raise ValueError(f"Ambiguous module {name}. Supply the exact import path.")
        return found[0] if found else None

    combined = []
    for i, unit in enumerate(trees):
        names = dict(definitions[i])
        modules = {}
        external = imported_names(unit)
        aliases = set()
        for stmt in unit.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for item in stmt.names:
                    alias = item.asname or item.name.split(".")[0]
                    if alias == "*" or alias in aliases or alias in definitions[i]:
                        raise ValueError(f"{files[i].name}:{stmt.lineno} ambiguous import {alias}")
                    aliases.add(alias)
            if isinstance(stmt, ast.ImportFrom):
                for item in stmt.names:
                    module = stmt.module or item.name
                    j = lookup(module, stmt.level, files[i])
                    if j is None:
                        continue
                    key = item.asname or item.name
                    if not stmt.module:
                        modules[key] = definitions[j]
                    elif item.name in definitions[j]:
                        names[key] = definitions[j][item.name]
                    else:
                        raise ValueError(f"{files[i].name}:{stmt.lineno} unresolved import {item.name}")
            elif isinstance(stmt, ast.Import):
                for item in stmt.names:
                    j = lookup(item.name, 0, files[i])
                    if j is not None:
                        modules[item.asname or item.name] = definitions[j]

        class Link(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                local = {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
                local.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                             and isinstance(n.ctx, ast.Store))
                if local.intersection(set(names) | set(modules) | set(external)):
                    raise ValueError(f"{files[i].name}:{node.lineno} shadowed import or definition needs review")
                return self.generic_visit(node)

            def visit_Attribute(self, node):
                scope = ast.unparse(node.value)
                if scope in modules and node.attr in modules[scope]:
                    return ast.copy_location(ast.Name(modules[scope][node.attr], ast.Load()), node)
                return self.generic_visit(node)

            def visit_Name(self, node):
                if isinstance(node.ctx, ast.Load):
                    if node.id in names:
                        return ast.copy_location(ast.Name(names[node.id], node.ctx), node)
                    if i and node.id in external:
                        return ast.copy_location(ast.parse(external[node.id], mode="eval").body, node)
                return node

        for node in unit.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                new = Link().visit(deepcopy(node))
                new.name = definitions[i][node.name]
                for child in ast.walk(new):
                    child.source_name = files[i].name
                combined.append(new)
            elif not i and isinstance(node, (ast.ImportFrom, ast.Import)):
                combined.append(node)
    return ast.Module(body=combined, type_ignores=[])


def fold_dimensions(expr, inputs, tensors, aliases, value_of, guards, builder, unsupported):
    class Fold(ast.NodeTransformer):
        def dimension(self, node, name, axis):
            shape = inputs.get(name)
            if not shape or type(axis) is not int or not -len(shape) <= axis < len(shape):
                unsupported(node)
            guard = json.dumps([name, axis, shape[axis]])
            if guard not in guards:
                builder.add_note("shape_guard=" + guard)
                guards.add(guard)
            return ast.copy_location(ast.Constant(shape[axis]), node)

        def visit_Name(self, node):
            if node.id in aliases:
                ref = aliases[node.id]
                return self.dimension(node, ref["tensor"], ref["axis"])
            return node

        def visit_Subscript(self, node):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
                return self.dimension(node, tensors.get(ast.unparse(node.value.value)), value_of(node.slice))
            return self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "size" and len(node.args) == 1:
                return self.dimension(node, tensors.get(ast.unparse(node.func.value)), value_of(node.args[0]))
            return self.generic_visit(node)
    return Fold().visit(deepcopy(expr))
