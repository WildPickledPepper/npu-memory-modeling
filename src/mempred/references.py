"""Bounded may-alias paths. A clear site is not proof of the last live reference."""
import ast
from collections import defaultdict
from functools import lru_cache


def trace_references(index, observed, max_depth=12, max_paths=512):
    from .source_audit import _body
    paths, limits = [], set()
    clears, stores, callers = defaultdict(list), [], defaultdict(list)

    def location(file, node):
        return dict(file=file, line=node.lineno, expression=ast.unparse(node)[:300],
                    guards=index.guards(node))

    def assignments(node):
        if isinstance(node, ast.Assign):
            return node.targets
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            return [node.target]
        if isinstance(node, ast.Delete):
            return node.targets
        return []

    @lru_cache(None)
    def statements(fn):
        return sorted((n for n in _body(fn.body) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return,
                                                                    ast.Delete, ast.Call))),
                      key=lambda n: (n.lineno, n.col_offset))

    for (file, symbol), functions in list(index.functions.items()):
        owner = symbol.rpartition(".")[0]
        for fn in functions:
            if fn not in observed and not owner:
                continue
            for node in statements(fn):
                if isinstance(node, ast.Call) and fn in observed:
                    matches = index.resolve(file, node)
                    if len(matches) == 1:
                        callers[matches[0][1]].append((file, fn, node))
                for target in assignments(node):
                    if not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name):
                        continue
                    if target.value.id not in ("self", "cls") or not owner:
                        continue
                    key = file, owner, ast.unparse(target)
                    if isinstance(node, ast.Delete) or (isinstance(node.value, ast.Constant)
                                                       and node.value.value is None):
                        if fn.name != "__init__":
                            clears[key].append(location(file, node))
                    elif fn in observed:
                        stores.append((key, fn, node))

    def origins(file, fn, expr, slots, context, depth, trail):
        if depth > max_depth or len(trail) >= 64:
            limits.add(f"{file}:{fn.lineno}: reference trace limit")
            return
        if isinstance(expr, ast.Constant) or expr is None:
            return
        state = (fn, expr, slots)
        if state in trail:
            return
        trail = trail | {state}
        if (isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant)
                and type(expr.slice.value) is int and expr.slice.value >= 0):
            # A returned tuple may be unpacked later, including in a helper.
            yield from origins(file, fn, expr.value, (expr.slice.value,) + slots, context, depth+1, trail)
            return
        if isinstance(expr, (ast.Tuple, ast.List)):
            if not slots:
                for item in expr.elts:
                    yield from origins(file, fn, item, (), context, depth+1, trail)
            elif slots[0] < len(expr.elts):
                yield from origins(file, fn, expr.elts[slots[0]], slots[1:], context, depth+1, trail)
            return
        if isinstance(expr, ast.Name):
            for stmt in reversed(statements(fn)):
                if (stmt.end_lineno, stmt.end_col_offset) > (expr.lineno, expr.col_offset):
                    continue
                for target in assignments(stmt):
                    sub = slots
                    if isinstance(target, (ast.Tuple, ast.List)):
                        matching = [i for i, t in enumerate(target.elts) if isinstance(t, ast.Name) and t.id == expr.id]
                        if not matching:
                            continue
                        sub = (matching[0],) + slots
                    elif not isinstance(target, ast.Name) or target.id != expr.id:
                        continue
                    if not isinstance(stmt, ast.Delete):
                        for chain in origins(file, fn, stmt.value, sub, context, depth+1, trail):
                            yield chain + [location(file, stmt)]
                    if not index.guards(stmt):
                        return
            params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
            if params and params[0] in ("self", "cls"):
                params.pop(0)
            if expr.id in params or expr.id in [a.arg for a in fn.args.kwonlyargs]:
                for src, caller, call in (context[-1:] if context else callers[fn]):
                    arg = next((k.value for k in call.keywords if k.arg == expr.id), None)
                    if arg is None and expr.id in params and params.index(expr.id) < len(call.args):
                        arg = call.args[params.index(expr.id)]
                    if arg is not None:
                        for chain in origins(src, caller, arg, slots, context[:-1], depth+1, trail):
                            yield chain + [location(src, call)]
            return
        if isinstance(expr, ast.Call):
            matches = index.resolve(file, expr)
            if len(matches) == 1:
                dest, callee = matches[0]
                for stmt in statements(callee):
                    if isinstance(stmt, ast.Return):
                        for chain in origins(dest, callee, stmt.value, slots, context+[(file, fn, expr)], depth+1, trail):
                            yield chain + [location(dest, stmt)]
            else:
                # An external factory can allocate or wrap existing storage. Keep
                # arguments of state containers as possibilities, never as proven aliases.
                if ast.unparse(expr.func).split(".")[-1][:1].isupper():
                    for arg in [*expr.args, *(kw.value for kw in expr.keywords)]:
                        yield from origins(file, fn, arg, (), context, depth+1, trail)
                yield [location(file, expr)]
        elif isinstance(expr, ast.IfExp):
            for branch in (expr.body, expr.orelse):
                yield from origins(file, fn, branch, slots, context, depth+1, trail)
        elif isinstance(expr, (ast.Attribute, ast.Subscript, ast.BinOp)):
            yield [location(file, expr)]

    for (file, owner, member), fn, node in sorted(stores, key=lambda s: not clears[s[0]]):
        for chain in origins(file, fn, node.value, (), [], 0, set()):
            if len(paths) >= max_paths:
                limits.add("Reference path count limit reached")
                break
            if len(chain) == 1 and not clears[file, owner, member]:
                continue
            paths.append(dict(owner=owner, member=member, status="candidate",
                              path=chain+[location(file, node)], clear_sites=clears[file, owner, member]))
        if len(paths) >= max_paths:
            break
    return paths, sorted(limits)
