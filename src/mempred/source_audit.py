"""Bounded, read-only call traversal over indexed Python files. Never import the target."""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import PurePosixPath
from .references import trace_references
from .source_integrity import source_tree


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COPY_PRODUCERS = {"clone", "to", "float", "half", "bfloat16", "contiguous", "cat", "stack",
                   "div", "mul", "add", "sub", "true_divide", "type_as"}
_ENTRY_PHASE = {
    "main": "trainer", "train": "trainer", "train_step": "trainer", "training_step": "trainer",
    "forward": "pre_forward", "backward": "pre_backward", "foreach_reduce": "post_backward",
    "reduce_scatter": "post_backward", "post_backward_hook": "post_backward",
    "finalize_backward": "final_callback", "wait_for_post_backward": "final_callback",
    "root_post_backward_final_callback": "final_callback", "step": "before_optimizer",
    "zero_grad": "after_optimizer",
    "copy_model_grads_to_main_grads": "before_optimizer",
    "finish_grad_sync": "before_optimizer",
    "start_grad_sync": "post_backward",
}


def _body(nodes):
    todo = list(reversed(nodes))
    while todo:
        node = todo.pop()
        if isinstance(node, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            continue
        yield node
        todo.extend(reversed(list(ast.iter_child_nodes(node))))


class CallIndex:
    def __init__(self, files):
        self.trees = {}
        self.functions = defaultdict(list)
        self.imports = defaultdict(list)
        self.modules = {}
        self.parents = {}
        self._locals = {}
        self.line_counts = {}
        for name, data in files.items():
            if not name.endswith(".py"):
                continue
            tree = self.trees[name] = source_tree(data)
            self.line_counts[name] = len(data.splitlines())
            self.parents.update((child, node) for node in ast.walk(tree) for child in ast.iter_child_nodes(node))
            parts = PurePosixPath(name.replace("\\", "/")).with_suffix("").parts
            self.modules[name] = parts
            for node in tree.body:
                if isinstance(node, _FUNCTIONS):
                    self.functions[name, node.name].append(node)
                elif isinstance(node, ast.ClassDef):
                    for method in node.body:
                        if isinstance(method, _FUNCTIONS):
                            self.functions[name, node.name + "." + method.name].append(method)
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        self.imports[name, alias.asname or alias.name].append(
                            (node.level, node.module or "", alias.name))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        local = alias.asname or alias.name.split(".")[0]
                        self.imports[name, local].append((0, alias.name if alias.asname else local, ""))

    def resolve(self, file, call):
        """Only follow unique direct definitions, self methods and indexed imports."""
        target = ast.unparse(call.func)
        head, _, tail = target.partition(".")
        if not isinstance(call.func, (ast.Name, ast.Attribute)):
            return []
        if head in ("self", "cls") and tail:
            owner = call
            while owner is not None and not isinstance(owner, ast.ClassDef):
                owner = self.parents.get(owner)
            return [] if owner is None else [(file, fn) for fn in self.functions[file, owner.name + "." + tail]]
        # A parameter or local assignment can hide a module-level helper.
        owner = self.parents.get(call)
        while owner is not None and not isinstance(owner, _FUNCTIONS):
            owner = self.parents.get(owner)
        if owner is not None and head in self.local_names(owner):
            return []
        if owner is not None and not tail:
            nested = [fn for fn in owner.body if isinstance(fn, _FUNCTIONS) and fn.name == head]
            if nested:
                return [(file, fn) for fn in nested]
        matches = [(file, fn) for fn in self.functions[file, target]]
        for level, module, symbol in self.imports[file, head]:
            parts = tuple(filter(None, ".".join([module, symbol, tail]).split(".")))
            if len(parts) < 2:
                continue
            path, fn = parts[:-1], parts[-1]
            if level:
                path = self.modules[file][:-level] + path
            for name, mod in self.modules.items():
                candidate = mod[:-1] if mod[-1] == "__init__" else mod
                if (candidate == path if level else candidate[-len(path):] == path):
                    matches.extend((name, node) for node in self.functions[name, fn])
        return matches

    def local_names(self, fn):
        if fn not in self._locals:
            self._locals[fn] = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)
                                and isinstance(n.ctx, ast.Store)}
            self._locals[fn].update(n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg))
        return self._locals[fn]

    def guards(self, node):
        tests = []
        while node in self.parents:
            parent = self.parents[node]
            if isinstance(parent, _FUNCTIONS):
                break
            if isinstance(parent, ast.If):
                cond = ast.unparse(parent.test)
                tests.append(f"not ({cond})" if node in parent.orelse else cond)
            node = parent
        return list(reversed(tests))

    def discover(self, request, phases, gaps):
        """Return candidate roots. A hook's registration alone cannot prove execution."""
        found = defaultdict(list)
        trainer = request.get("trainer")
        entry = request.get("entry")
        if trainer in self.trees and not entry:
            found["trainer"].append((trainer, "<module>", list(_body(self.trees[trainer].body)), [], True))
        for (file, symbol), definitions in list(self.functions.items()):
            for fn in definitions:
                name = fn.name.strip("_")
                phase = name if name in phases else _ENTRY_PHASE.get(name)
                if file == trainer and symbol == entry:
                    phase = "trainer"
                elif phase == "trainer" and trainer and (file != trainer or entry):
                    continue
                if phase:
                    found[phase].append((file, f"{symbol}:{fn.lineno}", list(_body(fn.body)), [],
                                         file == trainer and symbol == entry))
        for file, tree in self.trees.items():
            for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
                method = ast.unparse(call.func).split(".")[-1]
                phase = {"register_forward_pre_hook": "pre_forward", "register_forward_hook": "post_forward",
                         "register_full_backward_pre_hook": "pre_backward", "register_hook": "post_backward",
                         "register_full_backward_hook": "post_backward", "queue_callback": "final_callback"}.get(method)
                if not phase:
                    continue
                key = "callback" if method == "queue_callback" else "hook"
                callback = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == key), None)
                site = f"{file}:{call.lineno}:{call.col_offset}"
                guards = self.guards(call)
                if callback is None:
                    gaps.append(dict(phase=phase, caller=site, call=method, reason="unknown_callback", guards=guards))
                    continue
                ref = ast.Call(func=callback, args=[], keywords=[])
                self.parents[ref] = call
                matches = self.resolve(file, ref)
                if len(matches) == 1:
                    name, fn = matches[0]
                    found[phase].append((name, f"{fn.name}:{fn.lineno} registered at {site}",
                                         list(_body(fn.body)), guards, True))
                else:
                    gaps.append(dict(phase=phase, caller=site, call=ast.unparse(callback),
                                     reason="ambiguous_callback" if matches else "unknown_callback", guards=guards))
        return found

    def trace(self, evidence, rules, implicit_ops, max_depth=6, max_functions=100, request=None):
        sites, edges, gaps, hints = {}, [], [], []
        observed = set()
        expanded = []
        discovered = self.discover(request, rules, gaps) if request is not None else {}
        coverage, lifetimes = {}, []
        for phase in dict.fromkeys((*rules, *discovered)):
            item = evidence.get(phase, {})
            queue = deque()
            roots, name_candidates = [], []
            if item.get("status") == "source_verified":
                file = item["file"]
                start, end = item["lines"]
                nodes = [n for n in ast.walk(self.trees[file]) if start <= getattr(n, "lineno", 0) <= end]
                # Expand the context for ownership analysis only. A broader read
                # must not silently expand the evidence binding for event rules.
                for fn in ast.walk(self.trees[file]):
                    if isinstance(fn, _FUNCTIONS) and fn.lineno <= end and fn.end_lineno >= start:
                        observed.add(fn)
                        if start > fn.lineno or end < fn.end_lineno:
                            expanded.append(dict(file=file, phase=phase, requested=[start, end],
                                                 function=fn.name, analyzed=[fn.lineno, fn.end_lineno]))
                queue.append((file, nodes, [], []))
                roots.append(f"{file}:{start}-{end}")
            for file, symbol, nodes, guards, anchored in discovered.get(phase, []):
                label = f"{file}:{symbol}"
                if label in roots or label in name_candidates:
                    continue
                if len(roots) + len(name_candidates) >= max_functions:
                    gaps.append(dict(phase=phase, caller=label, call=symbol, reason="root_limit", guards=guards))
                    break
                if anchored:
                    roots.append(label)
                else:
                    name_candidates.append(label)
                queue.append((file, nodes, [], guards))
            seen = set()
            visited = set()
            while queue:
                name, nodes, via, guards = queue.popleft()
                if via or request is not None:
                    for expr in implicit_ops(nodes):
                        hints.append({"phase": phase, "file": name, "expression": expr, "via": via})
                for node in nodes:
                    if isinstance(node, (ast.Call, ast.Assign, ast.AnnAssign, ast.Delete)):
                        observed.add(node)
                        owner = self.parents.get(node)
                        while owner is not None and not isinstance(owner, _FUNCTIONS):
                            owner = self.parents.get(owner)
                        if owner is not None:
                            observed.add(owner)
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) for t in node.targets):
                        action = "clear" if isinstance(node.value, ast.Constant) and node.value.value is None else "retain"
                    elif isinstance(node, ast.Delete):
                        action = "clear"
                    elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in (
                            "pop", "clear", "release", "free", "reshard", "resize_"):
                        action = "possible_release"
                    elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in (
                            "record_stream", "wait_event", "wait_stream", "queue_callback", "wait"):
                        action = "synchronization"
                    else:
                        continue
                    lifetimes.append(dict(phase=phase, file=name, line=node.lineno, action=action,
                                          expression=ast.unparse(node)[:300], guards=guards + self.guards(node)))
                for call in (n for n in nodes if isinstance(n, ast.Call)):
                    symbol = ast.unparse(call.func)
                    site = f"{name}:{call.lineno}:{call.col_offset}"
                    visited.add(site)
                    conditions = guards + self.guards(call)
                    if symbol.endswith(".copy_"):
                        arg = next(iter(call.args), None)
                        if arg is None:
                            arg = next((kw.value for kw in call.keywords if kw.arg == "src"), None)
                        if (isinstance(arg, ast.BinOp) or
                            isinstance(arg, ast.Call) and ast.unparse(arg.func).split(".")[-1] in _COPY_PRODUCERS):
                            sites.setdefault((phase, site), dict(phase=phase, site=site, file=name,
                                line=call.lineno, expression=ast.unparse(call), guards=conditions, via=via))
                        continue
                    matches = self.resolve(name, call)
                    location = {"phase": phase, "caller": site, "call": symbol, "guards": conditions}
                    if len(matches) != 1:
                        gaps.append(dict(location, reason="ambiguous" if matches else "external_or_dynamic"))
                        continue
                    target, fn = matches[0]
                    dest = f"{target}:{fn.lineno}:{fn.name}"
                    if fn in seen:
                        edges.append(dict(location, callee=dest, repeated=True))
                        continue
                    if len(via) >= max_depth or len(seen) >= max_functions:
                        gaps.append(dict(location, reason="limit"))
                        continue
                    seen.add(fn)
                    edges.append(dict(location, callee=dest))
                    queue.append((target, list(_body(fn.body)), via + [dest], conditions))
            coverage[phase] = dict(roots=roots, name_candidates=name_candidates,
                                   followed_functions=len(seen), call_sites=len(visited),
                                   status="scanned" if roots else "candidate_only" if name_candidates
                                   else "no_entry" if self.trees else "no_python")

        pending = []
        # The trainer is an observation point, not an executable lifecycle phase.
        # Retain its path, but do not ask for a second allocation for the same site.
        resolved = defaultdict(list)
        for phase in sorted(coverage, key=lambda p: p == "trainer"):
            events = rules.get(phase, [])
            candidates = {key: v for (p, key), v in sites.items() if p == phase}
            modeled = {e["site"] for e in events if e["action"] == "copy_temp"}
            excluded = evidence.get(phase, {}).get("excluded_temporaries", {})
            if not isinstance(excluded, dict) or any(not isinstance(v, str) or not v.strip()
                                                    for v in excluded.values()):
                raise ValueError(f"{phase}: excluded_temporaries needs a reason per site")
            missing = modeled - candidates.keys()
            if missing and evidence.get(phase, {}).get("status") == "assumed":
                pending.extend(f"{phase} {site}: assumed copy_temp has no traced origin" for site in sorted(missing))
            elif missing:
                raise ValueError(f"{phase}: conflicting or stale copy_temp site")
            if modeled & excluded.keys() or excluded.keys() - candidates.keys():
                raise ValueError(f"{phase}: conflicting or stale copy_temp site")
            for site, finding in candidates.items():
                if site in modeled:
                    finding["status"] = "modeled"
                elif site in excluded:
                    finding.update(status="excluded", reason=excluded[site])
                elif phase == "trainer" and resolved[site]:
                    finding.update(status="see_phase", phases=resolved[site])
                else:
                    finding["status"] = "unresolved"
                    pending.append(f"{phase} {site}: {finding['expression']} needs copy_temp or a reviewed exclusion")
                if phase in rules and finding["status"] in ("modeled", "excluded"):
                    resolved[site].append(phase)
        paths, limits = trace_references(self, observed)
        pending.extend(limits)
        return {"calls": edges, "unresolved_calls": gaps, "callee_hints": hints,
                "reference_paths": paths, "source_coverage": {"read_lines": self.line_counts,
                    "expanded_ranges": expanded, "reference_limits": limits},
                "indexed_python": sorted(self.trees), "coverage": coverage, "lifetime_sites": lifetimes,
                "max_depth": max_depth, "max_functions_per_phase": max_functions,
                "copy_temporaries": list(sites.values()), "pending": pending}
