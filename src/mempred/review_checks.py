"""Cross-check the proposed execution against the indexed implementation."""
import ast
from collections import defaultdict
from dataclasses import replace

from .framework_spec import _file
from .source_integrity import active_tree, read_complete


def _calls(body):
    """Python evaluates nested arguments before applying the enclosing call."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield from _calls(ast.iter_child_nodes(node))
        if isinstance(node, ast.Call):
            yield node


def _first_uses(graph):
    owners = defaultdict(set)
    first = {}
    embeddings = set()
    for index, node in enumerate(n for block in graph.blocks for n in block.ops):
        for name in node.params:
            parts = name.split(".")[:-1]
            for i, leaf in enumerate(parts):
                if leaf.isdecimal():
                    continue
                prefix = ".".join(parts[:i+1])
                owners[leaf].add(prefix)
                first.setdefault(prefix, index)
            if node.op == "embedding" and parts:
                embeddings.add(parts[-1])
    # Only a unique module path can be matched by a short attribute name.
    positions = {leaf: first[next(iter(paths))] for leaf, paths in owners.items() if len(paths) == 1}
    paths = {k: next(iter(owners[k])) for k in positions}
    return positions, embeddings, paths


def _order_findings(tree, name, graph):
    positions, embeddings, paths = _first_uses(graph)
    local_classes = {c.name for c in tree.body if isinstance(c, ast.ClassDef)}
    constructors = defaultdict(set)
    for owner in tree.body:
        if not isinstance(owner, ast.ClassDef):
            continue
        for init in owner.body:
            if not isinstance(init, ast.FunctionDef) or init.name != "__init__":
                continue
            for stmt in ast.walk(init):
                if not isinstance(stmt, ast.Assign):
                    continue
                for target in stmt.targets:
                    if isinstance(target, ast.Attribute) and ast.unparse(target.value) == "self":
                        direct_call = stmt in init.body and isinstance(stmt.value, ast.Call)
                        constructors[target.attr].add(ast.unparse(stmt.value.func) if direct_call else None)
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        functions = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        if "forward" not in functions:
            continue
        sequence = {}
        for call in _calls(functions["forward"].body):
            target = ast.unparse(call.func)
            if target == "self.get_input_embeddings()" and len(embeddings) == 1:
                targets = list(embeddings)
            elif target.startswith("self.") and target.count(".") == 1:
                method = target[5:]
                if method in functions and method != "forward":
                    targets = [c.func.attr for c in _calls(functions[method].body)
                               if isinstance(c.func, ast.Attribute) and ast.unparse(c.func.value) == "self"]
                else:
                    targets = [method]
            else:
                continue
            for leaf in targets:
                if leaf in positions:
                    sequence.setdefault(leaf, call.lineno)
        # A child can be invoked separately before its enclosing module.
        order = [k for k in sequence if not any(paths[q].startswith(paths[k] + ".")
                 for q in sequence.keys() | (embeddings & positions.keys()))]
        # Two children constructed directly on the same instance must share a parent path.
        # A short leaf from an unrelated class is not an execution-order constraint.
        direct = {t.attr for stmt in getattr(functions.get("__init__"), "body", ())
                  if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                  for t in stmt.targets if isinstance(t, ast.Attribute) and ast.unparse(t.value) == "self"}
        for left, right in zip(order, order[1:]):
            if (left in direct and right in direct
                    and paths[left].rpartition(".")[0] != paths[right].rpartition(".")[0]):
                continue
            parent = paths[left].rpartition(".")[0]
            if parent and parent == paths[right].rpartition(".")[0]:
                types = constructors[parent.split(".")[-1]]
                if len(types) == 1 and types <= local_classes and cls.name not in types:
                    continue
            if positions[left] > positions[right]:
                yield (f"order/{cls.name}/{left}/{right}",
                       f"{name}:{sequence[left]} calls {left} before {right} at line {sequence[right]}, "
                       "but the graph reverses first use. Check active guards and prefetch timing.")


def _guard_lines(tree, line):
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.lineno != line:
            continue
        calls = [c for c in _calls(fn.body) if isinstance(c.func, ast.Attribute)
                 and c.func.attr == "set_modules_to_backward_prefetch"]
        for node in ast.walk(fn):
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
                continue
            test = node.test
            if (len(test.ops) == 1 and isinstance(test.ops[0], ast.Gt)
                    and ast.unparse(test.left).endswith(".num_to_backward_prefetch")
                    and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == 0
                    and calls and set(calls) <= set(_calls(node.body))):
                yield node.lineno


def source_conflicts(graph, plan, facts, root):
    def tree(name):
        return active_tree(read_complete(_file(root, name), facts["files"][name]))

    from .decoder_source import selection_conflicts
    findings = selection_conflicts(graph, facts, root)
    if any(n.op == "dropout" for b in graph.blocks for n in b.ops):
        from .source_attention import attention_contract
        contract = attention_contract(graph, plan, facts, root, dict(assumptions=[], warnings=[]))
        if contract and contract.get("overrides"):
            findings["attention_dropout"] = (
                f"{contract['file']}:{contract['line']} reads a configured probability. "
                "Keep the indexed setting or the unresolved active/dropout-free alternatives. "
                "An absent flag cannot establish zero.")
    hashes = {n.partition("=")[2] for n in graph.manifest.notes if n.startswith("source_sha256=")}
    for name, digest in facts["files"].items():
        if digest in hashes and name.endswith(".py"):
            findings.update(_order_findings(tree(name), name, graph))
    lifecycle = facts["derived"].get("execution:lifecycle", {}).get("value", {})
    if (plan.bwd_prefetch == 0 and plan.fsdp_size > 1 and lifecycle.get("patterns")
            and facts["derived"].get("config:bwd_prefetch", {}).get("value") == 0
            and replace(plan, bwd_prefetch=None).effective_bwd_prefetch):
        for entry in lifecycle.get("evidence", []):
            if entry["function"] == "set_modules_to_prefetch":
                for line in _guard_lines(tree(entry["file"]), entry["line"]):
                    findings["implicit_prefetch"] = (
                        f"{entry['file']}:{line} does not install a backward list at zero. "
                        "Use null for implicit prefetch. Zero disables it and needs a separate active override.")
    return findings
