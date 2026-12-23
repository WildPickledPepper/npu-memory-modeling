"""Apply checked local edits to an unbound symbolic graph, without executing agent code."""
from copy import deepcopy
import re

from .framework_spec import _digest
from .ir import ModelGraphSpec, _expand_repeated_blocks
from .schema import format_index_template


def _unique(names, label):
    seen = set()
    for name in names:
        if not name or name in seen:
            raise ValueError(f"Missing or duplicate {label}: {name}")
        seen.add(name)
    return seen


def check_flow(graph):
    """Check forward dependencies. Captured tensors may be shared across blocks."""
    available = _unique((t.name for t in graph.inputs), "input")
    _unique((b.name for b in graph.blocks), "block")
    _unique((n.id for b in graph.blocks for n in b.ops), "operation")
    params = _unique((p.name for p in graph.manifest.parameters), "parameter")
    buffers = _unique((b.name for b in graph.manifest.buffers), "buffer")
    defined = set(available)
    for block in graph.blocks:
        if not set(block.inputs) <= available:
            raise ValueError(f"{block.name}: unavailable block input {sorted(set(block.inputs)-available)}")
        local = set(block.inputs)
        for node in block.ops:
            missing = set(node.inputs) - available
            if missing:
                raise ValueError(f"{node.id}: input used before production or after release: {sorted(missing)}")
            if set(node.params) - params or set(node.buffers) - buffers:
                raise ValueError(f"{node.id}: unknown parameter or buffer")
            if node.op == "custom_op":
                outputs = _unique((o["name"] for o in node.attrs.get("outputs", [])), "custom tensor")
                if (not outputs or not node.outputs or set(node.outputs) - outputs
                        or set(node.attrs.get("save_inputs", [])) - set(node.inputs)
                        or set(node.attrs.get("save_outputs", [])) - set(outputs)):
                    raise ValueError(f"{node.id}: inconsistent custom output or saved tensor")
                _unique(node.outputs, "custom output")
                for hidden in outputs - set(node.outputs):
                    if hidden in defined:
                        raise ValueError(f"{node.id}: duplicate internal tensor {hidden}")
                    defined.add(hidden)
            for name in node.outputs:
                if not name or name in defined:
                    raise ValueError(f"{node.id}: duplicate output {name}")
                defined.add(name)
                local.add(name)
                available.add(name)
            for name in node.release_inputs_after_forward:
                if name not in node.inputs:
                    raise ValueError(f"{node.id}: release expects an input: {name}")
                available.discard(name)
                local.discard(name)
        if set(block.outputs) - local:
            raise ValueError(f"{block.name}: unknown or released block output")


def _target(blocks, name):
    matches = [i for i, block in enumerate(blocks) if block["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one block {name}")
    return matches[0]


def _edit_nodes(blocks, edit):
    pattern = edit["op_id"]
    if pattern.count("{i}") > 1:
        raise ValueError("Use a single {i} for a repeated operation")
    matcher = re.compile(re.escape(pattern).replace(r"\{i\}", r"([0-9]+)"))
    hits = 0
    for block in blocks:
        updated = []
        for node in block["ops"]:
            match = matcher.fullmatch(node["id"])
            if match is None:
                updated.append(node)
                continue
            if node["op"] != edit["expect_op"]:
                raise ValueError(f"{node['id']}: operation differs from expect_op")
            values = deepcopy(edit.get("replace", edit.get("attrs")))
            if match.groups():
                values = format_index_template(values, "i", int(match[1]))
            if "attrs" in edit:
                if not isinstance(values, dict) or not values:
                    raise ValueError("Expected nonempty attrs")
                values = [dict(node, attrs={**node.get("attrs", {}), **values})]
            if not isinstance(values, list) or not values:
                raise ValueError("Expected replacement operations")
            updated.extend(values)
            hits += 1
        block["ops"] = updated
    count = edit.get("count", 1)
    if type(count) is not int or count < 1 or hits != count:
        raise ValueError(f"{pattern}: expected {count} matches, found {hits}")


def patch_graph(raw, patch):
    if "agent_review" in raw:
        raise ValueError("Edit the unbound draft and review again")
    if (not isinstance(patch, dict) or set(patch) != {"graph_sha256", "edits"}
            or patch["graph_sha256"] != _digest(raw)):
        raise ValueError("Patch requires the exact draft graph_sha256 and edits")
    if not isinstance(patch["edits"], list) or not patch["edits"]:
        raise ValueError("Expected a nonempty edits list")
    result = deepcopy(raw)
    blocks = result["blocks"] = _expand_repeated_blocks(result["blocks"])
    for edit in patch["edits"]:
        if not isinstance(edit, dict):
            raise ValueError("Expected a graph edit object")
        keys = set(edit)
        if keys in ({"move_block", "before"}, {"insert_block", "before"}):
            block = (blocks.pop(_target(blocks, edit["move_block"])) if "move_block" in edit
                     else deepcopy(edit["insert_block"]))
            blocks.insert(_target(blocks, edit["before"]), block)
        elif keys == {"block", "inputs"}:
            if not isinstance(edit["inputs"], list) or not all(isinstance(n, str) for n in edit["inputs"]):
                raise ValueError("Expected block input names")
            blocks[_target(blocks, edit["block"])]["inputs"] = list(edit["inputs"])
        elif keys in ({"add_parameters"}, {"add_buffers"}):
            key = next(iter(edit))
            result["manifest"].setdefault(key[4:], []).extend(deepcopy(edit[key]))
        elif keys - {"count"} in ({"op_id", "expect_op", "attrs"}, {"op_id", "expect_op", "replace"}):
            _edit_nodes(blocks, edit)
        else:
            raise ValueError(f"Unsupported graph edit: {sorted(keys)}")
    check_flow(ModelGraphSpec.from_dict(result))
    return result
