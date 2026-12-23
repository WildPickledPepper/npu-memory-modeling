"""Bounded storage for loops that reuse fixed-size slots with a possible tail."""
import ast
from dataclasses import dataclass, replace
import json

from .framework_spec import _file
from .optimizer import UnmodeledConfiguration
from .source_integrity import read_complete, source_tree


@dataclass(frozen=True)
class TileSchedule:
    extent: int
    width: int
    buffers: int

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.extent, self.width, self.buffers)):
            raise ValueError("Expected positive tile dimensions and slot count")
        if self.buffers > 1024:
            raise ValueError("Review unusually large slot count")

    @property
    def count(self):
        return (self.extent + self.width - 1) // self.width

    @property
    def tail(self):
        return self.extent % self.width

    def slot(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        return i % self.buffers

    def allocate(self, ctx, name, module, rows, dtype, inputs, *, replace_tail=True, retain_old=False):
        # Full iterations reuse storage after the previous consumer's wait.
        shape = (rows, self.width)
        slots = list(ctx.g.emit(name + ".slots", module=module, inputs=inputs,
                           outputs=[(f"{name}.slot.{i}", "loss_buf", ctx.nbytes(shape, dtype), shape, dtype)
                                    for i in range(self.buffers)],
                           note=f"{self.count} tiles, reuse after {self.buffers} iterations"))
        if self.tail and replace_tail:
            index = self.slot(self.count - 1)
            old = slots[index]
            shape = (rows, self.tail)
            slots[index] = ctx.g.temp(name + ".tail", ctx.nbytes(shape, dtype), module=module, inputs=slots,
                                      shape=shape, dtype=dtype, category="loss_buf")
            if retain_old:
                slots.append(old)
        return slots


def inspect_rotation(fn, constants):
    """Match a preallocated comprehension and a modulo-indexed out= call."""
    for stmt in fn.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.ListComp)):
            continue
        comp = stmt.value
        if len(comp.generators) != 1 or comp.generators[0].ifs or not isinstance(comp.elt, ast.Call):
            continue
        loop = comp.generators[0].iter
        if (not isinstance(loop, ast.Call) or ast.unparse(loop.func) != "range" or len(loop.args) != 1
                or ast.unparse(comp.elt.func) != "torch.empty" or len(comp.elt.args) != 2):
            continue
        counter = ast.unparse(loop.args[0])
        count = constants.get(counter, getattr(loop.args[0], "value", None))
        if type(count) is not int or count <= 0:
            continue
        name = stmt.targets[0].id
        for block in fn.body:
            if not isinstance(block, ast.For):
                continue
            for kw in (n for n in ast.walk(block) if isinstance(n, ast.keyword) and n.arg == "out"):
                ref = kw.value
                if (isinstance(ref, ast.Subscript) and ast.unparse(ref.value) == name
                        and isinstance(ref.slice, ast.BinOp) and isinstance(ref.slice.op, ast.Mod)
                        and ast.unparse(ref.slice.right) == counter):
                    return dict(buffers=count, shape=[ast.unparse(a) for a in comp.elt.args],
                                slots=name, counter=counter, line=stmt.lineno, write_line=kw.lineno)


def _tile_generators(tree):
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or len(fn.args.args) != 2:
            continue
        extent, width = (arg.arg for arg in fn.args.args)
        for expr in ast.walk(fn):
            if not isinstance(expr, ast.ListComp) or len(expr.generators) != 1:
                continue
            gen = expr.generators[0]
            start = ast.unparse(gen.target)
            if (not gen.ifs and ast.unparse(gen.iter) == f"range(0, {extent}, {width})"
                    and ast.unparse(expr.elt) == f"({start}, min({start} + {width}, {extent}))"):
                yield fn.name


def _rotation_phase(fn, schedule, generators, backward):
    """Bind the vocabulary extent, tile dimension and slot owner in each scope."""
    assignments = {s.targets[0].id: s.value for s in fn.body if isinstance(s, ast.Assign)
                   and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)}
    slots = schedule["slots"]
    counter = schedule["counter"]
    rows, width = schedule["shape"]
    storage = assignments.get(slots)
    if not isinstance(storage, ast.ListComp) or not isinstance(storage.elt, ast.Call):
        return False
    if (len(storage.generators) != 1 or ast.unparse(storage.generators[0].iter) != f"range({counter})"
            or ast.unparse(storage.elt.func) != "torch.empty"
            or [ast.unparse(arg) for arg in storage.elt.args] != [rows, width]):
        return False
    dtype = next((kw.value for kw in storage.elt.keywords if kw.arg == "dtype"), None)
    if not isinstance(dtype, ast.Attribute) or dtype.attr != "dtype":
        return False
    hidden = ast.unparse(dtype.value)
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    ranges = [v for v in assignments.values() if isinstance(v, ast.Call) and ast.unparse(v.func) in generators
              and len(v.args) == 2 and ast.unparse(v.args[1]) == width]
    if len(ranges) != 1:
        return False
    extent = assignments.get(ast.unparse(ranges[0].args[0]))
    if not isinstance(extent, ast.Subscript) or not ast.unparse(extent).endswith(".shape[0]"):
        return False
    weight = ast.unparse(extent.value.value)
    if not backward and not any(ast.unparse(c.func).endswith(".save_for_backward") and len(c.args) == 5
                                and [ast.unparse(a) for a in c.args[:2]] == [hidden, weight] for c in calls):
        return False
    if backward:
        if not any(ast.unparse(c.func) == "torch.zeros" and c.args and ast.unparse(c.args[0]) == rows
                   and any(k.arg == "dtype" and ast.unparse(k.value) == "torch.float32" for k in c.keywords)
                   for c in calls):
            return False
        if len(fn.args.args) < 2:
            return False
        upstream = fn.args.args[1].arg
        if not any(isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult)
                   and ast.unparse(v.left) == name and ast.unparse(v.right) == upstream
                   for name, v in assignments.items()):
            return False
    for loop in (n for n in fn.body if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple)):
        index = ast.unparse(loop.target.elts[0])
        step = index + " + 1" if backward else index
        target = f"{slots}[({step}) % {counter}]" if backward else f"{slots}[{step} % {counter}]"
        writes_tail = any(isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == target
                          and isinstance(s.value, ast.BinOp) and isinstance(s.value.op, ast.MatMult)
                          and ast.unparse(s.value.left) == hidden for s in ast.walk(loop))
        if writes_tail and any(isinstance(c, ast.Call) and ast.unparse(c.func).endswith(".wait_event")
                               and len(c.args) == 1 and isinstance(c.args[0], ast.Subscript)
                               and ast.unparse(c.args[0].slice) == f"{step} - {counter}" for c in ast.walk(loop)):
            return True
    return False


def vocab_contract(tree):
    generators = set(_tile_generators(tree))
    if not generators:
        return None
    constants = {s.targets[0].id: s.value.value for s in tree.body
                 if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                 and isinstance(s.value, ast.Constant)}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        methods = {s.name: s for s in cls.body if isinstance(s, ast.FunctionDef)}
        if not {"forward", "backward"} <= methods.keys():
            continue
        fwd = inspect_rotation(methods["forward"], constants)
        if not fwd:
            continue
        if (_rotation_phase(methods["forward"], fwd, generators, False)
                and _rotation_phase(methods["backward"], fwd, generators, True)):
            return dict(axis="vocab", buffers=fwd["buffers"], forward_line=fwd["line"],
                        backward_line=methods["backward"].lineno)
    return None


def _loss_config(facts, root):
    if not facts:
        return {}
    config = facts["request"].get("config")
    if config not in facts["files"]:
        return {}
    return json.loads(read_complete(_file(root, config), facts["files"][config]))


def has_source_loss(facts, root):
    """Keep the source path reachable even if its implementation still needs evidence."""
    return _loss_config(facts, root).get("enable_chunk_loss") is True


def source_loss(facts, root):
    """Only infer a tiled implementation from bound trainer inputs and kernel code."""
    cfg = _loss_config(facts, root)
    if cfg.get("enable_chunk_loss") is not True:
        return None
    files = facts["files"]

    def read(name):
        return read_complete(_file(root, name), files[name])

    plan = cfg.get("chunkloss_plan")
    yaml_path = cfg.get("trainer_yaml_path")
    if yaml_path in files:
        try:
            import yaml
        except ImportError:
            raise UnmodeledConfiguration("Install PyYAML to inspect the indexed training plan") from None
        try:
            document = yaml.safe_load(read(yaml_path))
        except yaml.YAMLError as exc:
            raise UnmodeledConfiguration("Cannot resolve the indexed YAML training plan") from exc
        features = document.get("features", {}) if isinstance(document, dict) else {}
        if not isinstance(features, dict):
            raise ValueError("Expected a features mapping in the trainer YAML")
        if features.get("enable_chunk_loss") is False:
            raise ValueError("Training YAML contradicts the chunk loss setting")
        selected = features.get("chunkloss_plan")
        if selected and plan and selected != plan:
            raise ValueError("Conflicting chunk loss plans")
        plan = selected or plan
    if not plan or plan.get("impl_type") != "cce":
        return None
    kernels = []
    for name in files:
        if not name.endswith(".py"):
            continue
        content = read(name)
        if b"save_for_backward" in content and b"wait_event" in content:
            found = vocab_contract(source_tree(content))
            if found:
                kernels.append((name, found))
    if len(kernels) != 1 or not facts["derived"].get("backend:torch_npu"):
        raise UnmodeledConfiguration("Index the active NPU chunked loss kernel and device profile")
    kernel, contract = kernels[0]
    width = plan.get("vocab_tile_size")
    store = plan.get("store_logits", False)
    if type(width) is not int or width < 1 or type(store) is not bool:
        raise UnmodeledConfiguration("Verify vocabulary tile size and logits storage")
    if plan.get("chunk_size") not in (0, None):
        raise UnmodeledConfiguration("Nested token and vocabulary tiling requires an explicit schedule")
    return dict(contract, tile_vocab=width, store_logits=store, file=kernel, sha256=files[kernel])


def apply_source_loss(graph, contract):
    from .configuration import _tile_loss
    if not contract:
        return graph
    if not graph.blocks or not graph.blocks[-1].ops:
        raise UnmodeledConfiguration("Missing training loss for the indexed vocabulary schedule")
    if graph.blocks[-1].ops[-1].op == "chunked_cross_entropy":
        prior = graph.blocks[-1].ops[-1].attrs.get("tile_schedule")
        if prior != contract:
            raise UnmodeledConfiguration("Explicit chunked loss conflicts with the indexed schedule")
        return graph
    merged = _tile_loss(graph, contract["tile_vocab"])
    loss = merged.blocks[-1]
    ce = replace(loss.ops[0], attrs={"tile_schedule": contract, "dual_dw_buffer": True})
    return replace(merged, blocks=merged.blocks[:-1] + (replace(loss, ops=(ce,)),))
