"""Exact allocator-visible workspaces from isolated ACLNN operator calls."""
from __future__ import annotations

import json
from math import prod

from .tensor_layout import dense_strides
from .workspace_model import FAMILY, VERSION, estimate, grad_add, modeled
from . import workspace_contracts as contracts


def key(op, phase, operands, attrs):
    return json.dumps([op, phase, operands, attrs], sort_keys=True, separators=(",", ":"))


def environment(config):
    from .hardware import architecture
    return dict(hardware=config.get("hardware"), arch=architecture(config), cann=config.get("cann"),
                torch_npu=config.get("torch_npu"), dispatch=config.get("dispatch"),
                cube_math_type=config.get("cube_math_type"))


def validate(config):
    data = config["aclnn_ops"]
    env = environment(config)
    if (not isinstance(data, dict) or set(data) != {"environment", "records"}
            or None in env.values() or env["dispatch"] != "aclnn"
            or data["environment"] != env or type(data["environment"]["cube_math_type"]) is not int):
        raise ValueError("ACLNN operator environment mismatch")
    if not isinstance(data["records"], dict) or not data["records"]:
        raise ValueError("Empty ACLNN operator profile")
    for signature, item in data["records"].items():
        try:
            op, phase, operands, attrs = json.loads(signature)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid ACLNN operator descriptor") from exc
        if (signature != key(op, phase, operands, attrs) or phase not in ("forward", "backward")
                or not isinstance(op, str) or not op or not isinstance(attrs, dict)
                or not isinstance(operands, list) or not operands or not isinstance(item, dict)
                or any(not isinstance(arg, list) or len(arg) != 4 or not isinstance(arg[0], list)
                       or not isinstance(arg[1], list) or len(arg[0]) != len(arg[1])
                       or any(type(d) is not int or d < 0 for d in arg[0] + arg[1])
                       or not isinstance(arg[2], str) or type(arg[3]) is not bool for arg in operands)
                or type(item.get("bytes")) is not int or item["bytes"] < 0
                or not isinstance(item.get("source"), str) or not item["source"].strip()):
            raise ValueError("Invalid ACLNN operator workspace")


def descriptor(ctx, node, phase):
    inputs = [ctx.tensors[n] for n in node.inputs]
    if any(t.storage_offset for t in inputs):
        return None
    args = [[t.shape, t.stride, t.dtype, t.requires_grad] for t in inputs]
    for name in node.params:
        shape = ctx.effective_param_shape(name)
        args.append([shape, dense_strides(shape), ctx.plan.compute_dtype,
                     bool(ctx.param_grad_targets((name,)))])
    attrs = dict(node.attrs)
    if node.op in ("conv1d", "conv2d"):
        for name, default in (("stride", 1), ("dilation", 1), ("groups", 1), ("padding", 0)):
            if attrs.get(name) == default:
                attrs.pop(name)
    return key(node.op, phase, args, attrs)


def apply_scratch(ctx, node, phase, start):
    """Only charge a known call at a fresh allocation in this invocation."""
    graph = ctx.g
    backend = graph.backend
    audit = backend.workspace_audit
    if not audit and node.op not in backend.profile_ops:
        return
    sig = descriptor(ctx, node, phase) if node.op in backend.profile_ops else None
    record = backend.operator_records.get(sig)
    events = [ev for ev in graph.events[start:] if ev.writes and ev.source == "in_graph"
              and not ev.op.startswith("bwd.acc.") and ev.op != node.id + ".softmax.cast_backward"]
    if backend.contracts:
        if record and node.op == "mul" and phase == "backward" and len(events) > 1:
            reductions = [ev for ev in events if ".sum_to_size." in ev.op]
            if len(reductions) == 1:
                events = reductions
        if not events and FAMILY.get(node.op) != "collective":
            audit.mark(node.op, phase, "alias_or_no_allocation")
            return
        if record and record["bytes"] == 0:
            if len(events) > 1:
                audit.mark(node.op, phase, "exact")
                return
        if not record and contracts.schedule(ctx, node, phase, start):
            if node.op == "softmax" and phase == "forward":
                x, y = ctx.tensors[node.inputs[0]], ctx.tensors[node.outputs[0]]
                if x.dtype != y.dtype:
                    graph.scratch(events[0].event_id, node.id + ".cast_input", ctx.nbytes(x.shape, y.dtype))
            return
    if audit and not record:
        kind = node.op
        if FAMILY.get(kind) == "collective":
            audit.mark(kind, phase, "explicit_buffers")
            return
        if not events:
            audit.mark(kind, phase, "alias_or_no_allocation")
            return
        size = modeled(ctx, node, phase)
        if (kind == "cross_entropy" and not node.attrs.get("vocab_parallel")
                and node.attrs.get("upcast_dtype", "fp32") == "fp32"):
            x = ctx.tensors[node.inputs[0]]
            rows, width = prod(x.shape[:-1]), x.shape[-1]
            done = 0
            for ev in events:
                for call in ("nll_loss", "log_softmax"):
                    if ev.op.endswith(call+"."+phase):
                        n = estimate(call, phase, rows, width)
                        if n is not None and rows % 128 == 0:
                            graph.scratch(ev.event_id, ev.op+".workspace", n)
                            done += 1
            if done == 2:
                audit.mark(kind, phase, "empirical")
                return
        if size is not None and len(events) > 1:
            # Do not sum sequential kernel workspaces or charge a composite twice.
            if kind == "rmsnorm" and phase == "forward":
                events = [ev for ev in events if ev.op.endswith(".rstd")]
            elif kind == "divide_sum" and phase == "forward":
                events = [ev for ev in events if ev.op.endswith(".sum")]
            elif kind == "subtract_max" and phase == "forward":
                events = [ev for ev in events if ev.op.endswith(".max")]
            elif kind == "sqrt_softplus" and phase == "forward":
                events = events[-1:]
            elif kind == "signed_sqrt" and phase == "backward":
                events = events[:1]
            elif size == 0:
                audit.mark(kind, phase, "empirical")
                return
        if size is not None and len(events) == 1:
            record = dict(bytes=size, source=VERSION)
    if not record or len(events) != 1:
        backend.missed_ops.add((node.op, phase))
        if audit:
            audit.mark(node.op, phase, "unknown")
        return
    if audit:
        audit.mark(node.op, phase, "empirical" if record["source"] == VERSION else "exact")
    event = events[0]
    if node.op == "softmax" and node.attrs.get("upcast_dtype", "fp32") == "fp32":
        x = ctx.tensors[node.inputs[0]]
        if x.dtype != "fp32" and phase == "forward":
            # The cast operand is live alongside the softmax output, separate from ACLNN scratch.
            graph.scratch(event.event_id, node.id + ".cast_input", ctx.nbytes(x.shape, "fp32"))
    name = f"{node.id}.{phase}.aclnn_workspace"
    graph.scratch(event.event_id, name, record["bytes"])
    backend.record(name, event.event_id, record["bytes"], 0, record["source"], descriptor=sig)


def tied_workspace(backend, old, fresh):
    """A transposed linear dW and dense embedding dW may require an Add workspace."""
    if not old.grad_layout or not fresh.grad_layout:
        return None
    args = []
    for block in (old, fresh):
        if len(block.shape) != 2:
            return None
        stride = (1, block.shape[0]) if block.grad_layout == "T" else dense_strides(block.shape)
        args.append([block.shape, stride, block.dtype, False])
    record = backend.operator_records.get(key("grad_add", "forward", args, {}))
    if backend.workspace_audit:
        size = grad_add(old.shape, old.dtype, old.grad_layout + fresh.grad_layout)
        if record:
            backend.workspace_audit.mark("grad_add", "backward", "exact")
        elif size is not None:
            backend.workspace_audit.mark("grad_add", "backward", "empirical")
            record = dict(bytes=size, source=VERSION)
    return record
