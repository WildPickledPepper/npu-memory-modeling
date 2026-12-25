"""PyTorch ATen / derivatives.yaml operator primitive library (pure forward & reverse-mode AD)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .backend import MATRIX_OPS
from .config import TrainingPlan
from .graph import MemoryGraph
from .ir import OpNode
from .optimizer import UnmodeledConfiguration
from .operator_workspace import apply_scratch, descriptor, tied_workspace
from .workspace_model import VERSION, modeled
from . import workspace_contracts as contracts
from .schema import ModelManifest, ParameterSpec, dtype_width, normalize_dtype
from .static_model import effective_shape_after_tp_ep, lora_adapters_for_param
from .tensor_layout import contiguous, dense_strides, preserved_strides, reshape_strides
from .tiled import TileSchedule


@dataclass
class TensorState:
    block_id: Optional[int]
    shape: Tuple[int, ...]
    dtype: str
    requires_grad: bool = True
    strides: Optional[Tuple[int, ...]] = None
    storage_offset: int = 0

    @property
    def stride(self):
        return self.strides if self.strides is not None else dense_strides(self.shape)

    def alias(self, shape, strides, offset=0):
        return TensorState(self.block_id, shape, self.dtype, self.requires_grad,
                           strides, self.storage_offset + offset)


@dataclass
class OpSavedState:
    node: OpNode
    saved_ids: List[int] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


class GraphExecContext:
    """Execution state for one forward/backward pass over a `ModelGraphSpec`."""

    def __init__(
        self,
        graph: MemoryGraph,
        manifest: ModelManifest,
        plan: TrainingPlan,
        *,
        param_blocks: Optional[Dict[str, int]] = None,
        buffer_blocks: Optional[Dict[str, int]] = None,
        ep_runtime: Any = None,
    ) -> None:
        self.g = graph
        self.manifest = manifest
        self.decoder_source = any(note.startswith("decoder_forward_sites=") for note in manifest.notes)
        self.plan = plan
        self.param_map: Dict[str, ParameterSpec] = manifest.param_map()
        self.param_blocks: Dict[str, int] = dict(param_blocks or {})
        self.buffer_blocks: Dict[str, int] = dict(buffer_blocks or {})
        self.unit_weight_ids: Dict[str, List[int]] = {}
        self.ep_runtime = ep_runtime
        self.tensors: Dict[str, TensorState] = {}
        self.grads: Dict[str, Optional[int]] = {}
        self.saved_storage = set()
        self.unit_full_grads: Dict[str, Dict[str, int]] = {}  # wrap_unit -> {owner_param_name: block_id}

    def clone_for_recompute(self, restored_inputs: Dict[str, TensorState]) -> "GraphExecContext":
        sub = GraphExecContext(
            self.g,
            self.manifest,
            self.plan,
            param_blocks=self.param_blocks,
            buffer_blocks=self.buffer_blocks,
            ep_runtime=self.ep_runtime,  # Replay expert dispatch and combine at checkpoint boundaries.
        )
        sub.unit_weight_ids = self.unit_weight_ids
        sub.tensors = dict(self.tensors)
        sub.tensors.update(restored_inputs)
        sub.grads = self.grads
        sub.unit_full_grads = self.unit_full_grads
        return sub

    @staticmethod
    def numel(shape: Sequence[int]) -> int:
        n = 1
        for d in shape:
            n *= int(d)
        return n

    @classmethod
    def nbytes(cls, shape: Sequence[int], dtype: str) -> int:
        return cls.numel(shape) * dtype_width(dtype)

    def resolve_dtype(self, dtype: str) -> str:
        raw = str(dtype).strip().lower()
        if raw == "compute":
            return self.plan.compute_dtype
        return normalize_dtype(raw)

    def active_weight_inputs(self, param_names: Sequence[str]) -> List[int]:
        ids: List[int] = []
        for pname in param_names:
            owner = self.manifest.resolve_owner_param(pname)
            if owner.name in self.param_blocks:
                ids.append(self.param_blocks[owner.name])
            elif owner.module_group in self.unit_weight_ids:
                ids.extend(self.unit_weight_ids[owner.module_group])
        return list(dict.fromkeys(ids))

    def active_buffer_inputs(self, buf_names: Sequence[str]) -> List[int]:
        return [self.buffer_blocks[b] for b in buf_names if b in self.buffer_blocks]

    def effective_param_shape(self, pname: str) -> Tuple[int, ...]:
        owner = self.manifest.resolve_owner_param(pname)
        eff_shape, _ = effective_shape_after_tp_ep(owner, self.plan)
        return eff_shape

    def _is_param_trainable(self, owner: ParameterSpec) -> bool:
        if self.plan.inference_only or owner.host_only or not owner.trainable:
            return False
        if self.plan.trainable_scope == "head_only":
            return owner.role in self.plan.head_roles
        if self.plan.trainable_scope == "lora":
            return False
        return True

    def param_grad_targets(self, param_names: Sequence[str]) -> List[Tuple[str, str, Tuple[int, ...], int]]:
        """Return [(owner_param_name, wrap_unit, shape, full_grad_bytes)] for trainable weights/LoRA adapters."""
        c_bytes = dtype_width(self.plan.compute_dtype)
        targets: List[Tuple[str, str, Tuple[int, ...], int]] = []
        if self.plan.inference_only:
            return targets
        for pname in param_names:
            owner = self.manifest.resolve_owner_param(pname)
            if owner.host_only or not owner.trainable:
                continue
            if self.plan.trainable_scope == "lora":
                adapters = lora_adapters_for_param(owner, self.plan)
                for ap in adapters:
                    ashape, _ = effective_shape_after_tp_ep(ap, self.plan)
                    nbytes = self.numel(ashape) * c_bytes
                    if nbytes > 0:
                        targets.append((ap.name, ap.module_group, ashape, nbytes))
            elif self._is_param_trainable(owner):
                eff_shape, _ = effective_shape_after_tp_ep(owner, self.plan)
                nbytes = self.numel(eff_shape) * c_bytes
                if nbytes > 0:
                    targets.append((owner.name, owner.module_group, eff_shape, nbytes))
        return targets

    def record_param_grad(self, unit_name: str, owner_name: str, grad_bid: int, module: str) -> None:
        unit_map = self.unit_full_grads.setdefault(unit_name, {})
        if owner_name in unit_map:
            prev_bid = unit_map[owner_name]
            if prev_bid == grad_bid:
                return
            old, fresh = self.g.blocks[prev_bid], self.g.blocks[grad_bid]
            if (old.nbytes, old.dtype, old.shape) != (fresh.nbytes, fresh.dtype, fresh.shape):
                raise ValueError(f"Incompatible shared gradients for {owner_name}")
            op = f"grad.accumulate_tied.{owner_name}"
            backend = self.g.backend
            inplace = backend.config.get("tied_grad_add") == "inplace"
            scratch = None if inplace else tied_workspace(backend, old, fresh)
            if "tied_grad_add" not in backend.config:
                backend.assumptions[f"{op}: assume out-of-place addition"] = None
                if scratch is None:
                    backend.assumptions[f"{op}: add kernel scratch unknown"] = None
            if not inplace and (backend.operator_records or backend.workspace_audit) and scratch is None:
                backend.missed_ops.add(("grad_add", "backward"))
            extra = scratch["bytes"] if scratch else 0
            backend.record(op, len(self.g.events), 0 if inplace else old.nbytes + extra,
                           old.nbytes if inplace else 0, "inplace" if inplace else "out_of_place")
            if inplace:
                self.g.emit(op, module=module, inputs=[prev_bid, grad_bid], free_ids=[grad_bid])
            else:
                unit_map[owner_name] = self.g.temp(
                    op, old.nbytes, module=module, inputs=[prev_bid, grad_bid], free_ids=[prev_bid, grad_bid],
                    category="full_grad", dtype=old.dtype, shape=old.shape, pinned=True,
                    note="Shared gradient sum owns new storage until the last consumer")
                if scratch:
                    eid = len(self.g.events) - 1
                    self.g.scratch(eid, op + ".workspace", extra)
                    backend.record(op + ".workspace", eid, extra, 0, scratch["source"])
        else:
            unit_map[owner_name] = grad_bid

    def accumulate_tensor_grad(self, tensor_name: str, new_grad_id: Optional[int], module: str) -> None:
        if new_grad_id is None:
            return
        tstate = self.tensors.get(tensor_name)
        if tstate is not None and not tstate.requires_grad:
            return
        prev = self.grads.get(tensor_name)
        if prev is None:
            self.grads[tensor_name] = new_grad_id
            return
        blk = self.g.blocks[new_grad_id]
        shape = tstate.shape if tstate is not None else blk.shape
        summed = self.g.temp(
            f"bwd.acc.{tensor_name}",
            self.nbytes(shape, blk.dtype),
            module=module,
            inputs=[prev, new_grad_id],
            category="activation",
            shape=shape,
            dtype=blk.dtype,
        )
        self.grads[tensor_name] = summed


def _broadcast_matmul_shape(sa: Tuple[int, ...], sb: Tuple[int, ...], ta: bool, tb: bool) -> Tuple[int, ...]:
    if min(len(sa), len(sb)) < 2:
        raise ValueError(f"Matmul needs two matrices, got {sa}, {sb}")
    a_m, a_k = (sa[-1], sa[-2]) if ta else (sa[-2], sa[-1])
    b_k, b_n = (sb[-1], sb[-2]) if tb else (sb[-2], sb[-1])
    if a_k != b_k:
        raise ValueError(f"Matmul inner dim mismatch: {sa} (ta={ta}) vs {sb} (tb={tb})")
    ba, bb = sa[:-2], sb[:-2]
    mlen = max(len(ba), len(bb))
    ba_pad = (1,) * (mlen - len(ba)) + ba
    bb_pad = (1,) * (mlen - len(bb)) + bb
    if any(x != y and x != 1 and y != 1 for x, y in zip(ba_pad, bb_pad)):
        raise ValueError(f"Matmul batch mismatch: {sa} vs {sb}")
    batch = tuple(max(x, y) for x, y in zip(ba_pad, bb_pad))
    return (*batch, a_m, b_n)


def _norm_shape_tail(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return (*shape[:-1], 1) if len(shape) >= 2 else (1,)


def _sp_column_input(ctx, node, x, module, name):
    """Megatron saves the shard and gathers again for wgrad into the shared mpu buffer."""
    tokens = node.attrs["_sp_tokens"]
    if len(x.shape) != 3 or x.shape[1] * ctx.plan.tp_size != tokens:
        raise ValueError(f"{name}: invalid sequence shard {x.shape}")
    shape = (x.shape[0], tokens, x.shape[2])
    size = ctx.nbytes(shape, x.dtype)
    buffers = ctx.g.sp_gather_buffers
    old = buffers.get(x.dtype)
    if old is None or ctx.g.blocks[old].nbytes < size:
        buffers[x.dtype] = ctx.g.temp(name, size, module=module, inputs=[x.block_id],
                                      category="comm_buffer", shape=shape, dtype=x.dtype, pinned=True,
                                      external=True, free_ids=[] if old is None else [old])
    else:
        ctx.g.emit(name, module=module, inputs=[x.block_id, old], external=True)
    return buffers[x.dtype], shape


def _emit_param_grads_for_node(
    ctx: GraphExecContext,
    node: OpNode,
    module: str,
    pfx: str,
    bwd_inputs: List[Optional[int]],
    extra_outs: List[Tuple[str, str, int, Tuple[int, ...], str]],
    dx_specs: List[Tuple[str, Tuple[int, ...], str]],
) -> None:
    """Shared backward emitter for ops with trainable parameters + activation gradients."""
    targets = ctx.param_grad_targets(node.params)
    outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
    dx_tnames: List[str] = []
    for tname, shape, dt in dx_specs:
        tstate = ctx.tensors.get(tname)
        if tstate is not None and not tstate.requires_grad:
            continue
        nbytes = ctx.nbytes(shape, dt)
        if nbytes <= 0:
            continue
        dx_tnames.append(tname)
        outs.append((f"{pfx}.dx.{tname}", "activation", nbytes, shape, dt))
    scratch = ctx.g.backend.workspace(ctx, node, "backward") if node.op in MATRIX_OPS else None
    replaced_bytes = 0
    if scratch is not None and scratch[0] is not None and scratch[1] not in (VERSION, contracts.VERSION):
        # A measured total includes internal workspaces such as a grouped weight transpose.
        replaced_bytes = sum(item[2] for item in extra_outs if item[1] == "workspace")
        extra_outs = [item for item in extra_outs if item[1] != "workspace"]
    for spec in extra_outs:
        if spec[2] > 0:
            outs.append(spec)
    grad_start = len(outs)
    dw_targets: List[Tuple[str, str]] = []
    for owner_name, unit_name, gshape, gbytes in targets:
        if gbytes <= 0:
            continue
        dw_targets.append((owner_name, unit_name))
        outs.append((f"{pfx}.dw.{owner_name}", "full_grad", gbytes, gshape, ctx.plan.compute_dtype))

    emitted = ctx.g.emit(f"{pfx}.backward", module=module, inputs=[x for x in bwd_inputs if x is not None], outputs=outs)
    if scratch is not None:
        _matrix_scratch(ctx, node, "backward", len(ctx.g.events) - 1, scratch, replaced_bytes)
    for dx_idx, tname in enumerate(dx_tnames):
        if node.attrs.get("_tp_axis") == "col":
            ctx.g.emit(f"tp.all_reduce.dx.{pfx}", module=module, inputs=[emitted[dx_idx]], external=True)
        ctx.accumulate_tensor_grad(tname, emitted[dx_idx], module)

    for idx_g, (owner_name, unit_name) in enumerate(dw_targets):
        gbid = emitted[grad_start + idx_g]
        if node.op == "grouped_matmul" and node.attrs.get("copy_transposed_grad") is True:
            src = ctx.g.blocks[gbid]
            gbid = ctx.g.temp(f"{pfx}.accumulate_grad.contiguous", src.nbytes, module=module,
                              inputs=[gbid], category="full_grad", shape=src.shape, dtype=src.dtype)
        ctx.g.blocks[gbid].pinned = True
        if (ctx.g.backend.operator_records or ctx.g.backend.workspace_audit) and ctx.plan.trainable_scope != "lora":
            if node.op == "embedding" and not node.attrs.get("sparse"):
                ctx.g.blocks[gbid].grad_layout = "N"
            elif node.op == "linear" and node.id in ctx.g.backend.transposed_dw:
                ctx.g.blocks[gbid].grad_layout = "T"
        ctx.record_param_grad(unit_name, owner_name, gbid, module)


def _matrix_scratch(ctx, node, phase, event, scratch=None, replaced_bytes=0):
    backend = ctx.g.backend
    size, source, signature = scratch or backend.workspace(ctx, node, phase)
    fallback = ctx.plan.op_workspace_bytes if phase == "backward" else 0
    if size is None:
        size = fallback
        source = "plan.op_workspace_bytes" if size else "no matching workspace; assumed zero"
        backend.assumptions[f"{node.op} {phase}: {source} ({size} bytes)"] = None
        alternative = None
    else:
        alternative = fallback + replaced_bytes
    name = f"{node.id}.{phase}.op_workspace"
    backend.record(name, event, size, alternative, source, signature=signature)
    ctx.g.scratch(event, name, size)


def _vocab_loss(ctx, node, module, pfx):
    """MCore unsmoothed CE reuses the local float logits for probabilities and gradients."""
    logits, labels = (ctx.tensors[name] for name in node.inputs)
    if logits.shape[:-1] != labels.shape:
        raise ValueError(f"{pfx}: expected integer targets for local vocabulary logits")

    def allocate(key, shape, dtype, *inputs):
        return ctx.g.temp(f"{pfx}.{key}", ctx.nbytes(shape, dtype), module=module, inputs=inputs,
                          category="loss_buf", shape=shape, dtype=dtype)

    def reduce(key, *inputs):
        bid = allocate(key, labels.shape, "fp32", *inputs)
        if node.attrs.get("_vocab_parallel", 1) > 1:
            ctx.g.emit(f"tp.all_reduce.ce.{key}", module=module, inputs=[bid], external=True)
        return bid

    probs = logits.block_id
    if logits.dtype != "fp32":
        probs = allocate("local_float", logits.shape, "fp32", logits.block_id)
    maximum = reduce("max", probs)
    mask = allocate("target_mask", labels.shape, "bool", labels.block_id)
    indices = allocate("masked_target", labels.shape, "int64", labels.block_id, mask)
    target = reduce("target", probs, maximum, indices)
    total = reduce("sum", probs, maximum)
    loss = allocate("token_loss", labels.shape, "fp32", total, target, probs)
    ctx.tensors[node.outputs[0]] = TensorState(loss, labels.shape, "fp32", requires_grad=False)
    return [x for x in (probs, mask, indices) if x is not None], {"local_probs": probs}


def _vocab_tiled_forward(ctx, node, pfx, module, w_ids, hidden, labels, tokens, vocab):
    rule = node.attrs["tile_schedule"]
    if rule.get("axis") != "vocab" or node.attrs.get("_vocab_parallel") or "tile_tokens" in node.attrs:
        raise ValueError(f"{pfx}: unsupported composite tile schedule")
    schedule = TileSchedule(vocab, rule["tile_vocab"], rule["buffers"])
    n = rule.get("valid_tokens", tokens)
    if type(n) is not int or not 0 < n <= tokens or type(rule.get("store_logits", False)) is not bool:
        raise ValueError(f"{pfx}: check valid tokens and store_logits")
    x, y = hidden.block_id, labels.block_id
    if n != tokens:
        shape = (n, hidden.shape[-1])
        x = ctx.g.temp(pfx + ".valid_hidden", ctx.nbytes(shape, hidden.dtype), module=module,
                       inputs=[x, y], shape=shape, dtype=hidden.dtype)
        y = ctx.g.temp(pfx + ".valid_labels", ctx.nbytes((n,), labels.dtype), module=module,
                       inputs=[y], shape=(n,), dtype=labels.dtype)
    ins = [x, y, *w_ids]
    stats = ctx.g.emit(pfx + ".online_stats", module=module, inputs=ins,
                       outputs=[(pfx + "." + key, "loss_buf", n * 4, (n,), "fp32")
                                for key in ("max", "sum", "correct")])
    saved = [x, y]
    if rule.get("store_logits"):
        shape = (n, vocab)
        saved.append(ctx.g.temp(pfx + ".logits", ctx.nbytes(shape, hidden.dtype), module=module,
                                category="logits", shape=shape, dtype=hidden.dtype, inputs=ins))
    slots = schedule.allocate(ctx, pfx + ".forward", module, n, hidden.dtype, ins)
    lse, loss = ctx.g.emit(pfx + ".finish", module=module, inputs=[*stats, *slots, *saved],
                           outputs=[(pfx + ".lse", "loss_buf", n * 4, (n,), "fp32"),
                                    (pfx + ".loss", "loss_buf", 4, (1,), "fp32")])
    ctx.tensors[node.outputs[0]] = TensorState(loss, (1,), "fp32", False)
    return [i for i in (*saved, lse) if i is not None], dict(schedule=schedule, valid=n)


def _vocab_tiled_backward(ctx, state, module, w_ids):
    node, n, schedule = state.node, state.extra["valid"], state.extra["schedule"]
    pfx = node.id
    hidden = ctx.tensors[node.inputs[0]]
    shape = (n, hidden.shape[-1])
    targets = ctx.param_grad_targets(node.params)
    if len(targets) != 1:
        raise ValueError("Vocabulary-tiled training requires one trainable projection weight")
    owner, unit, wshape, size = targets[0]
    ins = [*state.saved_ids, *w_ids]
    dx, dw = ctx.g.emit(pfx + ".grad_buffers", module=module, inputs=ins,
                        outputs=[(pfx + ".dx_fp32", "activation", ctx.nbytes(shape, "fp32"), shape, "fp32"),
                                 (pfx + ".dw", "full_grad", size, wshape, ctx.plan.compute_dtype)])
    slots = schedule.allocate(ctx, pfx + ".backward", module, n, hidden.dtype, ins,
                              replace_tail=not node.attrs["tile_schedule"].get("store_logits"),
                              retain_old=schedule.count > 1)
    if hidden.dtype != "fp32":
        dx = ctx.g.temp(pfx + ".cast_dx", ctx.nbytes(shape, hidden.dtype), module=module,
                        inputs=[dx, *slots], shape=shape, dtype=hidden.dtype)
    dx = ctx.g.temp(pfx + ".scale_dx", ctx.nbytes(shape, hidden.dtype), module=module,
                    inputs=[dx, *slots], shape=shape, dtype=hidden.dtype)
    # grad_weight = grad_weight * grad_output allocates before dropping its input.
    dw = ctx.g.temp(pfx + ".scale_dw", size, module=module, inputs=[dw, dx, *slots, *ins],
                    category="full_grad", shape=wshape, dtype=ctx.plan.compute_dtype, pinned=True)
    if n != ctx.numel(hidden.shape[:-1]):
        dx = ctx.g.temp(pfx + ".scatter_dx", ctx.nbytes(hidden.shape, hidden.dtype), module=module,
                        inputs=[dx], shape=hidden.shape, dtype=hidden.dtype)
    ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
    ctx.record_param_grad(unit, owner, dw, module)


def emit_forward(ctx: GraphExecContext, node: OpNode, *, module: str, prefix: str = "") -> OpSavedState:
    """Emit forward storage blocks and record exact tensors needed for reverse-mode AD."""
    op = node.op
    pfx = f"{prefix}{node.id}"
    c_dt = ctx.plan.compute_dtype
    saved: List[int] = []
    extra: Dict[str, Any] = {}
    prev_phase = ctx.g.phase
    event_start = len(ctx.g.events)
    if node.phase:
        ctx.g.phase = node.phase

    try:
        w_ids = ctx.active_weight_inputs(node.params)
        b_ids = ctx.active_buffer_inputs(node.buffers)

        if op == "autograd":
            from .autograd_ir import forward
            if ctx.g.backend.workspace_audit:
                ctx.g.backend.workspace_audit.mark(op, "forward", "expanded")
            return forward(ctx, node, module, pfx)
        if op == "sp_reduce_scatter":
            x = ctx.tensors[node.inputs[0]]
            if len(x.shape) != 3 or x.shape[1] != node.attrs["tokens"]:
                raise ValueError(f"{pfx}: expected full CP-local sequence before reduce-scatter")
            shape = (x.shape[0], x.shape[1] // node.attrs["size"], x.shape[2])
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), module=module, inputs=[x.block_id],
                             category="comm_buffer", shape=shape, dtype=x.dtype, external=True)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, requires_grad=x.requires_grad)
        elif op == "cp_exchange":
            x = ctx.tensors[node.inputs[0]]
            cp, seq = node.attrs["size"], node.attrs["seq"]
            if len(x.shape) != 4:
                raise ValueError(f"{pfx}: Ulysses expects [batch, heads, sequence, width]")
            b, heads, tokens, d = x.shape
            if node.attrs["reverse"]:
                if tokens != seq or tokens % cp:
                    raise ValueError(f"{pfx}: invalid full sequence length")
                shape = (b, heads * cp, tokens // cp, d)
            else:
                if heads % cp or tokens * cp != seq:
                    raise ValueError(f"{pfx}: invalid Ulysses partition {x.shape}")
                shape = (b, heads // cp, tokens * cp, d)
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), module=module, inputs=[x.block_id],
                             category="comm_buffer", shape=shape, dtype=x.dtype, external=True)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, requires_grad=x.requires_grad)

        elif op == "parallel_gather":
            x = ctx.tensors[node.inputs[0]]
            shape = list(x.shape)
            axis = -2 if node.attrs["group"] == "cp" else -1
            if "global_extent" in node.attrs:
                if shape[axis] != node.attrs["local_extent"]:
                    raise ValueError(f"{pfx}: inconsistent local gather shape")
                shape[axis] = node.attrs["global_extent"]
            elif axis == -2 and (len(shape) < 3 or shape[axis] * node.attrs["size"] != node.attrs["seq"]):
                raise ValueError(f"{pfx}: unexpected local KV shape {shape}")
            else:
                shape[axis] *= node.attrs["size"]
            shape = tuple(shape)
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), module=module, inputs=[x.block_id],
                             category="comm_buffer", shape=shape, dtype=x.dtype, external=True)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, requires_grad=x.requires_grad)

        elif op == "embedding":
            x_name = node.inputs[0]
            x = ctx.tensors[x_name]
            w_shape = ctx.effective_param_shape(node.params[0])
            out_shape = (*x.shape, w_shape[-1])
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[x.block_id, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=True)
            saved = [x.block_id] if x.block_id is not None else []

        elif op == "linear":
            x_name = node.inputs[0]
            x = ctx.tensors[x_name]
            w_shape = ctx.effective_param_shape(node.params[0])
            if len(w_shape) != 2 or not x.shape or x.shape[-1] != w_shape[1]:
                raise ValueError(f"{pfx}: linear input {x.shape} incompatible with weight {w_shape}")
            if len(node.params) > 1 and ctx.effective_param_shape(node.params[1]) != (w_shape[0],):
                raise ValueError(f"{pfx}: linear bias does not match output width {w_shape[0]}")
            source, shape = x.block_id, x.shape
            if "_sp_tokens" in node.attrs:
                source, shape = _sp_column_input(ctx, node, x, module, f"sp.all_gather.{pfx}")
            out_shape = (*shape[:-1], w_shape[0])
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[source, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=True)
            saved = [x.block_id] if x.block_id is not None else []

        elif op in ("matmul", "bmm"):
            a = ctx.tensors[node.inputs[0]]
            b = ctx.tensors[node.inputs[1]]
            ta = bool(node.attrs.get("transpose_a", False))
            tb = bool(node.attrs.get("transpose_b", False))
            try:
                out_shape = _broadcast_matmul_shape(a.shape, b.shape, ta, tb)
            except ValueError as exc:
                raise ValueError(f"{pfx}: {exc}") from exc
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, a.dtype), module=module, inputs=[a.block_id, b.block_id], shape=out_shape, dtype=a.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, a.dtype, requires_grad=a.requires_grad or b.requires_grad)
            saved = [bid for req, bid in ((b.requires_grad, a.block_id), (a.requires_grad, b.block_id))
                     if req and bid is not None]

        elif op == "conv3d":
            x = ctx.tensors[node.inputs[0]]
            shape = ctx.effective_param_shape(node.params[0])
            stride = node.attrs.get("stride", [1, 1, 1])
            if (len(x.shape) != 5 or len(shape) != 5 or x.shape[1] != shape[1]
                    or len(stride) != 3 or any(type(n) is not int or n <= 0 for n in stride)
                    or any(node.attrs.get(k, v) != v for k, v in (("padding", 0), ("dilation", 1), ("groups", 1)))
                    or len(node.params) > 2 or len(node.params) == 2 and
                    ctx.effective_param_shape(node.params[1]) != shape[:1]):
                raise ValueError(f"{pfx}: unsupported 3D convolution shape or geometry")
            spatial = tuple((a-k)//s+1 for a, k, s in zip(x.shape[2:], shape[2:], stride))
            if min(spatial) < 1:
                raise ValueError(f"{pfx}: convolution kernel exceeds input")
            out_shape = (x.shape[0], shape[0], *spatial)
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module,
                             inputs=[x.block_id, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt)
            saved = [x.block_id] if x.block_id is not None else []
        elif op == "bilinear_grid":
            x = ctx.tensors[node.inputs[0]]
            if len(x.shape) != 2 or len(node.outputs) != 2:
                raise ValueError(f"{pfx}: expected patch rows and two grid outputs")
            for name, shape, dtype in ((node.outputs[0], (x.shape[0], 4), "int64"),
                                       (node.outputs[1], (x.shape[0], 4, 1), "fp32")):
                bid = ctx.g.temp(prefix + name, ctx.nbytes(shape, dtype), module=module,
                                 inputs=[x.block_id], shape=shape, dtype=dtype)
                ctx.tensors[name] = TensorState(bid, shape, dtype, False)
        elif op in ("group_linear", "stream_projection", "append_sink", "subtract_max", "divide_sum",
                    "lookup_ids", "gather_last", "sqrt_softplus"):
            from .grouped_decoder import storage
            saved = storage(ctx, node, module, pfx, w_ids, b_ids)
        elif op == "ngram_ids":
            from .ngram import hash_rows
            hash_rows(ctx, node, pfx, module, b_ids)
        elif op == "signed_sqrt":
            x = ctx.tensors[node.inputs[0]]
            size = ctx.nbytes(x.shape, x.dtype)
            def unary(key, *ids):
                return ctx.g.temp(pfx + "." + key, size, inputs=ids, module=module, shape=x.shape, dtype=x.dtype)
            absolute = unary("abs", x.block_id)
            root = unary("sqrt", unary("clamp", absolute))
            sign = unary("sign", x.block_id)
            bid = unary("product", root, sign)
            ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, x.requires_grad)
            saved = [i for i in (x.block_id, absolute, root, sign) if i is not None]
        elif op == "token_mask":
            ids = ctx.tensors[node.inputs[0]]
            if ids.dtype not in ("int32", "int64") or len(ids.shape) != 2:
                raise ValueError(f"{pfx}: expected token IDs")
            shape = (*ids.shape, 1)
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, "bool"), module=module,
                             inputs=[ids.block_id], shape=shape, dtype="bool")
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, "bool", False)
        elif op == "masked_scatter":
            dst, mask, src = (ctx.tensors[k] for k in node.inputs)
            if (mask.dtype != "bool" or dst.dtype != src.dtype or mask.shape != (*dst.shape[:-1], 1)
                    or src.shape[-1] != dst.shape[-1] or ctx.numel(src.shape) > ctx.numel(dst.shape)):
                raise ValueError(f"{pfx}: incompatible masked feature injection")
            bid = ctx.g.temp(pfx, ctx.nbytes(dst.shape, dst.dtype), module=module,
                             inputs=[dst.block_id, mask.block_id, src.block_id], shape=dst.shape, dtype=dst.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, dst.shape, dst.dtype, dst.requires_grad or src.requires_grad)
            saved = [mask.block_id] if mask.block_id is not None else []
        elif op == "conv2d":
            x = ctx.tensors[node.inputs[0]]
            w_shape = ctx.effective_param_shape(node.params[0])
            n, _, h, w = x.shape
            c_out, _, kh, kw = w_shape
            stride = int(node.attrs.get("stride", 1))
            pad = int(node.attrs.get("padding", 0))
            dil = int(node.attrs.get("dilation", 1))
            ho = (h + 2 * pad - dil * (kh - 1) - 1) // stride + 1
            wo = (w + 2 * pad - dil * (kw - 1) - 1) // stride + 1
            out_shape = (n, c_out, ho, wo)
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[x.block_id, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=True)
            saved = [x.block_id] if x.block_id is not None else []

        elif op == "chunk_delta":
            from .delta_scan import forward
            saved, extra = forward(ctx, node, module, pfx)
        elif op == "delta_decay":
            x = ctx.tensors[node.inputs[0]]
            width = x.shape[-1:]
            if (x.dtype != "fp32" or len(node.params) != 2
                    or any(ctx.effective_param_shape(k) != width for k in node.params)):
                raise ValueError(f"{pfx}: incompatible decay scale or bias")
            scale = ctx.g.temp(pfx + ".exp", ctx.nbytes(width, "fp32"), inputs=w_ids,
                               module=module, dtype="fp32", shape=width)
            neg = ctx.g.temp(pfx + ".neg", ctx.nbytes(width, "fp32"), inputs=[scale],
                             module=module, dtype="fp32", shape=width)
            size = ctx.nbytes(x.shape, "fp32")
            bias = ctx.g.temp(pfx + ".bias", size, inputs=[x.block_id, *w_ids],
                              module=module, dtype="fp32", shape=x.shape)
            gate = ctx.g.temp(pfx + ".softplus", size, inputs=[bias], module=module, dtype="fp32", shape=x.shape)
            bid = ctx.g.temp(pfx, size, inputs=[neg, gate], module=module, dtype="fp32", shape=x.shape)
            ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, "fp32")
            saved = [scale, neg, bias, gate]
        elif op == "conv1d":
            x = ctx.tensors[node.inputs[0]]
            w_shape = ctx.effective_param_shape(node.params[0])
            n, _, l_in = x.shape
            c_out, _, kl = w_shape
            stride = int(node.attrs.get("stride", 1))
            pad = int(node.attrs.get("padding", 0))
            dil = int(node.attrs.get("dilation", 1))
            l_out = (l_in + 2 * pad - dil * (kl - 1) - 1) // stride + 1
            if "slice_len" in node.attrs:
                l_out = int(node.attrs["slice_len"])
            out_shape = (n, c_out, l_out)
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[x.block_id, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=True)
            saved = [x.block_id] if x.block_id is not None else []

        elif op == "batch_norm2d":
            x = ctx.tensors[node.inputs[0]]
            c = x.shape[1]
            out_b, mean_b, inv_b = ctx.g.emit(
                pfx,
                module=module,
                inputs=[x.block_id, *w_ids, *b_ids],
                outputs=[
                    (f"{pfx}.out", "activation", ctx.nbytes(x.shape, c_dt), x.shape, c_dt),
                    (f"{pfx}.save_mean", "activation", c * 4, (c,), "fp32"),
                    (f"{pfx}.save_invstd", "activation", c * 4, (c,), "fp32"),
                ],
            )
            ctx.tensors[node.outputs[0]] = TensorState(out_b, x.shape, c_dt, requires_grad=True)
            saved = [tid for tid in (x.block_id, mean_b, inv_b) if tid is not None]

        elif op == "max_pool2d":
            x = ctx.tensors[node.inputs[0]]
            n, c, h, w = x.shape
            k = int(node.attrs.get("kernel_size", 3))
            stride = int(node.attrs.get("stride", 2))
            pad = int(node.attrs.get("padding", 1))
            ho = (h + 2 * pad - k) // stride + 1
            wo = (w + 2 * pad - k) // stride + 1
            out_shape = (n, c, ho, wo)
            out_b, idx_b = ctx.g.emit(
                pfx,
                module=module,
                inputs=[x.block_id],
                outputs=[
                    (f"{pfx}.out", "activation", ctx.nbytes(out_shape, c_dt), out_shape, c_dt),
                    (f"{pfx}.indices", "activation", ctx.nbytes(out_shape, "int64"), out_shape, "int64"),
                ],
            )
            ctx.tensors[node.outputs[0]] = TensorState(out_b, out_shape, c_dt, requires_grad=x.requires_grad)
            saved = [tid for tid in (x.block_id, idx_b) if tid is not None]

        elif op == "adaptive_avg_pool2d":
            x = ctx.tensors[node.inputs[0]]
            oh, ow = node.attrs.get("output_size", (1, 1))
            out_shape = (x.shape[0], x.shape[1], int(oh), int(ow))
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[x.block_id], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=x.requires_grad)
            saved = [x.block_id] if x.block_id is not None else []

        elif op in ("flatten", "view", "reshape", "transpose", "permute", "slice", "expand"):
            x = ctx.tensors[node.inputs[0]]
            offset = 0
            if op == "expand":
                target = tuple(int(d) for d in node.attrs["shape"])
                extra_dims = len(target) - len(x.shape)
                if extra_dims < 0 or -1 in target[:extra_dims]:
                    raise ValueError(f"{pfx}: invalid expand dimensions {x.shape} -> {target}")
                padded = (1,) * extra_dims + x.shape
                out_shape = tuple(a if b == -1 else b for a, b in zip(padded, target))
                if any(b <= 0 or a not in (1, b) for a, b in zip(padded, out_shape)):
                    raise ValueError(f"{pfx}: cannot expand {x.shape} -> {target}")
                strides = tuple(0 if a != b else s for a, b, s in
                                zip(padded, out_shape, (0,) * extra_dims + x.stride))
            elif op == "flatten":
                sd = int(node.attrs.get("start_dim", 1))
                ed = int(node.attrs.get("end_dim", -1))
                if sd < 0:
                    sd += len(x.shape)
                if ed < 0:
                    ed = len(x.shape) + ed
                if not 0 <= sd <= ed < len(x.shape):
                    raise ValueError(f"{pfx}: invalid flatten dimensions")
                flat_d = 1
                for d in x.shape[sd : ed + 1]:
                    flat_d *= d
                out_shape = (*x.shape[:sd], flat_d, *x.shape[ed + 1 :])
            elif op in ("view", "reshape"):
                raw_s = []
                for dim in node.attrs.get("source_shape", node.attrs.get("shape", [])):
                    if isinstance(dim, dict):
                        ref = ctx.tensors[dim["tensor"]].shape
                        if dim.get("rank", len(ref)) != len(ref) or not -len(ref) <= dim["axis"] < len(ref):
                            raise ValueError(f"{pfx}: invalid dimension reference {dim} for {ref}")
                        raw_s.append(ref[dim["axis"]])
                    else:
                        raw_s.append(int(dim))
                if node.attrs.get("_local_view"):
                    from .parallel import local_view
                    layout = node.attrs["_local_view"]
                    if "source_shape" in node.attrs and len(raw_s) >= 2 and isinstance(node.attrs["source_shape"][1], dict):
                        # A sequence length read from a rank-local tensor is already partitioned.
                        layout = (layout[0], 1, layout[2])
                    raw_s = local_view(x.shape, raw_s, layout)
                size = ctx.numel(x.shape)
                if raw_s.count(-1) > 1 or any(d == 0 or d < -1 for d in raw_s):
                    raise ValueError(f"{pfx}: invalid {op} target {raw_s}")
                if -1 in raw_s:
                    known = math.prod(d for d in raw_s if d != -1)
                    raw_s[raw_s.index(-1)] = size // known
                out_shape = tuple(raw_s)
                if math.prod(out_shape) != size:
                    raise ValueError(f"{pfx}: {op} changes element count {x.shape} -> {out_shape}")
            elif op == "transpose":
                d0 = int(node.attrs["dim0"])
                d1 = int(node.attrs["dim1"])
                if not all(-len(x.shape) <= d < len(x.shape) for d in (d0, d1)):
                    raise ValueError(f"{pfx}: invalid transpose dimensions for {x.shape}")
                lst = list(x.shape)
                lst[d0], lst[d1] = lst[d1], lst[d0]
                out_shape = tuple(lst)
                steps = list(x.stride)
                steps[d0], steps[d1] = steps[d1], steps[d0]
                strides = tuple(steps)
            elif op == "permute":
                order = [int(d) for d in node.attrs["dims"]]
                if (any(not -len(x.shape) <= d < len(x.shape) for d in order)
                        or sorted(d % len(x.shape) for d in order) != list(range(len(x.shape)))):
                    raise ValueError(f"{pfx}: invalid permutation for {x.shape}")
                out_shape = tuple(x.shape[d] for d in order)
                strides = tuple(x.stride[d] for d in order)
            else:
                dim = int(node.attrs.get("dim", 0))
                if not -len(x.shape) <= dim < len(x.shape):
                    raise ValueError(f"{pfx}: invalid slice dimension")
                if node.attrs.get("expected_extent", x.shape[dim]) != x.shape[dim]:
                    raise UnmodeledConfiguration(f"{pfx}: split extent changed, regenerate the source graph")
                start = int(node.attrs.get("start", 0))
                end = int(node.attrs.get("end", x.shape[dim]))
                lst = list(x.shape)
                start, end, step = slice(start, end, node.attrs.get("step", 1)).indices(x.shape[dim])
                if step <= 0 or start >= end:
                    raise ValueError(f"{pfx}: empty or reversed slice needs review")
                lst[dim] = len(range(start, end, step))
                out_shape = tuple(lst)
                offset = start * x.stride[dim]
                steps = list(x.stride)
                steps[dim] *= step
                strides = tuple(steps)

            if op in ("flatten", "view", "reshape"):
                strides = reshape_strides(x.shape, x.stride, out_shape)
            if strides is None:
                if op == "view":
                    raise ValueError(f"{pfx}: view would require copying a strided input")
                bid = ctx.g.temp(f"{pfx}.copy", ctx.nbytes(out_shape, x.dtype), module=module,
                                 inputs=[x.block_id], shape=out_shape, dtype=x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, x.dtype, x.requires_grad)
            else:
                ctx.g.emit(f"{pfx}({op})", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = x.alias(out_shape, strides, offset)

        elif op == "contiguous":
            x = ctx.tensors[node.inputs[0]]
            if contiguous(x.shape, x.stride):
                ctx.g.emit(f"{pfx}(noop)", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = x
            else:
                bid = ctx.g.temp(pfx, ctx.nbytes(x.shape, x.dtype), module=module, inputs=[x.block_id], shape=x.shape, dtype=x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, requires_grad=x.requires_grad)

        elif op == "repeat_kv":
            x = ctx.tensors[node.inputs[0]]
            n_heads = int(node.attrs["num_heads"])
            n_kv = int(node.attrs["num_kv_heads"])
            if n_kv <= 0 or n_heads % n_kv or (len(x.shape) == 4 and x.shape[1] != n_kv):
                raise ValueError(f"{pfx}: invalid attention heads {n_heads}/{n_kv} for {x.shape}")
            if n_heads == n_kv:
                ctx.g.emit(f"{pfx}(noop)", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = TensorState(x.block_id, x.shape, x.dtype, requires_grad=x.requires_grad)
            else:
                out_shape = (x.shape[0], n_heads, *x.shape[2:]) if len(x.shape) >= 3 else (*x.shape[:-1], x.shape[-1] * (n_heads // max(1, n_kv)))
                bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, x.dtype), module=module, inputs=[x.block_id], shape=out_shape, dtype=x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, x.dtype, requires_grad=x.requires_grad)

        elif op == "topk":
            x = ctx.tensors[node.inputs[0]]
            k = node.attrs["k"]
            if type(k) is not int or not 1 <= k <= x.shape[-1] or len(node.outputs) != 2:
                raise ValueError(f"{pfx}: invalid top-k outputs")
            shape = (*x.shape[:-1], k)
            vals, ids = ctx.g.emit(pfx, module=module, inputs=[x.block_id], outputs=[
                (pfx + ".values", "activation", ctx.nbytes(shape, x.dtype), shape, x.dtype),
                (pfx + ".indices", "activation", ctx.nbytes(shape, "int64"), shape, "int64")])
            ctx.tensors[node.outputs[0]] = TensorState(vals, shape, x.dtype, x.requires_grad)
            ctx.tensors[node.outputs[1]] = TensorState(ids, shape, "int64", False)
            saved = [ids]
        elif op == "gather_rows":
            x, ids = (ctx.tensors[name] for name in node.inputs)
            if ids.dtype not in ("int32", "int64") or ids.shape[:-1] != x.shape[:-1]:
                raise ValueError(f"{pfx}: incompatible routing indices")
            shape = (ctx.numel(ids.shape), x.shape[-1])
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), inputs=[x.block_id, ids.block_id],
                             module=module, dtype=x.dtype, shape=shape)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, x.requires_grad)
            saved = [ids.block_id]
        elif op in ("sum_dim", "mean_dim"):
            x = ctx.tensors[node.inputs[0]]
            axis = node.attrs["dim"]
            if type(axis) is not int or not -len(x.shape) <= axis < len(x.shape):
                raise ValueError(f"{pfx}: invalid reduction axis")
            axis %= len(x.shape)
            shape = x.shape[:axis] + x.shape[axis+1:]
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), inputs=[x.block_id],
                             module=module, dtype=x.dtype, shape=shape)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, x.requires_grad)
        elif op == "split":
            x = ctx.tensors[node.inputs[0]]
            axis, width = node.attrs["dim"], node.attrs.get("width")
            if type(axis) is not int or not -len(x.shape) <= axis < len(x.shape):
                raise ValueError(f"{pfx}: invalid split axis")
            extent = x.shape[axis]
            sizes = node.attrs.get("sizes")
            if sizes is None and type(width) is int and width > 0 and len(node.outputs) == (extent+width-1)//width:
                sizes = [min(width, extent - i * width) for i in range(len(node.outputs))]
            if (not isinstance(sizes, (list, tuple)) or len(sizes) != len(node.outputs)
                    or any(type(size) is not int or size <= 0 for size in sizes)
                    or sum(sizes) != extent or extent != node.attrs["expected_extent"]
                    or "sizes" in node.attrs and "width" in node.attrs):
                raise UnmodeledConfiguration(f"{pfx}: split extent changed, regenerate the source graph")
            ctx.g.emit(f"{pfx}(split)", module=module, inputs=[x.block_id])
            offset = 0
            for size, name in zip(sizes, node.outputs):
                shape = list(x.shape)
                shape[axis] = size
                ctx.tensors[name] = x.alias(tuple(shape), x.stride, offset * x.stride[axis])
                offset += size

        elif op == "cat":
            ins = [ctx.tensors[n] for n in node.inputs]
            x = ins[0]
            dim = int(node.attrs.get("dim", -1))
            base = list(ins[0].shape)
            if dim < 0:
                dim += len(base)
            if not 0 <= dim < len(base) or any(
                    t.dtype != x.dtype or len(t.shape) != len(base) or any(
                        a != b for i, (a, b) in enumerate(zip(t.shape, base)) if i != dim) for t in ins):
                raise ValueError(f"{pfx}: incompatible cat inputs")
            base[dim] = sum(t.shape[dim] for t in ins)
            out_shape = tuple(base)
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, ins[0].dtype), module=module, inputs=[t.block_id for t in ins], shape=out_shape, dtype=ins[0].dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, ins[0].dtype, requires_grad=any(t.requires_grad for t in ins))
            extra["split_sizes"] = [t.shape[dim] for t in ins]

        elif op == "rmsnorm":
            x = ctx.tensors[node.inputs[0]]
            up_dt = node.attrs.get("upcast_dtype")
            if up_dt is not None:
                up_dt = ctx.resolve_dtype(str(up_dt))
            if up_dt and up_dt != x.dtype:
                xf32 = ctx.g.temp(f"{pfx}.to_{up_dt}", ctx.nbytes(x.shape, up_dt), module=module, inputs=[x.block_id], shape=x.shape, dtype=up_dt)
                squared = xf32
                if ctx.g.backend.contracts:
                    squared = ctx.g.temp(f"{pfx}.square", ctx.nbytes(x.shape, up_dt), inputs=[xf32],
                                         module=module, shape=x.shape, dtype=up_dt)
                rstd = ctx.g.temp(f"{pfx}.rstd", ctx.nbytes(_norm_shape_tail(x.shape), up_dt), module=module, inputs=[squared], shape=_norm_shape_tail(x.shape), dtype=up_dt)
                nf32 = ctx.g.temp(f"{pfx}.norm_{up_dt}", ctx.nbytes(x.shape, up_dt), module=module, inputs=[xf32, rstd], shape=x.shape, dtype=up_dt)
                ncast = ctx.g.temp(f"{pfx}.norm_cast", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[nf32], shape=x.shape, dtype=x.dtype)
                out = ctx.g.temp(f"{pfx}.out", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[ncast, *w_ids], shape=x.shape, dtype=x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(out, x.shape, x.dtype, requires_grad=True)
                saved = [tid for tid in (xf32, rstd, ncast) if tid is not None]
                extra["upcast_dtype"] = up_dt
            else:
                out, rstd = ctx.g.emit(
                    pfx,
                    module=module,
                    inputs=[x.block_id, *w_ids],
                    outputs=[
                        (f"{pfx}.out", "activation", ctx.nbytes(x.shape, x.dtype), x.shape, x.dtype),
                        (f"{pfx}.rstd", "activation", ctx.nbytes(_norm_shape_tail(x.shape), "fp32"), _norm_shape_tail(x.shape), "fp32"),
                    ],
                )
                ctx.tensors[node.outputs[0]] = TensorState(out, x.shape, x.dtype, requires_grad=True)
                saved = [tid for tid in (x.block_id, rstd) if tid is not None]
                extra["upcast_dtype"] = None

        elif op == "layer_norm":
            x = ctx.tensors[node.inputs[0]]
            tail = _norm_shape_tail(x.shape)
            out, mean, rstd = ctx.g.emit(
                pfx,
                module=module,
                inputs=[x.block_id, *w_ids],
                outputs=[
                    (f"{pfx}.out", "activation", ctx.nbytes(x.shape, x.dtype), x.shape, x.dtype),
                    (f"{pfx}.mean", "activation", ctx.nbytes(tail, "fp32"), tail, "fp32"),
                    (f"{pfx}.rstd", "activation", ctx.nbytes(tail, "fp32"), tail, "fp32"),
                ],
            )
            ctx.tensors[node.outputs[0]] = TensorState(out, x.shape, x.dtype, requires_grad=True)
            saved = [tid for tid in (x.block_id, mean, rstd) if tid is not None]

        elif op == "relu":
            x = ctx.tensors[node.inputs[0]]
            inplace = bool(node.attrs.get("inplace", False))
            if inplace:
                ctx.g.emit(f"{pfx}(inplace)", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = TensorState(x.block_id, x.shape, x.dtype, requires_grad=x.requires_grad)
                saved = [x.block_id] if x.block_id is not None else []
            else:
                bid = ctx.g.temp(pfx, ctx.nbytes(x.shape, x.dtype), module=module, inputs=[x.block_id], shape=x.shape, dtype=x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, requires_grad=x.requires_grad)
                saved = [bid] if bid is not None else []

        elif op in ("silu", "gelu", "sigmoid"):
            x = ctx.tensors[node.inputs[0]]
            bid = ctx.g.temp(pfx, ctx.nbytes(x.shape, x.dtype), module=module, inputs=[x.block_id], shape=x.shape, dtype=x.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, requires_grad=x.requires_grad)
            keep = bid if op == "sigmoid" else x.block_id
            saved = [keep] if keep is not None else []

        elif op == "dropout":
            x = ctx.tensors[node.inputs[0]]
            prob = node.attrs.get("p")
            unknown = prob is None and node.attrs.get("assume_active") is True
            training = node.attrs.get("training", not ctx.plan.inference_only)
            if (not unknown and (type(prob) not in (int, float) or not 0 <= prob <= 1)) or type(training) is not bool:
                raise ValueError(f"{pfx}: invalid dropout probability or training flag")
            extra["active"] = training and (unknown or prob > 0)
            if not extra["active"]:
                ctx.g.emit(pfx + ".identity", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = x
            else:
                outputs = [(pfx, "activation", ctx.nbytes(x.shape, x.dtype), x.shape, x.dtype)]
                if unknown or prob < 1:
                    # Logical eager mask. Packed native masks require a separate backend contract.
                    outputs.append((pfx + ".mask", "activation", ctx.numel(x.shape), x.shape, "bool"))
                    ctx.g.backend.assumptions["Dropout uses one logical bool per element. Backend mask packing unverified."] = None
                bid, *saved = ctx.g.emit(pfx, module=module, inputs=[x.block_id], outputs=outputs)
                ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, requires_grad=x.requires_grad)

        elif (op == "scalar_pointwise" and ctx.g.backend.contracts
              and contracts.operation(ctx, node) == "rotary"
              and (rotary_saved := contracts.rotary(ctx, node, module, prefix)) is not None):
            saved = rotary_saved
            extra["rotary"] = True
        elif op in ("mul", "weight_mul", "scalar_pointwise", "square", "rsqrt", "mean_last", "clone"):
            x = ctx.tensors[node.inputs[0]]
            shape = _norm_shape_tail(x.shape) if op == "mean_last" else x.shape
            args = [ctx.tensors[n] for n in node.inputs]
            if op == "mul":
                y = args[1]
                if x.dtype != y.dtype or len(x.shape) != len(y.shape) or any(
                        a != b and min(a, b) != 1 for a, b in zip(x.shape, y.shape)):
                    raise ValueError(f"{pfx}: unsupported multiply {x.shape}/{x.dtype}, {y.shape}/{y.dtype}")
                shape = tuple(max(a, b) for a, b in zip(x.shape, y.shape))
            if op == "weight_mul" and ctx.effective_param_shape(node.params[0]) != x.shape[-1:]:
                raise ValueError(f"{pfx}: expected one scale per feature")
            ids = [t.block_id for t in args]
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, x.dtype), module=module, inputs=[*ids, *w_ids],
                             shape=shape, dtype=x.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, requires_grad=bool(
                node.params or any(t.requires_grad for t in args)))
            if op == "rsqrt":
                saved = [bid]
            elif op == "mul":
                saved = list(dict.fromkeys(ids[1-i] for i, t in enumerate(args)
                                           if t.requires_grad and ids[1-i] is not None))
            elif op == "clone":
                ctx.tensors[node.outputs[0]].strides = preserved_strides(x.shape, x.stride)
            elif op in ("square", "weight_mul"):
                saved = [i for i in ids if i is not None]

        elif op == "silu_mul":
            gate = ctx.tensors[node.inputs[0]]
            up = ctx.tensors[node.inputs[1]]
            if gate.shape != up.shape:
                raise ValueError(f"{pfx}: incompatible gated projections {gate.shape}, {up.shape}")
            s_gate = ctx.g.temp(f"{pfx}.silu", ctx.nbytes(gate.shape, gate.dtype), module=module, inputs=[gate.block_id], shape=gate.shape, dtype=gate.dtype)
            out = ctx.g.temp(f"{pfx}.mul", ctx.nbytes(gate.shape, gate.dtype), module=module, inputs=[s_gate, up.block_id], shape=gate.shape, dtype=gate.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(out, gate.shape, gate.dtype, requires_grad=gate.requires_grad or up.requires_grad)
            saved = [tid for tid in (gate.block_id, s_gate, up.block_id) if tid is not None]

        elif op == "add":
            a = ctx.tensors[node.inputs[0]]
            b = ctx.tensors[node.inputs[1]]
            if a.shape != b.shape and (ctx.plan.tp_size > 1 or ctx.plan.cp_size > 1
                                        or node.attrs.get("require_same_shape")):
                raise ValueError(f"{pfx}: inconsistent local residual shapes {a.shape}, {b.shape}")
            inplace = bool(node.attrs.get("inplace", False))
            if inplace:
                if (a.dtype != b.dtype or any(s == 0 and n > 1 for s, n in zip(a.stride, a.shape))
                        or (a.block_id is not None and a.block_id in ctx.saved_storage)):
                    raise ValueError(f"{pfx}: in-place add conflicts with dtype, overlapping or saved storage")
                ctx.g.emit(f"{pfx}(inplace)", module=module, inputs=[a.block_id, b.block_id])
                ctx.tensors[node.outputs[0]] = TensorState(a.block_id, a.shape, a.dtype, a.requires_grad or b.requires_grad,
                                                          a.stride, a.storage_offset)
            else:
                bid = ctx.g.temp(pfx, ctx.nbytes(a.shape, a.dtype), module=module, inputs=[a.block_id, b.block_id], shape=a.shape, dtype=a.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, a.shape, a.dtype, requires_grad=a.requires_grad or b.requires_grad)

        elif op == "cast":
            x = ctx.tensors[node.inputs[0]]
            target_dt = (ctx.tensors[node.attrs["dtype_from"]].dtype if "dtype_from" in node.attrs
                         else ctx.resolve_dtype(str(node.attrs["dtype"])))
            extra["target_dtype"] = target_dt
            if target_dt == x.dtype:
                ctx.g.emit(f"{pfx}(noop)", module=module, inputs=[x.block_id])
                ctx.tensors[node.outputs[0]] = x
            else:
                bid = ctx.g.temp(pfx, ctx.nbytes(x.shape, target_dt), module=module, inputs=[x.block_id], shape=x.shape, dtype=target_dt)
                ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, target_dt, x.requires_grad,
                                                          preserved_strides(x.shape, x.stride))

        elif op == "softmax":
            x = ctx.tensors[node.inputs[0]]
            up_dt = node.attrs.get("upcast_dtype", "fp32")
            out_dt = ctx.resolve_dtype(str(up_dt)) if up_dt else x.dtype
            bid = ctx.g.temp(f"{pfx}.softmax", ctx.nbytes(x.shape, out_dt), module=module, inputs=[x.block_id], shape=x.shape, dtype=out_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, out_dt, requires_grad=x.requires_grad)
            saved = [bid] if bid is not None else []

        elif op == "index_select_tokens":
            from .index_score import forward
            forward(ctx, node, module, pfx, w_ids)
        elif op == "index_mask":
            ids = ctx.tensors[node.inputs[0]]
            if len(ids.shape) != 3 or ids.dtype not in ("int32", "int64"):
                raise ValueError(f"{pfx}: expected integer indices [batch, sequence, top-k]")
            batch, seq, _ = ids.shape
            shape = (batch, 1, seq, seq)
            bid = ctx.g.temp(pfx, ctx.nbytes(shape, "bool"), inputs=[ids.block_id],
                             module=module, shape=shape, dtype="bool")
            ctx.tensors[node.outputs[0]] = TensorState(bid, shape, "bool", False)
        elif op == "flash_attention":
            q = ctx.tensors[node.inputs[0]]
            k = ctx.tensors[node.inputs[1]]
            v = ctx.tensors[node.inputs[2]]
            if len(q.shape) == 4:
                b_sz, nh, s_len, _ = q.shape
                if (len(k.shape) != 4 or len(v.shape) != 4 or k.shape[:3] != v.shape[:3]
                        or b_sz != k.shape[0] or nh % k.shape[1] or q.shape[-1] != k.shape[-1]):
                    raise ValueError(f"{pfx}: incompatible attention shapes {q.shape}, {k.shape}, {v.shape}")
            elif len(q.shape) == 3:
                b_sz, s_len, _ = q.shape
                nh = int(node.attrs.get("num_heads", 1))
                if (nh <= 0 or len(k.shape) != 3 or len(v.shape) != 3 or k.shape[:2] != v.shape[:2]
                        or k.shape[0] != b_sz or any(t.shape[-1] % nh for t in (q, k, v))):
                    raise ValueError(f"{pfx}: inconsistent packed attention shapes for {nh} heads")
            else:
                b_sz = 1
                s_len = q.shape[0]
                nh = int(node.attrs.get("num_heads", 1))
            # Attention produces one value vector per query head. Packed MLA
            # can have a different value width from the query/key width.
            from .hardware import attention_stats
            rule = attention_stats(ctx.g.backend.config, ctx.plan, q.shape, k.shape, v.shape, nh)
            if not rule and ((ctx.g.backend.contracts and contracts._shape_cost(
                    ctx, node, "flash_attention", "forward") is not None)
                             or (op in ctx.g.backend.profile_ops
                              and descriptor(ctx, node, "forward") in ctx.g.backend.operator_records)
                             or (ctx.g.backend.workspace_audit and modeled(ctx, node, "forward") is not None)):
                rule = dict(fp32_lanes=8, saved_stats=["softmaxMax", "softmaxSum"])
            out_shape = (*q.shape[:-1], v.shape[-1])
            mask_ids = []
            if len(node.inputs) > 3:
                mask = ctx.tensors[node.inputs[3]]
                if (len(node.inputs) != 4 or len(q.shape) != 4 or mask.requires_grad
                        or mask.shape != (b_sz, 1, s_len, k.shape[2]) or mask.dtype != "bool"):
                    raise ValueError(f"{pfx}: unsupported flash mask")
                mask_ids.append(mask.block_id)
            stat_shape = (b_sz, nh, s_len, rule["fp32_lanes"]) if rule else (b_sz, nh, s_len)
            stats = rule["saved_stats"] if rule else ["softmax_lse"]
            *stat_ids, out_id = ctx.g.emit(
                f"{pfx}.flash",
                module=module,
                inputs=[q.block_id, k.block_id, v.block_id, *mask_ids],
                outputs=[
                    *((f"{pfx}.{name}", "activation", ctx.nbytes(stat_shape, "fp32"), stat_shape, "fp32")
                      for name in stats),
                    (f"{pfx}.out", "activation", ctx.nbytes(out_shape, c_dt), out_shape, c_dt),
                ],
            )
            ctx.tensors[node.outputs[0]] = TensorState(out_id, out_shape, c_dt, requires_grad=True)
            saved = [tid for tid in (q.block_id, k.block_id, v.block_id, out_id, *stat_ids, *mask_ids)
                     if tid is not None]

        elif op == "cross_entropy" and node.attrs.get("vocab_parallel"):
            saved, extra = _vocab_loss(ctx, node, module, pfx)

        elif op == "cross_entropy":
            logits = ctx.tensors[node.inputs[0]]
            labels = ctx.tensors[node.inputs[1]]
            if logits.shape[:-1] != labels.shape and logits.shape != labels.shape:
                raise ValueError(f"{pfx}: logits and labels do not align: {logits.shape}, {labels.shape}")
            up_dt = ctx.resolve_dtype(str(node.attrs.get("upcast_dtype", "fp32")))
            rel_logits = bool(node.attrs.get("release_logits_before_backward", False))
            if rel_logits and logits.block_id is not None and logits.dtype != up_dt:
                ctx.g.blocks[logits.block_id].pinned = True
            if logits.dtype != up_dt:
                up_id = ctx.g.temp(f"{pfx}.logits.float", ctx.nbytes(logits.shape, up_dt), module=module, inputs=[logits.block_id], category="logits", shape=logits.shape, dtype=up_dt)
            else:
                up_id = logits.block_id
            probs_id = ctx.g.temp(f"{pfx}.log_softmax.forward", ctx.nbytes(logits.shape, up_dt), module=module, inputs=[up_id], category="loss_buf", shape=logits.shape, dtype=up_dt)
            loss_id = ctx.g.temp(f"{pfx}.nll_loss.forward", 4, module=module, inputs=[probs_id, labels.block_id], category="loss_buf", shape=(1,), dtype="fp32")
            if rel_logits and logits.block_id is not None and logits.dtype != up_dt:
                ctx.g.release("loss.release_logits", [logits.block_id], module=module, external=True)
            ctx.tensors[node.outputs[0]] = TensorState(loss_id, (1,), "fp32", requires_grad=False)
            saved = [tid for tid in (probs_id, loss_id, labels.block_id) if tid is not None]
            if not rel_logits and logits.block_id is not None and logits.dtype != up_dt:
                saved.append(logits.block_id)
            extra = {"probs_id": probs_id, "loss_id": loss_id, "labels_id": labels.block_id, "logits_shape": logits.shape, "logits_dtype": logits.dtype, "up_dt": up_dt, "rel_logits": rel_logits, "kept_logits_id": None if rel_logits or logits.dtype == up_dt else logits.block_id}

        elif op == "chunked_cross_entropy":
            hidden = ctx.tensors[node.inputs[0]]
            labels = ctx.tensors[node.inputs[1]]
            w_shape = ctx.effective_param_shape(node.params[0])
            if hidden.shape[-1] != w_shape[1] or hidden.shape[:-1] != labels.shape:
                raise ValueError(f"{pfx}: incompatible chunked loss inputs")
            tokens = max(1, ctx.numel(hidden.shape[:-1]))
            vocab = w_shape[0]
            if "tile_schedule" in node.attrs:
                saved, extra = _vocab_tiled_forward(ctx, node, pfx, module, w_ids, hidden, labels, tokens, vocab)
                if ctx.g.backend.workspace_audit and not (
                        ctx.g.backend.contracts and contracts.schedule(ctx, node, "forward", event_start)):
                    ctx.g.backend.workspace_audit.mark(op, "forward", "explicit_tiles_scratch_unknown")
                return OpSavedState(node=node, saved_ids=saved, extra=extra)
            tile_tokens = int(node.attrs.get("tile_tokens", 128))
            if tile_tokens <= 0:
                raise ValueError("tile_tokens must be positive")
            tile_n = min(tokens, tile_tokens)
            loss_id, tile_id = ctx.g.emit(
                f"{pfx}.chunked_cce.forward",
                module=module,
                inputs=[hidden.block_id, *w_ids, labels.block_id],
                outputs=[
                    (f"{pfx}.cce.loss", "loss_buf", 4, (1,), "fp32"),
                    (f"{pfx}.cce.tile", "loss_buf", tile_n * vocab * 4, (tile_n, vocab), "fp32"),
                ],
            )
            ctx.tensors[node.outputs[0]] = TensorState(loss_id, (1,), "fp32", requires_grad=False)
            saved = [tid for tid in (hidden.block_id, labels.block_id, loss_id, tile_id) if tid is not None]
            if node.attrs.get("_vocab_parallel"):
                # Each token tile reduces the maximum, exponential sum and target logit.
                for statistic in ("max", "sum", "target"):
                    ctx.g.temp(f"tp.all_reduce.ce.{statistic}", tile_n * 4, module=module, inputs=[tile_id],
                               category="comm_buffer", shape=(tile_n,), dtype="fp32", external=True)
            extra = {"tile_shape": (tile_n, vocab), "loss_id": loss_id}

        elif op == "square_mean_loss":
            x = ctx.tensors[node.inputs[0]]
            bid = ctx.g.temp(f"{pfx}.loss.square_mean", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[x.block_id], category="loss_buf", shape=x.shape, dtype=x.dtype)
            ctx.tensors[node.outputs[0]] = TensorState(bid, x.shape, x.dtype, requires_grad=False)
            saved = [bid] if bid is not None else []

        elif op == "grouped_matmul":
            x = ctx.tensors[node.inputs[0]]
            w_shape = ctx.effective_param_shape(node.params[0])
            top_k = int(node.attrs.get("top_k", 1))
            out_dim = int(node.attrs.get("out_dim", w_shape[1] if len(w_shape) >= 2 else x.shape[-1]))
            if len(x.shape) == 2 and top_k > 1 and not node.attrs.get("already_routed", False):
                out_shape = (x.shape[0] * top_k, out_dim)
            else:
                out_shape = (*x.shape[:-1], out_dim)
            bid = ctx.g.temp(pfx, ctx.nbytes(out_shape, c_dt), module=module, inputs=[x.block_id, *w_ids], shape=out_shape, dtype=c_dt)
            ctx.tensors[node.outputs[0]] = TensorState(bid, out_shape, c_dt, requires_grad=True)
            saved = [x.block_id] if x.block_id is not None else []

        elif op == "ep_all_to_all":
            x = ctx.tensors[node.inputs[0]]
            shape = x.shape
            source = x.block_id
            if "_ep_rows" in node.attrs:
                sent, received = node.attrs["_ep_rows"]
                if len(x.shape) != 2 or x.shape[0] != sent:
                    raise UnmodeledConfiguration(f"{pfx}: EP split does not match routed input {x.shape}")
                shape = (received, x.shape[1])
            elif "_ep_bound" in node.attrs:
                info = node.attrs["_ep_bound"]
                k = info["top_k"]
                if len(x.shape) != 2 or x.shape[0] <= 0:
                    raise UnmodeledConfiguration(f"{pfx}: expected nonempty EP row matrix")
                sent = x.shape[0]
                if info["pack"]:
                    sent *= k
                    packed = extra["packed"] = (sent, x.shape[1])
                    source = ctx.g.temp(pfx + ".pack", ctx.nbytes(packed, x.dtype), inputs=[source],
                                        module=module, shape=packed, dtype=x.dtype)
                if k and sent % k:
                    raise UnmodeledConfiguration(f"{pfx}: routed rows must be divisible by top-k")
                group_rows = ctx.plan.ep_size * sent
                received = group_rows // k * min(k, info["local_experts"]) if k else group_rows
                ctx.g.ep_dispatches[node.id] = dict(
                    top_k=k, local_experts=info["local_experts"], total_experts=info["total_experts"],
                    sent_rows=sent, group_rows=group_rows, max_received_rows=received,
                    rule="distinct_top_k" if k else "all_rows")
                shape = (received, x.shape[1])
            elif "_ep_return" in node.attrs:
                dispatch = ctx.g.ep_dispatches[node.attrs["_ep_return"]]
                if len(x.shape) != 2 or x.shape[0] != dispatch["max_received_rows"]:
                    raise UnmodeledConfiguration(f"{pfx}: expert output changed routed row count")
                shape = (dispatch["sent_rows"], x.shape[1])
            if ctx.ep_runtime is not None and ctx.plan.ep_size > 1:
                bid = ctx.ep_runtime.all_to_all(pfx, module, source, ctx.nbytes(shape, x.dtype), shape, x.dtype)
                ctx.tensors[node.outputs[0]] = TensorState(bid, shape, x.dtype, requires_grad=x.requires_grad)
            else:
                ctx.tensors[node.outputs[0]] = TensorState(x.block_id, shape, x.dtype, requires_grad=x.requires_grad)

        elif op == "custom_op":
            out_specs = node.attrs.get("outputs", [])
            if not out_specs:
                raise ValueError(f"custom_op {node.id!r} requires attrs['outputs']")
            missing = set(node.inputs) - ctx.tensors.keys()
            if missing:
                raise ValueError(f"{node.id}: missing custom operation inputs {sorted(missing)}")
            in_ids = [ctx.tensors[n].block_id for n in node.inputs]
            emit_outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
            for spec in out_specs:
                dt = ctx.resolve_dtype(str(spec.get("dtype", c_dt)))
                shp = tuple(int(d) for d in spec["shape"])
                cat = str(spec.get("category", "activation"))
                emit_outs.append((str(spec["name"]), cat, ctx.nbytes(shp, dt), shp, dt))
            bids = ctx.g.emit(pfx, module=module, inputs=[*in_ids, *w_ids, *b_ids], outputs=emit_outs)
            for idx_o, spec in enumerate(out_specs):
                oname = str(spec["name"])
                dt = ctx.resolve_dtype(str(spec.get("dtype", c_dt)))
                shp = tuple(int(d) for d in spec["shape"])
                rg = bool(spec.get("requires_grad", True))
                ctx.tensors[oname] = TensorState(bids[idx_o], shp, dt, requires_grad=rg)
            save_in = set(node.attrs.get("save_inputs", node.inputs))
            save_out = set(node.attrs.get("save_outputs", ()))
            for n in node.inputs:
                if n in save_in and n in ctx.tensors and ctx.tensors[n].block_id is not None:
                    saved.append(ctx.tensors[n].block_id)  # type: ignore[arg-type]
            for oname in save_out:
                if oname in ctx.tensors and ctx.tensors[oname].block_id is not None:
                    saved.append(ctx.tensors[oname].block_id)  # type: ignore[arg-type]

        else:
            raise ValueError(f"Unsupported built-in op {op!r} in node {node.id!r}")

        if ctx.g.auto_cp and op in ("cross_entropy", "chunked_cross_entropy", "square_mean_loss"):
            ctx.g.emit(f"cp.all_reduce.loss.{pfx}", module=module, inputs=[ctx.tensors[node.outputs[0]].block_id],
                       external=True)
        if op in MATRIX_OPS or (op == "flash_attention" and ctx.g.backend.config.get("flash_attention_api")):
            bid = ctx.tensors[node.outputs[0]].block_id
            if bid is not None:
                _matrix_scratch(ctx, node, "forward", ctx.g.blocks[bid].born_event)
        elif ctx.g.backend.operator_records or ctx.g.backend.workspace_audit:
            apply_scratch(ctx, node, "forward", event_start)
        if not node.attrs.get("_sp_scatter") and (node.attrs.get("_tp_axis") == "row"
                                                 or (op == "embedding" and node.attrs.get("_tp_axis") == "col")):
            ctx.g.emit(f"tp.all_reduce.{pfx}", module=module, inputs=[ctx.tensors[node.outputs[0]].block_id],
                       external=True)
        for rname in node.release_inputs_after_forward:
            t = ctx.tensors.get(rname)
            if t is not None and t.block_id is not None and not ctx.g.blocks[t.block_id].resident:
                if ctx.g.blocks[t.block_id].pinned and not ctx.g.blocks[t.block_id].released:
                    ctx.g.release(f"{pfx}.release.{rname}", [t.block_id], module=module, external=True)

        if not ctx.plan.inference_only:
            ctx.saved_storage.update(saved)
        return OpSavedState(node=node, saved_ids=saved, extra=extra)
    finally:
        ctx.g.phase = prev_phase


def emit_backward(ctx: GraphExecContext, state: OpSavedState, *, module: str) -> None:
    """Emit reverse-mode AD events consuming `state` and propagating gradients to inputs/params."""
    start = len(ctx.g.events)
    _backward(ctx, state, module=module)
    if ((ctx.g.backend.operator_records or ctx.g.backend.workspace_audit) and state.node.op not in MATRIX_OPS
            and state.node.op != "embedding" and len(ctx.g.events) > start
            and not (state.node.op == "flash_attention" and ctx.g.backend.config.get("flash_attention_api"))):
        apply_scratch(ctx, state.node, "backward", start)


def _backward(ctx: GraphExecContext, state: OpSavedState, *, module: str) -> None:
    node = state.node
    op = node.op
    pfx = node.id
    c_dt = ctx.plan.compute_dtype
    w_ids = ctx.active_weight_inputs(node.params)

    if op in ("cross_entropy", "chunked_cross_entropy", "square_mean_loss"):
        ctx.g.phase = "backward"
        if op == "cross_entropy" and "local_probs" in state.extra:
            x = ctx.tensors[node.inputs[0]]
            ctx.g.emit(f"{pfx}.local_softmax_grad_inplace", module=module, inputs=state.saved_ids)
            dx = state.extra["local_probs"]
            if x.dtype != "fp32":
                dx = ctx.g.temp(f"{pfx}.local_grad_cast", ctx.nbytes(x.shape, x.dtype), module=module,
                                inputs=[dx], category="logits", shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
            return
        if op == "cross_entropy":
            ex = state.extra
            l_shape = ex["logits_shape"]
            l_dt = ex["logits_dtype"]
            up_dt = ex["up_dt"]
            dp = ctx.g.temp(
                f"{pfx}.nll_loss.backward",
                ctx.nbytes(l_shape, up_dt),
                module=module,
                inputs=[ex["loss_id"], ex["labels_id"]],
                category="loss_buf",
                shape=l_shape,
                dtype=up_dt,
            )
            dl_ins = [dp, ex["probs_id"]]
            if ex.get("kept_logits_id") is not None:
                dl_ins.append(ex["kept_logits_id"])
            dl = ctx.g.temp(
                "log_softmax.backward",
                ctx.nbytes(l_shape, up_dt),
                module=module,
                inputs=dl_ins,
                category="loss_buf",
                shape=l_shape,
                dtype=up_dt,
            )
            if l_dt != up_dt:
                dl_cast = ctx.g.temp(
                    f"{pfx}.logits.cast_backward",
                    ctx.nbytes(l_shape, l_dt),
                    module=module,
                    inputs=[dl],
                    category="logits",
                    shape=l_shape,
                    dtype=l_dt,
                )
            else:
                dl_cast = dl
            ctx.accumulate_tensor_grad(node.inputs[0], dl_cast, module)
            return

        if op == "chunked_cross_entropy":
            if "schedule" in state.extra:
                _vocab_tiled_backward(ctx, state, module, w_ids)
                return
            hidden = ctx.tensors[node.inputs[0]]
            t_shape = state.extra["tile_shape"]
            t_bytes = ctx.nbytes(t_shape, "fp32")
            dual_dw = bool(node.attrs.get("dual_dw_buffer", False))
            outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = [
                ("head.dx", "activation", ctx.nbytes(hidden.shape, hidden.dtype), hidden.shape, hidden.dtype),
                ("cce.logits_tile", "loss_buf", t_bytes, t_shape, "fp32"),
                ("cce.probs_tile", "loss_buf", t_bytes, t_shape, "fp32"),
                ("cce.dlogits_tile", "loss_buf", t_bytes, t_shape, "fp32"),
            ]
            targets = ctx.param_grad_targets(node.params)
            grad_start = len(outs)
            for owner_name, _, gshape, gbytes in targets:
                outs.append((f"{pfx}.{owner_name}.dw", "full_grad", gbytes, gshape, c_dt))
                if dual_dw:
                    outs.append((f"{pfx}.{owner_name}.dw_accumulator", "loss_buf", gbytes, gshape, c_dt))

            emitted = ctx.g.emit(
                "chunked_cce.backward",
                module=module,
                inputs=[*state.saved_ids, *w_ids],
                outputs=outs,
            )
            if node.attrs.get("_vocab_parallel"):
                ctx.g.emit("tp.all_reduce.ce.dx", module=module, inputs=[emitted[0]], external=True)
            ctx.accumulate_tensor_grad(node.inputs[0], emitted[0], module)
            step_g = 2 if dual_dw else 1
            for idx_g, (owner_name, unit_name, _, _) in enumerate(targets):
                gbid = emitted[grad_start + idx_g * step_g]
                ctx.g.blocks[gbid].pinned = True
                ctx.record_param_grad(unit_name, owner_name, gbid, module)
            return

        # square_mean_loss
        x = ctx.tensors[node.inputs[0]]
        dx = ctx.g.temp("loss.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=state.saved_ids, shape=x.shape, dtype=x.dtype)
        ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "autograd":
        from .autograd_ir import backward
        return backward(ctx, state, module)
    if op == "split":
        grads = [ctx.grads.pop(name, None) for name in node.outputs]
        x = ctx.tensors[node.inputs[0]]
        if any(g is not None for g in grads) and x.requires_grad:
            for i, grad in enumerate(grads):
                if grad is None:
                    t = ctx.tensors[node.outputs[i]]
                    grads[i] = ctx.g.temp(f"{pfx}.zero.{i}", ctx.nbytes(t.shape, t.dtype),
                                          module=module, shape=t.shape, dtype=t.dtype)
            dx = ctx.g.temp(f"{pfx}.backward.cat", ctx.nbytes(x.shape, x.dtype), inputs=grads,
                            module=module, shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "custom_op":
        d_outs = [ctx.grads.pop(oname, None) for oname in node.outputs]
        if all(g is None for g in d_outs):
            return
        dx_shapes = node.attrs.get("dx_shapes", {})
        dx_specs: List[Tuple[str, Tuple[int, ...], str]] = []
        for in_name in node.inputs:
            t = ctx.tensors.get(in_name)
            if t is None or not t.requires_grad:
                continue
            shp = tuple(int(d) for d in dx_shapes[in_name]) if in_name in dx_shapes else t.shape
            dx_specs.append((in_name, shp, t.dtype))
        extra_outs = []
        for tspec in node.attrs.get("backward_temps", []):
            dt = ctx.resolve_dtype(str(tspec.get("dtype", c_dt)))
            shp = tuple(int(d) for d in tspec["shape"])
            cat = str(tspec.get("category", "activation"))
            extra_outs.append((str(tspec["name"]), cat, ctx.nbytes(shp, dt), shp, dt))
        _emit_param_grads_for_node(
            ctx, node, module, pfx, [g for g in d_outs if g is not None] + [*state.saved_ids, *w_ids], extra_outs, dx_specs
        )
        return

    out_name = node.outputs[0]
    d_out = ctx.grads.pop(out_name, None)
    if d_out is None:
        return
    if state.extra.get("rotary"):
        return contracts.rotary_grad(ctx, node, module, d_out, state.saved_ids)
    if op == "chunk_delta":
        from .delta_scan import backward
        return backward(ctx, state, module, d_out)
    if op == "delta_decay":
        x = ctx.tensors[node.inputs[0]]
        _emit_param_grads_for_node(ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], [],
                                   [(node.inputs[0], x.shape, x.dtype)])
        return

    if op in ("topk", "gather_rows", "sum_dim", "mean_dim"):
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            dx = d_out
            if op != "sum_dim":
                action = ".backward.scale" if op == "mean_dim" else ".backward.scatter"
                dx = ctx.g.temp(pfx + action, ctx.nbytes(x.shape, x.dtype), module=module,
                                inputs=[d_out, *state.saved_ids], shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return
    if op == "sp_reduce_scatter":
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            dx = ctx.g.temp(f"sp.all_gather.dx.{node.outputs[0]}", ctx.nbytes(x.shape, x.dtype),
                            module=module, inputs=[d_out], category="comm_buffer", shape=x.shape,
                            dtype=x.dtype, external=True)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return
    if op == "cp_exchange":
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            dx = ctx.g.temp(f"{pfx}.backward", ctx.nbytes(x.shape, x.dtype), module=module,
                            inputs=[d_out], category="comm_buffer", shape=x.shape, dtype=x.dtype, external=True)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "parallel_gather":
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            # CP consumes distinct queries on each rank. Replicated full-vocabulary
            # losses in TP only need to select their own logit gradient shard.
            action = "cp.reduce_scatter" if node.attrs["group"] == "cp" else "tp.split"
            dx = ctx.g.temp(f"{action}.{node.id}", ctx.nbytes(x.shape, x.dtype), module=module,
                            inputs=[d_out], category="comm_buffer", shape=x.shape, dtype=x.dtype, external=True)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "weight_mul":
        x = ctx.tensors[node.inputs[0]]
        _emit_param_grads_for_node(ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], [],
                                   [(node.inputs[0], x.shape, x.dtype)] if x.requires_grad else [])
        return

    if op in ("dropout", "clone", "mul", "scalar_pointwise", "square", "rsqrt", "mean_last", "signed_sqrt"):
        for idx, name in enumerate(node.inputs):
            x = ctx.tensors[name]
            if not x.requires_grad:
                continue
            dx = d_out
            if not (op == "clone" or (op == "dropout" and not state.extra["active"])
                    or (op == "scalar_pointwise" and node.attrs.get("identity_grad"))):
                shape = ctx.tensors[out_name].shape if op == "mul" else x.shape
                dx = ctx.g.temp(f"{pfx}.backward.{idx}", ctx.nbytes(shape, x.dtype), module=module,
                                inputs=[d_out, *state.saved_ids], shape=shape, dtype=x.dtype)
                if shape != x.shape:
                    suffix = f".{idx}" if ctx.g.backend.contracts else ""
                    dx = ctx.g.temp(f"{pfx}.sum_to_size{suffix}", ctx.nbytes(x.shape, x.dtype), module=module,
                                    inputs=[dx], shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(name, dx, module)
        return

    if op == "expand":
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            dx = d_out
            if ctx.numel(x.shape) != ctx.numel(ctx.tensors[out_name].shape):
                dx = ctx.g.temp(f"{pfx}.sum_to_size", ctx.nbytes(x.shape, x.dtype), module=module,
                                inputs=[d_out], shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op in ("flatten", "view", "reshape", "transpose", "permute", "slice", "contiguous"):
        x = ctx.tensors[node.inputs[0]]
        if x.requires_grad:
            if op == "slice" and node.attrs.get("scatter_backward"):
                dx = ctx.g.temp(f"{pfx}.backward.scatter", ctx.nbytes(x.shape, x.dtype), module=module,
                                inputs=[d_out], shape=x.shape, dtype=x.dtype)
            else:
                ctx.g.emit(f"{pfx}.backward(view)", module=module, inputs=[d_out])
                dx = d_out
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "repeat_kv":
        x = ctx.tensors[node.inputs[0]]
        if not x.requires_grad:
            return
        n_heads = int(node.attrs["num_heads"])
        n_kv = int(node.attrs["num_kv_heads"])
        if n_heads == n_kv:
            ctx.g.emit(f"{pfx}.backward(noop)", module=module, inputs=[d_out])
            ctx.accumulate_tensor_grad(node.inputs[0], d_out, module)
        else:
            dx = ctx.g.temp(f"{pfx}.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[d_out], shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "cat":
        sizes: List[int] = state.extra["split_sizes"]
        if len(sizes) <= 1:
            ctx.accumulate_tensor_grad(node.inputs[0], d_out, module)
        else:
            ctx.g.emit(f"{pfx}.backward(split)", module=module, inputs=[d_out])
            for in_name in node.inputs:
                t = ctx.tensors[in_name]
                if t.requires_grad:
                    ctx.accumulate_tensor_grad(in_name, d_out, module)
        return

    if op == "add":
        ctx.g.emit(f"{pfx}.backward(add)", module=module, inputs=[d_out])
        ctx.accumulate_tensor_grad(node.inputs[0], d_out, module)
        ctx.accumulate_tensor_grad(node.inputs[1], d_out, module)
        return

    if op == "cast":
        x = ctx.tensors[node.inputs[0]]
        target_dt = state.extra["target_dtype"]
        if target_dt == x.dtype:
            ctx.accumulate_tensor_grad(node.inputs[0], d_out, module)
        else:
            dx = ctx.g.temp(f"{pfx}.cast.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[d_out], shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "softmax":
        x = ctx.tensors[node.inputs[0]]
        out_dt = ctx.g.blocks[state.saved_ids[0]].dtype if state.saved_ids else x.dtype
        dx = ctx.g.temp(f"{pfx}.softmax.backward", ctx.nbytes(x.shape, out_dt), module=module, inputs=[d_out, *state.saved_ids], shape=x.shape, dtype=out_dt)
        if x.dtype != out_dt and ((op in ctx.g.backend.profile_ops
                                   and descriptor(ctx, node, "backward") in ctx.g.backend.operator_records)
                                  or (ctx.g.backend.contracts and x.dtype in ("bf16", "fp32"))
                                  or (ctx.g.backend.workspace_audit and modeled(ctx, node, "backward") is not None)):
            dx = ctx.g.temp(f"{pfx}.softmax.cast_backward", ctx.nbytes(x.shape, x.dtype), module=module,
                            inputs=[dx], shape=x.shape, dtype=x.dtype)
        ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op in ("relu", "silu", "gelu", "sigmoid"):
        x = ctx.tensors[node.inputs[0]]
        if op == "relu" and bool(node.attrs.get("inplace", False)):
            dx = ctx.g.temp(f"{pfx}.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[d_out, *state.saved_ids], shape=x.shape, dtype=x.dtype)
        else:
            dx = ctx.g.temp(f"{pfx}.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[d_out, *state.saved_ids], shape=x.shape, dtype=x.dtype)
        ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "silu_mul":
        g_t = ctx.tensors[node.inputs[0]]
        u_t = ctx.tensors[node.inputs[1]]
        outs = []
        if g_t.requires_grad:
            outs.append((f"{pfx}.d_gate", "activation", ctx.nbytes(g_t.shape, g_t.dtype), g_t.shape, g_t.dtype))
        if u_t.requires_grad:
            outs.append((f"{pfx}.d_up", "activation", ctx.nbytes(u_t.shape, u_t.dtype), u_t.shape, u_t.dtype))
        if outs:
            emitted = ctx.g.emit(f"{pfx}.backward", module=module, inputs=[d_out, *state.saved_ids], outputs=outs)
            idx = 0
            if g_t.requires_grad:
                ctx.accumulate_tensor_grad(node.inputs[0], emitted[idx], module)
                idx += 1
            if u_t.requires_grad:
                ctx.accumulate_tensor_grad(node.inputs[1], emitted[idx], module)
        return

    if op in ("matmul", "bmm"):
        a = ctx.tensors[node.inputs[0]]
        b = ctx.tensors[node.inputs[1]]
        outs = []
        if a.requires_grad:
            outs.append((f"{pfx}.da", "activation", ctx.nbytes(a.shape, a.dtype), a.shape, a.dtype))
        if b.requires_grad:
            outs.append((f"{pfx}.db", "activation", ctx.nbytes(b.shape, b.dtype), b.shape, b.dtype))
        if outs:
            emitted = ctx.g.emit(f"{pfx}.backward", module=module, inputs=[d_out, *state.saved_ids], outputs=outs)
            idx = 0
            if a.requires_grad:
                ctx.accumulate_tensor_grad(node.inputs[0], emitted[idx], module)
                idx += 1
            if b.requires_grad:
                ctx.accumulate_tensor_grad(node.inputs[1], emitted[idx], module)
        return

    if op == "flash_attention":
        q, k, v = (ctx.tensors[n] for n in node.inputs[:3])
        outs = [
            (f"{pfx}.dq", "activation", ctx.nbytes(q.shape, q.dtype), q.shape, q.dtype),
            (f"{pfx}.dk", "activation", ctx.nbytes(k.shape, k.dtype), k.shape, k.dtype),
            (f"{pfx}.dv", "activation", ctx.nbytes(v.shape, v.dtype), v.shape, v.dtype),
        ]
        dq, dk, dv = ctx.g.emit(f"{pfx}.flash.backward", module=module, inputs=[d_out, *state.saved_ids], outputs=outs)
        if ctx.g.backend.config.get("flash_attention_api"):
            _matrix_scratch(ctx, node, "backward", len(ctx.g.events) - 1)
        ctx.accumulate_tensor_grad(node.inputs[0], dq, module)
        ctx.accumulate_tensor_grad(node.inputs[1], dk, module)
        ctx.accumulate_tensor_grad(node.inputs[2], dv, module)
        return

    if op in ("max_pool2d", "adaptive_avg_pool2d"):
        x = ctx.tensors[node.inputs[0]]
        dx = ctx.g.temp(f"{pfx}.backward", ctx.nbytes(x.shape, x.dtype), module=module, inputs=[d_out, *state.saved_ids], shape=x.shape, dtype=x.dtype)
        ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        return

    if op == "ep_all_to_all":
        x = ctx.tensors[node.inputs[0]]
        if ctx.ep_runtime is not None and ctx.plan.ep_size > 1:
            shape = state.extra.get("packed", x.shape)
            dx = ctx.ep_runtime.all_to_all(f"{pfx}.backward", module, d_out, ctx.nbytes(shape, x.dtype),
                                           shape, x.dtype)
            if "packed" in state.extra:
                dx = ctx.g.temp(pfx + ".unpack_grad", ctx.nbytes(x.shape, x.dtype), inputs=[dx],
                                module=module, shape=x.shape, dtype=x.dtype)
            ctx.accumulate_tensor_grad(node.inputs[0], dx, module)
        else:
            ctx.accumulate_tensor_grad(node.inputs[0], d_out, module)
        return

    if op == "rmsnorm":
        x = ctx.tensors[node.inputs[0]]
        up_dt = state.extra.get("upcast_dtype")
        extra_outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
        if up_dt:
            extra_outs = [
                (f"{pfx}.bwd.d_norm_{up_dt}", "activation", ctx.nbytes(x.shape, up_dt), x.shape, up_dt),
                (f"{pfx}.bwd.d_x_{up_dt}", "activation", ctx.nbytes(x.shape, up_dt), x.shape, up_dt),
            ]
        _emit_param_grads_for_node(
            ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], extra_outs, [(node.inputs[0], x.shape, x.dtype)]
        )
        return

    if op == "embedding":
        x = ctx.tensors[node.inputs[0]]
        extra_outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
        if c_dt in ("bf16", "fp16") and ctx.param_grad_targets(node.params):
            size = ctx.g.backend.embedding(ctx, node, len(ctx.g.events))
            if size:
                extra_outs.append((f"{pfx}.accum_workspace", "workspace", size, (size,), "uint8"))
        _emit_param_grads_for_node(
            ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], extra_outs, [(node.inputs[0], x.shape, x.dtype)]
        )
        return

    if op == "masked_scatter":
        for i in (0, 2):
            t = ctx.tensors[node.inputs[i]]
            if t.requires_grad:
                dx = ctx.g.temp(f"{pfx}.backward.{i}", ctx.nbytes(t.shape, t.dtype), module=module,
                                inputs=[d_out, *state.saved_ids], shape=t.shape, dtype=t.dtype)
                ctx.accumulate_tensor_grad(node.inputs[i], dx, module)
        return
    if op in ("group_linear", "stream_projection", "append_sink", "subtract_max", "divide_sum",
              "gather_last", "sqrt_softplus"):
        x = ctx.tensors[node.inputs[0]]
        _emit_param_grads_for_node(ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], [],
                                   [(node.inputs[0], x.shape, x.dtype)])
        return
    if op == "linear" and "_sp_tokens" in node.attrs:
        x = ctx.tensors[node.inputs[0]]
        inputs = [d_out, *w_ids]
        if ctx.param_grad_targets(node.params):
            gathered, _ = _sp_column_input(ctx, node, x, module, f"sp.all_gather.dw.{pfx}")
            inputs.append(gathered)
        if x.requires_grad:
            full = (x.shape[0], node.attrs["_sp_tokens"], x.shape[2])
            dx = ctx.g.temp(f"{pfx}.dgrad", ctx.nbytes(full, x.dtype), inputs=[d_out, *w_ids],
                            module=module, shape=full, dtype=x.dtype)
            shard = ctx.g.temp(f"sp.reduce_scatter.dx.{pfx}", ctx.nbytes(x.shape, x.dtype),
                               inputs=[dx], category="comm_buffer", module=module, shape=x.shape,
                               dtype=x.dtype, external=True)
            # The asynchronous scatter reads dx until the weight gradient finishes.
            inputs.extend((dx, shard))
        _emit_param_grads_for_node(ctx, node, module, pfx, inputs, [], [])
        if x.requires_grad:
            ctx.accumulate_tensor_grad(node.inputs[0], shard, module)
        return
    if op in ("linear", "conv2d", "conv3d", "conv1d", "batch_norm2d", "layer_norm"):
        x = ctx.tensors[node.inputs[0]]
        _emit_param_grads_for_node(
            ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], [], [(node.inputs[0], x.shape, x.dtype)]
        )
        return

    if op == "grouped_matmul":
        x = ctx.tensors[node.inputs[0]]
        extra_outs = []
        if bool(node.attrs.get("transpose_weight_in_backward", False)):
            w_shape = ctx.effective_param_shape(node.params[0])
            extra_outs.append((f"{pfx}.gmm_transpose", "workspace", ctx.nbytes(w_shape, c_dt), w_shape, c_dt))
        _emit_param_grads_for_node(
            ctx, node, module, pfx, [d_out, *state.saved_ids, *w_ids], extra_outs, [(node.inputs[0], x.shape, x.dtype)]
        )
        return

    raise ValueError(f"Unsupported built-in op backward for {op!r} in node {node.id!r}")
