"""Model-agnostic computation graph IR (`ModelGraphSpec`) and fluent `ModelGraphBuilder`."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .optimizer import UnmodeledConfiguration
from .schema import (
    BufferSpec,
    ModelManifest,
    ParameterSpec,
    eval_dim_expr,
    format_index_template,
    normalize_dtype,
    resolve_shape,
)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: str = "bf16"
    category: str = "input"
    requires_grad: bool = False
    pinned_for_step: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "category": self.category,
            "requires_grad": self.requires_grad,
            "pinned_for_step": self.pinned_for_step,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "TensorSpec":
        return cls(
            name=str(raw["name"]),
            shape=resolve_shape(raw["shape"], dims),
            dtype=str(raw.get("dtype", "bf16")),
            category=str(raw.get("category", "input")),
            requires_grad=bool(raw.get("requires_grad", False)),
            pinned_for_step=bool(raw.get("pinned_for_step", False)),
        )


@dataclass(frozen=True)
class OpNode:
    id: str
    op: str
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    params: Tuple[str, ...] = ()
    buffers: Tuple[str, ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)
    phase: Optional[str] = None
    release_inputs_after_forward: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "op": self.op,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
        }
        if self.params:
            d["params"] = list(self.params)
        if self.buffers:
            d["buffers"] = list(self.buffers)
        if self.attrs:
            d["attrs"] = dict(self.attrs)
        if self.phase is not None:
            d["phase"] = self.phase
        if self.release_inputs_after_forward:
            d["release_inputs_after_forward"] = list(self.release_inputs_after_forward)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "OpNode":
        attrs = dict(raw.get("attrs", {}))
        if dims:
            attrs = _resolve_attrs_dims(attrs, dims, raw["op"])
        return cls(
            id=str(raw["id"]),
            op=str(raw["op"]),
            inputs=tuple(str(x) for x in raw.get("inputs", ())),
            outputs=tuple(str(x) for x in raw.get("outputs", ())),
            params=tuple(str(x) for x in raw.get("params", ())),
            buffers=tuple(str(x) for x in raw.get("buffers", ())),
            attrs=attrs,
            phase=raw.get("phase"),
            release_inputs_after_forward=tuple(str(x) for x in raw.get("release_inputs_after_forward", ())),
        )


def _resolve_attrs_dims(attrs: Dict[str, Any], dims: Dict[str, int], op: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in attrs.items():
        if k == "shape" and isinstance(v, (list, tuple)):
            if op in ("view", "reshape", "expand"):
                # These operators interpret -1 against the runtime input shape.
                # Concrete tensor allocations must still reject negative sizes.
                out[k] = [eval_dim_expr(d, dims) for d in v]
                if any(d < -1 for d in out[k]) or (op != "expand" and out[k].count(-1) > 1):
                    raise ValueError(f"Invalid {op} target {out[k]}")
            else:
                out[k] = list(resolve_shape(v, dims))
        elif k == "outputs" and isinstance(v, list):
            resolved_outs = []
            for item in v:
                if isinstance(item, dict) and "shape" in item:
                    item_copy = dict(item)
                    item_copy["shape"] = list(resolve_shape(item_copy["shape"], dims))
                    resolved_outs.append(item_copy)
                else:
                    resolved_outs.append(item)
            out[k] = resolved_outs
        elif k == "backward_temps" and isinstance(v, list):
            resolved_temps = []
            for item in v:
                if isinstance(item, dict) and "shape" in item:
                    item_copy = dict(item)
                    item_copy["shape"] = list(resolve_shape(item_copy["shape"], dims))
                    resolved_temps.append(item_copy)
                else:
                    resolved_temps.append(item)
            out[k] = resolved_temps
        elif k in ("out_dim", "start", "end", "num_heads", "num_kv_heads") and isinstance(v, str):
            out[k] = eval_dim_expr(v, dims)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class ModuleBlock:
    name: str
    ops: Tuple[OpNode, ...]
    wrap_unit: Optional[str] = None
    checkpoint: bool = False
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    is_loss_block: bool = False
    pp_stage_group: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "wrap_unit": self.wrap_unit,
            "checkpoint": self.checkpoint,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "is_loss_block": self.is_loss_block,
            "ops": [op.to_dict() for op in self.ops],
        }
        if self.pp_stage_group is not None:
            d["pp_stage_group"] = self.pp_stage_group
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], dims: Optional[Dict[str, int]] = None) -> "ModuleBlock":
        ops = tuple(OpNode.from_dict(o, dims) for o in raw.get("ops", ()))
        return cls(
            name=str(raw["name"]),
            ops=ops,
            wrap_unit=raw.get("wrap_unit"),
            checkpoint=bool(raw.get("checkpoint", False)),
            inputs=tuple(str(x) for x in raw.get("inputs", ())),
            outputs=tuple(str(x) for x in raw.get("outputs", ())),
            is_loss_block=bool(raw.get("is_loss_block", False)),
            pp_stage_group=raw.get("pp_stage_group"),
        )


def _apply_string_replacements(obj: Any, repl: Dict[str, str]) -> Any:
    if isinstance(obj, str):
        return repl.get(obj, obj)
    if isinstance(obj, list):
        return [_apply_string_replacements(x, repl) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_apply_string_replacements(x, repl) for x in obj)
    if isinstance(obj, dict):
        return {k: _apply_string_replacements(v, repl) for k, v in obj.items()}
    return obj


def _expand_repeated_blocks(raw_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for blk in raw_blocks:
        rep = blk.get("repeat")
        if rep is None:
            if "blocks" in blk:
                raise ValueError("A block group requires repeat")
            out.append(blk)
            continue
        if isinstance(rep, int):
            count, var_name, start, first_repl = rep, "i", 0, {}
        elif isinstance(rep, dict):
            count = int(rep["count"])
            var_name = str(rep.get("index_var", "i"))
            start = int(rep.get("start", 0))
            first_repl = {str(k): str(v) for k, v in rep.get("first_replace", {}).items()}
        else:
            raise ValueError(f"Unsupported block repeat spec: {rep!r}")

        if "blocks" in blk:
            templates = blk["blocks"]
            if set(blk) != {"repeat", "blocks"} or not isinstance(templates, list) or not templates:
                raise ValueError("A repeat group must contain only repeat and a non-empty blocks list")
            if any(not isinstance(t, dict) or "repeat" in t or "blocks" in t for t in templates):
                raise ValueError("A repeat group requires plain ModuleBlocks, not nested groups or repeats")
        else:
            templates = [{k: v for k, v in blk.items() if k != "repeat"}]

        for idx in range(start, start + count):
            items = format_index_template(templates, var_name, idx)
            if idx == start and first_repl:
                items = _apply_string_replacements(items, first_repl)
            out.extend(items)
    return out


@dataclass(frozen=True)
class ModelGraphSpec:
    """Complete model-agnostic static manifest + ordered module-block computation graph."""

    manifest: ModelManifest
    inputs: Tuple[TensorSpec, ...]
    blocks: Tuple[ModuleBlock, ...]
    dims: Dict[str, int] = field(default_factory=dict)
    unknown_items: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "mempred-graph-v2",
            "dims": dict(self.dims),
            "manifest": self.manifest.to_dict(),
            "inputs": [t.to_dict() for t in self.inputs],
            "blocks": [b.to_dict() for b in self.blocks],
            "unknown_items": list(self.unknown_items),
        }

    def to_json(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ModelGraphSpec":
        dims = {str(k): int(v) for k, v in raw.get("dims", {}).items()}
        manifest = ModelManifest.from_dict(raw["manifest"], dims)
        inputs = tuple(TensorSpec.from_dict(t, dims) for t in raw.get("inputs", ()))
        for note in manifest.notes:
            if note.startswith("shape_guard="):
                name, axis, expected = json.loads(note.partition("=")[2])
                shape = next((t.shape for t in inputs if t.name == name), ())
                if not -len(shape) <= axis < len(shape) or shape[axis] != expected:
                    raise UnmodeledConfiguration(f"{name}: branch input changed. Regenerate the source graph.")
        expanded_blocks = _expand_repeated_blocks(list(raw.get("blocks", ())))
        blocks = tuple(ModuleBlock.from_dict(b, dims) for b in expanded_blocks)
        return cls(
            manifest=manifest,
            inputs=inputs,
            blocks=blocks,
            dims=dims,
            unknown_items=tuple(str(x) for x in raw.get("unknown_items", ())),
        )

    @classmethod
    def from_json(cls, path: Path) -> "ModelGraphSpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class _BlockRecorder:
    def __init__(
        self,
        name: str,
        wrap_unit: Optional[str],
        checkpoint: bool,
        inputs: Tuple[str, ...],
        outputs: Tuple[str, ...],
        is_loss_block: bool,
        pp_stage_group: Optional[str],
    ) -> None:
        self.name = name
        self.wrap_unit = wrap_unit
        self.checkpoint = checkpoint
        self.inputs = inputs
        self.outputs = outputs
        self.is_loss_block = is_loss_block
        self.pp_stage_group = pp_stage_group
        self.ops: List[OpNode] = []

    def to_block(self) -> ModuleBlock:
        outs = self.outputs
        if not outs and self.ops:
            outs = self.ops[-1].outputs
        return ModuleBlock(
            name=self.name,
            ops=tuple(self.ops),
            wrap_unit=self.wrap_unit,
            checkpoint=self.checkpoint,
            inputs=self.inputs,
            outputs=outs,
            is_loss_block=self.is_loss_block,
            pp_stage_group=self.pp_stage_group,
        )


class ModelGraphBuilder:
    """Fluent Python builder for constructing `ModelGraphSpec` directly from model source."""

    def __init__(self, name: str, dims: Optional[Dict[str, int]] = None) -> None:
        self.name = name
        self.dims: Dict[str, int] = dict(dims or {})
        self._params: List[ParameterSpec] = []
        self._buffers: List[BufferSpec] = []
        self._inputs: List[TensorSpec] = []
        self._blocks: List[ModuleBlock] = []
        self._source_files: List[str] = []
        self._source_overrides: List[str] = []
        self._notes: List[str] = []
        self._unknown_items: List[str] = []
        self._cur_block: Optional[_BlockRecorder] = None
        self._op_seq = 0

    def add_source_file(self, path: str) -> None:
        self._source_files.append(path)

    def add_source_override(self, note: str) -> None:
        self._source_overrides.append(note)

    def add_note(self, note: str) -> None:
        self._notes.append(note)

    def add_unknown(self, msg: str) -> None:
        self._unknown_items.append(msg)

    def add_param(
        self,
        name: str,
        module_group: str,
        shape: Sequence[int],
        *,
        dtype: str = "bf16",
        role: str = "weight",
        tied_to: Optional[str] = None,
        tp_axis: Optional[str] = None,
        is_expert: bool = False,
        trainable: bool = True,
        host_only: bool = False,
        quant_bits: Optional[int] = None,
        quant_group_size: Optional[int] = None,
    ) -> str:
        self._params.append(
            ParameterSpec(
                name=name,
                module_group=module_group,
                shape=tuple(int(d) for d in shape),
                dtype=dtype,
                role=role,
                tied_to=tied_to,
                tp_axis=tp_axis,
                is_expert=is_expert,
                trainable=trainable,
                host_only=host_only,
                quant_bits=quant_bits,
                quant_group_size=quant_group_size,
            )
        )
        return name

    def add_buffer(
        self,
        name: str,
        module_group: str,
        shape: Sequence[int],
        *,
        dtype: str = "fp32",
        persistent: bool = True,
        host_only: bool = False,
    ) -> str:
        self._buffers.append(
            BufferSpec(
                name=name,
                module_group=module_group,
                shape=tuple(int(d) for d in shape),
                dtype=dtype,
                persistent=persistent,
                host_only=host_only,
            )
        )
        return name

    def add_input(
        self,
        name: str,
        shape: Sequence[int],
        *,
        dtype: str = "bf16",
        category: str = "input",
        requires_grad: bool = False,
        pinned_for_step: bool = False,
    ) -> str:
        self._inputs.append(
            TensorSpec(
                name=name,
                shape=tuple(int(d) for d in shape),
                dtype=dtype,
                category=category,
                requires_grad=requires_grad,
                pinned_for_step=pinned_for_step,
            )
        )
        return name

    @contextmanager
    def block(
        self,
        name: str,
        *,
        wrap_unit: Optional[str] = None,
        checkpoint: bool = False,
        inputs: Sequence[str] = (),
        outputs: Sequence[str] = (),
        is_loss_block: bool = False,
        pp_stage_group: Optional[str] = None,
    ) -> Iterator[_BlockRecorder]:
        if self._cur_block is not None:
            raise RuntimeError(f"Nested blocks are not supported ({self._cur_block.name!r} already open)")
        rec = _BlockRecorder(
            name=name,
            wrap_unit=wrap_unit,
            checkpoint=checkpoint,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            is_loss_block=is_loss_block,
            pp_stage_group=pp_stage_group,
        )
        self._cur_block = rec
        try:
            yield rec
        finally:
            self._cur_block = None
            self._blocks.append(rec.to_block())

    def op(
        self,
        op_name: str,
        *,
        id: Optional[str] = None,
        inputs: Sequence[str] = (),
        outputs: Sequence[str] = (),
        params: Sequence[str] = (),
        buffers: Sequence[str] = (),
        attrs: Optional[Dict[str, Any]] = None,
        phase: Optional[str] = None,
        release_inputs_after_forward: Sequence[str] = (),
    ) -> Union[str, Tuple[str, ...]]:
        if self._cur_block is None:
            raise RuntimeError("Op must be emitted inside `with builder.block(...):`")
        self._op_seq += 1
        op_id = id or f"{self._cur_block.name}.{op_name}.{self._op_seq}"
        if not outputs:
            outputs = (f"{op_id}.out",)
        node = OpNode(
            id=op_id,
            op=op_name,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            params=tuple(params),
            buffers=tuple(buffers),
            attrs=dict(attrs or {}),
            phase=phase,
            release_inputs_after_forward=tuple(release_inputs_after_forward),
        )
        self._cur_block.ops.append(node)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    # Concise typed operator helpers
    def embedding(self, x: str, weight: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("embedding", id=id, inputs=(x,), params=(weight,), outputs=((out,) if out else ()))  # type: ignore[return-value]

    def linear(self, x: str, weight: str, bias: Optional[str] = None, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        ps = (weight, bias) if bias else (weight,)
        return self.op("linear", id=id, inputs=(x,), params=ps, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def matmul(
        self,
        a: str,
        b: str,
        *,
        transpose_a: bool = False,
        transpose_b: bool = False,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        attrs = {}
        if transpose_a:
            attrs["transpose_a"] = True
        if transpose_b:
            attrs["transpose_b"] = True
        return self.op("matmul", id=id, inputs=(a, b), attrs=attrs, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def conv2d(
        self,
        x: str,
        weight: str,
        bias: Optional[str] = None,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        ps = (weight, bias) if bias else (weight,)
        return self.op(
            "conv2d",
            id=id,
            inputs=(x,),
            params=ps,
            attrs={"stride": stride, "padding": padding, "dilation": dilation, "groups": groups},
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def conv1d(
        self,
        x: str,
        weight: str,
        bias: Optional[str] = None,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        slice_len: Optional[int] = None,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        ps = (weight, bias) if bias else (weight,)
        attrs: Dict[str, Any] = {"stride": stride, "padding": padding, "dilation": dilation, "groups": groups}
        if slice_len is not None:
            attrs["slice_len"] = slice_len
        return self.op("conv1d", id=id, inputs=(x,), params=ps, attrs=attrs, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def batch_norm2d(
        self,
        x: str,
        weight: str,
        bias: str,
        running_mean: str,
        running_var: str,
        num_batches_tracked: str,
        *,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        return self.op(
            "batch_norm2d",
            id=id,
            inputs=(x,),
            params=(weight, bias),
            buffers=(running_mean, running_var, num_batches_tracked),
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def max_pool2d(self, x: str, *, kernel_size: int = 3, stride: int = 2, padding: int = 1, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op(
            "max_pool2d",
            id=id,
            inputs=(x,),
            attrs={"kernel_size": kernel_size, "stride": stride, "padding": padding},
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def adaptive_avg_pool2d(self, x: str, *, output_size: Tuple[int, int] = (1, 1), id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op(
            "adaptive_avg_pool2d",
            id=id,
            inputs=(x,),
            attrs={"output_size": list(output_size)},
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def flatten(self, x: str, *, start_dim: int = 1, end_dim: int = -1, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("flatten", id=id, inputs=(x,), attrs={"start_dim": start_dim, "end_dim": end_dim}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def view(self, x: str, shape: Sequence[int], *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("view", id=id, inputs=(x,), attrs={"shape": list(shape)}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def reshape(self, x: str, shape: Sequence[int], *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("reshape", id=id, inputs=(x,), attrs={"shape": list(shape)}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def expand(self, x: str, shape: Sequence[int], *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("expand", id=id, inputs=(x,), attrs={"shape": list(shape)}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def transpose(self, x: str, dim0: int, dim1: int, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("transpose", id=id, inputs=(x,), attrs={"dim0": dim0, "dim1": dim1}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def permute(self, x: str, dims_order: Sequence[int], *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("permute", id=id, inputs=(x,), attrs={"dims": list(dims_order)}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def rmsnorm(self, x: str, weight: str, *, upcast_dtype: Optional[str] = "fp32", id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("rmsnorm", id=id, inputs=(x,), params=(weight,), attrs={"upcast_dtype": upcast_dtype}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def layer_norm(self, x: str, weight: str, bias: Optional[str] = None, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        ps = (weight, bias) if bias else (weight,)
        return self.op("layer_norm", id=id, inputs=(x,), params=ps, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def relu(self, x: str, *, inplace: bool = False, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("relu", id=id, inputs=(x,), attrs={"inplace": inplace}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def silu(self, x: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("silu", id=id, inputs=(x,), outputs=((out,) if out else ()))  # type: ignore[return-value]

    def gelu(self, x: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("gelu", id=id, inputs=(x,), outputs=((out,) if out else ()))  # type: ignore[return-value]

    def silu_mul(self, gate: str, up: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("silu_mul", id=id, inputs=(gate, up), outputs=((out,) if out else ()))  # type: ignore[return-value]

    def add(self, a: str, b: str, *, inplace: bool = False, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("add", id=id, inputs=(a, b), attrs={"inplace": inplace}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def cast(self, x: str, dtype: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("cast", id=id, inputs=(x,), attrs={"dtype": dtype}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def repeat_kv(self, x: str, num_heads: int, num_kv_heads: int, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op(
            "repeat_kv",
            id=id,
            inputs=(x,),
            attrs={"num_heads": num_heads, "num_kv_heads": num_kv_heads},
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def softmax(self, x: str, *, upcast_dtype: Optional[str] = "fp32", id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("softmax", id=id, inputs=(x,), attrs={"upcast_dtype": upcast_dtype}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def flash_attention(self, q: str, k: str, v: str, *, num_heads: Optional[int] = None, id: Optional[str] = None, out: Optional[str] = None) -> str:
        attrs = {"num_heads": num_heads} if num_heads is not None else {}
        return self.op("flash_attention", id=id, inputs=(q, k, v), attrs=attrs, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def cross_entropy(
        self,
        logits: str,
        labels: str,
        *,
        upcast_dtype: str = "fp32",
        release_logits_before_backward: bool = False,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        return self.op(
            "cross_entropy",
            id=id,
            inputs=(logits, labels),
            attrs={
                "upcast_dtype": upcast_dtype,
                "release_logits_before_backward": release_logits_before_backward,
            },
            phase="loss",
            release_inputs_after_forward=(logits,) if release_logits_before_backward else (),
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def chunked_cross_entropy(
        self,
        hidden: str,
        labels: str,
        lm_head_weight: str,
        *,
        tile_tokens: int = 128,
        dual_dw_buffer: bool = False,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        return self.op(
            "chunked_cross_entropy",
            id=id,
            inputs=(hidden, labels),
            params=(lm_head_weight,),
            attrs={"tile_tokens": tile_tokens, "dual_dw_buffer": dual_dw_buffer},
            phase="loss",
            outputs=((out,) if out else ()),
        )  # type: ignore[return-value]

    def square_mean_loss(self, x: str, *, id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("square_mean_loss", id=id, inputs=(x,), phase="loss", outputs=((out,) if out else ()))  # type: ignore[return-value]

    def grouped_matmul(
        self,
        x: str,
        expert_weight: str,
        *,
        top_k: int = 1,
        out_dim: Optional[int] = None,
        transpose_weight_in_backward: bool = False,
        id: Optional[str] = None,
        out: Optional[str] = None,
    ) -> str:
        attrs: Dict[str, Any] = {
            "top_k": top_k,
            "transpose_weight_in_backward": transpose_weight_in_backward,
        }
        if out_dim is not None:
            attrs["out_dim"] = out_dim
        return self.op("grouped_matmul", id=id, inputs=(x,), params=(expert_weight,), attrs=attrs, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def ep_all_to_all(self, x: str, *, direction: str = "dispatch", id: Optional[str] = None, out: Optional[str] = None) -> str:
        return self.op("ep_all_to_all", id=id, inputs=(x,), attrs={"direction": direction}, outputs=((out,) if out else ()))  # type: ignore[return-value]

    def custom_op(
        self,
        *,
        inputs: Sequence[str] = (),
        outputs_spec: Sequence[Dict[str, Any]],
        params: Sequence[str] = (),
        buffers: Sequence[str] = (),
        save_inputs: Sequence[str] = (),
        save_outputs: Sequence[str] = (),
        backward_temps: Sequence[Dict[str, Any]] = (),
        dx_shapes: Optional[Dict[str, Sequence[int]]] = None,
        id: Optional[str] = None,
        phase: Optional[str] = None,
    ) -> Union[str, Tuple[str, ...]]:
        out_names = tuple(str(o["name"]) for o in outputs_spec)
        attrs: Dict[str, Any] = {
            "outputs": [dict(o) for o in outputs_spec],
            "save_inputs": list(save_inputs),
            "save_outputs": list(save_outputs),
            "backward_temps": [dict(t) for t in backward_temps],
        }
        if dx_shapes is not None:
            attrs["dx_shapes"] = {k: list(v) for k, v in dx_shapes.items()}
        return self.op(
            "custom_op",
            id=id,
            inputs=inputs,
            outputs=out_names,
            params=params,
            buffers=buffers,
            attrs=attrs,
            phase=phase,
        )

    def build(self) -> ModelGraphSpec:
        manifest = ModelManifest(
            name=self.name,
            parameters=tuple(self._params),
            buffers=tuple(self._buffers),
            source_files=tuple(self._source_files),
            source_overrides=tuple(self._source_overrides),
            notes=tuple(self._notes),
            unknown_items=tuple(self._unknown_items),
        )
        return ModelGraphSpec(
            manifest=manifest,
            inputs=tuple(self._inputs),
            blocks=tuple(self._blocks),
            dims=dict(self.dims),
            unknown_items=tuple(self._unknown_items),
        )
