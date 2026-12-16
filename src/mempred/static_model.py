"""Static resident memory accounting (Y1..Y7) from ModelSpec + TrainingPlan."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .config import TrainingPlan
from .schema import (
    BufferSpec,
    ModelSpec,
    ParameterSpec,
    StaticLedger,
    StaticStorageEntry,
    dtype_width,
)


def chunk_dim0_numel(shape: Tuple[int, ...], shards: int, shard_idx: int) -> Tuple[int, int]:
    """Return (logical_local_numel, padded_local_numel) for dim-0 FSDP chunking.

    Follows PyTorch FSDP2 torch.chunk along dim 0 (docs/显存建模.md §2.6).
    """
    if shards <= 1 or not shape:
        n = 1
        for d in shape:
            n *= d
        return n, n
    d0 = shape[0]
    tail = 1
    for d in shape[1:]:
        tail *= d
    chunk_rows = math.ceil(d0 / shards)
    local_rows = max(0, min(chunk_rows, d0 - shard_idx * chunk_rows))
    return local_rows * tail, chunk_rows * tail


def _pp_layer_range(model: ModelSpec, plan: TrainingPlan) -> Tuple[int, int]:
    if plan.pp_size <= 1:
        return 0, model.num_layers
    base = model.num_layers // plan.pp_size
    rem = model.num_layers % plan.pp_size
    start = plan.pp_stage * base + min(plan.pp_stage, rem)
    count = base + (1 if plan.pp_stage < rem else 0)
    return start, start + count


def _layer_index_from_group(group: str) -> Optional[int]:
    if group.startswith("layer."):
        parts = group.split(".")
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                return None
    # ResNet groups like layer1.0 don't match PP transformer split; stage 0 keeps them
    return None


def _is_group_on_pp_stage(group: str, model: ModelSpec, plan: TrainingPlan) -> bool:
    if plan.pp_size <= 1:
        return True
    idx = _layer_index_from_group(group)
    if idx is not None:
        lo, hi = _pp_layer_range(model, plan)
        return lo <= idx < hi
    if group in ("embedding", "stem", "vision", "ple_ngram") or group.startswith("vision."):
        return plan.pp_stage == 0
    if group in ("norm", "lm_head", "fc"):
        return plan.pp_stage == plan.pp_size - 1
    return plan.pp_stage == 0


def _effective_shape_after_tp_ep(p: ParameterSpec, plan: TrainingPlan) -> Tuple[Tuple[int, ...], str]:
    shape = list(p.shape)
    rule_parts: List[str] = []
    if p.is_expert and plan.ep_size > 1:
        if shape[0] % plan.ep_size != 0:
            raise ValueError(f"Expert tensor {p.name} dim0={shape[0]} not divisible by ep_size={plan.ep_size}")
        shape[0] //= plan.ep_size
        rule_parts.append(f"EP/{plan.ep_size}")
    if plan.tp_size > 1 and p.tp_axis is not None:
        if p.tp_axis == "col":
            shape[0] = math.ceil(shape[0] / plan.tp_size)
            rule_parts.append(f"TP_col/{plan.tp_size}")
        elif p.tp_axis == "row":
            axis = 1 if not p.is_expert else 2
            if axis < len(shape):
                shape[axis] = math.ceil(shape[axis] / plan.tp_size)
                rule_parts.append(f"TP_row/{plan.tp_size}")
    return tuple(shape), "+".join(rule_parts) if rule_parts else "replicated_tp_ep"


def _effective_module_group(group: str, is_expert: bool, moe_layers: set[int], plan: TrainingPlan) -> str:
    if plan.fsdp_wrap_granularity == "fine_grained" and group.startswith("layer."):
        idx = _layer_index_from_group(group)
        if idx is not None and idx in moe_layers:
            return f"layer.{idx}.experts" if is_expert else f"layer.{idx}.non_expert"
    return group


def _effective_parameters(model: ModelSpec, plan: TrainingPlan) -> List[ParameterSpec]:
    params: List[ParameterSpec] = []
    lora_on = plan.trainable_scope == "lora"
    head_only = plan.trainable_scope == "head_only"
    moe_layers = {layer.index for layer in model.layers if layer.has_moe}

    for p in model.parameters:
        eff_group = _effective_module_group(p.module_group, p.is_expert, moe_layers, plan)
        if not _is_group_on_pp_stage(eff_group, model, plan):
            continue
        trainable = p.trainable
        if head_only:
            trainable = p.role in ("head", "fc")
        elif lora_on:
            trainable = False
        host_only = p.host_only or (p.module_group == "ple_ngram" and plan.vp_host_by_cpu)
        params.append(
            ParameterSpec(
                name=p.name,
                module_group=eff_group,
                shape=p.shape,
                dtype=p.dtype,
                role=p.role,
                tied_to=p.tied_to,
                tp_axis=p.tp_axis,
                is_expert=p.is_expert,
                trainable=trainable,
                host_only=host_only,
                quant_bits=plan.quant_bits if (plan.quant_bits is not None and not trainable and not host_only) else p.quant_bits,
                quant_group_size=plan.quant_group_size if plan.quant_bits is not None else p.quant_group_size,
            )
        )

    if lora_on:
        r = plan.lora_rank
        for layer in model.layers:
            grp = _effective_module_group(f"layer.{layer.index}", False, moe_layers, plan)
            if not _is_group_on_pp_stage(grp, model, plan):
                continue
            h = model.hidden_size
            # Attention + shared_expert + MLP linear adapters (excludes 3D MoE expert tensors)
            if layer.attention_type == "linear":
                qkv_out = 2 * layer.linear_k_dim + layer.linear_v_dim
                attn_shapes = [(qkv_out, h), (layer.linear_v_dim, h), (h, layer.linear_v_dim)]
            else:
                q_out = layer.q_dim * (2 if layer.attn_output_gate else 1)
                attn_shapes = [(q_out, h), (layer.kv_dim, h), (layer.kv_dim, h), (h, layer.q_dim)]
            mlp_shapes: List[Tuple[int, int]] = []
            if layer.has_moe and layer.shared_expert_ffn_dim > 0:
                sf = layer.shared_expert_ffn_dim
                mlp_shapes.extend([(sf, h), (sf, h), (h, sf)])
            elif not layer.has_moe and layer.ffn_dim > 0:
                mlp_shapes.extend([(layer.ffn_dim, h), (layer.ffn_dim, h), (h, layer.ffn_dim)])
            idx = 0
            for shapes, role_tag in ((attn_shapes, "lora_attn"), (mlp_shapes, "lora_mlp")):
                for dout, din in shapes:
                    params.append(ParameterSpec(f"layers.{layer.index}.lora_{idx}.A", grp, (r, din), plan.weight_dtype, role_tag, trainable=True))
                    params.append(ParameterSpec(f"layers.{layer.index}.lora_{idx}.B", grp, (dout, r), plan.weight_dtype, role_tag, trainable=True))
                    idx += 1

    return params


def _shard_divisor(plan: TrainingPlan, kind: str) -> int:
    """Return shard count for weight / optimizer / grad under plan.sharding_strategy."""
    s = plan.sharding_strategy
    if s in ("none", "ddp"):
        return 1
    if s == "zero1":
        return plan.fsdp_size if kind in ("master", "optimizer") else 1
    if s == "zero2":
        return plan.fsdp_size if kind in ("master", "optimizer", "gradient") else 1
    # zero3, fsdp2, hsdp
    return plan.fsdp_size


def _adafactor_factor_bytes(shape: Tuple[int, ...], b_elem: int) -> int:
    if len(shape) < 2:
        n = 1
        for d in shape:
            n *= d
        return n * b_elem
    prefix = 1
    for d in shape[:-2]:
        prefix *= d
    a, c = shape[-2], shape[-1]
    return prefix * (a + c) * b_elem


def _greedy_resident_grad_names(params: List[ParameterSpec], budget_bytes: int, w_bytes: int) -> set[str]:
    if budget_bytes <= 0:
        return set()
    ordered = sorted(
        [(idx, p) for idx, p in enumerate(params) if p.trainable and p.tied_to is None and not p.host_only],
        key=lambda item: (-item[1].numel, item[0]),
    )
    used = 0
    chosen: set[str] = set()
    for _, p in ordered:
        sz = p.numel * w_bytes
        if sz <= budget_bytes - used:
            chosen.add(p.name)
            used += sz
    return chosen


def compute_static_ledger(model: ModelSpec, plan: TrainingPlan) -> StaticLedger:
    """Compute exact per-rank 7-item static resident memory ledger (docs/显存建模.md §2.2-2.6)."""
    params = _effective_parameters(model, plan)
    w_bytes_default = dtype_width(plan.weight_dtype)
    m_bytes_default = dtype_width(plan.moment_dtype)
    g_bytes_default = dtype_width(plan.grad_dtype)
    scale_bytes = dtype_width(plan.quant_scale_dtype)

    dp_world = plan.world_size // (plan.tp_size * plan.pp_size * plan.cp_size)
    dp_rank = (plan.rank // (plan.tp_size * plan.pp_size * plan.cp_size)) % max(1, dp_world)
    fsdp_idx = dp_rank % max(1, plan.fsdp_size)

    greedy_res_grads = _greedy_resident_grad_names(params, plan.resident_grad_budget_bytes, dtype_width(plan.grad_dtype))

    entries: List[StaticStorageEntry] = []
    group_bytes: Dict[str, Dict[str, int]] = {}

    def add_group(grp: str, key: str, val: int) -> None:
        row = group_bytes.setdefault(
            grp,
            {
                "weight": 0,
                "master": 0,
                "moment": 0,
                "gradient": 0,
                "model_buffer": 0,
                "padding": 0,
                "compute_elements": 0,
                "shard_elements": 0,
                "trainable_compute_elements": 0,
                "trainable_shard_elements": 0,
                "weight_capacity": 0,
                "master_capacity": 0,
                "moment_capacity": 0,
                "gradient_capacity": 0,
            },
        )
        row[key] = row.get(key, 0) + val

    y1 = y2 = y3 = y4 = y5 = y6 = y7 = 0
    cpu_bytes = 0
    cap_w = cap_master = cap_opt = cap_grad = 0
    aliases_by_target: Dict[str, List[str]] = {}
    for p in params:
        if p.tied_to:
            aliases_by_target.setdefault(p.tied_to, []).append(p.name)

    sid_counter = 0

    def next_sid() -> str:
        nonlocal sid_counter
        sid_counter += 1
        return f"s{sid_counter:04d}"

    for p in params:
        eff_shape, tp_ep_rule = _effective_shape_after_tp_ep(p, plan)
        # Tied weights share the same underlying parameter storage
        if p.tied_to is not None:
            continue
        aliases = tuple([p.name] + aliases_by_target.get(p.name, []))
        local_total = 1
        for d in eff_shape:
            local_total *= d

        w_div = 1 if p.host_only else _shard_divisor(plan, "weight")
        if p.is_expert and plan.ep_size > 1:
            w_div = max(1, w_div // plan.ep_size)
        w_idx = fsdp_idx % w_div if w_div > 1 else 0
        logical_w_numel, padded_w_numel = chunk_dim0_numel(eff_shape, w_div, w_idx)
        add_group(p.module_group, "compute_elements", local_total)
        add_group(p.module_group, "shard_elements", logical_w_numel)
        if p.trainable and not p.host_only and not plan.inference_only:
            add_group(p.module_group, "trainable_compute_elements", local_total)
            add_group(p.module_group, "trainable_shard_elements", logical_w_numel)

        if p.quant_bits is not None:
            qbits = p.quant_bits
            gsize = p.quant_group_size or 64
            w_data_bytes = math.ceil(logical_w_numel * qbits / 8)
            w_meta_bytes = math.ceil(logical_w_numel / gsize) * scale_bytes
            w_pad_bytes = math.ceil((padded_w_numel - logical_w_numel) * qbits / 8) if padded_w_numel > logical_w_numel else 0
        else:
            wb = dtype_width(p.dtype) if p.dtype != plan.weight_dtype and p.host_only else w_bytes_default
            w_data_bytes = logical_w_numel * wb
            w_meta_bytes = 0
            w_pad_bytes = (padded_w_numel - logical_w_numel) * wb

        w_dev = "cpu" if (p.host_only or plan.cpu_offload_params) else "device"
        if not p.host_only:
            cap_w += w_data_bytes + w_pad_bytes
            add_group(p.module_group, "weight_capacity", w_data_bytes + w_pad_bytes)

        if w_dev == "cpu":
            cpu_bytes += w_data_bytes + w_meta_bytes + w_pad_bytes
        else:
            y1 += w_data_bytes
            y7 += w_meta_bytes + w_pad_bytes
            add_group(p.module_group, "weight", w_data_bytes)
            add_group(p.module_group, "padding", w_meta_bytes + w_pad_bytes)

        entries.append(
            StaticStorageEntry(
                storage_id=next_sid(),
                name=p.name,
                aliases=aliases,
                category_y="cpu_offload" if w_dev == "cpu" else "Y1_weight",
                shape=eff_shape,
                dtype=f"int{p.quant_bits}" if p.quant_bits else plan.weight_dtype,
                nbytes=w_data_bytes,
                device=w_dev,
                shard_rule=f"{tp_ep_rule};shard/{w_div}",
                reason="host_only" if p.host_only else ("cpu_offload" if plan.cpu_offload_params else "resident_weight"),
            )
        )
        if w_meta_bytes > 0 or w_pad_bytes > 0:
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=f"{p.name}.meta_pad",
                    aliases=(f"{p.name}.meta_pad",),
                    category_y="cpu_offload" if w_dev == "cpu" else "Y7_padding_meta",
                    shape=(w_meta_bytes + w_pad_bytes,),
                    dtype="uint8",
                    nbytes=w_meta_bytes + w_pad_bytes,
                    device=w_dev,
                    shard_rule=f"{tp_ep_rule};shard/{w_div}",
                    reason="quant_scales_and_fsdp_padding",
                )
            )

        if not p.trainable or p.host_only or plan.inference_only:
            continue

        # Optimizer & master states
        opt_div = _shard_divisor(plan, "optimizer")
        if p.is_expert and plan.ep_size > 1:
            opt_div = max(1, opt_div // plan.ep_size)
        opt_idx = fsdp_idx % opt_div if opt_div > 1 else 0
        logical_opt_numel, padded_opt_numel = chunk_dim0_numel(eff_shape, opt_div, opt_idx)
        opt_dev = "cpu" if plan.effective_cpu_offload_optimizer else "device"

        if plan.master_dtype == "fp32" and plan.weight_dtype != "fp32":
            m_master = padded_opt_numel * 4
            cap_master += m_master
            add_group(p.module_group, "master_capacity", m_master)
            if opt_dev == "cpu":
                cpu_bytes += m_master
            else:
                y2 += m_master
                add_group(p.module_group, "master", m_master)
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=f"{p.name}.master",
                    aliases=(f"{p.name}.master",),
                    category_y="cpu_offload" if opt_dev == "cpu" else "Y2_master",
                    shape=eff_shape,
                    dtype="fp32",
                    nbytes=m_master,
                    device=opt_dev,
                    shard_rule=f"{tp_ep_rule};shard/{opt_div}",
                    reason="independent_fp32_master",
                )
            )

        opt_bytes = 0
        if plan.optimizer.startswith("adamw"):
            mult = 3 if plan.amsgrad else 2
            opt_bytes = padded_opt_numel * m_bytes_default * mult
        elif plan.optimizer == "sgd":
            opt_bytes = padded_opt_numel * m_bytes_default if plan.sgd_momentum > 0 else 0
        elif plan.optimizer == "adafactor":
            # Compute factor shape on sharded tensor
            sharded_shape = list(eff_shape)
            if opt_div > 1 and sharded_shape:
                sharded_shape[0] = math.ceil(sharded_shape[0] / opt_div)
            opt_bytes = _adafactor_factor_bytes(tuple(sharded_shape), m_bytes_default)

        if opt_bytes > 0:
            cap_opt += opt_bytes
            add_group(p.module_group, "moment_capacity", opt_bytes)
            if opt_dev == "cpu":
                cpu_bytes += opt_bytes
            else:
                y3 += opt_bytes
                add_group(p.module_group, "moment", opt_bytes)
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=f"{p.name}.opt_state",
                    aliases=(f"{p.name}.opt_state",),
                    category_y="cpu_offload" if opt_dev == "cpu" else "Y3_optimizer",
                    shape=eff_shape,
                    dtype=plan.moment_dtype,
                    nbytes=opt_bytes,
                    device=opt_dev,
                    shard_rule=f"{tp_ep_rule};shard/{opt_div}",
                    reason=f"{plan.optimizer}_state",
                )
            )

        # Persistent gradient buffer (Y4): only if zero_grad(set_to_none=False) and not CPU-offloaded,
        # OR selected by greedy resident gradient budget (e.g. 1F1B 4 GiB pool).
        grad_div = _shard_divisor(plan, "gradient")
        if p.is_expert and plan.ep_size > 1:
            grad_div = max(1, grad_div // plan.ep_size)
        grad_idx = fsdp_idx % grad_div if grad_div > 1 else 0
        _, padded_g_numel = chunk_dim0_numel(eff_shape, grad_div, grad_idx)
        g_bytes = padded_g_numel * g_bytes_default
        cap_grad += g_bytes
        add_group(p.module_group, "gradient_capacity", g_bytes)
        is_res_grad = (not plan.cpu_offload_params) and (
            (not plan.zero_grad_set_to_none) or (p.name in greedy_res_grads)
        )
        if is_res_grad:
            y4 += g_bytes
            add_group(p.module_group, "gradient", g_bytes)
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=f"{p.name}.grad_buf",
                    aliases=(f"{p.name}.grad_buf",),
                    category_y="Y4_grad_buffer",
                    shape=eff_shape,
                    dtype=plan.grad_dtype,
                    nbytes=g_bytes,
                    device="device",
                    shard_rule=f"{tp_ep_rule};shard/{grad_div}",
                    reason="persistent_grad_buffer",
                )
            )

    # Model buffers (Y5)
    for b in model.buffers:
        if not b.persistent or not _is_group_on_pp_stage(b.module_group, model, plan):
            continue
        sz = b.numel * dtype_width(b.dtype)
        b_dev = "cpu" if b.host_only else "device"
        if b_dev == "cpu":
            cpu_bytes += sz
        else:
            y5 += sz
            add_group(b.module_group, "model_buffer", sz)
        entries.append(
            StaticStorageEntry(
                storage_id=next_sid(),
                name=b.name,
                aliases=(b.name,),
                category_y="cpu_offload" if b_dev == "cpu" else "Y5_model_buffer",
                shape=b.shape,
                dtype=b.dtype,
                nbytes=sz,
                device=b_dev,
                shard_rule="replicated",
                reason="persistent_model_buffer",
            )
        )

    # Other resident runtime buffers (Y6)
    if plan.base_runtime_bytes > 0:
        y6 += plan.base_runtime_bytes
        entries.append(
            StaticStorageEntry(
                storage_id=next_sid(),
                name="runtime.base_buffers",
                aliases=("runtime.base_buffers",),
                category_y="Y6_other_buffer",
                shape=(plan.base_runtime_bytes,),
                dtype="uint8",
                nbytes=plan.base_runtime_bytes,
                device="device",
                shard_rule="per_device",
                reason="configured_runtime_base_buffers",
            )
        )

    steady_total = y1 + y2 + y3 + y4 + y5 + y6 + y7
    init_total = steady_total - y3  # optimizer moments are lazily created on step 1
    unknowns: List[str] = []
    if plan.base_runtime_bytes == 0:
        unknowns.append("Vendor BLAS/CANN persistent context workspace not included unless base_runtime_bytes is configured.")
    if plan.cp_size > 1:
        unknowns.append("CP ring-attention communication buffers approximated via activation/comm sizing.")

    return StaticLedger(
        rank=plan.rank,
        device_id=plan.device_id,
        y1_weight=y1,
        y2_master=y2,
        y3_optimizer=y3,
        y4_grad_buffer=y4,
        y5_model_buffer=y5,
        y6_other_buffer=y6,
        y7_padding_meta=y7,
        resident_steady_bytes=steady_total,
        resident_init_bytes=init_total,
        model_state_capacity_bytes={
            "weight": cap_w,
            "master": cap_master,
            "optimizer_state": cap_opt,
            "gradient": cap_grad,
        },
        cpu_resident_bytes=cpu_bytes,
        group_bytes=group_bytes,
        entries=tuple(entries),
        unknown_items=tuple(unknowns),
    )


def compute_layer_grad_split_bytes(model: ModelSpec, plan: TrainingPlan) -> Dict[int, Tuple[int, int, int]]:
    """Return {layer_idx: (expert_grad_bytes, mlp_non_expert_grad_bytes, attn_grad_bytes)} in compute_dtype."""
    splits: Dict[int, List[int]] = {layer.index: [0, 0, 0] for layer in model.layers}
    if plan.inference_only:
        return {k: (0, 0, 0) for k in splits}
    c_bytes = dtype_width(plan.compute_dtype)
    for p in _effective_parameters(model, plan):
        if not p.trainable or p.tied_to is not None or p.host_only:
            continue
        idx = _layer_index_from_group(p.module_group)
        if idx is None or idx not in splits:
            continue
        eff_shape, _ = _effective_shape_after_tp_ep(p, plan)
        numel = 1
        for d in eff_shape:
            numel *= d
        nbytes = numel * c_bytes
        if p.is_expert:
            splits[idx][0] += nbytes
        elif p.role in ("mlp", "lora_mlp") or p.name.endswith(("post_attention_layernorm.weight", "hc_mlp.weight")):
            splits[idx][1] += nbytes
        else:
            splits[idx][2] += nbytes
    return {idx: (vals[0], vals[1], vals[2]) for idx, vals in splits.items()}


def compute_interaction(
    model: ModelSpec,
    p00: TrainingPlan,
    p10: TrainingPlan,
    p01: TrainingPlan,
    p11: TrainingPlan,
) -> int:
    """Compute joint configuration interaction J = F11 - F10 - F01 + F00 (docs/显存建模.md §2.6)."""
    f00 = compute_static_ledger(model, p00).resident_steady_bytes
    f10 = compute_static_ledger(model, p10).resident_steady_bytes
    f01 = compute_static_ledger(model, p01).resident_steady_bytes
    f11 = compute_static_ledger(model, p11).resident_steady_bytes
    return f11 - f10 - f01 + f00
