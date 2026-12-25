"""Model-agnostic static resident memory accounting (Y1..Y7) from ModelManifest + TrainingPlan."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from .config import TrainingPlan
from .schema import (
    ModelManifest,
    ParameterSpec,
    StaticLedger,
    StaticStorageEntry,
    dtype_width,
)
from .storage_layout import layouts, tensor_partition, zero_partitions


def chunk_dim0_numel(shape: Tuple[int, ...], shards: int, shard_idx: int) -> Tuple[int, int]:
    """Return (logical_local_numel, padded_local_numel) for dim-0 FSDP2 torch.chunk sharding."""
    return tensor_partition(shape, shards, shard_idx)


def effective_shape_after_tp_ep(p: ParameterSpec, plan: TrainingPlan) -> Tuple[Tuple[int, ...], str]:
    """Apply EP and TP dimension splitting to a parameter tensor shape (honoring RuntimeSpec rules)."""
    rs = plan.resolved_runtime_spec()
    shape = list(p.shape)
    rule_parts: List[str] = []
    eff_ep = rs.effective_ep_for_param(p, plan.ep_size)
    if p.is_expert and eff_ep > 1:
        if plan.ep_expert_counts:
            if (eff_ep != plan.ep_size or plan.ep_rank is None or sum(plan.ep_expert_counts) != shape[0]):
                raise ValueError(f"{p.name}: expert ownership does not match the EP mesh")
            shape[0] = plan.ep_expert_counts[plan.ep_rank]
        elif shape[0] % eff_ep != 0:
            raise ValueError(f"Expert tensor {p.name} dim0={shape[0]} not divisible by ep_size={eff_ep}")
        else:
            shape[0] //= eff_ep
        rule_parts.append(f"EP/{eff_ep}")
    eff_tp = rs.effective_tp_for_param(p, plan.tp_size)
    widths = (plan.tp_splits or {}).get(p.name)
    if widths:
        axis = 0 if p.tp_axis == "col" else 1
        if (p.is_expert or not p.tp_axis or eff_tp != plan.tp_size
                or axis >= len(shape) or sum(widths) != shape[axis]):
            raise ValueError(f"{p.name}: invalid TP split for shape {p.shape}")
        shape[axis] = widths[plan.tp_rank]
        rule_parts.append(f"TP_{p.tp_axis}/{eff_tp}[{plan.tp_rank}]")
    elif eff_tp > 1 and p.tp_axis is not None:
        if p.tp_axis == "col":
            axis = 1 if p.is_expert else 0
            shape[axis] = math.ceil(shape[axis] / eff_tp)
            rule_parts.append(f"TP_col/{eff_tp}")
        elif p.tp_axis == "row":
            axis = 1 if not p.is_expert else 2
            if axis < len(shape):
                shape[axis] = math.ceil(shape[axis] / eff_tp)
                rule_parts.append(f"TP_row/{eff_tp}")
    return tuple(shape), "+".join(rule_parts) if rule_parts else "replicated_tp_ep"


def lora_adapters_for_param(p: ParameterSpec, plan: TrainingPlan) -> List[ParameterSpec]:
    """Synthesize exact LoRA A/B parameter specs matching a 2D weight matrix without model templates."""
    if (
        plan.trainable_scope != "lora"
        or p.host_only
        or not p.trainable
        or p.tied_to is not None
        or p.is_expert
        or len(p.shape) != 2
    ):
        return []

    if plan.lora_target_patterns:
        matched = any(pat in p.name or re.search(pat, p.name) for pat in plan.lora_target_patterns)
    else:
        matched = p.role not in ("embed", "head", "norm", "fc", "aux")
    if not matched:
        return []

    dout, din = p.shape
    r = plan.lora_rank
    return [
        ParameterSpec(
            f"{p.name}.lora_A",
            p.module_group,
            (r, din),
            plan.weight_dtype,
            "lora_A",
            tp_axis="row" if p.tp_axis == "row" else None,
            trainable=True,
        ),
        ParameterSpec(
            f"{p.name}.lora_B",
            p.module_group,
            (dout, r),
            plan.weight_dtype,
            "lora_B",
            tp_axis="col" if p.tp_axis == "col" else None,
            trainable=True,
        ),
    ]


def group_pp_stage_map(manifest: ModelManifest, plan: TrainingPlan) -> Dict[str, int]:
    """Map each module_group in the manifest to a pipeline parallel stage index."""
    groups = manifest.module_groups()
    if plan.pp_size <= 1:
        return {g: 0 for g in groups}
    if plan.pp_stage_groups is not None:
        mapping: Dict[str, int] = {g: 0 for g in groups}
        for stg, gnames in plan.pp_stage_groups.items():
            for g in gnames:
                mapping[g] = int(stg)
        return mapping

    # Balanced contiguous partition across module_groups order
    n = len(groups)
    base = n // plan.pp_size
    rem = n % plan.pp_size
    mapping = {}
    pos = 0
    for stg in range(plan.pp_size):
        cnt = base + (1 if stg < rem else 0)
        for g in groups[pos : pos + cnt]:
            mapping[g] = stg
        pos += cnt
    return mapping


def _effective_parameters(manifest: ModelManifest, plan: TrainingPlan) -> List[ParameterSpec]:
    stage_map = group_pp_stage_map(manifest, plan)
    params: List[ParameterSpec] = []
    head_only = plan.trainable_scope == "head_only"
    lora_on = plan.trainable_scope == "lora"

    for p in manifest.parameters:
        if not p.host_only and stage_map.get(p.module_group, 0) != plan.pp_stage:
            continue
        if p.host_only and plan.pp_stage != 0:
            continue

        trainable = p.trainable
        if head_only:
            trainable = p.role in plan.head_roles
        elif lora_on:
            trainable = False

        params.append(
            ParameterSpec(
                name=p.name,
                module_group=p.module_group,
                shape=p.shape,
                dtype=p.dtype,
                role=p.role,
                tied_to=p.tied_to,
                tp_axis=p.tp_axis,
                is_expert=p.is_expert,
                trainable=trainable,
                host_only=p.host_only,
                quant_bits=plan.quant_bits if (plan.quant_bits is not None and not trainable and not p.host_only) else p.quant_bits,
                quant_group_size=plan.quant_group_size if plan.quant_bits is not None else p.quant_group_size,
            )
        )
        if lora_on:
            params.extend(lora_adapters_for_param(p, plan))

    return params


def _shard_divisor(
    plan: TrainingPlan,
    kind: str,
    rs=None,
    param: Optional[ParameterSpec] = None,
) -> int:
    rs = rs or plan.resolved_runtime_spec()
    if param is not None:
        ov = rs.shard_divisor_override_for_param(param)
        if ov is not None:
            return ov
    mode_map = {
        "weight": rs.param_shard_mode,
        "gradient": rs.grad_shard_mode,
        "master": rs.opt_shard_mode,
        "optimizer": rs.opt_shard_mode,
    }
    explicit = mode_map.get(kind, "auto")
    if explicit == "replicated":
        return 1
    if explicit == "fsdp":
        return plan.fsdp_size

    s = plan.sharding_strategy
    if s in ("none", "ddp"):
        return 1
    if s == "zero1":
        return plan.fsdp_size if kind in ("master", "optimizer") else 1
    if s == "zero2":
        return plan.fsdp_size if kind in ("master", "optimizer", "gradient") else 1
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


def _greedy_resident_grad_names(params: List[ParameterSpec], budget_bytes: int, g_bytes: int) -> set[str]:
    if budget_bytes <= 0:
        return set()
    ordered = sorted(
        [(idx, p) for idx, p in enumerate(params) if p.trainable and p.tied_to is None and not p.host_only],
        key=lambda item: (-item[1].numel, item[0]),
    )
    used = 0
    chosen: set[str] = set()
    for _, p in ordered:
        sz = p.numel * g_bytes
        if sz <= budget_bytes - used:
            chosen.add(p.name)
            used += sz
    return chosen


def _local_divisor(plan, rs, p, kind):
    divisor = _shard_divisor(plan, kind, rs=rs, param=p)
    ep = rs.effective_ep_for_param(p, plan.ep_size)
    if p.is_expert and ep > 1 and rs.shard_divisor_override_for_param(p) is None:
        divisor = max(1, divisor // ep)
    return divisor


def compute_static_ledger(manifest: ModelManifest, plan: TrainingPlan) -> StaticLedger:
    """Compute exact per-rank 7-item static resident memory ledger (Y1..Y7 + CPU host)."""
    rs = plan.resolved_runtime_spec()
    params = _effective_parameters(manifest, plan)
    if plan.tp_splits and set(plan.tp_splits) - {p.name for p in manifest.parameters if not p.tied_to}:
        raise ValueError("tp_splits must reference parameter owners")
    stage_map = group_pp_stage_map(manifest, plan)
    w_bytes_default = dtype_width(plan.weight_dtype)
    m_bytes_default = dtype_width(plan.moment_dtype)
    g_bytes_default = dtype_width(plan.grad_dtype)
    main_width = dtype_width(plan.main_grad_dtype or plan.grad_dtype)
    scale_bytes = dtype_width(plan.quant_scale_dtype)

    dp_rank = plan.dp_rank
    native_fsdp2 = (plan.framework_profile == "pytorch_2.10_fsdp2"
                    and plan.sharding_strategy in ("fsdp2", "hsdp"))
    zero = plan.framework_profile == f"deepspeed_{plan.sharding_strategy}"
    zero_flat = zero and plan.sharding_strategy in ("zero1", "zero2")
    zero3 = zero and plan.sharding_strategy == "zero3"
    items = []
    if plan.framework_profile == "pytorch_2.10_fsdp1" or plan.grad_bucket_elements or zero_flat:
        for p in params:
            if not p.host_only and not p.tied_to:
                size = math.prod(effective_shape_after_tp_ep(p, plan)[0])
                items.append((p, size, *(_local_divisor(plan, rs, p, k)
                                         for k in ("weight", "gradient", "optimizer"))))
    flat, storage_layouts = layouts(items, plan, dp_rank)
    zero_counts, zero_pad = {}, {}
    if zero_flat:
        zero_counts, partitions = zero_partitions(items, plan, dp_rank)
        storage_layouts.extend(partitions)
        for group in partitions:
            zero_pad[group["spans"][-1]["name"]] = group["padded_elements"] - group["elements"]
    opt_counts = {s["name"]: s["local_elements"] for b in storage_layouts
                  if b["kind"] == "gradient_bucket" and b["shards"] > 1 for s in b["spans"]}

    greedy_res_grads = _greedy_resident_grad_names(params, plan.resident_grad_budget_bytes, main_width)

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
        eff_shape, tp_ep_rule = effective_shape_after_tp_ep(p, plan)
        if p.tied_to is not None:
            continue
        aliases = tuple([p.name] + aliases_by_target.get(p.name, []))
        local_total = 1
        for d in eff_shape:
            local_total *= d

        w_div = 1 if p.host_only else _local_divisor(plan, rs, p, "weight")
        # With contiguous EP groups, ranks holding the same expert are EP strides apart.
        ep = rs.effective_ep_for_param(p, plan.ep_size) if p.is_expert else 1
        turbo_expert = (p.is_expert and rs.framework == "fsdpturbo"
                        and rs.shard_divisor_override_for_param(p) is not None)
        owner_rank = (plan.stage_rank if turbo_expert else dp_rank) // ep
        axis = None if zero3 else int(turbo_expert and len(eff_shape) > 1)
        if axis == 1 and eff_shape[axis] % w_div:
            raise ValueError(f"{p.name}: native FSDP Shard(1) requires even sharding")
        w_idx = owner_rank % w_div
        logical_w_numel, padded_w_numel = tensor_partition(eff_shape, w_div, w_idx, axis)
        padded_w_numel += zero_pad.get(p.name, 0)
        if p.name in flat:
            logical_w_numel, padded_w_numel = flat[p.name]
        if not p.host_only:
            add_group(p.module_group, "compute_elements", local_total)
            shard_elements = padded_w_numel if p.name in flat else logical_w_numel
            add_group(p.module_group, "shard_elements", shard_elements)
            if native_fsdp2 or zero3:
                # FSDPParam keeps a padded backing tensor and exposes a narrow view.
                # Round each parameter before packing a collective, never the group sum.
                add_group(p.module_group, "padded_shard_elements", padded_w_numel)
                add_group(p.module_group, "gather_elements", padded_w_numel * w_div)
            if p.trainable and not plan.inference_only:
                add_group(p.module_group, "trainable_compute_elements", local_total)
                add_group(p.module_group, "trainable_shard_elements", shard_elements)

        if p.quant_bits is not None:
            qbits = p.quant_bits
            gsize = p.quant_group_size or 64
            w_data_bytes = math.ceil(logical_w_numel * qbits / 8)
            w_meta_bytes = math.ceil(logical_w_numel / gsize) * scale_bytes
            w_pad_bytes = math.ceil((padded_w_numel - logical_w_numel) * qbits / 8) if padded_w_numel > logical_w_numel else 0
        else:
            wb = dtype_width(p.dtype) if (p.dtype != plan.weight_dtype and p.host_only) else w_bytes_default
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

        opt_div = _local_divisor(plan, rs, p, "optimizer")
        opt_idx = owner_rank % opt_div
        logical_opt, padded_opt = tensor_partition(eff_shape, opt_div, opt_idx, axis)
        # Adam creates its states with zeros_like(param) on the local view.
        opt_numel = logical_opt if native_fsdp2 else padded_opt
        if p.name in flat:
            # With original parameters the optimizer sees views of real elements only.
            opt_numel = flat[p.name][0 if plan.fsdp_flat_alignment else 1]
        elif p.name in opt_counts:
            opt_numel = opt_counts[p.name]
        elif p.name in zero_counts:
            opt_numel = zero_counts[p.name]
        if native_fsdp2:
            add_group(p.module_group, "optimizer_elements", opt_numel)
        opt_dev = "cpu" if plan.effective_cpu_offload_optimizer else "device"

        if plan.master_dtype == "fp32" and plan.weight_dtype != "fp32":
            m_master = opt_numel * 4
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
            opt_bytes = opt_numel * m_bytes_default * mult
        elif plan.optimizer == "sgd":
            opt_bytes = opt_numel * m_bytes_default if plan.sgd_momentum > 0 else 0
        elif plan.optimizer == "adafactor" and zero:
            opt_bytes = opt_numel * m_bytes_default
        elif plan.optimizer == "adafactor":
            sharded_shape = list(eff_shape)
            if opt_div > 1 and sharded_shape:
                sharded_shape[0] = ((logical_opt if native_fsdp2 else padded_opt)
                                    // math.prod(eff_shape[1:]))
            opt_bytes = _adafactor_factor_bytes(tuple(sharded_shape), m_bytes_default) if opt_numel else 0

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

        grad_div = _local_divisor(plan, rs, p, "gradient")
        grad_idx = owner_rank % grad_div
        logical_g_numel, padded_g_numel = tensor_partition(eff_shape, grad_div, grad_idx, axis)
        if zero_flat and plan.sharding_strategy == "zero2":
            padded_g_numel = zero_counts[p.name]
            add_group(p.module_group, "reduce_output_elements", padded_g_numel)
        if native_fsdp2 or zero3:
            # foreach_reduce casts the whole packed output before as_strided
            # exposes individual gradients. Those views retain the backing storage.
            add_group(p.module_group, "reduce_input_elements", padded_g_numel * grad_div)
            add_group(p.module_group, "reduce_output_elements", padded_g_numel)
            add_group(p.module_group, "logical_gradient_elements", logical_g_numel)
        if p.name in flat:
            padded_g_numel = flat[p.name][1]
        g_bytes = padded_g_numel * g_bytes_default
        cap_grad += g_bytes
        add_group(p.module_group, "gradient_capacity", g_bytes)
        is_res_grad = (not plan.cpu_offload_params) and (
            plan.effective_persistent_grad_buffer
            or (p.name in greedy_res_grads)
        )
        if is_res_grad:
            g_bytes = padded_g_numel * main_width
            y4 += g_bytes
            add_group(p.module_group, "gradient", g_bytes)
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=f"{p.name}.grad_buf",
                    aliases=(f"{p.name}.grad_buf",),
                    category_y="Y4_grad_buffer",
                    shape=eff_shape,
                    dtype=plan.main_grad_dtype or plan.grad_dtype,
                    nbytes=g_bytes,
                    device="device",
                    shard_rule=f"{tp_ep_rule};shard/{grad_div}",
                    reason="persistent_grad_buffer",
                )
            )

    for layout in storage_layouts:
        if layout["kind"] != "gradient_bucket":
            continue
        padding = (layout["padded_elements"] - layout["elements"]) * main_width
        if padding:
            y4 += padding
            entries.append(StaticStorageEntry(next_sid(), layout["name"] + ".padding", (),
                           "Y4_grad_buffer", (padding // main_width,), plan.main_grad_dtype or plan.grad_dtype,
                           padding, "device", "replicated", "gradient_bucket_padding"))

    for b in manifest.buffers:
        if not b.persistent:
            continue
        if not b.host_only and stage_map.get(b.module_group, 0) != plan.pp_stage:
            continue
        if b.host_only and plan.pp_stage != 0:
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

    for rb in rs.resident_buffers:
        if rb.nbytes > 0:
            y6 += rb.nbytes
            entries.append(
                StaticStorageEntry(
                    storage_id=next_sid(),
                    name=rb.name,
                    aliases=(rb.name,),
                    category_y="Y6_other_buffer",
                    shape=(rb.nbytes,),
                    dtype=rb.dtype,
                    nbytes=rb.nbytes,
                    device="device",
                    shard_rule="per_device",
                    reason=rb.reason,
                )
            )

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
    init_total = steady_total - y3
    unknowns: List[str] = list(manifest.unknown_items)
    if zero_flat:
        unknowns.append("ZeRO-1/2 assumes one flat optimizer group per dense/expert partition in manifest "
                        "order, aligned to two elements per rank. Verify group order, per-parameter padding "
                        "and round-robin reordering.")
    if plan.ep_size > 1:
        unknowns.append("Verify expert mesh ordering and rank-local dispatcher traffic.")
    if plan.tp_splits or plan.cp_lengths:
        unknowns.append("Declared uneven TP/CP widths assume variable-size collectives without extra "
                        "packing buffers. Verify the selected backend.")
    if plan.base_runtime_bytes == 0:
        unknowns.append("Vendor BLAS/CANN persistent context workspace not modeled unless base_runtime_bytes is configured.")
    unknowns.append("Allocator reserved caching/fragmentation overhead is not empirically fitted; only physical lower bound (>= allocated) is reported.")
    if plan.cp_size > 1:
        unknowns.append("CP dynamic communication is excluded from the static ledger. Check the simulated attention schedule.")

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
        storage_layouts=tuple(storage_layouts),
        unknown_items=tuple(dict.fromkeys(unknowns)),
    )


def compute_interaction(
    manifest: ModelManifest,
    p00: TrainingPlan,
    p10: TrainingPlan,
    p01: TrainingPlan,
    p11: TrainingPlan,
) -> int:
    """Compute joint configuration interaction J = F11 - F10 - F01 + F00."""
    f00 = compute_static_ledger(manifest, p00).resident_steady_bytes
    f10 = compute_static_ledger(manifest, p10).resident_steady_bytes
    f01 = compute_static_ledger(manifest, p01).resident_steady_bytes
    f11 = compute_static_ledger(manifest, p11).resident_steady_bytes
    return f11 - f10 - f01 + f00
