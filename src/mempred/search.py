"""Peak-guided search over counterfactual training configurations."""
from __future__ import annotations

import heapq
import math
from dataclasses import replace
from itertools import count

from .config import TrainingPlan
from .engine import _simulate, _stage_blocks
from .ir import ModelGraphSpec
from .static_model import compute_static_ledger, group_pp_stage_map


_BOOL = {"reshard_after_forward", "cpu_offload_params", "activation_offload"}
_SIZES = {"fsdp_size", "micro_batch", "ep_size", "pp_size"}
_PREFETCH = {"fwd_prefetch", "bwd_prefetch"}
_AXES = _BOOL | _SIZES | _PREFETCH | {"checkpoint"}


def _positive(name, n):
    if type(n) is not int or n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def _plan_dict(plan):
    return {k: v for k, v in plan.to_dict().items() if k in TrainingPlan.__dataclass_fields__}


def _data_parallel(plan):
    return plan.world_size // (plan.tp_size * plan.cp_size * plan.pp_size)


def _checkpointable(block):
    # Do not invent checkpoint boundaries for input embeddings, output heads or loss.
    if block.checkpoint:
        return True
    if block.is_loss_block or not block.inputs or not block.outputs or len(block.ops) < 2:
        return False
    available = set(block.inputs)
    for node in block.ops:
        if node.op in {"embedding", "cross_entropy"} or not available.issuperset(node.inputs):
            return False
        available.update(node.outputs)
    return available.issuperset(block.outputs)


def _axes(graph, plan, space, batch, total, symbolic):
    dp = _data_parallel(plan)
    original = tuple(b.name for b in graph.blocks if b.checkpoint)
    eligible = tuple(b.name for b in graph.blocks if _checkpointable(b))
    fsdp = plan.sharding_strategy in ("fsdp2", "hsdp")
    if space is None:
        space = {"checkpoint": ["original", "all", "none"]}
        if fsdp:
            space.update(fsdp_size=_divisors(dp), reshard_after_forward=[True, False],
                         bwd_prefetch=[0, plan.effective_bwd_prefetch], fwd_prefetch=[0, plan.fwd_prefetch])
        if symbolic:
            space["micro_batch"] = _divisors(total // dp)
    if not isinstance(space, dict) or set(space) - _AXES:
        raise ValueError(f"Search space must be a mapping of these axes: {sorted(_AXES)}")
    if not fsdp and set(space) & {"fsdp_size", "reshard_after_forward", *_PREFETCH}:
        raise ValueError("Sharding and prefetch axes require an FSDP2/HSDP plan")
    if "pp_size" in space and plan.pp_stage_groups is not None:
        raise ValueError("Changing pp_size requires automatic stage placement")
    if "ep_size" in space and (not any(p.is_expert for p in graph.manifest.parameters)
                               or not any(n.op == "ep_all_to_all" for b in graph.blocks for n in b.ops)):
        raise ValueError("ep_size requires expert parameters and explicit ep_all_to_all operators")
    axes = {}
    for key in sorted(space):
        values = space[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} requires a non-empty list")
        normalized = []
        for v in values:
            if key in _BOOL and type(v) is not bool:
                raise ValueError(f"{key} requires booleans")
            if key in _SIZES:
                _positive(key, v)
            if key in _PREFETCH and (type(v) is not int or v < 0):
                raise ValueError(f"{key} requires non-negative integers")
            if key == "micro_batch" and v != batch and not symbolic:
                raise ValueError("Changing micro_batch requires symbolic B in the original graph inputs")
            if key == "checkpoint":
                if isinstance(v, list) and all(isinstance(name, str) and name in eligible for name in v):
                    v = tuple(name for name in eligible if name in v)
                elif v in ("original", "all", "none"):
                    v = {"original": original, "all": eligible, "none": ()}[v]
                else:
                    raise ValueError("checkpoint requires original, all, none or eligible block names")
            if v not in normalized:
                normalized.append(v)
        initial = {"checkpoint": original, "micro_batch": batch, "bwd_prefetch": plan.effective_bwd_prefetch}
        preferred = initial[key] if key in initial else getattr(plan, key)
        axes[key] = sorted(normalized, key=lambda v: v != preferred)
    return axes


def _check_stages(graph, plan):
    if plan.pp_size == 1:
        return
    mapping = group_pp_stage_map(graph.manifest, plan)
    order = []
    for stage in range(plan.pp_size):
        blocks, _ = _stage_blocks(graph, replace(plan, pp_stage=stage))
        if not blocks:
            raise ValueError(f"Empty pipeline stage {stage}")
        for block in blocks:
            for node in block.ops:
                for name in node.params:
                    owner = graph.manifest.resolve_owner_param(name)
                    if mapping.get(owner.module_group) != stage:
                        raise ValueError(f"Cross-stage parameter {name} needs an explicit placement model")
        order.extend(blocks)
    if tuple(order) != graph.blocks:
        raise ValueError("Pipeline stages must be contiguous in graph order")


def _candidate(graph, plan, choice, total, batch):
    micro = choice.get("micro_batch", batch)
    pp = choice.get("pp_size", plan.pp_size)
    model_parallel = plan.tp_size * plan.cp_size * pp
    if plan.world_size % model_parallel:
        raise ValueError("Model parallel size must divide card count")
    dp = plan.world_size // model_parallel
    accum, rem = divmod(total, dp * micro)
    if rem or not accum:
        raise ValueError("Global batch must be divisible by DP size times micro_batch")
    shard = choice.get("fsdp_size", plan.fsdp_size)
    ep = choice.get("ep_size", plan.ep_size)
    if dp % shard or dp % ep or (ep > 1 and shard > 1 and shard % ep):
        raise ValueError("DP must divide into whole shard and expert groups; EP must fit within sharded groups")
    if ep > 1 and any(p.is_expert and p.shape[0] % ep for p in graph.manifest.parameters):
        raise ValueError("Expert tensor counts must be divisible by ep_size")
    changes = {k: v for k, v in choice.items() if k not in ("checkpoint", "micro_batch")}
    if plan.sharding_strategy in ("fsdp2", "hsdp"):
        changes["sharding_strategy"] = "fsdp2" if shard == dp else "hsdp"
    schedule = "none" if pp == 1 else ("1f1b" if plan.pp_schedule == "none" else plan.pp_schedule)
    current = replace(plan, **changes, pp_schedule=schedule, pp_stage=0, grad_accum_steps=accum, rank=0)
    if "checkpoint" in choice:
        names = set(choice["checkpoint"])
        graph = replace(graph, blocks=tuple(replace(b, checkpoint=b.name in names) for b in graph.blocks))
    if current.activation_offload and not any(b.checkpoint for b in graph.blocks):
        raise ValueError("Activation offload requires checkpointed blocks")
    _check_stages(graph, current)
    return graph, current


def _evaluate(graph, plan, framework_factory):
    # The built-in runtime only reads rank via shard placement and pipeline stage.
    # Compare actual storage entries as well as group shapes before sharing a sweep.
    cache = {}
    representatives = {}
    peaks = []
    unknown = {}
    stride = plan.tp_size * plan.cp_size
    for rank in range(plan.world_size):
        stage = (rank // stride) % plan.pp_size
        placement = (stage, rank // (stride * plan.pp_size) % plan.fsdp_size)
        if framework_factory is None and placement in representatives:
            peaks.append(representatives[placement])
            continue
        local = replace(plan, rank=rank, pp_stage=stage)
        key = rank
        if framework_factory is None:
            ledger = compute_static_ledger(graph.manifest, local)
            key = (stage, tuple((e.name, e.nbytes, e.device) for e in ledger.entries),
                   tuple((name, tuple(group.items())) for name, group in ledger.group_bytes.items()))
        if key not in cache:
            spec = framework_factory(graph, local) if framework_factory else None
            if framework_factory and spec is None:
                raise ValueError("Framework factory returned no program")
            result = _simulate(graph, local, framework_spec=spec)
            peak = max(result.event_table, key=lambda row: row["peak_bytes"])
            cache[key] = {
                "rank": rank, "stage": stage, "peak_bytes": peak["peak_bytes"],
                "cold_bytes": result.cold_peak["peak_bytes"], "steady_bytes": result.steady_peak["peak_bytes"],
                "cpu_resident_bytes": result.static_ledger.cpu_resident_bytes,
                "trigger": {k: peak[k] for k in ("step", "event_id", "phase", "module", "op", "by_category_bytes")},
            }
            unknown.update(dict.fromkeys(result.unknown_items))
        representatives[placement] = cache[key]
        peaks.append(cache[key])
    worst = max(peaks, key=lambda p: p["peak_bytes"])
    return {
        "peak_bytes": worst["peak_bytes"], "worst_rank": worst["rank"], "trigger": worst["trigger"],
        "cold_bytes": max(p["cold_bytes"] for p in peaks), "steady_bytes": max(p["steady_bytes"] for p in peaks),
        "cpu_resident_bytes_per_rank_max": max(p["cpu_resident_bytes"] for p in peaks),
        "rank_peaks_bytes": [p["peak_bytes"] for p in peaks], "rank_sweeps": len(cache),
        "unknown_items": list(unknown),
    }


def _priority(row, key, old, new):
    """Use bytes exposed to a change for scheduling only. Never prune on this estimate."""
    cats = row["trigger"]["by_category_bytes"]
    state = ("weight", "master", "moment", "grad_shard", "grad_buffer", "optimizer_temp")
    active = ("activation", "checkpoint", "input", "workspace", "logits", "loss_buf")
    gathered = ("comm_buffer", "gathered_weight", "staging")
    targets = {
        "checkpoint": ("activation",),
        "activation_offload": ("checkpoint",),
        "cpu_offload_params": state,
        "micro_batch": active,
        "fsdp_size": state,
        "pp_size": state + active,
        "ep_size": state + gathered,
        "reshard_after_forward": gathered,
        "fwd_prefetch": gathered,
        "bwd_prefetch": gathered,
    }
    if key == "checkpoint":
        direction = len(new) > len(old)
    elif key in _PREFETCH or key == "micro_batch":
        direction = new < old
    else:
        direction = new > old
    exposed = sum(cats.get(c, 0) for c in targets[key]) if direction else 0
    return row["peak_bytes"] - exposed, exposed


def search_configurations(model_graph, plan=None, *, cards=None, global_batch=None, space=None,
                          capacity_bytes=None, budget=None, top_k=5, framework_factory=None):
    """Minimize the largest per-rank allocated peak in a finite space, without training."""
    _positive("top_k", top_k)
    for key, value in (("budget", budget), ("capacity_bytes", capacity_bytes), ("cards", cards)):
        if value is not None:
            _positive(key, value)
    assumptions = ["Offline configuration estimates; validate the target framework and backend before deployment.",
                   "Rank layout from fastest to slowest: TP, CP, PP, DP. Device ids are not assigned by search."]
    if plan is None:
        _positive("cards", cards)
        plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=cards, fsdp_size=cards)
        assumptions.append("No plan supplied: PyTorch 2.10 FSDP2, BF16, fused AdamW, full training, no CPU offload.")
    elif cards is not None and plan.world_size != cards:
        raise ValueError("cards conflicts with plan.world_size")
    if plan.inference_only or plan.num_steps < 2:
        raise ValueError("Search requires training with at least two simulated steps")
    if plan.framework_profile.startswith("custom") and not framework_factory and plan.runtime_spec is None:
        raise ValueError("Custom training requires a runtime_spec or a framework_factory")
    if framework_factory is None:
        assumptions.append(f"Using {plan.framework_profile} runtime rules without a source-verified event program.")
    raw = model_graph if isinstance(model_graph, dict) else model_graph.to_dict()
    graph = ModelGraphSpec.from_dict(raw) if isinstance(model_graph, dict) else model_graph
    if not graph.blocks or len(set(b.name for b in graph.blocks)) != len(graph.blocks):
        raise ValueError("Graph must have non-empty, uniquely named blocks")
    if not any(n.op in ("cross_entropy", "chunked_cross_entropy", "square_mean_loss")
               for block in graph.blocks for n in block.ops):
        raise ValueError("Training search needs a supported loss operator to seed backward")
    symbolic = any(t["shape"] and t["shape"][0] == "B" for t in raw.get("inputs", ()))
    batch = _positive("B", graph.dims.get("B", graph.inputs[0].shape[0] if graph.inputs and graph.inputs[0].shape else 1))
    if "B" not in graph.dims:
        assumptions.append(f"Microbatch inferred from the first input (fallback 1): {batch}")
    dp = _data_parallel(plan)
    total = batch * dp * plan.grad_accum_steps if global_batch is None else _positive("global_batch", global_batch)
    if total % dp and (space is None or "pp_size" not in space):
        raise ValueError("Global batch must be divisible by data parallel size")
    axes = _axes(graph, plan, space, batch, total, symbolic)
    if plan.op_workspace_bytes == 0:
        assumptions.append("No extra plan-level op_workspace_bytes. Operator-specific graph allocations still apply.")
    if "ep_size" in axes or plan.ep_size > 1:
        assumptions.append("Expert parallelism uses an evenly partitioned expert dimension within DP.")
    if "pp_size" in axes and plan.pp_schedule == "none":
        assumptions.append("New pipeline stages use 1F1B with contiguous placement.")
    if "micro_batch" in axes and len(axes["micro_batch"]) > 1:
        assumptions.append("Batch-dependent graph dimensions use symbolic B; fixed numeric shapes stay fixed.")
    if any(axes.get("cpu_offload_params", [plan.cpu_offload_params])) or any(
            axes.get("activation_offload", [plan.activation_offload])):
        assumptions.append("CPU offload is permitted. Host capacity, transfer time and throughput are not optimized.")
    if capacity_bytes is not None:
        assumptions.append("Capacity is an allocated budget. Allow separately for reserved memory and external allocations.")
    graph_cache = {batch: graph}
    keys = list(axes)
    size = math.prod(map(len, axes.values()))
    queue = []
    serial = count()
    seen = set()
    queued = {}

    def enqueue(point, priority, parent=None, axis=None, exposed=0):
        if point in seen or (point in queued and priority >= queued[point]):
            return
        queued[point] = priority
        heapq.heappush(queue, (priority, next(serial), point, parent, axis, exposed))

    enqueue((0,) * len(keys), 0)
    history = []
    winners = []
    best = None
    evaluated = 0
    while queue and (budget is None or evaluated < budget):
        _, _, point, parent, axis, exposed = heapq.heappop(queue)
        if point in seen:
            continue
        seen.add(point)
        choice = {key: axes[key][i] for key, i in zip(keys, point)}
        micro = choice.get("micro_batch", batch)
        row = dict(id=len(history), choice=choice, parent=parent, changed_axis=axis, targeted_bytes=exposed)
        try:
            if micro not in graph_cache:
                scaled = ModelGraphSpec.from_dict({**raw, "dims": {**graph.dims, "B": micro}})
                if scaled.manifest != graph.manifest:
                    raise ValueError("Batch change would alter model parameters or buffers")
                graph_cache[micro] = scaled
            candidate, local = _candidate(graph_cache[micro], plan, choice, total, batch)
            row.update(_evaluate(candidate, local, framework_factory))
        except ValueError as exc:
            row["rejected"] = str(exc)
        else:
            evaluated += 1
            row.update(micro_batch=micro, grad_accum_steps=local.grad_accum_steps, dp_size=_data_parallel(local))
            if parent is not None and "peak_bytes" in history[parent]:
                row["peak_delta_from_parent_bytes"] = row["peak_bytes"] - history[parent]["peak_bytes"]
            row["within_capacity"] = capacity_bytes is None or row["peak_bytes"] <= capacity_bytes
            score = (row["peak_bytes"], row["cpu_resident_bytes_per_rank_max"], local.grad_accum_steps, point)
            if best is None or score < best[0]:
                best = score, row, local, candidate
            if row["within_capacity"]:
                winners.append((score, row["id"]))
                winners.sort()
                del winners[top_k:]
        history.append(row)
        # Expand rejected points too: coupled axes can require more than one change.
        for j, key in enumerate(keys):
            for i, value in enumerate(axes[key]):
                if i == point[j]:
                    continue
                neighbor = point[:j] + (i,) + point[j + 1:]
                if "rejected" in row:
                    priority, weight = math.inf, 0
                else:
                    priority, weight = _priority(row, key, choice[key], value)
                enqueue(neighbor, priority, row["id"], key, weight)
    report = {
        "objective": "minimize maximum logical allocated bytes across all ranks and events",
        "model": graph.manifest.name, "cards": plan.world_size, "global_batch": total, "base_plan": _plan_dict(plan),
        "capacity_bytes": capacity_bytes, "budget": budget, "axes": axes, "space_size": size, "evaluated": evaluated,
        "rejected": len(history) - evaluated, "remaining": size - len(history), "complete": len(history) == size,
        "assumptions": assumptions, "top_ids": [i for _, i in winners], "history": history,
        "best": None, "minimum_evaluated_id": None,
    }
    if best:
        _, row, local, candidate = best
        report["minimum_evaluated_id"] = row["id"]
        report["minimum_evaluated_peak_bytes"] = row["peak_bytes"]
        if row["within_capacity"]:
            report["best"] = {**row, "plan": _plan_dict(local), "graph": candidate.to_dict()}
    return report
