"""Model-agnostic execution engine uniting StaticLedger, IR/ops, and composable RuntimeSpec runtimes."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import TrainingPlan
from .execution_policy import resolve_execution
from .source_placement import bind_flat_graph, bind_nested_groups
from .mesh import resolve_mesh
from .parallel import lower_parallel
from .review import review_inputs
from .framework_spec import FrameworkSpec
from .frameworks import (
    ActivationOffloadRuntime,
    EPRuntime,
    FSDP2Runtime,
    OptimizerRuntime,
    RuntimeHookExecutor,
    WrapUnit,
    build_wrap_units,
    get_framework_profile,
)
from .frameworks.program import ProgramRuntime
from .frameworks.execution import execution_plan, runtime_name
from .frameworks.pytorch_fsdp1 import FSDP1Runtime
from .frameworks.deepspeed import ZeroRuntime
from .frameworks.megatron import CoreRuntime
from .graph import MemoryGraph
from .ir import ModelGraphSpec, ModuleBlock
from .ops import GraphExecContext, OpSavedState, TensorState, emit_backward, emit_forward
from .schema import ModelManifest, PredictionResult

from .static_model import compute_static_ledger, group_pp_stage_map


def _block_wrap_units(block: ModuleBlock, manifest: ModelManifest, units: Dict[str, WrapUnit]) -> List[str]:
    found: List[str] = []
    seen: set[str] = set()
    if block.wrap_unit and block.wrap_unit in units:
        found.append(block.wrap_unit)
        seen.add(block.wrap_unit)
    for node in block.ops:
        for pname in node.params:
            owner = manifest.resolve_owner_param(pname)
            if owner.module_group in units and owner.module_group not in seen:
                found.append(owner.module_group)
                seen.add(owner.module_group)
    return found


def _block_stage_group(
    blk: ModuleBlock,
    manifest: ModelManifest,
    stage_map: Dict[str, int],
) -> Optional[str]:
    if blk.pp_stage_group:
        return blk.pp_stage_group
    if blk.name in stage_map:
        return blk.name
    if blk.wrap_unit:
        return blk.wrap_unit
    for node in blk.ops:
        if node.params:
            return manifest.resolve_owner_param(node.params[0]).module_group
    return None


def _stage_blocks(graph_spec: ModelGraphSpec, plan: TrainingPlan) -> Tuple[List[ModuleBlock], Set[str]]:
    if plan.pp_size <= 1:
        return list(graph_spec.blocks), set()
    stage_map = group_pp_stage_map(graph_spec.manifest, plan)
    selected: List[ModuleBlock] = []
    downstream_inputs: Set[str] = set()
    for blk in graph_spec.blocks:
        if blk.is_loss_block:
            stg = plan.pp_size - 1
        else:
            grp = _block_stage_group(blk, graph_spec.manifest, stage_map)
            stg = stage_map.get(grp, 0) if grp is not None else 0
        if stg == plan.pp_stage:
            selected.append(blk)
        elif stg > plan.pp_stage:
            downstream_inputs.update(blk.inputs)
            for node in blk.ops:
                downstream_inputs.update(node.inputs)
    return selected, downstream_inputs


def _infer_pp_tensor_specs(
    graph_spec: ModelGraphSpec,
    plan: TrainingPlan,
) -> Dict[str, Tuple[Tuple[int, ...], str, bool]]:
    """Run a fast full-graph dry pass to obtain exact shapes/dtypes for pipeline stage boundaries."""
    dry_g = MemoryGraph()
    dry_ctx = GraphExecContext(dry_g, graph_spec.manifest, plan)
    for tspec in graph_spec.inputs:
        dry_ctx.tensors[tspec.name] = TensorState(
            None,
            tspec.shape,
            tspec.dtype,
            requires_grad=tspec.requires_grad,
        )
    for blk in graph_spec.blocks:
        for node in blk.ops:
            emit_forward(dry_ctx, node, module=blk.name, prefix="dry.")
    return {name: (ts.shape, ts.dtype, ts.requires_grad) for name, ts in dry_ctx.tensors.items()}


def _collect_live_saved_block_ids(saved_blocks: Dict[str, List[OpSavedState]]) -> set[int]:
    ids: set[int] = set()
    for states in saved_blocks.values():
        for st in states:
            ids.update(st.saved_ids)
    return ids


def _prepare_wrap_units(
    ctx: GraphExecContext,
    runtime: FSDP2Runtime | CoreRuntime | ProgramRuntime,
    block_units: List[List[str]],
    pos: int,
    pending: Dict[str, Tuple[List[int], List[int]]],
    depth: int,
    *,
    backward: bool = False,
) -> None:
    """Consume this block's gathers and refill the window in execution order."""
    current = block_units[pos]
    enter = runtime.pre_backward if backward else runtime.pre_forward
    for unit in reversed(current) if backward else current:
        ready = (unit, pending.pop(unit)) if unit in pending else None
        weights, _ = enter(unit, prefetched=ready)
        ctx.unit_weight_ids[unit] = weights

    phase = "backward" if backward else "forward"
    edges = getattr(runtime, "registered_targets", {}).get(phase, {})
    if edges and (getattr(runtime, "replace_window", False) or any(u in edges for u in current)):
        for owner in current:
            for target in edges.get(owner, ()):
                if target in current or target in pending:
                    continue
                if backward and not any(target in group for group in block_units[:pos]):
                    runtime.g.backend.assumptions[
                        f"Skipped backward prefetch {owner} -> {target} without a remaining consumer."] = None
                    continue
                runtime.issue_prefetch(target, pending)
        return
    if backward and current and current[-1] in ctx.plan.disable_implicit_prefetch_units:
        return
    if len(pending) >= depth or (backward and not current):
        return
    ahead = range(pos - 1, -1, -1) if backward else range(pos + 1, len(block_units))
    for index in ahead:
        upcoming = block_units[index]
        for unit in reversed(upcoming) if backward else upcoming:
            if unit in current or unit in pending:
                continue
            pending[unit] = runtime.unshard(unit, prefetch=True)
            if len(pending) == depth:
                return


def _run_micro_forward(
    micro: int,
    graph_spec: ModelGraphSpec,
    stage_blocks: List[ModuleBlock],
    plan: TrainingPlan,
    g: MemoryGraph,
    unit_rt: FSDP2Runtime | CoreRuntime | ProgramRuntime,
    act_offload: ActivationOffloadRuntime,
    ep_rt: EPRuntime,
    units: Dict[str, WrapUnit],
    param_blocks: Dict[str, int],
    buffer_blocks: Dict[str, int],
    *,
    pp_tensor_specs: Optional[Dict[str, Tuple[Tuple[int, ...], str, bool]]] = None,
    pp_downstream_inputs: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    manifest = graph_spec.manifest
    g.phase = "forward"
    g.microbatch = micro
    unit_rt.last_micro = micro == plan.grad_accum_steps

    ctx = GraphExecContext(
        g,
        manifest,
        plan,
        param_blocks=param_blocks,
        buffer_blocks=buffer_blocks,
        ep_runtime=ep_rt,
    )
    ctx.unit_weight_ids = {k: list(v) for k, v in unit_rt.resident_weights.items()}

    # 1. Emit microbatch input tensors
    pinned_inputs: List[int] = []
    if graph_spec.inputs:
        in_outs: List[Tuple[str, str, int, Tuple[int, ...], str]] = []
        for tspec in graph_spec.inputs:
            in_outs.append(
                (tspec.name, tspec.category, ctx.nbytes(tspec.shape, tspec.dtype), tspec.shape, tspec.dtype)
            )
        in_bids = g.emit("batch.inputs", module="data", outputs=in_outs, external=True)
        for tspec, bid in zip(graph_spec.inputs, in_bids):
            if tspec.pinned_for_step:
                g.blocks[bid].pinned = True
                pinned_inputs.append(bid)
            ctx.tensors[tspec.name] = TensorState(bid, tspec.shape, tspec.dtype, requires_grad=tspec.requires_grad)

    # 2. General pipeline activation receive for any upstream cross-stage tensor consumed in this stage
    recv_inputs: List[str] = []
    if plan.pp_size > 1 and plan.pp_stage > 0 and stage_blocks:
        produced_locally: Set[str] = set(ctx.tensors.keys())
        for blk in stage_blocks:
            for node in blk.ops:
                produced_locally.update(node.outputs)
        needed_order: List[str] = []
        seen_in: Set[str] = set()
        for blk in stage_blocks:
            for nm in (*blk.inputs, *(in_n for nd in blk.ops for in_n in nd.inputs)):
                if nm not in produced_locally and nm not in seen_in:
                    seen_in.add(nm)
                    needed_order.append(nm)
        for idx_i, in_name in enumerate(needed_order):
            if pp_tensor_specs and in_name in pp_tensor_specs:
                shp, dt, req_grad = pp_tensor_specs[in_name]
            else:
                ref = next(iter(ctx.tensors.values()))
                shp, dt, req_grad = ref.shape, plan.compute_dtype, True
            bid = g.temp(
                f"pp.recv_act.m{micro}.{idx_i}",
                ctx.nbytes(shp, dt),
                module="pp",
                category="comm_buffer",
                shape=shp,
                dtype=dt,
                external=True,
            )
            ctx.tensors[in_name] = TensorState(bid, shp, dt, requires_grad=req_grad)
            recv_inputs.append(in_name)

    block_units_list = [_block_wrap_units(b, manifest, units) for b in stage_blocks]
    root = plan.fsdp_root_unit if plan.framework_profile == "pytorch_2.10_fsdp2" else None
    root_end = None
    if root:
        # The parent owns one pair of hooks around the model, not a pair per consumer.
        model_positions = [i for i, b in enumerate(stage_blocks) if not b.is_loss_block]
        if (not model_positions or model_positions != list(range(len(model_positions)))
                or not any(root in block_units_list[i] for i in model_positions)
                or any(root in us for us in block_units_list[len(model_positions):])):
            raise ValueError("FSDP2 root requires consecutive model blocks and a separate external loss")
        root_end = model_positions[-1]
        block_units_list = [[u for u in us if u != root] for us in block_units_list]
        ctx.unit_weight_ids[root], _ = unit_rt.pre_forward(root)
    checkpoints: Dict[str, List[Tuple[str, int, Tuple[int, ...], str]]] = {}
    ckpt_boundary_specs: Dict[str, List[Tuple[Tuple[int, ...], str, int]]] = {}
    saved_blocks: Dict[str, List[OpSavedState]] = {}
    prefetched_fwd: Dict[str, Tuple[List[int], List[int]]] = {}
    last_use = {name: i for i, block in enumerate(stage_blocks)
                for node in block.ops for name in node.inputs}
    shared_ids = set()

    for pos, blk in enumerate(stage_blocks):
        b_units = block_units_list[pos]

        boundary_entries: List[Tuple[str, int, Tuple[int, ...], str]] = []
        boundary_specs: List[Tuple[Tuple[int, ...], str, int]] = []
        if blk.checkpoint and not plan.inference_only:
            in_names = blk.inputs or (() if not blk.ops else blk.ops[0].inputs[:1])
            for in_name in in_names:
                ts = ctx.tensors.get(in_name)
                if ts is not None and ts.block_id is not None and not g.blocks[ts.block_id].resident:
                    boundary_entries.append((in_name, ts.block_id, ts.shape, ts.dtype))

        _prepare_wrap_units(ctx, unit_rt, block_units_list, pos, prefetched_fwd, plan.fwd_prefetch)

        op_states: List[OpSavedState] = []
        for node in blk.ops:
            st = emit_forward(ctx, node, module=blk.name)
            op_states.append(st)

        if blk.checkpoint and not plan.inference_only:
            if boundary_entries:
                # A checkpoint does not own storage retained by another backward,
                # a future forward consumer (including a view), or the training step.
                candidates = {bid for _, bid, _, _ in boundary_entries}
                shared = {t.block_id for key, t in ctx.tensors.items()
                          if t.block_id in candidates and (last_use.get(key, -1) > pos
                                                         or key in (pp_downstream_inputs or ()))}
                shared.update(bid for bid in candidates if g.blocks[bid].pinned or bid in shared_ids)
                seen = set()
                for _, bid, _, _ in boundary_entries:
                    if bid in seen:
                        shared.add(bid)
                    seen.add(bid)
                shared_ids.update(shared)
                boundary_entries = [e for e in boundary_entries if e[1] not in shared]
                for _, bid, _, _ in boundary_entries:
                    g.blocks[bid].category = "checkpoint"
                    g.blocks[bid].pinned = True
                boundary_specs = [(shp, dt, g.blocks[bid].nbytes) for _, bid, shp, dt in boundary_entries]
                if plan.activation_offload:
                    act_offload.offload_boundary(blk.name, [e[1] for e in boundary_entries])
                    checkpoints[blk.name] = [(n, -1, shp, dt) for n, _, shp, dt in boundary_entries]
                else:
                    checkpoints[blk.name] = boundary_entries
            ckpt_boundary_specs[blk.name] = boundary_specs
        elif not plan.inference_only:
            saved_blocks[blk.name] = op_states
            shared_ids.update(bid for st in op_states for bid in st.saved_ids)

        for u in b_units:
            unit_rt.post_forward(u, is_loss=blk.is_loss_block)
            ctx.unit_weight_ids[u] = list(unit_rt.resident_weights.get(u, ()))
        if pos == root_end:
            unit_rt.post_forward(root)
            ctx.unit_weight_ids[root] = list(unit_rt.resident_weights.get(root, ()))

    send_outputs: List[str] = []
    if plan.pp_size > 1 and plan.pp_stage < plan.pp_size - 1 and stage_blocks:
        if pp_downstream_inputs:
            send_outputs = [
                oname
                for blk in stage_blocks
                for node in blk.ops
                for oname in node.outputs
                if oname in pp_downstream_inputs and oname in ctx.tensors
            ]
        if not send_outputs and stage_blocks[-1].outputs:
            send_outputs = [n for n in stage_blocks[-1].outputs if n in ctx.tensors]
        if not send_outputs and stage_blocks[-1].ops:
            send_outputs = [n for n in stage_blocks[-1].ops[-1].outputs if n in ctx.tensors]
        send_ids = [ctx.tensors[n].block_id for n in send_outputs if ctx.tensors[n].block_id is not None]
        if send_ids:
            g.emit(f"pp.send_act.m{micro}", module="pp", inputs=send_ids, external=True)

    return {
        "micro": micro,
        "ctx": ctx,
        "stage_blocks": stage_blocks,
        "block_units_list": block_units_list,
        "root_end": root_end,
        "outstanding_gathers": prefetched_fwd,
        "checkpoints": checkpoints,
        "ckpt_boundary_specs": ckpt_boundary_specs,
        "saved_blocks": saved_blocks,
        "pinned_inputs": pinned_inputs,
        "recv_inputs": recv_inputs,
        "send_outputs": send_outputs,
    }


def _run_micro_backward(
    state: Dict[str, Any],
    graph_spec: ModelGraphSpec,
    plan: TrainingPlan,
    g: MemoryGraph,
    unit_rt: FSDP2Runtime | CoreRuntime | ProgramRuntime,
    act_offload: ActivationOffloadRuntime,
    is_last_micro: bool,
) -> None:
    param_order = {p.name: i for i, p in enumerate(graph_spec.manifest.parameters)}
    ctx: GraphExecContext = state["ctx"]
    stage_blocks: List[ModuleBlock] = state["stage_blocks"]
    block_units_list: List[List[str]] = state["block_units_list"]
    checkpoints: Dict[str, List[Tuple[str, int, Tuple[int, ...], str]]] = state["checkpoints"]
    ckpt_boundary_specs: Dict[str, List[Tuple[Tuple[int, ...], str, int]]] = state["ckpt_boundary_specs"]
    saved_blocks: Dict[str, List[OpSavedState]] = state["saved_blocks"]
    g.microbatch = state["micro"]
    unit_rt.last_micro = is_last_micro

    if plan.pp_size > 1 and plan.pp_stage < plan.pp_size - 1 and stage_blocks:
        g.phase = "backward"
        for idx_o, out_name in enumerate(state.get("send_outputs", ())):
            t = ctx.tensors.get(out_name)
            if t is not None and t.requires_grad:
                dy = g.temp(
                    f"pp.recv_grad.m{state['micro']}.{idx_o}",
                    ctx.nbytes(t.shape, t.dtype),
                    module="pp",
                    category="comm_buffer",
                    shape=t.shape,
                    dtype=t.dtype,
                    external=True,
                )
                ctx.grads[out_name] = dy

    # Determine the final backward block where each wrap_unit finishes all its gradients (handles tied_to)
    last_bwd_pos_for_unit: Dict[str, int] = {}
    for pos in reversed(range(len(stage_blocks))):
        for u in block_units_list[pos]:
            last_bwd_pos_for_unit[u] = pos

    ckpt_block_order = [stage_blocks[p].name for p in reversed(range(len(stage_blocks))) if stage_blocks[p].checkpoint]
    ckpt_pos_map = {name: idx for idx, name in enumerate(ckpt_block_order)}

    prefetched_bwd = state["outstanding_gathers"]
    root = plan.fsdp_root_unit if state["root_end"] is not None else None
    if root:
        last_bwd_pos_for_unit[root] = 0
    bwd_positions = list(reversed(range(len(stage_blocks))))
    g.phase = "backward"
    for target in getattr(unit_rt, "root_backward_prefetch", ()):
        if target not in prefetched_bwd:
            unit_rt.issue_prefetch(target, prefetched_bwd)

    for b_idx, pos in enumerate(bwd_positions):
        blk = stage_blocks[pos]
        b_units = block_units_list[pos]
        g.phase = "backward"

        if pos == state["root_end"]:
            ctx.unit_weight_ids[root], _ = unit_rt.pre_backward(root)
            if not b_units and plan.effective_bwd_prefetch and root not in plan.disable_implicit_prefetch_units:
                prior = next((us for us in reversed(block_units_list[:pos]) if us), ())
                if prior:
                    unit_rt.issue_prefetch(prior[-1], prefetched_bwd)
        _prepare_wrap_units(ctx, unit_rt, block_units_list, pos, prefetched_bwd, plan.effective_bwd_prefetch, backward=True)

        if blk.checkpoint:
            raw_ckpts = checkpoints.pop(blk.name, [])
            restored_inputs: Dict[str, TensorState] = {}
            release_ckpt_ids: List[int] = []
            if plan.activation_offload and blk.name in ckpt_pos_map:
                h2d_ids = act_offload.prefetch_for_backward(ckpt_block_order, ckpt_pos_map[blk.name], ckpt_boundary_specs)
                for (in_name, _, shp, dt), h2d_id in zip(raw_ckpts, h2d_ids, strict=True):
                    original = ctx.tensors[in_name]
                    restored_inputs[in_name] = TensorState(h2d_id, shp, dt, original.requires_grad,
                                                           original.stride, original.storage_offset)
            else:
                for in_name, bid, shp, dt in raw_ckpts:
                    original = ctx.tensors.get(in_name)
                    restored_inputs[in_name] = (original.alias(shp, original.stride)
                                                if original and original.block_id == bid else TensorState(bid, shp, dt))
                    release_ckpt_ids.append(bid)

            rec_ctx = ctx.clone_for_recompute(restored_inputs)
            rec_states = [emit_forward(rec_ctx, node, module=blk.name, prefix="recompute.") for node in blk.ops]
            for st in reversed(rec_states):
                emit_backward(rec_ctx, st, module=blk.name)

            if plan.activation_offload:
                act_offload.release_after_backward(blk.name)
            elif release_ckpt_ids:
                still_needed = _collect_live_saved_block_ids(saved_blocks)
                to_release: List[int] = []
                for bid in release_ckpt_ids:
                    if bid in still_needed:
                        g.blocks[bid].pinned = False
                    else:
                        to_release.append(bid)
                if to_release:
                    g.release(f"ckpt.free.{blk.name}", to_release, module=blk.name, external=True)
        else:
            op_states = saved_blocks.pop(blk.name, [])
            for st in reversed(op_states):
                emit_backward(ctx, st, module=blk.name)

        for u in reversed(([root] if root and pos == 0 else []) + b_units):
            is_final_u = last_bwd_pos_for_unit.get(u) == pos
            grad_map = ctx.unit_full_grads.pop(u, {}) if is_final_u else {}
            grad_ids = [grad_map[name] for name in sorted(grad_map, key=lambda n: param_order.get(n, len(param_order)))]
            if g.auto_cp and grad_ids:
                g.emit(f"cp.all_reduce.grad.{u}", module=u, inputs=grad_ids, external=True)
            unit_rt.post_backward(u, grad_ids, final_use=is_final_u, hold_async_reduce=b_idx < len(bwd_positions) - 1)
            ctx.unit_weight_ids[u] = list(unit_rt.resident_weights.get(u, ()))

    if plan.pp_size > 1 and state.get("recv_inputs"):
        g.phase = "backward"
        for idx_r, in_name in enumerate(state["recv_inputs"]):
            d_in = ctx.grads.pop(in_name, None)
            if d_in is not None:
                g.emit(
                    f"pp.send_grad.m{state['micro']}.{idx_r}",
                    module="pp",
                    inputs=[d_in],
                    free_ids=[d_in],
                    external=True,
                )

    if prefetched_bwd:
        raise ValueError(f"Unconsumed registered prefetch: {sorted(prefetched_bwd)}")
    unit_rt.boundary("final_callback")


def run_prediction(
    graph_spec: ModelGraphSpec | dict, plan: TrainingPlan, *,
    options: dict | None = None, global_batch: int | None = None, quick: bool = False, sensitivity: bool = True,
    framework_spec: FrameworkSpec | None = None, facts: dict | None = None,
    evidence_root: Path | None = None, source_lookup: dict | None = None, hardware_profile=None,
) -> PredictionResult:
    """Predict once, keeping all assumptions and failed lookups visible."""
    from .prediction import prepare_prediction_context, predict_rank
    context = prepare_prediction_context(
        graph_spec, plan, global_batch=global_batch, framework_spec=framework_spec,
        facts=facts, evidence_root=evidence_root, source_lookup=source_lookup, hardware_profile=hardware_profile)
    return predict_rank(context, options, rank=plan.rank, quick=quick, sensitivity=sensitivity)


def _complete_review(result, graph_spec, plan, framework_spec, facts, evidence_root, options, *,
                     quick=False, sensitivity=True, baseline_events=None):
    audit = result.framework_profile["audit"]
    audit["purpose"] = "diagnostic" if quick else "prediction"
    skip = quick or not sensitivity
    audit["sensitivity"] = "skipped" if skip else "full"
    if skip:
        warning = "Release and plan sensitivity simulations skipped."
        audit["warnings"].append(warning)
        from dataclasses import replace
        result = replace(result, unknown_items=(*result.unknown_items, warning))
    if options is not None:
        audit["configuration_options"] = dict(options)
    from .uncertainty import prioritize_reviews
    prioritize_reviews(result, graph_spec, plan, framework_spec, facts, evidence_root,
                       quick=skip, baseline_events=baseline_events)
    return result


def _graph_with_contract(graph_spec, plan, facts):
    if facts:
        contract = facts["derived"].get("graph:embedding_backward_accum_dtype")
        if contract and not plan.inference_only and plan.compute_dtype in ("bf16", "fp16"):
            graph_spec = deepcopy(graph_spec)
            for block in graph_spec.blocks:
                for node in block.ops:
                    if node.op == "embedding":
                        node.attrs.setdefault("backward_accum_dtype", contract["value"])
                        if node.attrs["backward_accum_dtype"] != contract["value"]:
                            raise ValueError(f"{node.id}: backward_accum_dtype conflicts with {contract['source']}")
    return graph_spec


def _simulate(
    graph_spec: ModelGraphSpec, plan: TrainingPlan, *,
    framework_spec: FrameworkSpec | None = None, facts: dict | None = None,
    evidence_root: Path | None = None, source_lookup: dict | None = None,
) -> PredictionResult:
    """Shared simulator. Internal sweeps alone are not sealed predictions."""
    inputs = _prepare_simulation(graph_spec, plan, framework_spec=framework_spec, facts=facts,
                                 evidence_root=evidence_root, source_lookup=source_lookup)
    return _execute_simulation(*inputs)


def _prepare_simulation(graph_spec, plan, *, framework_spec=None, facts=None,
                        evidence_root=None, source_lookup=None):
    """Resolve the actual execution inputs before computing either bound or peak."""
    if framework_spec is None:
        plan = resolve_mesh(plan, facts)
    profile = get_framework_profile(plan.framework_profile, plan.runtime_spec)
    report_profile = profile.to_dict()
    framework_spec = deepcopy(framework_spec)
    graph_spec = _graph_with_contract(graph_spec, plan, facts)
    audit = review_inputs(graph_spec, plan, framework_spec, facts, evidence_root, source_lookup, report_profile)
    for block in graph_spec.blocks:
        for node in block.ops:
            if node.op == "chunked_cross_entropy" and "tile_schedule" in node.attrs:
                audit["tile_schedule"] = dict(node.attrs["tile_schedule"])
                audit["assumptions"].append("Vocabulary tiles reuse slots after stream waits. "
                                            "Use all token rows unless valid_tokens is supplied. "
                                            "Ignored labels and stream-internal scratch need verification.")
    if framework_spec is None:
        manifest = bind_nested_groups(graph_spec.manifest, plan, facts, audit["assumptions"])
        if manifest is not graph_spec.manifest:
            from dataclasses import replace
            graph_spec = replace(graph_spec, manifest=manifest)
            from .framework_spec import _digest
            audit["graph"]["effective_graph_sha256"] = _digest(graph_spec.to_dict())
    audit["purpose"] = "diagnostic"
    graph_spec, plan = bind_flat_graph(graph_spec, plan, facts, audit["assumptions"])
    if plan.fsdp_root_unit:
        from .framework_spec import _digest
        audit["graph"]["effective_graph_sha256"] = _digest(graph_spec.to_dict())
    plan = resolve_execution(plan, graph_spec.manifest, facts, evidence_root, audit["assumptions"], audit=audit)
    if plan.framework_profile.startswith("deepspeed_zero"):
        bucket = (facts or {}).get("derived", {}).get("placement:zero_bucket", {}).get("value")
        if bucket and bucket["version"] and plan.sharding_strategy == f"zero{bucket['stage']}":
            report_profile["version"] = bucket["version"]
    if getattr(facts, "default_main_grad_from_reduction", False) and plan.main_grad_dtype is None:
        from dataclasses import replace
        plan = replace(plan, main_grad_dtype=plan.reduce_dtype)
        audit["assumptions"].append(f"Using baseline main_grad_dtype={plan.reduce_dtype} from reduce_dtype.")
    from .references import classify_paths
    classify_paths(audit["source_analysis"]["reference_paths"], plan.main_grad_dtype or plan.grad_dtype)
    from .source_events import derive_optimizer_events
    framework_spec = derive_optimizer_events(plan, framework_spec, audit)
    from .source_attention import resolve_attention
    graph_spec = resolve_attention(graph_spec, plan, facts, evidence_root, audit)
    from .source_storage import resolve_storage
    graph_spec = resolve_storage(graph_spec, plan, facts, evidence_root, audit)
    report_profile["runtime_spec"] = plan.resolved_runtime_spec().to_dict()
    if (framework_spec and plan.effective_persistent_grad_buffer
            and (plan.main_grad_dtype or plan.grad_dtype) == "fp32"):
        for event in framework_spec.data["rules"].get("before_optimizer", []):
            if event["action"] == "allocate" and event["category"] == "gradient" and event["dtype"] == "fp32":
                audit["warnings"].append(f"{event['name']}: explicit FP32 allocation alongside FP32 main_grad. "
                                         "Verify .float() creates new storage or alias main_grad instead.")
    from .hardware import hardware_report, resolve_backend, check_operators
    backend = resolve_backend(plan, facts)
    check_operators(backend, graph_spec)
    audit["backend"] = backend
    audit["hardware"] = hardware_report(backend)
    audit["assumptions"].extend(audit["hardware"]["assumptions"])
    active = set(plan.wrap_units) if plan.wrap_units is not None else set(graph_spec.manifest.module_groups())
    blocks = [_block_wrap_units(b, graph_spec.manifest, active) for b in graph_spec.blocks]
    audit["execution_rules"] = execution_plan(plan, report_profile, framework_spec, facts, graph_spec, blocks, audit)
    return graph_spec, plan, framework_spec, report_profile


def _execute_simulation(graph_spec, plan, framework_spec, report_profile, *, ledger=None, layout=None,
                        baseline_events=None):
    report_profile = deepcopy(report_profile)
    audit = report_profile["audit"]
    backend = audit["backend"]
    g, ledger, sweep = _simulate_events(graph_spec, plan, framework_spec, backend, ledger=ledger, layout=layout,
                                         execution=audit["execution_rules"]["rules"],
                                         optimizer_source=audit.get("optimizer_source"))
    if baseline_events is not None:
        baseline_events.append((g, ledger, sweep))
    if g.ep_dispatches:
        audit["ep_dispatch_bounds"] = g.ep_dispatches
    if g.backend.workspace_audit:
        audit["workspace_coverage"] = g.backend.workspace_audit.report()
    if g.backend.operator_records or g.backend.workspace_audit:
        audit["unmatched_operator_phases"] = sorted(f"{op}.{phase}" for op, phase in g.backend.missed_ops)
        if g.backend.missed_ops:
            audit["warnings"].append("Unmatched ACLNN operator sites in " + ", ".join(audit["unmatched_operator_phases"]))
    steady_pk = sweep.steady_peak["peak_bytes"]
    budget = audit["hardware"]["budget"]["allocated_budget_bytes"]
    if budget is not None:
        audit["hardware"]["allocated_headroom_bytes"] = budget - max(r["peak_bytes"] for r in sweep.rows)
    res_lower = {
        "lower_bound_bytes": steady_pk,
        "lower_bound_gib": round(steady_pk / (1024 ** 3), 4),
        "allocator_fragmentation": "unknown",
        "note": "Exact physical lower bound (reserved >= allocated); allocator caching/fragmentation is not empirically fitted.",
    }

    curve = [
        {
            "event_id": r["event_id"],
            "step": r["step"],
            "microbatch": r["microbatch"],
            "phase": r["phase"],
            "allocated_bytes": r["peak_bytes"],
            "resident_bytes": r["resident_bytes"],
            "dynamic_bytes": r["dynamic_bytes"],
        }
        for r in sweep.rows
    ]

    from .backend import nearest_workspace
    audit["peak_impact"] = g.backend.impact(sweep.rows)
    audit["nearest_workspace"] = nearest_workspace(sweep.rows, audit["peak_impact"])
    audit["assumptions"].extend(g.backend.assumptions)
    audit["warnings"].extend(note for note in g.backend.assumptions if "backward_accum_dtype" in note)
    unused = sorted(set(range(len(backend.get("workspaces", [])))) - g.backend.used)
    if unused:
        audit["warnings"].append(f"Unmatched workspace signatures at indices {unused}; not applied")
    audit["assumptions"] = list(dict.fromkeys(audit["assumptions"]))
    all_unknowns = tuple(dict.fromkeys([*ledger.unknown_items, *graph_spec.unknown_items,
                                      *audit["assumptions"], *audit["warnings"]]))

    return PredictionResult(
        schema_version="mempred-v2",
        metric_scope="logical_device_allocated_bytes",
        rank=plan.rank,
        device_id=plan.device_id,
        framework_profile=report_profile,
        model_summary=graph_spec.manifest.summary(),
        plan_summary=plan.to_dict(),
        static_ledger=ledger,
        cold_peak=sweep.cold_peak,
        steady_peak=sweep.steady_peak,
        phase_peaks=sweep.phase_peaks,
        event_table=sweep.rows,
        timeline_curve=curve,
        reserved_lower_bound=res_lower,
        unknown_items=all_unknowns,
    )


def _simulate_events(graph_spec, plan, framework_spec, backend, *, optimizer_source=None, ledger=None,
                     layout=None, execution=None):
    """Execute a checked baseline or an internal change to its release schedule."""
    profile = get_framework_profile(plan.framework_profile, plan.runtime_spec)
    rs = plan.resolved_runtime_spec()
    if plan.activation_offload and not any(b.checkpoint for b in graph_spec.blocks):
        raise ValueError("activation_offload=True requires at least one checkpoint=True ModuleBlock in ModelGraphSpec")

    graph_spec, parallel_notes, auto_cp = layout if layout is not None else lower_parallel(graph_spec, plan)
    if ledger is None:
        ledger = compute_static_ledger(graph_spec.manifest, plan)
    g = MemoryGraph(backend)
    for note in parallel_notes:
        g.backend.assumptions[note] = None
    g.auto_cp = auto_cp
    units = build_wrap_units(graph_spec.manifest, plan, ledger)
    hooks = RuntimeHookExecutor(g, plan, ledger, rs, units)
    args = (g, graph_spec.manifest, plan, ledger, units)
    runtime = runtime_name(plan.framework_profile, framework_spec is not None, plan)
    if plan.framework_profile == "pytorch_2.10_fsdp2" and plan.fsdp_root_unit and (
            runtime != "FSDP2Runtime" or plan.fsdp_root_unit not in units):
        raise ValueError("fsdp_root_unit must name an active FSDP2 preset unit")
    if execution and execution["runtime"] != runtime:
        raise ValueError("Execution rules and reviewed runtime disagree")
    if runtime == "ProgramRuntime":
        if plan.grad_bucket_elements:
            g.backend.assumptions["Gradient bucket placement only. The supplied event program owns communication timing."] = None
        unit_rt = ProgramRuntime(*args, spec=framework_spec, hooks=hooks)
    elif runtime == "FSDP1Runtime":
        if plan.fsdp_root_unit is not None and plan.fsdp_root_unit not in units:
            raise ValueError("fsdp_root_unit must name an active FlatParameter group")
        g.backend.assumptions["FSDP1: one flat handle per module group in manifest order. "
                              f"Start alignment={plan.fsdp_flat_alignment or 1} element(s). "
                              "Root=" + str(plan.fsdp_root_unit)] = None
        unit_rt = FSDP1Runtime(*args, hooks=hooks)
    elif runtime == "ZeroRuntime":
        unit_rt = ZeroRuntime(*args, hooks=hooks, execution=execution)
    elif runtime == "CoreRuntime":
        unit_rt = CoreRuntime(*args, hooks=hooks)
    else:
        if plan.grad_bucket_elements:
            g.backend.assumptions["Gradient buckets use reverse manifest order, in-place communication and "
                                  "unit-level readiness. Overlapped work waits at the backward callback."] = None
        unit_rt = FSDP2Runtime(*args, hooks=hooks, eager_sharded_reduction=profile.eager_sharded_reduction,
                               execution=execution)
    opt_rt = OptimizerRuntime(g, graph_spec.manifest, plan, ledger, hooks=hooks)
    opt_rt.source_main_grad = bool(optimizer_source and optimizer_source["applied"])
    act_offload = ActivationOffloadRuntime(g, plan)
    ep_rt = EPRuntime(g, plan)

    param_blocks, buffer_blocks = unit_rt.emit_init()
    if framework_spec is not None:
        param_blocks = {}  # bind events select the active storage, even for replicated weights
    stage_blocks, pp_downstream_inputs = _stage_blocks(graph_spec, plan)
    pp_tensor_specs = _infer_pp_tensor_specs(graph_spec, plan) if plan.pp_size > 1 else None
    num_steps = 1 if plan.inference_only else plan.num_steps

    for step in range(1, num_steps + 1):
        g.step = step
        step_pinned_inputs: List[int] = []

        if plan.inference_only:
            for m_idx in range(plan.grad_accum_steps):
                st = _run_micro_forward(
                    m_idx + 1,
                    graph_spec,
                    stage_blocks,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    ep_rt,
                    units,
                    param_blocks,
                    buffer_blocks,
                    pp_tensor_specs=pp_tensor_specs,
                    pp_downstream_inputs=pp_downstream_inputs,
                )
                step_pinned_inputs.extend(st["pinned_inputs"])
            unit_rt.finish_step()
            if step_pinned_inputs:
                g.release("eval_cleanup", step_pinned_inputs, module="data", external=True)
            continue

        if plan.pp_schedule == "fill_drain" and plan.pp_size > 1:
            in_flight_fd: Dict[int, Dict[str, Any]] = {}
            for m_idx in range(plan.grad_accum_steps):
                st = _run_micro_forward(
                    m_idx + 1,
                    graph_spec,
                    stage_blocks,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    ep_rt,
                    units,
                    param_blocks,
                    buffer_blocks,
                    pp_tensor_specs=pp_tensor_specs,
                    pp_downstream_inputs=pp_downstream_inputs,
                )
                in_flight_fd[m_idx] = st
                step_pinned_inputs.extend(st["pinned_inputs"])
            for b_i in reversed(range(plan.grad_accum_steps)):
                _run_micro_backward(
                    in_flight_fd.pop(b_i),
                    graph_spec,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    is_last_micro=(b_i == 0),
                )
        elif plan.pp_schedule == "1f1b" and plan.pp_size > 1:
            num_warmup = min(plan.grad_accum_steps, max(0, plan.pp_size - plan.pp_stage - 1))
            in_flight: Dict[int, Dict[str, Any]] = {}
            for w_i in range(num_warmup):
                st = _run_micro_forward(
                    w_i + 1,
                    graph_spec,
                    stage_blocks,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    ep_rt,
                    units,
                    param_blocks,
                    buffer_blocks,
                    pp_tensor_specs=pp_tensor_specs,
                    pp_downstream_inputs=pp_downstream_inputs,
                )
                in_flight[w_i] = st
                step_pinned_inputs.extend(st["pinned_inputs"])
            for m_i in range(num_warmup, plan.grad_accum_steps):
                st = _run_micro_forward(
                    m_i + 1,
                    graph_spec,
                    stage_blocks,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    ep_rt,
                    units,
                    param_blocks,
                    buffer_blocks,
                    pp_tensor_specs=pp_tensor_specs,
                    pp_downstream_inputs=pp_downstream_inputs,
                )
                in_flight[m_i] = st
                step_pinned_inputs.extend(st["pinned_inputs"])
                b_i = m_i - num_warmup
                _run_micro_backward(
                    in_flight.pop(b_i),
                    graph_spec,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    is_last_micro=(b_i == plan.grad_accum_steps - 1),
                )
            for b_i in sorted(in_flight.keys()):
                _run_micro_backward(
                    in_flight.pop(b_i),
                    graph_spec,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    is_last_micro=(b_i == plan.grad_accum_steps - 1),
                )
        else:
            for m_idx in range(plan.grad_accum_steps):
                st = _run_micro_forward(
                    m_idx + 1,
                    graph_spec,
                    stage_blocks,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    ep_rt,
                    units,
                    param_blocks,
                    buffer_blocks,
                    pp_tensor_specs=pp_tensor_specs,
                    pp_downstream_inputs=pp_downstream_inputs,
                )
                step_pinned_inputs.extend(st["pinned_inputs"])
                _run_micro_backward(
                    st,
                    graph_spec,
                    plan,
                    g,
                    unit_rt,
                    act_offload,
                    is_last_micro=(m_idx == plan.grad_accum_steps - 1),
                )

        g.phase = "optimizer"
        unit_rt.boundary("before_optimizer")
        opt_rt.step(unit_rt, param_blocks=param_blocks)
        unit_rt.boundary("after_optimizer")
        opt_rt.zero_grad(unit_rt)
        unit_rt.finish_step()
        hooks.release_all_remaining()
        if step_pinned_inputs:
            g.release(f"end_train_one_step:step{step}", step_pinned_inputs, module="data", external=True)

    if framework_spec is not None and unit_rt.unused_temporaries:
        raise ValueError(f"copy_temp rule(s) never executed: {sorted(unit_rt.unused_temporaries)}")
    if g.sp_gather_buffers:
        g.release("sp.release_gather_buffers", list(g.sp_gather_buffers.values()), module="runtime", external=True)
    if g.backend.workspace_audit:
        from .workspace_model import framework_events
        framework_events(g, plan)
    sweep = g.sweep(expected_steady_bytes=ledger.resident_steady_bytes)
    return g, ledger, sweep
