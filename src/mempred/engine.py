"""Unified execution engine combining StaticLedger, MemoryGraph, in-graph, and off-graph builders."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .config import TrainingPlan
from .graph import MemoryGraph
from .in_graph import ResNetInGraphBuilder, TransformerInGraphBuilder
from .off_graph import (
    ActivationOffloadRuntime,
    EPRuntime,
    FSDP2Runtime,
    OptimizerRuntime,
    build_wrap_units,
)
from .schema import GIB, ModelSpec, PredictionResult, StaticLedger, dtype_width
from .static_model import compute_layer_grad_split_bytes, compute_static_ledger


def _is_layer_checkpointed(layer_attn: str, plan: TrainingPlan) -> bool:
    if plan.inference_only:
        return False
    if plan.activation_checkpointing == "none":
        return False
    if plan.activation_checkpointing == "full_layer":
        return True
    if plan.activation_checkpointing == "selective_linear_only":
        return layer_attn == "linear"
    return False


def _pp_range(model: ModelSpec, plan: TrainingPlan) -> Tuple[int, int]:
    if plan.pp_size <= 1:
        return 0, model.num_layers
    base = model.num_layers // plan.pp_size
    rem = model.num_layers % plan.pp_size
    lo = plan.pp_stage * base + min(plan.pp_stage, rem)
    cnt = base + (1 if plan.pp_stage < rem else 0)
    return lo, lo + cnt


def _run_transformer_micro_forward(
    micro: int,
    seq_len: int,
    model: ModelSpec,
    plan: TrainingPlan,
    in_graph: TransformerInGraphBuilder,
    fsdp_rt: FSDP2Runtime,
    act_offload: ActivationOffloadRuntime,
    ep_rt: EPRuntime,
    units: Dict,
    lo: int,
    hi: int,
) -> dict:
    g = in_graph.g
    g.phase = "forward"
    g.microbatch = micro
    tok_id, lbl_id = in_graph.forward_inputs(seq_len)

    vis_ckpts: List[int] = []
    if plan.pp_stage == 0 and model.has_vision:
        vis_units = [u for u in ("vision.stem", *(f"vision.block.{i}" for i in range(model.vision_layers)), "vision.merger") if u in units]
        if vis_units:
            vis_w, vis_comm = fsdp_rt.unshard(vis_units[0])
            vis_ckpts = in_graph.forward_vision_aux(vis_w)
            fsdp_rt.reshard(vis_units[0], vis_w, vis_comm)

    x: Optional[int] = None
    if plan.pp_stage == 0:
        if model.vocab_size > 0:
            emb_w, emb_comm = fsdp_rt.unshard("embedding")
            x = in_graph.forward_embedding(tok_id, emb_w, seq_len)
            fsdp_rt.reshard("embedding", emb_w, emb_comm)
        else:
            tokens = max(1, (plan.micro_batch_size * seq_len) // max(1, plan.cp_size))
            x = g.temp(
                "input.hidden",
                tokens * model.hidden_size * dtype_width(plan.compute_dtype),
                module="data",
                inputs=[tok_id],
                category="input",
                shape=(tokens, model.hidden_size),
                dtype=plan.compute_dtype,
            )
    else:
        tokens = max(1, (plan.micro_batch_size * seq_len) // max(1, plan.cp_size))
        x = g.temp(
            f"pp.recv_act.m{micro}",
            tokens * model.hidden_size * model.hc_count * dtype_width(plan.compute_dtype),
            module="pp",
            category="comm_buffer",
            dtype=plan.compute_dtype,
            external=True,
        )

    checkpoints: Dict[int, int] = {}
    saved_acts: Dict[int, Dict[str, object]] = {}
    prefetched: Optional[Tuple[List[int], List[int]]] = None
    pre_head_comm: List[int] = []

    for i in range(lo, hi):
        layer = model.layers[i]
        is_fine_moe = f"layer.{i}.experts" in units
        if is_fine_moe:
            nonexp_name = f"layer.{i}.non_expert"
            exp_name = f"layer.{i}.experts"
            if prefetched is not None:
                w_nonexp, comm_nonexp = prefetched
                prefetched = None
            else:
                w_nonexp, comm_nonexp = fsdp_rt.unshard(nonexp_name)
            w_exp, comm_exp = fsdp_rt.unshard(exp_name)
            w_ids = [*w_nonexp, *w_exp]
            if plan.fwd_prefetch > 0 and i + 1 < hi:
                next_uname = f"layer.{i + 1}.non_expert" if f"layer.{i + 1}.experts" in units else f"layer.{i + 1}"
                prefetched = fsdp_rt.unshard(next_uname, prefetch=True)
        else:
            uname = f"layer.{i}"
            if prefetched is not None:
                w_ids, comm_ids = prefetched
                prefetched = None
            else:
                w_ids, comm_ids = fsdp_rt.unshard(uname)
            if plan.fwd_prefetch > 0 and i + 1 < hi:
                next_uname = f"layer.{i + 1}.non_expert" if f"layer.{i + 1}.experts" in units else f"layer.{i + 1}"
                prefetched = fsdp_rt.unshard(next_uname, prefetch=True)

        prev_x = x
        is_ckpt = _is_layer_checkpointed(layer.attention_type, plan)
        x, sdict = in_graph.forward_layer(layer, x, w_ids, seq_len, recompute=False, ep_runtime=ep_rt)

        if is_ckpt and prev_x is not None:
            g.blocks[prev_x].category = "checkpoint"
            g.blocks[prev_x].pinned = True
            if plan.activation_offload:
                act_offload.offload_checkpoint(i, prev_x)
            else:
                checkpoints[i] = prev_x
        elif not plan.inference_only:
            saved_acts[i] = sdict

        # In CCE loss mode, the top layer's AllGather comm buffer overlaps into CCE entry (observed in S6)
        keep_last_comm = (i == hi - 1) and (plan.loss_impl == "chunked_cce") and (not plan.inference_only)
        if is_fine_moe:
            fsdp_rt.reshard(f"layer.{i}.non_expert", w_nonexp, comm_nonexp, release_comm=not keep_last_comm)
            fsdp_rt.reshard(f"layer.{i}.experts", w_exp, comm_exp, release_comm=not keep_last_comm)
            if keep_last_comm:
                pre_head_comm = [*comm_nonexp, *comm_exp]
        else:
            fsdp_rt.reshard(f"layer.{i}", w_ids, comm_ids, release_comm=not keep_last_comm)
            if keep_last_comm:
                pre_head_comm = comm_ids

    if plan.pp_stage < plan.pp_size - 1 and x is not None:
        g.emit(f"pp.send_act.m{micro}", module="pp", inputs=[x], external=True)

    return {
        "micro": micro,
        "seq_len": seq_len,
        "tok_id": tok_id,
        "lbl_id": lbl_id,
        "x": x,
        "vis_ckpts": vis_ckpts,
        "checkpoints": checkpoints,
        "saved_acts": saved_acts,
        "pre_head_comm": pre_head_comm,
    }


def _run_transformer_micro_backward(
    state: dict,
    model: ModelSpec,
    plan: TrainingPlan,
    in_graph: TransformerInGraphBuilder,
    fsdp_rt: FSDP2Runtime,
    act_offload: ActivationOffloadRuntime,
    ep_rt: EPRuntime,
    units: Dict,
    layer_grad_splits: Dict[int, Tuple[int, int, int]],
    lo: int,
    hi: int,
    is_last_micro: bool,
) -> None:
    g = in_graph.g
    seq_len = state["seq_len"]
    g.microbatch = state["micro"]
    tokens = max(1, (plan.micro_batch_size * seq_len) // max(1, plan.cp_size))
    boundary_bytes = tokens * model.hidden_size * model.hc_count * dtype_width(plan.compute_dtype)

    dy: Optional[int] = None
    if plan.pp_stage == plan.pp_size - 1:
        g.phase = "loss"
        if model.vocab_size > 0:
            norm_w, norm_comm = fsdp_rt.unshard("norm")
            fsdp_rt.reshard("norm", [], norm_comm, release_comm=True)
            head_unit = "embedding" if model.tie_word_embeddings else "lm_head"
            head_w, head_comm = fsdp_rt.unshard(head_unit, keep_comm=False)
            # Release AllGather comm buffer before raw logits peak (matches S1 snapshot)
            if head_comm:
                fsdp_rt.reshard(head_unit, [], head_comm, release_comm=True)
            head_grad_bytes = units[head_unit].trainable_bytes(plan.compute_dtype) if head_unit in units else 0
            norm_grad_bytes = units["norm"].trainable_bytes(plan.compute_dtype) if "norm" in units else 0
            dy, _, _ = in_graph.forward_and_backward_loss(
                state["x"],
                state["lbl_id"],
                norm_w,
                head_w,
                head_grad_bytes,
                norm_grad_bytes,
                fsdp_rt,
                seq_len,
                pre_head_unsharded=state["pre_head_comm"],
            )
            fsdp_rt.reshard("norm", norm_w, [])
        else:
            dy, _, _ = in_graph.forward_and_backward_loss(
                state["x"], state["lbl_id"], [], [], 0, 0, None, seq_len
            )
    else:
        g.phase = "backward"
        dy = g.temp(
            f"pp.recv_grad.m{state['micro']}",
            boundary_bytes,
            module="pp",
            category="comm_buffer",
            dtype=plan.compute_dtype,
            external=True,
        )

    g.phase = "backward"
    checkpoints = state["checkpoints"]
    saved_acts = state["saved_acts"]
    prefetched_bwd: Optional[Tuple[List[int], List[int]]] = None

    for i in reversed(range(lo, hi)):
        layer = model.layers[i]
        is_fine_moe = f"layer.{i}.experts" in units
        if is_fine_moe:
            exp_name = f"layer.{i}.experts"
            nonexp_name = f"layer.{i}.non_expert"
            if prefetched_bwd is not None:
                w_exp, comm_exp = prefetched_bwd
                prefetched_bwd = None
            else:
                w_exp, comm_exp = fsdp_rt.unshard(exp_name)
            w_nonexp, comm_nonexp = fsdp_rt.unshard(nonexp_name)
            w_ids = [*w_exp, *w_nonexp]
            if plan.bwd_prefetch > 0 and i > lo:
                prev_uname = f"layer.{i - 1}.experts" if f"layer.{i - 1}.experts" in units else f"layer.{i - 1}"
                prefetched_bwd = fsdp_rt.unshard(prev_uname, prefetch=True)
        else:
            uname = f"layer.{i}"
            if prefetched_bwd is not None:
                w_ids, comm_ids = prefetched_bwd
                prefetched_bwd = None
            else:
                w_ids, comm_ids = fsdp_rt.unshard(uname)
            if plan.bwd_prefetch > 0 and i > lo:
                prev_uname = f"layer.{i - 1}.experts" if f"layer.{i - 1}.experts" in units else f"layer.{i - 1}"
                prefetched_bwd = fsdp_rt.unshard(prev_uname, prefetch=True)

        is_ckpt = _is_layer_checkpointed(layer.attention_type, plan)
        ckpt_in: Optional[int] = None
        if is_ckpt:
            if plan.activation_offload:
                ckpt_in = act_offload.prefetch_for_backward(i, boundary_bytes)
            else:
                ckpt_in = checkpoints.pop(i, None)

        exp_grad_b, mlp_nonexp_b, attn_grad_b = layer_grad_splits.get(i, (0, 0, 0))
        if is_fine_moe:
            dy, non_exp_grads, exp_grads = in_graph.backward_layer(
                layer,
                dy,
                ckpt_in,
                saved_acts.pop(i, None),
                w_ids,
                mlp_nonexp_b,
                seq_len,
                attn_grad_bytes=attn_grad_b,
                expert_grad_bytes=exp_grad_b,
                is_checkpointed=is_ckpt,
                ep_runtime=ep_rt,
            )
        else:
            dy, non_exp_grads, exp_grads = in_graph.backward_layer(
                layer,
                dy,
                ckpt_in,
                saved_acts.pop(i, None),
                w_ids,
                exp_grad_b + mlp_nonexp_b,
                seq_len,
                attn_grad_bytes=attn_grad_b,
                expert_grad_bytes=0,
                is_checkpointed=is_ckpt,
                ep_runtime=ep_rt,
            )

        if is_ckpt:
            if plan.activation_offload:
                act_offload.release_after_backward(i)
            elif ckpt_in is not None:
                g.release(f"ckpt.free.layer.{i}", [ckpt_in], module=f"layer.{i}", external=True)

        if is_fine_moe:
            fsdp_rt.post_backward(
                f"layer.{i}.experts",
                exp_grads,
                w_exp,
                comm_ids=comm_exp,
                hold_async_reduce=True,
            )
            fsdp_rt.post_backward(
                f"layer.{i}.non_expert",
                non_exp_grads,
                w_nonexp,
                comm_ids=comm_nonexp,
                hold_async_reduce=True,
            )
        else:
            fsdp_rt.post_backward(
                f"layer.{i}",
                [*non_exp_grads, *exp_grads],
                w_ids,
                comm_ids=comm_ids,
                hold_async_reduce=True,
            )

    # Vision runs before embedding in forward -> backward order is vision then embedding
    if plan.pp_stage == 0 and model.has_vision:
        vis_units = [u for u in ("vision.merger", *(f"vision.block.{i}" for i in reversed(range(model.vision_layers))), "vision.stem") if u in units]
        for v_idx, vname in enumerate(vis_units):
            vis_w, vis_comm = fsdp_rt.unshard(vname)
            if v_idx == 0 and state["vis_ckpts"]:
                g.release("vision.free_ckpts", state["vis_ckpts"], module="vision", external=True)
            vis_grad = units[vname].trainable_bytes(plan.compute_dtype)
            vdw = g.temp(f"{vname}.dw", vis_grad, module=vname, inputs=vis_w, category="full_grad", dtype=plan.compute_dtype)
            fsdp_rt.post_backward(
                vname,
                [vdw] if (vdw is not None and vis_grad > 0) else [],
                vis_w,
                comm_ids=vis_comm,
                hold_async_reduce=True,
            )

    if plan.pp_stage == 0 and model.vocab_size > 0 and "embedding" in units:
        emb_w, emb_comm = fsdp_rt.unshard("embedding")
        if emb_comm:
            fsdp_rt.reshard("embedding", [], emb_comm, release_comm=True)
        emb_grad = units["embedding"].trainable_bytes(plan.compute_dtype)
        emb_dw = g.temp(
            "embedding.dw",
            emb_grad,
            module="embedding",
            inputs=[state["tok_id"], dy, *emb_w],
            category="full_grad",
            dtype=plan.compute_dtype,
        )
        fsdp_rt.post_backward(
            "embedding",
            [emb_dw] if (emb_dw is not None and emb_grad > 0) else [],
            emb_w,
            comm_ids=[],
            hold_async_reduce=not is_last_micro,
        )

    if is_last_micro:
        fsdp_rt.final_callback(clear_async_reduce=True)


def run_prediction(model: ModelSpec, plan: TrainingPlan) -> PredictionResult:
    """Run full static + graph + off-graph lifetime prediction for any ModelSpec & TrainingPlan."""
    ledger: StaticLedger = compute_static_ledger(model, plan)
    g = MemoryGraph()
    units = build_wrap_units(model, plan, ledger)
    fsdp_rt = FSDP2Runtime(g, model, plan, ledger, units)
    opt_rt = OptimizerRuntime(g, model, plan, ledger)

    param_blocks, buffer_blocks = fsdp_rt.emit_init()
    num_steps = 1 if plan.inference_only else plan.num_steps

    if model.architecture_family == "resnet":
        resnet = ResNetInGraphBuilder(g, model, plan)
        for step in range(1, num_steps + 1):
            g.step = step
            g.microbatch = 1
            pgrads, input_ids = resnet.run_step(param_blocks, buffer_blocks)
            if not plan.inference_only:
                opt_rt.step(step, None, direct_grads=pgrads, param_blocks=param_blocks)
                opt_rt.zero_grad(None, direct_grads=pgrads)
                g.release(f"end_train_one_step:step{step}", input_ids, module="data", external=True)
    else:
        in_graph = TransformerInGraphBuilder(g, model, plan)
        act_offload = ActivationOffloadRuntime(g, plan)
        ep_rt = EPRuntime(g, plan)
        lo, hi = _pp_range(model, plan)
        layer_grad_splits = compute_layer_grad_split_bytes(model, plan)
        mb_seqs = plan.step_microbatches

        for step in range(1, num_steps + 1):
            g.step = step
            if plan.inference_only:
                for m_idx, seq_len in enumerate(mb_seqs):
                    _run_transformer_micro_forward(
                        m_idx + 1, seq_len, model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, lo, hi
                    )
                continue

            if plan.pp_schedule == "1f1b" and plan.pp_size > 1:
                num_warmup = min(len(mb_seqs), max(1, plan.pp_size - plan.pp_stage - 1))
                in_flight: Dict[int, dict] = {}
                for w_i in range(num_warmup):
                    in_flight[w_i] = _run_transformer_micro_forward(
                        w_i + 1, mb_seqs[w_i], model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, lo, hi
                    )
                for m_i in range(num_warmup, len(mb_seqs)):
                    in_flight[m_i] = _run_transformer_micro_forward(
                        m_i + 1, mb_seqs[m_i], model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, lo, hi
                    )
                    b_i = m_i - num_warmup
                    _run_transformer_micro_backward(
                        in_flight.pop(b_i), model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, layer_grad_splits, lo, hi,
                        is_last_micro=(b_i == len(mb_seqs) - 1),
                    )
                for b_i in sorted(in_flight.keys()):
                    _run_transformer_micro_backward(
                        in_flight.pop(b_i), model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, layer_grad_splits, lo, hi,
                        is_last_micro=(b_i == len(mb_seqs) - 1),
                    )
            else:
                for m_idx, seq_len in enumerate(mb_seqs):
                    state = _run_transformer_micro_forward(
                        m_idx + 1, seq_len, model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, lo, hi
                    )
                    _run_transformer_micro_backward(
                        state, model, plan, in_graph, fsdp_rt, act_offload, ep_rt, units, layer_grad_splits, lo, hi,
                        is_last_micro=(m_idx == len(mb_seqs) - 1),
                    )

            opt_rt.step(step, fsdp_rt)
            opt_rt.zero_grad(fsdp_rt)

    sweep = g.sweep(expected_steady_bytes=ledger.resident_steady_bytes)
    steady_pk = sweep.steady_peak["peak_bytes"]
    res_band = {
        "low_bytes": int(steady_pk * plan.reserved_overhead_low),
        "high_bytes": int(steady_pk * plan.reserved_overhead_high),
        "low_gib": round(steady_pk * plan.reserved_overhead_low / GIB, 3),
        "high_gib": round(steady_pk * plan.reserved_overhead_high / GIB, 3),
        "note": "Allocator reserved pool estimate band; depends on fragmentation and expandable_segments.",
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

    return PredictionResult(
        schema_version="mempred-v1",
        metric_scope="logical_device_allocated_bytes",
        rank=plan.rank,
        device_id=plan.device_id,
        model_summary=model.summary(),
        plan_summary=plan.to_dict(),
        static_ledger=ledger,
        cold_peak=sweep.cold_peak,
        steady_peak=sweep.steady_peak,
        phase_peaks=sweep.phase_peaks,
        event_table=sweep.rows,
        timeline_curve=curve,
        reserved_estimate_band=res_band,
        unknown_items=ledger.unknown_items,
    )
