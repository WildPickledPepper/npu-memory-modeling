"""Keep immutable input facts separate from the evidence applicable to a what-if plan."""
from copy import deepcopy

from .framework_spec import _digest


# Other locks (including optimizer, precision, hardware and card count) stay fixed.
_TOPOLOGY = {"fsdp_size", "ep_size", "pp_size", "tp_size", "cp_size"}
_PLACEMENT = {"sharding_strategy", "fsdp_mesh_ndim", "gradient_as_bucket_view", "reshard_after_forward",
              "async_reduce_scatter_overlap", "main_grad_dtype", "cpu_offload_optimizer",
              "cpu_offload_params", "cp_comm_type"}


class CandidateEvidence(dict):
    """Internal view of reports already verified when creating the prediction context."""

    def __init__(self, original, target, switched, original_plan, plan, graph, choice, total, traces, base_batch):
        selected = target if switched else original
        super().__init__(deepcopy(selected) if selected else dict(
            request={"sources": []}, files={}, derived={}, locked={}, questions={}, review=[], sites=[]))
        self.original = original
        self.target = target
        self.traces = traces
        self.changes = {}
        self.pending = []
        if switched and not target:
            self.pending.append("Target framework has no indexed source. Verify the selected preset and local patches.")
        locks, derived = self["locked"], self["derived"]
        if switched and original:
            for key, fact in original["locked"].items():
                if key not in _TOPOLOGY | _PLACEMENT | {"grad_accum_steps"}:
                    if locks.setdefault(key, fact)["value"] != fact["value"]:
                        raise ValueError(f"Target framework conflicts with fixed requirement {key}")
            for key, fact in original["derived"].items():
                if key.startswith("backend:") or key in {"graph:S", "graph:H", "graph:V"}:
                    if derived.setdefault(key, fact)["value"] != fact["value"]:
                        raise ValueError(f"Target evidence conflicts with {key}")

        def change(key, old, new):
            if old != new:
                self.changes[key] = {"original": old, "candidate": new}

        change("sharding_strategy", original_plan.sharding_strategy, plan.sharding_strategy)
        change("framework_profile", original_plan.framework_profile, plan.framework_profile)
        for key in ("fwd_prefetch", "bwd_prefetch", "activation_offload", "pp_schedule",
                    "grad_bucket_elements", "grad_bucket_alignment", "overlap_grad_reduce"):
            old = getattr(original_plan, key)
            new = getattr(plan, key)
            if key in choice or old != new:
                observed = derived.pop(f"config:{key}", None)
                change(key, observed["value"] if observed else old, new)
        allowed = set(choice) & (_TOPOLOGY | _PLACEMENT)
        placement_changed = switched or plan.sharding_strategy != original_plan.sharding_strategy
        if placement_changed or plan.fsdp_size != original_plan.fsdp_size:
            allowed.update(("fsdp_mesh_ndim", "fsdp_size"))
            if not switched:
                derived.pop("fsdp_mesh_ndim", None)
        if placement_changed:
            allowed.update(_PLACEMENT)
        if "cp_size" in choice and plan.cp_size == 1:
            allowed.add("cp_comm_type")
        if total is not None and (plan.grad_accum_steps != original_plan.grad_accum_steps
                                  or switched or "micro_batch" in choice or set(choice) & _TOPOLOGY):
            allowed.add("grad_accum_steps")
        for key in sorted(allowed):
            value = getattr(plan, key)
            old = (original or self)["locked"].get(key, {}).get("value", getattr(original_plan, key))
            change(key, old, value)
            if key in locks and locks[key]["value"] != value:
                del locks[key]
        batch = graph.dims.get("B", graph.inputs[0].shape[0] if graph.inputs and graph.inputs[0].shape else 1)
        if "micro_batch" in choice and batch != base_batch:
            change("graph:B", base_batch, batch)
            derived["graph:B"] = dict(value=batch, source="candidate.micro_batch")
        if ("graph:B" in self.changes or plan.tp_size != original_plan.tp_size
                or plan.cp_size != original_plan.cp_size):
            if derived.pop("graph:embedding_backward_accum_dtype", None):
                self.pending.append("Recheck embedding backward dispatch for the new input shape.")
        if "checkpoint" in choice:
            active = any(b.checkpoint for b in graph.blocks)
            change("graph:gradient_checkpointing",
                   (original or self)["derived"].get("graph:gradient_checkpointing", {}).get("value"), active)
            derived["graph:gradient_checkpointing"] = dict(value=active, source="candidate.checkpoint")
        if total is not None and "cli:num_microbatches" in derived and (
                batch != base_batch or switched or plan.grad_accum_steps != original_plan.grad_accum_steps):
            old = derived["cli:num_microbatches"]
            change("cli:num_microbatches", old["value"], plan.grad_accum_steps)
            derived["cli:num_microbatches"] = dict(value=plan.grad_accum_steps,
                dp_size=plan.world_size // (plan.tp_size * plan.pp_size * plan.cp_size),
                micro_batch_size=batch, source="candidate.global_batch / (DP * micro_batch)")
        self.trace_key = _digest([self["files"], self["request"]])
        self.provenance = dict(overrides=self.changes, choice=deepcopy(choice), global_batch=total,
                               switched_framework=switched, effective_locked=deepcopy(locks),
                               effective_derived=deepcopy(derived), pending=self.pending,
                               original_sha256=_digest(original) if original else None,
                               target_sha256=_digest(target) if target else None)
