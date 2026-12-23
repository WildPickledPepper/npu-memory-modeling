"""Versioned, inspectable execution rules. No model sizes or measured allocations."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re


def _key(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Layer:
    name: str
    requires: tuple[str, ...]
    rules: dict
    replaces: tuple[str, ...] = ()
    evidence: tuple[dict, ...] = ()


def compose(layers):
    """Only an explicit override of a dependency may change an inherited rule."""
    index, ordered, active, lineage = {}, [], set(), {}
    for layer in layers:
        if layer.name in index:
            raise ValueError(f"Duplicate execution layer {layer.name}")
        index[layer.name] = layer

    def visit(name):
        if name in lineage:
            return
        if name in active or name not in index:
            raise ValueError(f"Cyclic or missing execution dependency: {name}")
        active.add(name)
        parents = set()
        for parent in index[name].requires:
            visit(parent)
            parents.update(lineage[parent], [parent])
        active.remove(name)
        lineage[name] = parents
        ordered.append(index[name])

    for name in index:
        visit(name)
    owners, rules, records, keys = {}, {}, [], {}
    for layer in ordered:
        if not set(layer.replaces) <= (rules.keys() & layer.rules.keys()):
            raise ValueError(f"Unknown override in {layer.name}")
        for field, value in layer.rules.items():
            previous = owners.get(field)
            if previous and (field not in layer.replaces or previous not in lineage[layer.name]):
                raise ValueError(f"Conflicting execution rule {field}: {previous} / {layer.name}")
            owners[field], rules[field] = layer.name, value
        record = dict(name=layer.name, requires=list(layer.requires), rules=layer.rules,
                      replaces=list(layer.replaces), evidence=list(layer.evidence))
        keys[layer.name] = _key([record, [keys[k] for k in layer.requires]])
        records.append(dict(record, sha256=keys[layer.name]))
    return dict(layers=records, rules=rules, owners=owners, sha256=_key(keys))


def runtime_name(profile, program=False, plan=None):
    if program:
        return "ProgramRuntime"
    if profile.startswith("deepspeed_zero"):
        return "ZeroRuntime"
    if plan is not None:
        rs = plan.resolved_runtime_spec()
        if (profile.startswith("custom:") and any(k in rs.framework.lower() for k in ("megatron", "mindspeed"))
                and re.search(r"(?<![0-9.])0\.12\.1(?![0-9.])", rs.version)
                and rs.param_shard_mode == rs.grad_shard_mode == "replicated"
                and plan.effective_persistent_grad_buffer and plan.compute_dtype == plan.weight_dtype
                and not plan.cpu_offload_params and not rs.separate_param_grad_copy and not rs.custom_hooks
                and plan.trainable_scope == "full" and not plan.inference_only and not plan.wrap_units):
            return "CoreRuntime"
    elif profile.startswith(("custom:megatron_core_", "custom:mindspeed_")):
        return "CoreRuntime"
    return "FSDP1Runtime" if profile == "pytorch_2.10_fsdp1" else "FSDP2Runtime"


def baseline_layers(profile, framework, version, strategy, parent=None, *, plan=None):
    """One catalog for the public capability query and the simulator."""
    runtime = runtime_name(profile, plan=plan)
    if runtime == "ZeroRuntime":
        release = "optimizer_lifetime" if strategy == "zero3" else "gradient_epilogue"
    elif runtime == "CoreRuntime":
        release = "persistent_main_grad"
    else:
        release = "post_backward" if runtime == "FSDP1Runtime" else "microbatch_callback"
    prefetch = "replicated" if runtime == "CoreRuntime" else "execution_order"
    base = Layer(profile, (), dict(runtime=runtime, prefetch=prefetch, reduce_input=release))
    key = f"{framework}@{version}/{strategy}"
    layers = [base]
    if parent:
        layers.append(Layer(parent, (profile,), dict(inherits=parent)))
    layers.append(Layer(key, (parent or profile,), dict(framework=framework, version=version,
                        strategy=strategy, placement="runtime_spec" if profile.startswith("custom") else "preset")))
    return layers


def _match_unit(path, groups, parameters):
    """Accept a unique unit name or the unique owner of parameters under a module."""
    if path in groups:
        return path
    matches = {p.module_group for p in parameters if p.module_group in groups and
               (p.name == path or p.name.startswith(path + "."))}
    if not matches:
        matches = {u for u in groups if path.endswith("." + u)}
    return next(iter(matches)) if len(matches) == 1 else None


def _order(patterns, blocks, parameters):
    """Resolve registration patterns against actual owners, keeping nested units at their hook."""
    positions = {u: i for i, units in enumerate(blocks) for u in units}
    matched = {}
    for priority, pattern in enumerate(patterns):
        # Prefer the most specific matching path, then the last registration.
        parts = pattern.split(".")
        matcher = re.compile(r"\.".join(r"(\d+)" if s == "{*}" else re.escape(s) for s in parts) + r"\.")
        for param in parameters:
            u = param.module_group
            if u not in positions or param.host_only:
                continue
            hit = matcher.match(param.name)
            if not hit:
                continue
            parent = next((j for j, s in enumerate(patterns[:priority]) if pattern.startswith(s + ".")), priority)
            key = (len(parts), priority, parent, tuple(map(int, hit.groups())))
            matched[u] = max(matched.get(u, key), key)
    hooks = {}
    for unit, (_, priority, parent, indices) in matched.items():
        hooks.setdefault((parent, indices, positions[unit]), []).append((priority, unit))
    return [[u for _, u in sorted(hooks[k])] for k in sorted(hooks)]


def _targets(hooks, depth, backward):
    if backward:
        hooks = [list(reversed(group)) for group in reversed(hooks)]
    edges = {}
    for i, group in enumerate(hooks):
        edges[group[0]] = [u for later in hooks[i+1:i+1+depth] for u in later]
    return edges


def execution_plan(plan, profile, program, facts, graph, blocks, audit):
    from .baselines import STRATEGIES, framework_for_plan, get_baseline
    from ..backend import backend_dependencies

    family = framework_for_plan(plan)
    strategy = plan.sharding_strategy
    if (strategy == "custom" and family in ("megatron_core", "mindspeed")
            and plan.resolved_runtime_spec().opt_shard_mode == "fsdp"):
        strategy = "distributed_optimizer"
    parent = None
    if strategy in STRATEGIES.get(family, ()):
        try:
            candidate = get_baseline(family, strategy, version=profile["version"])
        except ValueError:
            candidate = get_baseline(family, strategy)
        if candidate.profile == plan.framework_profile and profile["version"] == candidate.version:
            parent = candidate.inherits
    layers = baseline_layers(plan.framework_profile, family, profile["version"], strategy, parent, plan=plan)
    base = layers[-1].name
    if audit.get("backend"):
        layers.append(Layer("device_backend", (base,), dict(backend=backend_dependencies(audit["backend"])),
                            evidence=(dict(sha256=_key(audit["backend"])),)))
    derived = (facts or {}).get("derived", {})
    if plan.fsdp_root_unit and plan.framework_profile == "pytorch_2.10_fsdp2":
        root = derived.get("placement:fsdp2_root", {}).get("value", {})
        layers.append(Layer("fsdp2_parent", (base,), dict(fsdp2_parent=dict(
            unit=plan.fsdp_root_unit, reshard_after_forward=bool(plan.fsdp_root_reshard_after_forward))),
            evidence=tuple(root.get("evidence", ()))))
    if plan.sequence_parallel:
        layers.append(Layer("sequence_parallel", (base,), dict(
            sequence_parallel=dict(group="tp", shards=plan.tp_size, residual_axis=1,
                                   column_input="all_gather", row_output="reduce_scatter"))))
    flat = derived.get("placement:fsdp1", {}).get("value")
    if flat and plan.framework_profile == "pytorch_2.10_fsdp1" and plan.fsdp_root_unit:
        layers.append(Layer("flat_parameter", (base,), dict(flat_handle=dict(
            root=plan.fsdp_root_unit, children=flat["path"], original_strategy=flat["strategy"],
            reshard_after_forward=plan.reshard_after_forward, alignment_elements=plan.fsdp_flat_alignment,
            version=flat["version"])), evidence=tuple(flat["evidence"])))
    bucket = derived.get("placement:zero_bucket", {}).get("value")
    if (bucket and plan.framework_profile == f"deepspeed_zero{bucket['stage']}" and not plan.inference_only
            and (bucket["stage"] == 3 or plan.zero_ipg_elements or not bucket["enabled"])):
        layers.append(Layer("contiguous_gradient_bucket", (base,), dict(zero_bucket=dict(
            enabled=bucket["enabled"], elements=bucket["elements"], stage=bucket["stage"],
            lifetime="resident" if bucket["stage"] == 3 else "first_gradient_to_epilogue",
            copies=(1 + int(bucket["stage"] < 3 and plan.async_reduce_scatter_overlap)) if bucket["enabled"] else 0,
            dtype=plan.reduce_dtype if bucket["stage"] == 3 else plan.weight_dtype,
            version=bucket["version"])), evidence=tuple(bucket["evidence"])))
    gradient = audit.get("gradient_layout")
    if gradient:
        layers.append(Layer("core_gradient_layout", (base,), dict(gradient_layout={
            k: v for k, v in gradient.items() if k not in ("file", "sha256")}),
            evidence=(dict(file=gradient["file"], sha256=gradient["sha256"]),)))
    for key in ("optimizer_source", "attention_source"):
        if key in audit:
            parent_key = "core_gradient_layout" if gradient and key == "optimizer_source" else base
            layers.append(Layer(key, (parent_key,), {key: _key(audit[key])}))
    source = derived.get("execution:lifecycle", {}).get("value")
    disabled = set(plan.disable_implicit_prefetch_units)
    if disabled:
        active = {u for group in blocks for u in group}
        if program or not disabled <= active:
            raise ValueError("Scoped implicit prefetch requires active preset units: " + str(sorted(disabled - active)))
        layers.append(Layer("scoped_prefetch", (base,), dict(disable_implicit_prefetch_units=sorted(disabled))))
    if program:
        layers.append(Layer("reviewed_program", (base,), dict(runtime="ProgramRuntime",
                            prefetch="program", reduce_input="program"),
                            ("runtime", "prefetch", "reduce_input"), (dict(sha256=_key(program.data)),)))
        return compose(layers)
    if family == "fsdpturbo" and plan.ep_size > 1 and plan.framework_profile == "pytorch_2.10_fsdp2":
        from ..static_model import _local_divisor
        rs = plan.resolved_runtime_spec()
        owners = {}
        for p in graph.manifest.parameters:
            if not p.host_only and not p.tied_to:
                owners.setdefault(p.module_group, set()).add(
                    p.is_expert and _local_divisor(plan, rs, p, "gradient") == 1)
        units = sorted(k for k, values in owners.items() if values == {True})
        native = get_baseline("fsdpturbo", "fsdp2").overlay
        if units and rs.version == native.version and rs.source_references == native.source_references:
            # Native preset: EPPlan defaults the factor to edp * efsdp * ep.
            # foreach_reduce copies a division result when the RS group has size one.
            layers.append(Layer("expert_gradient_division", (base,),
                                dict(single_shard_divide=units),
                                evidence=tuple(dict(reference=s) for s in rs.source_references
                                               if s.endswith(("expert_fully_shard_parallel.py",
                                                              "fsdp_turbo_config.py", "_fsdp_collectives.py")))))
            audit["assumptions"].append("Assuming native FSDPTurbo EPPlan sets gradient_divide_factor "
                                        "on single-shard expert units. Verify wrapper and collective patches.")
        elif units:
            audit["warnings"].append("Unknown expert gradient division policy. Check single-shard copy temporaries.")
    if not source or plan.framework_profile != "pytorch_2.10_fsdp2":
        return compose(layers)

    warnings, notes = audit["warnings"], audit["assumptions"]
    warnings.extend(source["pending"])
    notes.extend(source["assumptions"])
    audit["lifecycle_pending"] = list(source["pending"])
    evidence = tuple(source["evidence"])
    # Keep unrelated helper edits out of the patch and prefetch fingerprints.
    sync_names = {"train_step", "configure_hsdp_gradient_sync"}
    hooks_names = {"__call__", "set_modules_to_prefetch", "fully_shard_parallel_modules"}
    sync_refs = tuple(e for e in evidence if e["function"] in sync_names)
    hook_refs = tuple(e for e in evidence if e["function"] in hooks_names)
    if source.get("patches"):
        patch_refs = tuple(e for e in evidence if e not in sync_refs and e not in hook_refs)
        layers.append(Layer("framework_patch", (base,), dict(methods=source["patches"],
                            package=source["package"], fsdp_backend=source["backend"], torch=source["torch"]),
                            evidence=patch_refs))
        base = layers[-1].name
        if not source["torch"].startswith("2.10."):
            warnings.append(f"PyTorch {source['torch']} method selection traced. Base runtime targets 2.10. "
                            "Verify unchanged collective semantics before deployment.")
    if source.get("retain_reduce") and plan.fsdp_size > 1 and plan.grad_accum_steps > 1:
        if (plan.grad_sync_mode == "every_microbatch" and plan.async_reduce_scatter_overlap
                and plan.pp_size == 1 and not plan.inference_only and not plan.grad_bucket_elements):
            layers.append(Layer("trainer_last_backward", (base,), dict(
                reduce_input="next_reduce_or_last_callback", reduce_guard=source.get("guard"),
                reduce_owner="comm_ctx.reduce_scatter_state"), ("reduce_input",), sync_refs or evidence))
            notes.append("Indexed trainer sets last backward separately from gradient synchronization. "
                         "The communication context retains its input until the next wait or final callback.")
            if plan.has_replica_group:
                warnings.append("Verify independent replica AllReduce timing for this accumulation schedule.")
        else:
            warnings.append("Last-backward rule outside supported schedule. Verify communication waits.")
    elif (source.get("pending_reduce") and plan.fsdp_size > 1 and plan.grad_accum_steps > 1
          and plan.pp_size == 1 and not plan.inference_only and not plan.grad_bucket_elements
          and plan.grad_sync_mode == "every_microbatch" and plan.async_reduce_scatter_overlap):
        audit["review_reduce_retention"] = True
    groups = {u for group in blocks for u in group}
    parameters = graph.manifest.parameters
    edges = {"forward": {}, "backward": {}}
    if source.get("patterns"):
        hooks = _order(source["patterns"], blocks, parameters)
        if not hooks:
            warnings.append("Registration patterns did not match local graph owners. Verify prefetch targets.")
        else:
            wrapped = [u for group in hooks for u in group]
            owners = set(wrapped)
            execution_groups = [[u for u in block if u in owners] for block in blocks]
            execution_groups = [group for group in execution_groups if group]
            if source.get("root_wrap") and plan.pp_size == 1 and not plan.inference_only:
                layers.append(Layer("root_wrapper", (base,), dict(wrapped_units=wrapped,
                                    root_backward_prefetch=execution_groups[-1] if plan.effective_bwd_prefetch else []),
                                    evidence=hook_refs))
                base = layers[-1].name
                notes.append("Model root wraps the registered units. Assume root backward starts the final "
                             "group's gather before unwrapped loss operations.")
            for phase, depth in (("forward", plan.fwd_prefetch), ("backward", plan.bwd_prefetch)):
                if (phase == "backward" and depth is None and source.get("root_wrap")
                        and plan.effective_bwd_prefetch):
                    # Implicit backward prefetch uses actual execution order, not registration order.
                    edges[phase] = _targets(execution_groups, plan.effective_bwd_prefetch, True)
                    for unit in disabled & edges[phase].keys():
                        edges[phase][unit] = []
                if depth:
                    edges[phase] = _targets(hooks, depth, phase == "backward")
            if any(edges.values()):
                notes.append("Using source registration order. Nested owners in the same block share a hook. "
                             "Only active local graph units are represented.")
    for phase, owner, targets in source["registrations"]:
        override = "fwd_prefetch" if phase == "forward" else "bwd_prefetch"
        if override in getattr(facts, "changes", {}):
            from ..optimizer import UnmodeledConfiguration
            raise UnmodeledConfiguration(f"Provide updated {phase} prefetch registrations for {owner}. "
                                         "A literal registration is independent of the depth setting.")
        unit = _match_unit(owner, groups, parameters)
        mapped = [_match_unit(path, groups, parameters) for path in targets]
        if not unit or None in mapped or unit in mapped:
            warnings.append(f"Unresolved {phase} prefetch targets for {owner}. Verify local wrapping.")
            continue
        if unit in edges[phase] and edges[phase][unit] != mapped:
            raise ValueError(f"Conflicting {phase} prefetch registrations for {unit}")
        edges[phase][unit] = mapped
    if any(edges.values()):
        if plan.pp_size > 1 or plan.inference_only:
            warnings.append("Explicit prefetch graph requires a single training stage. Verify stage boundaries.")
        else:
            layers.append(Layer("registered_hooks", (base,), dict(prefetch="registered", targets=edges,
                                replace_window=bool(source.get("patterns"))),
                                ("prefetch",), hook_refs or evidence))
    return compose(layers)
