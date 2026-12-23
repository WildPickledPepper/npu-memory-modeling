"""Derive rank-local operations from one global, unmodified model graph."""
from dataclasses import replace

from .ir import OpNode
from .optimizer import UnmodeledConfiguration


def local_view(shape, target, layout):
    """Map global view sizes along token and head axes, then require equal numel."""
    tp, cp, seq = layout
    out = list(target)
    if cp > 1:
        if len(out) >= 3 and out[1] == seq:
            out[1] //= cp
        elif len(out) == 2 and out[0] > 0 and out[0] % cp == 0:
            out[0] //= cp
        elif len(out) == 3 and len(shape) == 2 and out[1] > 0 and out[1] % cp == 0:
            out[1] //= cp
    if tp > 1:
        # [B,S,H*D] -> [B,S,H,D] and the reverse after attention.
        axis = 2 if len(out) == 4 else len(out) - 1
        if out[axis] > 0:
            if out[axis] % tp:
                raise ValueError(f"Cannot divide local view {target} across {tp} tensor ranks")
            out[axis] //= tp
    return out


def _attention_sites(nodes):
    """Find K/V consumers by data flow, without assuming layer names or adjacency."""
    produced = {out: n for n in nodes for out in n.outputs}

    def upstream(name):
        seen = set()
        current = produced.get(name)
        while current and current.op in ("cast", "dropout", "scalar_pointwise"):
            if current.id in seen:
                raise ValueError("Cyclic attention dataflow")
            seen.add(current.id)
            current = produced.get(current.inputs[0])
        return current

    sites = {}
    for node in nodes:
        if node.op == "flash_attention":
            sites[node.id] = (1, 2)
        elif node.op in ("matmul", "bmm") and not node.attrs.get("transpose_b"):
            soft = upstream(node.inputs[0])
            if soft and soft.op == "softmax":
                score = upstream(soft.inputs[0])
                if score and score.op in ("matmul", "bmm"):
                    key = produced.get(score.inputs[1])
                    if score.attrs.get("transpose_b"):
                        sites[score.id] = (1,)
                    elif key and key.op == "transpose" and {key.attrs["dim0"], key.attrs["dim1"]} == {-2, -1}:
                        sites[key.id] = (0,)
                    else:
                        continue
                    sites[node.id] = (1,)
    return sites


def sequence_length(graph):
    if "S" in graph.dims:
        return graph.dims["S"]
    lengths = {t.shape[1] for t in graph.inputs if len(t.shape) in (2, 3)}
    return lengths.pop() if len(lengths) == 1 else None


def cp_policy(graph, plan):
    """Resolve the attention implementation before predicting any communication."""
    if plan.cp_size == 1:
        return {"source": "disabled", "cp_comm_type": None}
    explicit = [n for b in graph.blocks for n in b.ops
                if n.op == "custom_op" and n.attrs.get("parallel_group") == "CP"]
    if explicit:
        policies = {n.attrs["cp_comm_type"] for n in explicit if "cp_comm_type" in n.attrs}
        if plan.cp_comm_type and policies != {plan.cp_comm_type}:
            raise UnmodeledConfiguration("Cannot verify cp_comm_type against the supplied CP operations")
        return {"source": "graph", "cp_comm_type": next(iter(policies)) if len(policies) == 1 else None}
    if plan.cp_comm_type == "ulysses_cp_algo":
        nodes = [n for b in graph.blocks for n in b.ops]
        sites = _attention_sites(nodes)
        if (plan.resolved_runtime_spec().framework == "mindspeed" and sites
                and all(n.op == "flash_attention" for n in nodes if n.id in sites)):
            return {"source": "plan", "cp_comm_type": plan.cp_comm_type}
    if plan.cp_comm_type not in (None, "all_gather"):
        raise UnmodeledConfiguration(f"Automatic CP does not model cp_comm_type={plan.cp_comm_type!r}")
    return {"source": "plan" if plan.cp_comm_type else "assumed", "cp_comm_type": "all_gather"}


def validate_parallel(graph, plan):
    tp, cp = plan.tp_size, plan.cp_size
    if plan.sequence_parallel:
        if not sequence_length(graph) or sequence_length(graph) % (tp * cp):
            raise ValueError("Sequence length must be divisible by tp_size * cp_size")
        if plan.ep_size > 1 or any(p.is_expert for p in graph.manifest.parameters):
            raise UnmodeledConfiguration("Sequence-parallel expert dispatch needs an explicit local graph")
    if tp > 1:
        rs = plan.resolved_runtime_spec()
        if rs.tp_default_all_params:
            for key in ("NH", "KV_H", "num_attention_heads", "num_key_value_heads"):
                if graph.dims.get(key, 0) % tp:
                    raise ValueError(f"{key} must be divisible by tp_size")
        for p in graph.manifest.parameters:
            size = rs.effective_tp_for_param(p, tp)
            axis = (1 if p.is_expert else 0) if p.tp_axis == "col" else -1
            if p.tp_axis and p.shape[axis] % size:
                raise ValueError(f"{p.name} does not split evenly across TP ranks")
    if cp > 1 and (sequence_length(graph) or 0) % cp:
        raise ValueError("Sequence length must be divisible by cp_size")
    if cp > 1:
        cp_policy(graph, plan)
    if plan.ep_size > 1:
        if any(p.is_expert and p.shape[0] % plan.ep_size for p in graph.manifest.parameters):
            raise ValueError("Expert tensor counts must be divisible by ep_size")


def lower_parallel(graph, plan):
    """One local shape program per homogeneous rank. Keep the exported graph global."""
    validate_parallel(graph, plan)
    if plan.tp_size == plan.cp_size == 1:
        return graph, [], False
    nodes = [n for b in graph.blocks for n in b.ops]
    explicit = {n.attrs.get("parallel_group") for n in nodes if n.op == "custom_op"}
    for group, size in (("TP", plan.tp_size), ("CP", plan.cp_size)):
        if group in explicit and graph.dims.get(group, size) != size:
            raise ValueError(f"Explicit {group} graph disagrees with plan")
    tp = 1 if "TP" in explicit else plan.tp_size
    cp = 1 if "CP" in explicit else plan.cp_size
    notes = [f"{group}: user-supplied local operations, no automatic communication inserted."
             for group in ("TP", "CP") if group in explicit]
    inputs = graph.inputs
    seq = sequence_length(graph)
    sites = {}
    ulysses = False
    if cp > 1:
        sites = _attention_sites(nodes)
        if not seq or not sites:
            raise UnmodeledConfiguration("Automatic CP needs a sequence dimension S and recognizable attention")
        def split(t):
            if len(t.shape) >= 2 and t.shape[1] == seq:
                return replace(t, shape=(t.shape[0], seq // cp, *t.shape[2:]))
            return t
        inputs = tuple(map(split, inputs))
        if inputs == graph.inputs:
            raise UnmodeledConfiguration("No batch-major sequence input for CP")
        policy = cp_policy(graph, plan)
        ulysses = policy["cp_comm_type"] == "ulysses_cp_algo"
        if ulysses:
            notes.append(f"CP/{cp}: Ulysses exchanges head and sequence axes for Q/K/V and output. "
                         "Assume contiguous balanced shards. Packing, overlap and collective scratch unknown.")
        else:
            notes.append(f"CP/{cp}: cp_comm_type=all_gather ({policy['source']}), contiguous tokens, local queries and loss, full K/V all-gather, "
                         "backward reduce-scatter and in-place parameter gradient reduction. "
                         "No causal load balancing or collective library scratch.")
    if tp > 1:
        notes.append(f"TP/{tp}: column/row projections, gathered logits for standard CE, "
                     "vocabulary-parallel statistics for tiled CE. "
                     "Collective library scratch is unknown.")
    sp = plan.sequence_parallel
    if sp:
        if "TP" in explicit or "CP" in explicit:
            raise UnmodeledConfiguration("Cannot add sequence parallelism to pre-partitioned communication")
        notes.append(f"Sequence parallel: {seq // (cp*tp)} residual tokens per rank. Assume batch-major "
                     "vocab embedding reduce-scatter and a shared per-dtype column gather buffer.")
    if tp == cp == 1:
        return graph, notes, False
    rs = plan.resolved_runtime_spec()
    owners = graph.manifest.param_map()
    ce_inputs = {n.inputs[0] for n in nodes if n.op in ("cross_entropy", "square_mean_loss")
                 and not n.attrs.get("vocab_parallel")}
    # An isolated column-parallel projection feeding an unsharded projection
    # must reconstruct the feature axis before the next consumer.
    for n in nodes:
        if n.op == "linear" and n.params:
            w = owners[n.params[0]]
            if w.tp_axis != "row" or rs.effective_tp_for_param(w, tp) == 1:
                ce_inputs.add(n.inputs[0])
    split_by = {}
    sharded_tokens = set()
    if sp and not any(n.op == "embedding" for n in nodes):
        sharded_tokens = {t.name for t in inputs if len(t.shape) == 3 and t.shape[1] == seq // cp}
        inputs = tuple(replace(t, shape=(t.shape[0], seq // (tp*cp), t.shape[2]))
                       if t.name in sharded_tokens else t for t in inputs)
    blocks = []
    used_tp = False
    reserved = {name for n in nodes for name in (*n.inputs, *n.outputs)}
    for block in graph.blocks:
        ops = []
        for node in block.ops:
            attrs = dict(node.attrs)
            names = list(node.inputs)
            factor = split_by.get(names[0], 1) if names else 1
            axis = None
            if tp > 1 and node.params:
                p = owners[node.params[0]]
                if p.tied_to:
                    p = owners[p.tied_to]
                size = rs.effective_tp_for_param(p, tp)
                if size > 1 and p.tp_axis:
                    axis = p.tp_axis
                    used_tp = True
                    if size != tp:
                        raise UnmodeledConfiguration(f"{node.id}: heterogeneous TP groups need explicit local placement")
            if node.op in ("linear", "grouped_matmul", "embedding"):
                if axis == "row" and factor != tp:
                    raise ValueError(f"{node.id}: row-parallel input is not locally partitioned")
                factor = tp if axis == "col" and node.op != "embedding" else 1
                if axis == "col" and node.op == "grouped_matmul" and "out_dim" in attrs:
                    if attrs["out_dim"] % tp:
                        raise ValueError(f"{node.id}: grouped projection does not divide evenly")
                    attrs["out_dim"] //= tp
            local_tokens = sp and any(n in sharded_tokens for n in names)
            scatter = sp and (axis == "row" or node.op == "embedding")
            if sp:
                if node.op == "embedding" and axis != "col":
                    raise UnmodeledConfiguration("Sequence parallelism requires a vocabulary-sharded embedding")
                if node.op == "linear" and axis == "col":
                    if names[0] not in sharded_tokens:
                        raise UnmodeledConfiguration(f"{node.id}: expected a sequence-sharded column input")
                    attrs["_sp_tokens"] = seq // cp
                    local_tokens = False
                elif local_tokens and node.op not in (
                        "add", "mul", "dropout", "clone", "cast", "contiguous", "scalar_pointwise",
                        "rmsnorm", "layer_norm", "weight_mul", "square", "rsqrt", "mean_last"):
                    raise UnmodeledConfiguration(f"{node.id}: no sequence-parallel layout for {node.op}")
                if local_tokens or scatter:
                    sharded_tokens.update(node.outputs)
            if node.op in ("view", "reshape"):
                attrs["_local_view"] = (factor, cp, seq)
            elif node.op == "slice":
                dim = attrs.get("dim", -1)
                if factor > 1 and dim in (2, -1):
                    for key in ("start", "end"):
                        if key in attrs:
                            if attrs[key] % factor:
                                raise ValueError(f"{node.id}: uneven local slice")
                            attrs[key] //= factor
                elif cp > 1 and dim == 1 and attrs.get("end") == seq:
                    attrs["end"] //= cp
            elif node.op in ("repeat_kv", "flash_attention"):
                for key in ("num_heads", "num_kv_heads"):
                    if key in attrs:
                        if attrs[key] % factor:
                            raise ValueError(f"{node.id}: incompatible attention head count")
                        attrs[key] //= factor
            elif node.op == "custom_op" and (factor > 1 or cp > 1):
                axis_cp = attrs.get("cp_token_axis")
                if (factor > 1 or axis_cp not in (0, 1) or len(attrs["outputs"]) != 1
                        or attrs.get("backward_temps") or attrs.get("dx_shapes")):
                    raise UnmodeledConfiguration(f"{node.id}: custom operator lacks a local shape rule")
                out = attrs["outputs"][0]
                shape = list(out["shape"])
                if len(shape) <= axis_cp or shape[axis_cp] % cp:
                    raise UnmodeledConfiguration(f"{node.id}: uneven token partition")
                shape[axis_cp] //= cp
                attrs["outputs"] = [dict(out, shape=shape)]
            if ulysses and node.op == "flash_attention":
                if len(names) != 3 or len(node.outputs) != 1:
                    raise UnmodeledConfiguration("Ulysses requires three separate Q/K/V tensors and one output")
                for i, src in enumerate(names):
                    name = f"__ulysses.{node.id}.{i}"
                    if name in reserved:
                        raise ValueError(f"Conflicting generated name {name}")
                    reserved.add(name)
                    ops.append(OpNode(f"cp.all_to_all.{node.id}.{i}", "cp_exchange", (src,), (name,),
                                      attrs=dict(size=cp, seq=seq, reverse=False)))
                    names[i] = name
                name = f"__ulysses.{node.id}.out"
                if name in reserved:
                    raise ValueError(f"Conflicting generated name {name}")
                reserved.add(name)
                if "num_heads" in attrs:
                    if attrs["num_heads"] % cp:
                        raise UnmodeledConfiguration("Ulysses requires evenly divisible local heads")
                    attrs["num_heads"] //= cp
                ops.append(replace(node, inputs=tuple(names), outputs=(name,), attrs=attrs))
                ops.append(OpNode(f"cp.all_to_all.{node.id}.out", "cp_exchange", (name,), node.outputs,
                                  attrs=dict(size=cp, seq=seq, reverse=True)))
                split_by[node.outputs[0]] = factor
                continue
            for i in (() if ulysses else sites.get(node.id, ())):
                source = names[i]
                names[i] = f"__cp.{node.id}.{i}"
                if names[i] in reserved:
                    raise ValueError(f"Conflicting generated name {names[i]}")
                reserved.add(names[i])
                ops.append(OpNode(f"cp.all_gather.{node.id}.{i}", "parallel_gather",
                                  (source,), (names[i],), attrs={"group": "cp", "size": cp, "seq": seq}))
            if axis:
                if node.op not in ("linear", "grouped_matmul", "embedding", "chunked_cross_entropy"):
                    raise UnmodeledConfiguration(f"{node.id}: cannot infer TP behavior of {node.op}")
                attrs["_tp_axis"] = axis
            if node.op == "chunked_cross_entropy" and axis == "col":
                attrs["_vocab_parallel"] = tp
            if node.op == "cross_entropy" and attrs.get("vocab_parallel") and tp > 1:
                if factor != tp:
                    raise UnmodeledConfiguration("Vocabulary-parallel loss requires partitioned logits")
                attrs["_vocab_parallel"] = tp
                factor = 1
            local = replace(node, inputs=tuple(names), attrs=attrs)
            if scatter:
                name = f"__sp.{node.id}"
                if name in reserved or len(node.outputs) != 1:
                    raise ValueError(f"Invalid sequence-parallel output at {node.id}")
                reserved.add(name)
                attrs["_sp_scatter"] = True
                ops.append(replace(local, outputs=(name,)))
                local = OpNode(f"sp.reduce_scatter.{node.id}", "sp_reduce_scatter", (name,), node.outputs,
                               attrs={"size": tp, "tokens": seq // cp})
            if factor > 1 and node.outputs and node.outputs[0] in ce_inputs:
                name = f"__tp.{node.id}"
                if name in reserved:
                    raise ValueError(f"Conflicting generated name {name}")
                reserved.add(name)
                ops.append(replace(local, outputs=(name,)))
                local = OpNode(f"tp.all_gather.{node.id}", "parallel_gather", (name,), node.outputs,
                               attrs={"group": "tp", "size": tp})
                factor = 1
            ops.append(local)
            for out in node.outputs:
                split_by[out] = factor
        blocks.append(replace(block, ops=tuple(ops)))
    if tp > 1 and not used_tp:
        raise UnmodeledConfiguration("No tensor-parallel parameter axes in the model manifest")
    if sp and not sharded_tokens:
        raise UnmodeledConfiguration("Could not identify a sequence-parallel boundary")
    return replace(graph, inputs=inputs, blocks=tuple(blocks)), notes, cp > 1
