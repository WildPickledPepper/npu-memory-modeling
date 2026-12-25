"""Logical flat spans after TP/EP, before rank-local optimizer and weight placement."""
from collections import defaultdict
from math import lcm, prod


def shard_extent(length, shards, index, alignment=1):
    """Half-open valid interval and allocated width for a contiguous chunk."""
    if shards < 1 or not 0 <= index < shards or length < 0 or alignment < 1:
        raise ValueError("Invalid shard extent")
    width = _align(length, lcm(shards, alignment)) // shards
    return min(index * width, length), min((index + 1) * width, length), width


def tensor_partition(shape, shards, index, axis=0):
    """Return valid and padded element counts. None selects flattened storage."""
    if not shape:
        return 1, 1
    if axis is not None:
        if not -len(shape) <= axis < len(shape):
            raise ValueError("Shard axis out of range")
        axis %= len(shape)
    length = prod(shape) if axis is None else shape[axis]
    start, stop, width = shard_extent(length, shards, index)
    stride = 1 if axis is None else prod(shape[:axis] + shape[axis+1:])
    return (stop-start)*stride, width*stride


def zero_partitions(items, plan, dp_rank):
    """Default ZeRO-1/2 dense optimizer groups in registration order."""
    groups = defaultdict(list)
    for item in items:
        p, _, wd, gd, od = item
        if not p.trainable:
            continue
        if wd != 1 or gd != (od if plan.sharding_strategy == "zero2" else 1):
            raise ValueError("ZeRO flat partition needs matching optimizer and gradient placement")
        groups[p.is_expert, od].append(item)
    counts, records = {}, []
    for (expert, divisor), group in groups.items():
        # DeepSpeed aligns the flat low-precision group to 2 * group size.
        rank = dp_rank // plan.ep_size if expert else dp_rank
        record = _partition("zero_partition", f"zero.{len(records)}", group, rank, divisor, 2*divisor)
        for span in record["spans"]:
            counts[span["name"]] = span["local_elements"]
        # Assign trailing storage to the final owner once, even for an empty slice.
        counts[group[-1][0].name] += record["local_padding"]
        records.append(record)
    return counts, records


def _align(size, multiple):
    return (size + multiple - 1) // multiple * multiple


def layouts(items, plan, dp_rank):
    """items contain owner, local numel, and weight/gradient/optimizer divisors."""
    flat, buckets = {}, []
    if plan.framework_profile == "pytorch_2.10_fsdp1":
        if plan.grad_bucket_elements is not None:
            raise ValueError("FSDP1 flat handles cannot also use replicated gradient buckets")
        groups = defaultdict(list)
        for item in items:
            groups[item[0].module_group].append(item)
        for name, group in groups.items():
            divisors = {d for _, _, *ds in group for d in ds}
            if divisors != {plan.fsdp_size} or any(p.quant_bits for p, *_ in group):
                raise ValueError(f"{name}: FSDP1 flat handle requires uniform unquantized sharding")
            if len({p.trainable for p, *_ in group}) > 1:
                raise ValueError(f"{name}: separate frozen and trainable FSDP1 handles")
            handle = _partition("flat_parameter", name, group, dp_rank, plan.fsdp_size, 1,
                                plan.fsdp_flat_alignment or 1)
            buckets.append(handle)
            for span in handle["spans"]:
                flat[span["name"]] = (span["local_elements"], span["local_elements"])
            # Padding belongs to the handle. Charge the tail once, including wholly empty ranks.
            last = group[-1][0].name
            actual = flat[last][0]
            flat[last] = (actual, actual + handle["local_padding"])
        return flat, buckets

    if plan.grad_bucket_elements is None:
        return flat, buckets
    if not plan.effective_persistent_grad_buffer or plan.inference_only or plan.cpu_offload_params:
        raise ValueError("Gradient buckets require persistent device main gradients")
    streams = defaultdict(list)
    for item in reversed(items):
        p, size, wd, gd, od = item
        if not p.trainable:
            continue
        if wd != 1 or gd != 1:
            raise ValueError("Gradient buckets require replicated weights and gradients")
        streams[p.is_expert, od].append(item)
    for (_, divisor), stream in streams.items():
        current, used = [], 0
        for item in stream:
            current.append(item)
            used += item[1]
            if used >= plan.grad_bucket_elements or item is stream[-1]:
                owner_rank = dp_rank // plan.ep_size if item[0].is_expert else dp_rank
                buckets.append(_partition("gradient_bucket", f"bucket.{len(buckets)}", current,
                                          owner_rank, divisor, plan.grad_bucket_alignment or 1))
                current, used = [], 0
    return flat, buckets


def _partition(kind, name, items, rank, divisor, alignment, param_alignment=1):
    size = 0
    for _, count, *_ in items:
        size = _align(size, param_alignment) + count
    _, _, width = shard_extent(size, divisor, rank % divisor, alignment)
    padded = width * divisor
    begin = (rank % divisor) * width
    end = begin + width
    spans, offset = [], 0
    for p, count, *_ in items:
        offset = _align(offset, param_alignment)
        stop = offset + count
        local = max(0, min(stop, end) - max(offset, begin))
        spans.append(dict(name=p.name, unit=p.module_group, start=offset, end=stop,
                          local_elements=local))
        offset = stop
    return dict(kind=kind, name=name, elements=size, padded_elements=padded, shards=divisor,
                shard_start=begin, shard_end=end, local_padding=width - sum(s["local_elements"] for s in spans),
                spans=spans)
