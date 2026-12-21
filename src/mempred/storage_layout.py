"""Logical flat spans after TP/EP, before rank-local optimizer and weight placement."""
from collections import defaultdict
from math import lcm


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
                buckets.append(_partition("gradient_bucket", f"bucket.{len(buckets)}", current,
                                          dp_rank, divisor, plan.grad_bucket_alignment or 1))
                current, used = [], 0
    return flat, buckets


def _partition(kind, name, items, rank, divisor, alignment, param_alignment=1):
    size = 0
    for _, count, *_ in items:
        size = _align(size, param_alignment) + count
    padded = _align(size, lcm(divisor, alignment))
    width = padded // divisor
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
