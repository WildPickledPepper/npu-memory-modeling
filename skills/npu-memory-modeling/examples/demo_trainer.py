"""Synthetic source fixture, not a real accelerator implementation. Inspect only."""

VERSION = "1.0"


def enter(group):
    packed = group.gather(group.resident)
    weight = group.unpack(packed)
    group.release(packed)
    return weight


def forward(group):
    weight = enter(group)
    group.forward(weight)
    group.release(weight)


def backward(group):
    weight = enter(group)
    group.backward(weight)
    group.release(weight)
    if group.has_complete_gradient:
        shard = group.reduce_to_local(group.full_grad)
        group.release(group.full_grad)
        group.publish(shard)


def step(groups, optimizer):
    # Synchronous, no prefetch, no host transfers, no pending callbacks.
    for group in groups:
        forward(group)
    for group in reversed(groups):
        backward(group)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
