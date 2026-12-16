# Input-only harness. Imports are supplied by the test runner, not executed by the predictor.
# Horovod v0.28.1 torch/compression.py, mmcv v1.7.2 runner/dist_utils.py,
# FairScale v0.4.13 nn/misc/flatten_params_wrapper.py. Each branch is independent.
# Plan: 2 replicas, replicated params/grads, no buckets outside the functions, no offload,
# fp32 throughout except explicit casts. No prefetch, checkpoint, optimizer state or scratch.
# Linear 1024 -> 512, with bias; inputs fp32 [2,1024], requires_grad=False, square_mean_loss.
# Two steps; use the complete training graph. Single module group named proj.
# Metric: logical live device tensors, not host RAM/allocator/internal distributed-library buffers.
# At post_backward entry the only dynamic inputs are contiguous [.grad of weight, .grad of bias].
# Original gradients stay referenced by parameters through SGD. Synchronous in-place allreduce.
# Compare incremental peak of post_backward over its entry, plus the corresponding allocation.
# All local tensors and views in the helper go out of scope at return. No code runs at callbacks.

def post_backward(case, params):
    if case in ('h16', 'h0'):
        codec = Compression.fp16 if case == 'h16' else Compression.none
        x = params[0].grad
        wire, ctx = codec.compress(x)
        dist.all_reduce(wire)
        decoded = codec.decompress(wire, ctx)
        x.copy_(decoded)
        dist.all_reduce(params[1].grad)
    elif case in ('mc', 'mi'):
        allreduce_grads(params, coalesce=(case == 'mc'), bucket_size_mb=-1)
    elif case in ('fv', 'fc'):
        flat = FlatParameter([p.grad for p in params], requires_grad=False)
        dist.all_reduce(flat)
        views = list(flat.get_param_views())
        if case == 'fc':
            views = [v.clone() for v in views]
        for p, v in zip(params, views):
            p.grad.copy_(v)

def train(case, params, optimizer):
    for step in range(2):
        loss = linear_square_mean(params)
        loss.backward()
        post_backward(case, params)
        optimizer.step()  # SGD, no momentum, no weight decay
        optimizer.zero_grad(set_to_none=True)
