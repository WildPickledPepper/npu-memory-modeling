"""Element strides for dense tensors and views. None from reshape means materialization."""
from math import prod


def dense_strides(shape):
    result = []
    step = 1
    for width in reversed(shape):
        result.append(step)
        step *= max(1, width)
    return tuple(reversed(result))


def contiguous(shape, strides):
    return all(n == 1 or actual == expected
               for n, actual, expected in zip(shape, strides, dense_strides(shape)))


def reshape_strides(shape, strides, target):
    """A view may split contiguous runs but cannot join dimensions across a gap."""
    if prod(shape) != prod(target):
        raise ValueError("Reshape changes element count")
    if shape == target:
        return strides
    if contiguous(shape, strides):
        return dense_strides(target)
    runs = []
    for width, stride in reversed(list(zip(shape, strides))):
        if width == 1:
            continue
        if runs and stride == runs[-1][0] * runs[-1][1]:
            runs[-1] = (width * runs[-1][0], runs[-1][1])
        else:
            runs.append((width, stride))
    out = [0] * len(target)
    axis = len(target) - 1
    for elements, stride in runs:
        count = 1
        while axis >= 0 and (count < elements or target[axis] == 1):
            out[axis] = stride * count
            count *= target[axis]
            axis -= 1
        if count != elements:
            return None
    return tuple(out) if axis == -1 else None


def preserved_strides(shape, strides):
    """Default clone/cast preserves dense permutations, not holes or overlapping expands."""
    step = 1
    for stride, width in sorted(zip(strides, shape)):
        if width > 1:
            if stride != step:
                return dense_strides(shape)
            step *= width
    return strides
