"""Plan contiguous ND linear calls and replay exact ACLNN metadata offline."""
from math import prod
from pathlib import Path
import subprocess
from .backend import _missing_fields
from .schema import dtype_width


def _calls(s, math_type):
    backward = s.get("phase") == "backward"
    if (_missing_fields(s) or s.get("dispatch") != "aclnn" or s.get("layout") != "ND"
            or s.get("phase") not in ("forward", "backward") or s.get("op") != "linear"
            or s.get("dtype") not in ("fp16", "bf16", "fp32") or s.get("input_dtypes") != [s["dtype"]]
            or len(s.get("inputs", [])) != 1 or len(s.get("params", [])) != 1
            or (backward and (len(s.get("grad_targets", [])) != 1 or type(s.get("input_grad")) is not bool))
            or "_sp_tokens" in s.get("attrs", {}) or s.get("noncontiguous_input")
            or s.get("cube_math_type", math_type) != math_type
            or type(math_type) is not int or math_type not in range(4)):
        raise ValueError("Require a contiguous ACLNN ND bias-free linear signature and matching math type")
    x, w = s["inputs"][0], s["params"][0]
    if (not 2 <= len(x) <= 8 or len(w) != 2 or x[-1] != w[-1]
            or any(type(d) is not int or d <= 0 for d in (*x, *w))):
        raise ValueError("Incompatible activation and weight dimensions")
    m, n, k = prod(x[:-1]), w[0], w[1]
    # Physical right-hand dimensions first. Transpose 1 applies to X, 2 to W.
    if not backward:
        return [(s["dtype"], math_type, 2, n, k, *x)]
    calls = [(s["dtype"], math_type, 1, m, n, m, k)]
    if s["input_grad"]:
        calls.append((s["dtype"], math_type, 0, n, k, *x[:-1], n))
    return calls


def _record(s, sizes, math_type):
    if any(type(v) is not int or v < 0 for v in sizes):
        raise ValueError("Invalid ACLNN workspace response")
    source = f"aclnnMatmulGetWorkspaceSize ND math={math_type}"
    if s["phase"] == "forward":
        return dict(signature=s, bytes=sizes[0], source=f"{source} X@W.T={sizes[0]}")
    dw, dx = sizes[0], sizes[1] if len(sizes) > 1 else 0
    # The IR emits dW and dX together. During dW, dX has not been allocated yet.
    later = prod(s["inputs"][0]) * dtype_width(s["dtype"]) if s["input_grad"] else 0
    return dict(signature=s, bytes=max(dw - later, dx),
                source=f"{source} dW-first dW={dw} dX={dx} later_output={later}")


def linear_backward_workspace(signature, query, *, math_type):
    """Legacy single-site adapter, X.T @ dY first, then dY @ W."""
    if signature.get("phase") != "backward":
        raise ValueError("Expected a backward signature")
    calls = _calls(signature, math_type)
    sizes = [query(list(a), [k, n], bool(t), dtype, mode) for dtype, mode, t, k, n, *a in calls]
    return _record(signature, sizes, math_type)


_ENV = ("hardware", "arch", "cann", "torch_npu", "dispatch", "cube_math_type")


def validate_cache(config):
    from .hardware import architecture
    cache = config["aclnn_matmul"]
    env = {key: config.get(key) for key in _ENV}
    env["arch"] = architecture(config)
    if (not isinstance(cache, dict) or set(cache) != {"environment", "queries"}
            or cache["environment"] != env or env["dispatch"] != "aclnn"
            or _missing_fields(dict(env, layout="ND")) or env["cube_math_type"] is None
            or type(cache["environment"]["cube_math_type"]) is not int):
        raise ValueError("Invalid ACLNN matmul cache or environment mismatch")
    queries = cache["queries"]
    if not isinstance(queries, dict) or not queries:
        raise ValueError("Empty ACLNN matmul cache")
    for key, size in queries.items():
        parts = key.split() if isinstance(key, str) else []
        if (not 7 <= len(parts) <= 13 or parts[0] not in ("bf16", "fp16", "fp32")
                or parts[1] != str(env["cube_math_type"]) or parts[2] not in ("0", "1", "2")
                or any(not d.isdecimal() or int(d) <= 0 for d in parts[3:])
                or type(size) is not int or size < 0):
            raise ValueError("Invalid ACLNN matmul query or workspace bytes")


def query_profile(summary, executable, device, math_type):
    """Batch all eligible sites once per distinct physical descriptor."""
    audit = summary["framework_profile"]["audit"]
    calls = {}
    environment = None
    skipped = []
    if type(device) is not int or device < 0:
        raise ValueError("Select a visible device")
    for item in audit["peak_impact"]:
        s = item.get("signature", {})
        if s.get("op") != "linear":
            continue
        try:
            keys = _calls(s, math_type)
        except ValueError as exc:
            skipped.append((item["name"], str(exc)))
            continue
        current = {key: s.get(key) for key in _ENV}
        current["cube_math_type"] = math_type
        if environment is not None and environment != current:
            raise ValueError("Mixed environments in query")
        environment = current
        calls.update(dict.fromkeys(keys))
    if not calls:
        raise ValueError("No eligible ACLNN ND linear sites. Check dispatch, layout and cube math mode.")
    tool = Path(executable).resolve(strict=True)
    lines = [" ".join(map(str, key)) for key in calls]
    result = subprocess.run([str(tool), str(device), "--batch"], input="\n".join(lines) + "\n",
                            capture_output=True, text=True, timeout=180 + len(lines)*5)
    sizes = result.stdout.splitlines()
    if result.returncode or len(sizes) != len(lines) or not all(s.isdecimal() for s in sizes):
        raise ValueError(f"Invalid CANN batch response: {result.stderr[:300]}")
    data = dict(environment=environment, queries=dict(zip(lines, map(int, sizes))))
    profile = {key: value for key, value in environment.items() if value is not None}
    if "linear_layout" in audit["backend"]:
        profile["linear_layout"] = audit["backend"]["linear_layout"]
    return dict(profile, aclnn_matmul=data), skipped


def row_axis(call):
    """Remove only the token axis, keeping all physical batch and feature axes fixed."""
    dtype, mode, transpose, *dims = call
    if transpose == 1:
        if len(dims) != 4 or dims[0] != dims[2]:
            raise ValueError("Inconsistent transposed activation reduction")
        return (dtype, mode, transpose, dims[1], dims[3]), dims[0]
    return (dtype, mode, transpose, *dims[:-2], dims[-1]), dims[-2]


def plateau_index(cache):
    groups = {}
    for line, value in cache["queries"].items():
        dtype, *dims = line.split()
        group, rows = row_axis((dtype, *map(int, dims)))
        groups.setdefault(group, {})[rows] = value
    return groups


def plateau(group, rows):
    """Interpolate only within a locally constant, bounded planning regime."""
    left = max((m for m in group if m < rows), default=None)
    right = min((m for m in group if m > rows), default=None)
    if left and right and right <= 4*left and group[left] == group[right] and rows % 16 == 0:
        return group[left]
    return None


def lookup_linear(signature, cache, *, index=None):
    """Keep a missing subquery unknown even if another subquery was found."""
    if any(signature.get(k) != cache["environment"][k] for k in _ENV):
        return None
    mode = signature["cube_math_type"]
    try:
        calls = _calls(signature, mode)
    except ValueError:
        return None
    sizes = [cache["queries"].get(" ".join(map(str, key))) for key in calls]
    if None not in sizes:
        return _record(signature, sizes, mode)
    if index is None or signature["dtype"] != "bf16":
        return None
    for i, call in enumerate(calls):
        if sizes[i] is None:
            group, rows = row_axis(call)
            sizes[i] = plateau(index.get(group, {}), rows)
            if sizes[i] is None:
                return None
    result = _record(signature, sizes, mode)
    result["source"] = "Offline equal-neighbor estimate from " + result["source"]
    result["estimated"] = True
    return result


def query_record(summary, node, executable, device, math_type):
    """Run only an explicitly selected, locally built CANN metadata probe."""
    matches = [item["signature"] for item in summary["framework_profile"]["audit"]["peak_impact"]
               if item.get("signature", {}).get("node") == node
               and item["signature"]["phase"] == "backward"]
    if len(matches) != 1 or device < 0:
        raise ValueError("Select one unambiguous backward signature and a visible device")
    tool = Path(executable).resolve(strict=True)

    def query(left, right, transpose, dtype, mode):
        command = [str(tool), str(device), dtype, str(mode), str(int(transpose)),
                   *map(str, right), *map(str, left)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode or not result.stdout.strip().isdecimal():
            raise ValueError(f"CANN workspace query failed: {result.stderr[:300]}")
        return int(result.stdout)

    return linear_backward_workspace(matches[0], query, math_type=math_type)
