"""Prepare exact ND linear-backward workspace queries. Never read a measured peak."""
from math import prod
from pathlib import Path
import subprocess
from .backend import _missing_fields
from .schema import dtype_width


def linear_backward_workspace(signature, query, *, math_type):
    """Use a caller-provided aclnnMatmulGetWorkspaceSize adapter for each sequential GEMM.

    Only for the op-plugin path computing X.T @ dY before dY @ W, with contiguous
    ND X, dY and W. The caller must check the actual dispatch and cube math mode.
    """
    s = signature
    if (_missing_fields(s) or s.get("dispatch") != "aclnn" or s.get("layout") != "ND"
            or s.get("phase") != "backward" or s.get("op") != "linear"
            or s.get("dtype") not in ("fp16", "bf16", "fp32") or s.get("input_dtypes") != [s["dtype"]]
            or len(s.get("inputs", [])) != 1 or len(s.get("params", [])) != 1
            or len(s.get("grad_targets", [])) != 1 or type(s.get("input_grad")) is not bool
            or type(math_type) is not int or math_type not in range(4)):
        raise ValueError("Require a complete ACLNN ND bias-free linear backward signature and math type")
    x, w = s["inputs"][0], s["params"][0]
    if (len(x) < 2 or len(w) != 2 or x[-1] != w[-1]
            or any(type(d) is not int or d <= 0 for d in (*x, *w))):
        raise ValueError("Incompatible activation and weight dimensions")
    m, n, k = prod(x[:-1]), w[0], w[1]

    def size(left, right, transpose):
        value = query(left, right, transpose, s["dtype"], math_type)
        if type(value) is not int or value < 0:
            raise ValueError("Invalid ACLNN workspace response")
        return value

    dw = size([m, k], [m, n], True)
    dx = size([*x[:-1], n], [n, k], False) if s["input_grad"] else 0
    # The IR emits dW and dX together. During dW, dX has not been allocated yet.
    later = prod(x) * dtype_width(s["dtype"]) if s["input_grad"] else 0
    return dict(signature=s, bytes=max(dw - later, dx),
                source=f"aclnnMatmulGetWorkspaceSize ND dW-first math={math_type} dW={dw} dX={dx}")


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
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        if result.returncode or not result.stdout.strip().isdecimal():
            raise ValueError(f"CANN workspace query failed: {result.stderr[:300]}")
        return int(result.stdout)

    return linear_backward_workspace(matches[0], query, math_type=math_type)
