"""Compatibility entry point. The implementation lives in npu-memory-search."""
from pathlib import Path
import runpy

_SCRIPT = Path(__file__).resolve().parents[2] / "npu-memory-search" / "scripts" / Path(__file__).name

if __name__ == "__main__":
    runpy.run_path(str(_SCRIPT), run_name="__main__")
else:
    _module = runpy.run_path(str(_SCRIPT))
    build_graph = _module["build_graph"]
    run = _module["run"]
