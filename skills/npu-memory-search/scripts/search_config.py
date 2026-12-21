"""Run the shared training configuration search from a repository checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from mempred.cli import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(["search", *sys.argv[1:]], include_benchmarks=False))
