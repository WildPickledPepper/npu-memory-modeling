#!/usr/bin/env python3
"""Standalone Agent Skill CLI entrypoint for offline static & peak memory modeling."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mempred.cli import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main(include_benchmarks=False))
