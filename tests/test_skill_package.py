"""Contract tests verifying the standard Agent Skill package & CLI wrapper."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "npu-memory-modeling"


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", md_text, flags=re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter"
    data: dict[str, str] = {}
    cur_key: str | None = None
    buf: list[str] = []
    for line in match.group(1).splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+:\s*", line):
            if cur_key is not None:
                data[cur_key] = " ".join(buf).strip()
            k, v = line.split(":", 1)
            cur_key = k.strip()
            val = v.strip()
            buf = [] if val in (">-", ">", "|", "|-") else [val]
        elif cur_key is not None:
            buf.append(line.strip())
    if cur_key is not None:
        data[cur_key] = " ".join(buf).strip()
    return data


def test_skill_manifest_and_frontmatter_and_links():
    manifest = json.loads((ROOT / ".agents" / "skills.json").read_text(encoding="utf-8"))
    entry_paths = [e["path"] for e in manifest.get("entries", [])]
    assert "skills" in entry_paths

    skill_md = SKILL_DIR / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text(encoding="utf-8")
    fm = _parse_frontmatter(text)
    assert fm["name"] == "npu-memory-modeling"
    assert len(fm["description"]) >= 40

    # All relative markdown links in SKILL.md must resolve cleanly inside the skill folder
    rel_links = re.findall(r"\[[^\]]+\]\((\./[^)]+)\)", text)
    assert rel_links, "Expected progressive-disclosure links inside SKILL.md"
    for rel in rel_links:
        target = (SKILL_DIR / rel).resolve()
        assert target.is_file(), f"Missing skill link target: {rel}"


def test_skill_cli_script_runs_without_pythonpath(tmp_path: Path):
    script = SKILL_DIR / "scripts" / "predict_memory.py"
    model_cfg = ROOT / "configs" / "models" / "deepseek_v3_4l_demo.json"
    plan_cfg = SKILL_DIR / "examples" / "sample_plan.json"
    out_dir = tmp_path / "skill-out"

    # Run from tmp_path with clean environment (no PYTHONPATH needed)
    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}

    r_inspect = subprocess.run(
        [sys.executable, str(script), "inspect-model", "--model-config", str(model_cfg)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(r_inspect.stdout)
    assert info["model_summary"]["name"] == "deepseek_v3_4l_demo"

    r_static = subprocess.run(
        [sys.executable, str(script), "static", "--model-config", str(model_cfg), "--plan", str(plan_cfg)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    static_info = json.loads(r_static.stdout)
    assert static_info["resident_steady_bytes"] > 0

    subprocess.run(
        [sys.executable, str(script), "predict", "--model-config", str(model_cfg), "--plan", str(plan_cfg), "--out", str(out_dir)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    for fname in ("prediction_summary.json", "event_table.csv", "event_table.md", "curve_report.html", "seal.json"):
        assert (out_dir / fname).is_file(), f"Missing expected artifact: {fname}"
