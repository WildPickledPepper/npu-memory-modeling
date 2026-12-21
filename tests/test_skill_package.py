"""Contract tests verifying the standard Agent Skill package, documentation links, and CLI."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skills" / "npu-memory-modeling"
SEARCH_DIR = ROOT / "skills" / "npu-memory-search"


def test_prediction_skill_contains_only_reviewed_inputs_and_instructions():
    # The inventory lives outside the Skill. Review changed files for answer leakage
    # before updating their digests. Blind runs must never generate this inventory.
    inventory = Path(__file__).with_name("prediction_skill_files.json")
    expected = json.loads(inventory.read_bytes())
    actual = {}
    for path in SKILL_DIR.rglob("*"):
        assert not path.is_symlink() and path.resolve().is_relative_to(SKILL_DIR.resolve()), path
        if path.is_dir():
            continue
        rel = path.relative_to(SKILL_DIR).as_posix()
        assert rel in expected, f"Unreviewed Skill file: {rel}"
        data = path.read_bytes().replace(b"\r\n", b"\n")
        actual[rel] = hashlib.sha256(data).hexdigest()
        content = data.decode("utf-8")
        assert not re.search(r"validation_matrix|benchmark-(?:public|heldout)|\bMAPE\b|"
                             r"\d[\d,.]*\s*(?:GiB|MiB)\b|measured_peak_bytes", content, re.I), rel
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", content):
                if link.startswith(("https://", "#")):
                    continue
                target = (path.parent / link.split("#")[0]).resolve()
                assert target.is_relative_to(SKILL_DIR.resolve()) and target.is_file(), (rel, link)
    assert actual == expected, "Review changes to the prediction Skill before packaging"


def test_skill_cli_cannot_launch_historical_benchmarks(tmp_path):
    command = [sys.executable, str(SKILL_DIR / "scripts" / "predict_memory.py")]
    help_text = subprocess.check_output([*command, "--help"], cwd=tmp_path, text=True)
    for name in ("benchmark-public", "benchmark-heldout"):
        assert name not in help_text
        result = subprocess.run([*command, name, "--help"], cwd=tmp_path, capture_output=True)
        assert result.returncode == 2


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

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for skill in (SKILL_DIR, SEARCH_DIR):
        skill_md = skill / "SKILL.md"
        assert skill_md.relative_to(ROOT).as_posix() in readme
        text = skill_md.read_text(encoding="utf-8")
        fm = _parse_frontmatter(text)
        assert fm["name"] == skill.name
        assert len(fm["description"]) >= 40
        assert "$" + skill.name in (skill / "agents/openai.yaml").read_text(encoding="utf-8")
        rel_links = re.findall(r"\[[^\]]+\]\((\.{1,2}/[^)]+)\)", text)
        assert rel_links, "Expected progressive-disclosure links inside SKILL.md"
        for rel in rel_links:
            target = (skill / rel.split("#", 1)[0]).resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), f"Missing skill link target: {rel}"


def test_search_skill_exports_a_replayable_prediction(tmp_path):
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    graph = SKILL_DIR / "examples/deepseek_mla_moe_4l_graph.json"
    subprocess.run([sys.executable, SEARCH_DIR / "scripts/search_config.py", "--model-graph", graph,
                    "--cards", "4", "--global-batch", "8", "--auto", "--budget", "3",
                    "--export-dir", "plans", "--out", "search.json"],
                   cwd=tmp_path, env=env, check=True)
    report = json.loads((tmp_path / "search.json").read_bytes())
    assert report["evaluated"] == 3 and report["best"]
    subprocess.run([sys.executable, SKILL_DIR / "scripts/predict_memory.py", "predict",
                    "--model-graph", "plans/minimum/graph.json", "--plan", "plans/minimum/plan.json",
                    "--out", "replay"], cwd=tmp_path, env=env, check=True)
    with (tmp_path / "replay/event_table.csv").open(encoding="utf-8-sig", newline="") as stream:
        peak = max(int(row["peak_bytes"]) for row in csv.DictReader(stream))
    assert peak == report["best"]["rank_peaks_bytes"][0]


def test_skill_cli_script_runs_diverse_examples_without_pythonpath(tmp_path: Path):
    script = SKILL_DIR / "scripts" / "predict_memory.py"
    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}

    # 1. inspect-source works offline via AST without executing code
    r_insp = subprocess.run(
        [sys.executable, str(script), "inspect-source", "--model-source", str(ROOT / "src" / "mempred" / "ops.py")],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    insp_data = json.loads(r_insp.stdout)
    assert "model_source" in insp_data

    # 2. static & predict across all 3 diverse examples (Dense Qwen2.5, DeepSeek MLA+MoE, ResNet50 CNN)
    cases = [
        ("qwen25", SKILL_DIR / "examples" / "qwen25_0.5b_graph.json", SKILL_DIR / "examples" / "sample_plan.json"),
        ("deepseek", SKILL_DIR / "examples" / "deepseek_mla_moe_4l_graph.json", SKILL_DIR / "examples" / "sample_plan.json"),
        ("resnet50", SKILL_DIR / "examples" / "resnet50_graph.json", SKILL_DIR / "examples" / "resnet50_plan.json"),
    ]
    # Exercise the offline lookup records for the three synthetic fixtures.
    lookup = tmp_path / "lookup.json"
    lookup.write_text(json.dumps({
        side: {"target": side, "version": "test", "restriction": "user_offline", "impact": "fixture only"}
        for side in ("model", "framework", "backend")
    }), encoding="utf-8")
    for tag, gpath, ppath in cases:
        train = tmp_path / f"{tag}.json"
        train.write_text(json.dumps({"world_size": json.loads(ppath.read_bytes())["world_size"]}), encoding="utf-8")
        facts = tmp_path / f"facts-{tag}.json"
        subprocess.run([sys.executable, str(script), "extract-facts", "--config", train.name, "--out", str(facts)],
                       cwd=tmp_path, env=clean_env, check=True)
        evidence = ["--facts", str(facts), "--source-lookup", str(lookup)]
        r_static = subprocess.run(
            [sys.executable, str(script), "static", "--model-graph", str(gpath), "--plan", str(ppath)],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        static_data = json.loads(r_static.stdout)
        assert static_data["resident_steady_bytes"] > 0
        assert static_data["summary"]["device_parameter_elements"] > 0

        r_compact = subprocess.run(
            [sys.executable, str(script), "static", "--model-graph", str(gpath), "--plan", str(ppath), "--compact"],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        compact_data = json.loads(r_compact.stdout)
        assert compact_data["resident_steady_bytes"] == static_data["resident_steady_bytes"]
        assert compact_data["summary"]["local_shard_elements"] > 0
        assert "resident_steady_gib" in compact_data["summary"]
        assert static_data["entries"] and static_data["group_bytes"]
        assert compact_data == {k: v for k, v in static_data.items() if k not in ("group_bytes", "entries")}

        out_dir = tmp_path / f"out-{tag}"
        subprocess.run(
            [sys.executable, str(script), "predict", "--model-graph", str(gpath), "--plan", str(ppath),
             "--out", str(out_dir), *evidence],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        for fname in ("prediction_summary.json", "event_table.csv", "event_table.md", "curve_report.html", "seal.json"):
            assert (out_dir / fname).is_file(), f"Missing {fname} for {tag}"

    # 3. Standalone --runtime-spec CLI flag merges declaratively
    out_custom = tmp_path / "out-custom-rt"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "predict",
            "--facts", str(tmp_path / "facts-qwen25.json"),
            "--source-lookup", str(lookup),
            "--model-graph",
            str(SKILL_DIR / "examples" / "qwen25_0.5b_graph.json"),
            "--plan",
            str(SKILL_DIR / "examples" / "sample_plan.json"),
            "--runtime-spec",
            str(SKILL_DIR / "examples" / "custom_runtime_spec_example.json"),
            "--out",
            str(out_custom),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    custom_sum = json.loads((out_custom / "prediction_summary.json").read_text(encoding="utf-8"))
    assert custom_sum["framework_profile"]["audit"]["purpose"] == "prediction"
    assert custom_sum["framework_profile"]["runtime_spec"]["persistent_grad_buffer"] is True
    assert custom_sum["static_ledger"]["y4_grad_buffer_bytes"] > 0
