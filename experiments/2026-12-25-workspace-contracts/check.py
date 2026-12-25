"""Check the frozen workload and leave out one token extent at a time."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from mempred.matmul_workspace import plateau_index, plateau


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(path):
    by_phase, statuses = Counter(), Counter()
    for row in read(path):
        by_phase[row["series"], row["op"], row["phase"]] += int(row["calls"])
        statuses[row["status"]] += int(row["calls"])
    return by_phase, statuses


def check(out):
    prior = ROOT/"evidence/2026-12-24-offline-operators"
    before, _ = audit(prior/"coverage.csv")
    after, counts = audit(out/"coverage.csv")
    graphs = read(out/"graphs.csv")
    assert before == after
    assert Counter(r["series"] for r in graphs) == {"r15": 144, "six-skill-r1": 15, "search": 11}
    assert [int(r["index"]) for r in graphs] == list(range(1, 171))
    assert not (set(counts) - {"empirical", "conditional", "alias_or_no_allocation",
                               "explicit_buffers", "exact", "expanded"})
    lineage = read(out/"lineage.csv")
    archived = read(out/"archive.csv")
    keys = {(r["series"], r["case"]) for r in lineage}
    assert len(keys) == len(lineage) == len(archived) == 439
    assert keys == {(r["series"], r["case"]) for r in archived}
    assert Counter(r["method"] for r in archived) == {"same_effective_plan": 406, "replay_archived_plan": 33}
    assert all((r["method"] == "replay_archived_plan") == bool(r["changed_fields"])
               and int(r["steady_B"]) > 0 for r in archived)
    rows = read(out/"six.csv")
    assert len({(r["case"], r["rank"]) for r in rows}) == len(rows) == 90
    assert all(int(r["step"]) == 3 for r in rows)
    cache = json.loads((out/"profile.json").read_bytes())["aclnn_matmul"]
    held = Counter()
    for sizes in plateau_index(cache).values():
        for rows, value in sizes.items():
            others = {m: size for m, size in sizes.items() if m != rows}
            guess = plateau(others, rows)
            held["skip" if guess is None else "equal" if value == guess else "different"] += 1
    return counts, held


if __name__ == "__main__":
    print(check(Path(sys.argv[1])))
