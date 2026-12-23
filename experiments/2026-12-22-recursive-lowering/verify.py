"""Verify R14 with the same candidate, replay and score checks used in R13."""
import importlib.util
from pathlib import Path

from control import LOCK


CONTROL = "0cddea103ed01d6672a25459dc9ba664b8f2165ac1f47b8aafd3236e1adb1d96"
source = Path(__file__).resolve().parents[1] / "2026-12-22-candidate-blind" / "verify.py"
spec = importlib.util.spec_from_file_location("candidate_verify", source)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
verifier.LOCK = LOCK
verifier.CONTROL = CONTROL
snapshot = verifier.snapshot


def validate_control(root):
    groups, engine, hashes = snapshot(root)
    ids = {str(i) for group in groups.values() for i in group}
    verifier.require(set(hashes) == ids, "Control case mismatch")
    for key, digest in hashes.items():
        path = root / "control" / (key + ".json")
        verifier.require(verifier.sha(path.read_bytes()) == digest, "Control changed")
        item = verifier.load(path)
        case = verifier.load(root / item["group"] / key / "case.json")
        verifier.require(item["id"] == case["id"] == int(key) and item["world"] == case["world_size"]
                         and item["rank"] == 0 and item["device"] == case["physical_device_ids"][0]
                         and item["step"] == 3 and item["scope"] == "logical_device_allocated_bytes",
                         "Control scope mismatch")
    return groups, engine, hashes


if __name__ == "__main__":
    verifier.snapshot = validate_control
    verifier.main()
