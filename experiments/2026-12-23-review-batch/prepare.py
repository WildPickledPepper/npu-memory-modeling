"""Convert a locked pre-run workload to manifests. Never load agent answers or peaks."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def prepare(snapshot, dest):
    lock = (snapshot / "lock.json").read_bytes()
    if sha256(lock).hexdigest() != "23e48ed4c0fa01c6ad2cd61cf4b62fc5b5e059dc175360d53fb4a80efe21f921":
        raise ValueError("Wrong frozen input")
    files = json.loads(lock)

    def load(name):
        data = (snapshot / name).read_bytes()
        if sha256(data).hexdigest() != files[name]:
            raise ValueError(f"Changed input {name}")
        return json.loads(data)

    dest.mkdir(parents=True)
    for group, ids in load("groups.json").items():
        cases = []
        for i in ids:
            def get(key):
                return load(f"{group}/{i}/{key}.json")

            case = get("case")
            model = case["model_config_path"]
            config = load("input/" + model)
            modules = case["model_source_paths"]
            sig = get("signature")
            for k in ("qhc_implementation", "rmsnorm_implementation", "qhc_residual_injection"):
                sig.pop(k, None)
            facts = get("facts")
            args = dict(model_source=modules[0], model_config=model, signature=sig)
            if case.get("train_script_path"):
                args.update(trainer=case["train_script_path"])
            if "text_config" in config:
                base, = [k for k in facts["files"] if "raw_disk" in k and k.endswith(".json")]
                source, = [k for k in facts["files"] if Path(k).name.startswith("configuration_")
                           and Path(k).parent == Path(modules[2]).parent]
                args.update(model_source=modules[1], config_section="text_config", base_model_config=base,
                            config_source=source)
            elif Path(modules[0]).name == "gpt_model.py":
                args.update(module_sources=modules[1:])
            cases.append(dict(id=i, source=args, extract=facts["request"], plan=get("plan"), options=get("options")))
        (dest/f"{group}.json").write_bytes(json.dumps(dict(cases=cases), sort_keys=True).encode())


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
