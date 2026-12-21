"""Compare named parameter contracts only. Never run a training step or a memory simulation."""
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mempred.framework_spec import _digest
from mempred.ir import ModelGraphSpec


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ngram_size(cfg, index):
    """Reproduce embedding vocabulary padding from the local text constructor."""
    heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    start = cfg["ngram_vocab_size_base"]
    sizes = []
    while len(sizes) < (index + 1) * heads:
        if all(start % factor for factor in range(2, math.isqrt(start) + 1)):
            sizes.append(start)
        start += 1
    align = cfg["make_ngram_vocab_size_divisible_by"]
    return (sum(sizes[-heads:]) + align - 1) // align * align, cfg["ple_embed_dim"] // heads


def expand(cfg, reports, source, dtype, vision=None):
    """Expand the supported decoder conventions of this corpus without access to reference graphs.

    'candidate' means the shape came directly from inspect-source. 'adapter' means
    the experiment supplied shape semantics missing from that inventory. All paths,
    multiplicities, dtype and alias decisions are part of this experimental adapter.
    """
    result = {}
    h, vocab = cfg["hidden_size"], cfg["vocab_size"]
    depth = cfg.get("num_hidden_layers", cfg.get("num_layers"))
    root = "model.language_model." if vision else "model."
    strict = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_keep_in_fp32_modules_strict":
            strict.update(ast.literal_eval(node.value))

    def put(name, shape, origin="adapter", tied=None):
        precision = "fp32" if strict.intersection(name.split(".")) else dtype
        if name in result:
            raise ValueError(f"Duplicate generated name {name}")
        if not shape or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError(f"Unresolved shape for {name}")
        result[name] = dict(shape=list(shape), dtype=precision, tied_to=tied, origin=origin)

    def norm(prefix, size, bias=False):
        put(prefix + ".weight", [size])
        if bias:
            put(prefix + ".bias", [size])

    if "num_hidden_layers" not in cfg:
        # MCore reports per-expert global matrices. Restore the leading expert axis.
        projections = {(s["scope"], s["target"]): s["weight_shape"] for b in reports
                       for s in b["factory_candidates"] if s["weight_shape"]}
        put("embedding.word_embeddings.weight", [vocab, h])
        put("output_layer.weight", [vocab, h], tied=None if cfg["untie_embeddings_and_output_weights"]
            else "embedding.word_embeddings.weight")
        norm("decoder.final_layernorm", h)
        for index in range(depth):
            base = f"decoder.layers.{index}."
            for key in ("input_layernorm", "pre_mlp_layernorm"):
                norm(base + key, h)
            for cls, slot in [("Attention", "linear_proj"), ("SelfAttention", "linear_qkv")]:
                put(base + "self_attention." + slot + ".weight", projections[cls, "self." + slot], "factory")
            e = cfg.get("num_experts")
            if e:
                put(base + "mlp.router.weight", [e, h])
            for slot in ("linear_fc1", "linear_fc2"):
                shape = projections["TEGroupedMLP" if e else "MLP", "self." + slot]
                put(base + "mlp." + ("experts." if e else "") + slot + ".weight",
                    ([e] if e else []) + list(shape), "factory_stacked" if e else "factory")
        return result

    b, = reports
    layers = [x for x in b["layer_candidates"] if x["status"] not in ("different_config", "inactive")]
    params = [x for x in b["parameter_candidates"] if x["status"] not in ("different_config", "inactive")]
    lines = source.splitlines()

    def emit(prefix, row, shared=False, tied=None):
        if row["status"] == "multiple_shapes":
            choices = [v for v in row["variants"] if v["status"] != "inactive"
                       and ("shared_expert" in lines[v["caller_line"] - 1]) == shared]
            row, = choices
        key = prefix + row["target"].removeprefix("self.")
        put(key + ".weight", row["weight_shape"], "candidate", tied)
        if row["bias_unknown"]:
            raise ValueError("Unknown bias for " + key)
        if row["bias_shape"]:
            put(key + ".bias", row["bias_shape"], "candidate")

    def select(suffix):
        return [r for r in layers if r["scope"].endswith(suffix)]

    def residual(prefix, combine):
        norm(prefix + "hc_norm", h * cfg["hc_count"])
        for row in select("GatedResidual"):
            if combine or row["target"] != "self.block_inject_weight":
                emit(prefix, row)

    for row in layers:
        if row["target"] == "self.embed_tokens":
            emit(root, row)
        if row["target"] == "self.lm_head" and row["weight_shape"]:
            emit("", row, tied=root + "embed_tokens.weight" if cfg.get("tie_word_embeddings") else None)
    if "lm_head.weight" not in result:
        # A trainer-owned LM head is outside the model file.
        put("lm_head.weight", [vocab, h], tied=root + "embed_tokens.weight" if cfg.get("tie_word_embeddings") else None)
    if cfg.get("hc_count"):
        residual(root + "hyper_connection_mixer.", False)
    else:
        norm(root + "norm", h)
    for row in params:
        if row["scope"].endswith("HyperHead"):
            put(root + "hc_head." + row["target"][5:], row["weight_shape"], "candidate")
    for i in range(depth):
        base = root + f"layers.{i}."
        if cfg.get("hc_count"):
            for sub in ("attn_hyper_connection.", "mlp_hyper_connection."):
                residual(base + sub, True)
        else:
            for sub in ("input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm"):
                if "self." + sub + " =" in source:
                    norm(base + sub, h)
        for row in params:
            if row["scope"].endswith("HyperConnection"):
                for sub in ("attn_hc.", "ffn_hc."):
                    put(base + sub + row["target"][5:], row["weight_shape"], "candidate")
        ple = cfg.get("ple_layer_ids") or []
        if i + 1 in ple:
            for row in select("PLELayer"):
                emit(base + "ple.", row)
            for key in ("norm_key", "norm_query", "norm_conv"):
                norm(base + "ple." + key, h * cfg["hc_count"])
            put(base + "ple.conv1d.weight", [h * cfg["hc_count"], 1, cfg["ple_conv_kernel_size"]])
            put(base + "ple.ple_embedding.ngram_embedding.weight", ngram_size(cfg, ple.index(i + 1)))
        layer_types = cfg.get("layer_types")
        linear = layer_types[i] == "linear_attention" if layer_types else (
            "full_attention_interval" in cfg and (i + 1) % cfg["full_attention_interval"] != 0)
        if linear:
            prefix = base + "linear_attn."
            for row in select("GatedDeltaNet"):
                emit(prefix, row)
            width = result[prefix + "in_proj_qkv.weight"]["shape"][0]
            put(prefix + "conv1d.weight", [width, 1, cfg["linear_conv_kernel_dim"]])
            for key in ("dt_bias", "A_log"):
                put(prefix + key, [cfg["linear_num_value_heads"]])
            norm(prefix + "norm", cfg["linear_value_head_dim"])
        else:
            prefix = base + "self_attn."
            for row in select("Attention"):
                emit(prefix, row)
            if "self.q_norm =" in source and cfg.get("use_qk_norm", True):
                for key in ("q", "k"):
                    width = cfg["head_dim"]
                    if cfg.get("use_qk_norm"):
                        width = result[prefix + key + "_proj.weight"]["shape"][0]
                    norm(prefix + key + "_norm", width)
            if prefix + "kv_a_proj_with_mqa.weight" in result:
                norm(prefix + "kv_a_layernorm", cfg["kv_lora_rank"])
                if cfg["q_lora_rank"] is not None:
                    norm(prefix + "q_a_layernorm", cfg["q_lora_rank"])
            if "self.o_a_proj =" in source:
                groups = cfg["o_groups"]
                put(prefix + "o_a_proj.weight", [groups * cfg["o_lora_rank"],
                    cfg["num_attention_heads"] * cfg["head_dim"] // groups])
                norm(prefix + "q_a_norm", cfg["q_lora_rank"])
                norm(prefix + "kv_norm", cfg["head_dim"])
                put(prefix + "sinks", [cfg["num_attention_heads"]])
            elif select("Indexer"):
                for row in select("Indexer"):
                    emit(prefix + "indexer.", row)
                if "index_head_dim" in cfg:
                    norm(prefix + "indexer.k_norm", cfg["index_head_dim"], True)
                else:
                    for k in ("q_layernorm", "k_layernorm"):
                        norm(prefix + "indexer." + k, cfg["indexer_head_dim"])
        mlp = base + "mlp."
        experts = [r for r in params if r["target"] in ("self.gate_up_proj", "self.down_proj")]
        sparse = bool(experts) and i >= cfg.get("first_k_dense_replace", 0) and i not in cfg.get("mlp_only_layers", [])
        if cfg.get("mlp_layer_types"):
            sparse = cfg["mlp_layer_types"][i] == "sparse"
        if sparse:
            router = next(r for r in params if r["scope"].endswith("Router") and r["target"] == "self.weight")
            put(mlp + "gate.weight", router["weight_shape"], "candidate")
            for row in experts:
                put(mlp + "experts." + row["target"][5:], row["weight_shape"], "candidate")
            for row in layers:
                if row["target"] == "self.shared_expert_gate":
                    emit(mlp, row)
            if "self.shared_experts =" in source:
                mlp += "shared_experts."
            elif "self.shared_expert =" in source:
                mlp += "shared_expert."
            else:
                continue
        for row in select("MLP"):
            emit(mlp, row, sparse)
    return result


def run(inputs, sweep, outputs, dest):
    dest.mkdir(parents=True, exist_ok=False)
    generated = dest / "generated"
    generated.mkdir()
    mapping = defaultdict(list)
    with (sweep / "files.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mapping[int(row["id"])].append(row)
    cases = read(inputs / "index/cases_144.json")
    # Construct the entire comparison side before opening the historical graphs.
    for c in cases:
        i = c["id"]
        if c["model_family"] == "Qwen4":
            continue
        original = inputs / c["model_config_path"]
        cfg = read(original)
        reports = []
        for entry in mapping[i]:
            src = inputs / entry["source"]
            b = read(sweep / "reports" / entry["report"])["model_source"]["config_bindings"]
            if b["source_sha256"] != digest(src) or b["config_sha256"] != digest(original):
                raise ValueError(f"Wrong inputs for {i}")
            if b["layer_candidates"] or b["factory_candidates"]:
                reports.append(b)
        source = (inputs / c["model_source_paths"][0]).read_text(encoding="utf-8-sig")
        dtype = read(inputs / c["resolved_config_path"])["weight_dtype"]
        result = expand(cfg, reports, source, dtype)
        (generated / f"{i}.json").write_text(json.dumps(result, sort_keys=True), encoding="utf8")

    rows, differences, checks = [], [], []
    for c in cases:
        i = c["id"]
        if c["model_family"] == "Qwen4":
            continue
        work, = outputs.glob(f"skill-eval-r[78]/g*/work/{i}")
        graph = ModelGraphSpec.from_json(work / "graph.json")
        sealed = read(work / "prediction/seal.json")["model_graph_sha256"]
        if _digest(graph.to_dict()) != sealed:
            raise ValueError(f"Changed graph in {work}")
        result = read(generated / f"{i}.json")
        previous = {}
        for param in graph.manifest.parameters:
            # Some handwritten graphs abbreviate the backbone prefix to layer.<n>.
            name = param.name
            if name.startswith("layer."):
                name = "model.layers." + name[6:]
            if name in previous:
                raise ValueError("Duplicate manual parameter " + name)
            previous[name] = dict(shape=list(param.shape), dtype=param.dtype, tied_to=param.tied_to)
        counts = Counter()
        for name in sorted(previous.keys() | result.keys()):
            old = previous.get(name, {})
            new = result.get(name, {})
            delta = [k for k in ("shape", "dtype", "tied_to") if old.get(k) != new.get(k)]
            if not old or not new:
                delta = ["extra" if new else "missing"]
            item = dict(id=i, name=name, origin=new.get("origin"), delta=",".join(delta),
                        manual=json.dumps(old), generated=json.dumps(new))
            checks.append(item)
            if delta:
                differences.append(item)
            counts["different" if delta else "equal"] += 1
            counts[new.get("origin")] += 1
        rows.append(dict(id=i, model=c["model_name"], manual=len(previous), generated=len(result),
                         equal=counts["equal"], different=counts["different"], candidate=counts["candidate"],
                         factory=counts["factory"], stacked=counts["factory_stacked"], adapter=counts["adapter"],
                         graph_sha256=sealed, generated_sha256=digest(generated / f"{i}.json")))
    write(dest / "summary.csv", rows)
    write(dest / "parameters.csv", checks)
    (dest / "differences.json").write_text(json.dumps(differences, indent=2), encoding="utf8")
    print(len(rows), "cases", len(checks), "parameters", len(differences), "differences")
    print(Counter(r["origin"] for r in checks))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
