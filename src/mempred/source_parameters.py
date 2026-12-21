"""Expand lexical declarations into reviewable global parameters, without importing target code."""
from __future__ import annotations

import ast
import math

from .schema import normalize_dtype
from .source_integrity import read_complete


def _assignments(tree):
    """Collect self attributes in constructors, keeping class ownership and call sites."""
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name != "__init__":
                continue
            for stmt in ast.walk(fn):
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target = stmt.targets[0]
                elif isinstance(stmt, ast.AnnAssign) and stmt.value:
                    target = stmt.target
                else:
                    continue
                if isinstance(target, ast.Attribute) and ast.unparse(target.value) == "self":
                    yield cls.name, target.attr, stmt.value


def _trainer_head(trainer_tree, backbone):
    if not trainer_tree:
        return False
    assignments = list(_assignments(trainer_tree))
    wrappers = {cls for cls, name, call in assignments if name == "model" and isinstance(call, ast.Call)
                and ast.unparse(call.func).split(".")[0] == backbone}
    for cls, name, call in assignments:
        if cls not in wrappers:
            continue
        if name != "lm_head" or not isinstance(call, ast.Call) or len(call.args) < 2:
            continue
        if (ast.unparse(call.func).split(".")[-1] == "Linear"
                and ast.unparse(call.args[0]).endswith(".hidden_size")
                and ast.unparse(call.args[1]).endswith(".vocab_size")
                and any(k.arg == "bias" and ast.unparse(k.value) == "False" for k in call.keywords)):
            return True
    return False


def _construction_dtype(trainer_tree, explicit, fields, review, assumptions):
    if explicit is not None:
        dtype = normalize_dtype(explicit)
        if dtype == "none":
            raise ValueError("Expected a concrete --weight-dtype")
        return dtype, "explicit"
    values = set()
    if trainer_tree:
        for node in ast.walk(trainer_tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in ("from_config", "_from_config"):
                continue
            for kw in node.keywords:
                if kw.arg in ("dtype", "torch_dtype"):
                    value = kw.value.value if isinstance(kw.value, ast.Constant) else ast.unparse(kw.value)
                    values.add(value)
    if len(values) > 1:
        review.append("Multiple trainer dtypes. Verify the active constructor and supply --weight-dtype.")
        return None, "unresolved"
    source = "trainer" if values else "config"
    raw = values.pop() if values else fields.get("dtype") or fields.get("torch_dtype")
    try:
        dtype = normalize_dtype(raw)
    except ValueError:
        dtype = None
    if dtype in (None, "none"):
        review.append("Unknown construction dtype. Supply --weight-dtype.")
        return None, "unresolved"
    assumptions.append(f"Construction dtype from {source}. Verify active path and subsequent casts.")
    return dtype, source


def _ngram_size(cfg, index):
    """Prime-sized n-gram tables concatenated and rounded up to a common alignment."""
    heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    start = cfg["ngram_vocab_size_base"]
    count = (index + 1) * heads
    if not (2 <= start <= 10**9 and 0 < count <= 1024 and cfg["ple_embed_dim"] % heads == 0):
        raise ValueError("Unsupported n-gram vocabulary or head count")
    sizes = []
    while len(sizes) < count:
        if all(start % factor for factor in range(2, math.isqrt(start) + 1)):
            sizes.append(start)
        start += 1
    align = cfg["make_ngram_vocab_size_divisible_by"]
    return (sum(sizes[-heads:]) + align - 1) // align * align, cfg["ple_embed_dim"] // heads


class _Inventory:
    def __init__(self, dtype, review):
        self.dtype = dtype
        self.review = review
        self.parameters = {}

    def put(self, name, shape, origin="derived", tied=None, source=None):
        if name in self.parameters:
            raise ValueError(f"Duplicate parameter {name}")
        if not shape or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError(f"Unresolved shape for {name}")
        dtype = self.dtype
        if source and "declared_dtype" in source:
            try:
                dtype = normalize_dtype(source["declared_dtype"])
            except ValueError:
                self.review.append(f"Unresolved dtype for {name}: {source['declared_dtype']}")
                dtype = None
        if tied and (tied not in self.parameters or self.parameters[tied]["shape"] != list(shape)
                     or self.parameters[tied]["dtype"] != dtype):
            raise ValueError(f"Inconsistent shared parameter {name} -> {tied}")
        self.parameters[name] = dict(shape=list(shape), dtype=dtype, tied_to=tied, origin=origin)
        if source:
            self.parameters[name].update(scope=source["scope"], line=source["line"])

    def norm(self, prefix, size, bias=False):
        self.put(prefix + ".weight", [size], "normalization")
        if bias:
            self.put(prefix + ".bias", [size], "normalization")

    def layer(self, prefix, row, tied=None):
        key = prefix + row["target"].removeprefix("self.")
        if row["bias_unknown"]:
            raise ValueError("Unknown bias for " + key)
        self.put(key + ".weight", row["weight_shape"], "candidate", tied, row)
        if row["bias_shape"]:
            self.put(key + ".bias", row["bias_shape"], "candidate", source=row)


def _depth(cfg):
    depth = cfg.get("num_hidden_layers", cfg.get("num_layers"))
    if type(depth) is not int or not 1 <= depth <= 4096:
        raise ValueError("Unresolved or unsupported layer count")
    return depth


def _factory_parameters(inv, cfg, reports):
    if cfg.get("normalization") != "RMSNorm" or cfg.get("disable_bias_linear") is not True:
        raise ValueError("Verify factory normalization and linear biases")
    if cfg.get("position_embedding_type") != "rope" or cfg.get("moe_layer_freq", 1) != 1:
        raise ValueError("Verify factory position embeddings and expert schedule")
    h, vocab = cfg["hidden_size"], cfg["vocab_size"]
    projections = {}
    for report in reports:
        for item in report["factory_candidates"]:
            shape = item["weight_shape"]
            key = item["scope"], item["target"]
            if shape and projections.setdefault(key, shape) != shape:
                raise ValueError(f"Conflicting factory definitions for {key}")
    put, norm = inv.put, inv.norm
    put("embedding.word_embeddings.weight", [vocab, h])
    put("output_layer.weight", [vocab, h], tied=None if cfg["untie_embeddings_and_output_weights"]
        else "embedding.word_embeddings.weight")
    norm("decoder.final_layernorm", h)
    for index in range(_depth(cfg)):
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


def _decoder_parameters(inv, cfg, b, assignments, trainer, nested):
    h, vocab, depth = cfg["hidden_size"], cfg["vocab_size"], _depth(cfg)
    root = "model.language_model." if nested else "model."
    put, norm, result = inv.put, inv.norm, inv.parameters
    attrs = {attr for _, attr, _ in assignments}
    block_attrs = {a for cls, a, _ in assignments if cls.endswith("DecoderLayer")}
    attn_attrs = {a for cls, a, _ in assignments if cls.endswith("Attention")}
    shared_calls = {v.lineno for _, attr, v in assignments if attr.startswith("shared_expert")}
    if "layers" not in attrs or not {"mlp", "self_attn"} <= block_attrs:
        raise ValueError("Unrecognized decoder structure")
    for key in ("layer_types", "mlp_layer_types"):
        if cfg.get(key) and (not isinstance(cfg[key], list) or len(cfg[key]) != depth):
            raise ValueError(f"Verify {key} against layer count")
    if "linear_attn" in block_attrs and not (cfg.get("layer_types") or cfg.get("full_attention_interval")):
        raise ValueError("Unresolved linear attention schedule")
    if "compressor" in attn_attrs and any(cfg.get("compress_ratios") or []):
        raise ValueError("Verify compressed attention parameters")
    layers = [x for x in b["layer_candidates"] if x["status"] not in ("different_config", "inactive")]
    params = [x for x in b["parameter_candidates"] if x["status"] not in ("different_config", "inactive")]

    def emit(prefix, row, shared=False, tied=None):
        if row["status"] == "multiple_shapes":
            row, = [v for v in row["variants"] if v["status"] not in ("inactive", "different_config")
                    and (v["caller_line"] in shared_calls) == shared]
        inv.layer(prefix, row, tied)

    def select(suffix):
        return [r for r in layers if r["scope"].endswith(suffix)]

    def residual(prefix, combine):
        norm(prefix + "hc_norm", h * cfg["hc_count"])
        for row in select("GatedResidual"):
            if combine or row["target"] != "self.block_inject_weight":
                emit(prefix, row)

    embedding, = [r for r in layers if r["target"] == "self.embed_tokens"]
    emit(root, embedding)
    heads = [r for r in layers if r["target"] == "self.lm_head" and r["weight_shape"]]
    tied = root + "embed_tokens.weight" if cfg.get("tie_word_embeddings") else None
    if heads:
        head, = heads
        emit("", head, tied=tied)
    elif _trainer_head(trainer, embedding["scope"]):
        put("lm_head.weight", [vocab, h], "trainer", tied)
    else:
        raise ValueError("Missing or unresolved LM head")
    if cfg.get("hc_count"):
        residual(root + "hyper_connection_mixer.", False)
    elif any(cls == embedding["scope"] and attr == "norm" for cls, attr, _ in assignments):
        norm(root + "norm", h)
    for row in params:
        if row["scope"].endswith("HyperHead"):
            put(root + "hc_head." + row["target"][5:], row["weight_shape"], "candidate", source=row)
    for i in range(depth):
        base = root + f"layers.{i}."
        if cfg.get("hc_count"):
            for sub in ("attn_hyper_connection.", "mlp_hyper_connection."):
                residual(base + sub, True)
        else:
            for sub in ("input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm"):
                if sub in block_attrs:
                    norm(base + sub, h)
        for row in params:
            if row["scope"].endswith("HyperConnection"):
                for sub in ("attn_hc.", "ffn_hc."):
                    put(base + sub + row["target"][5:], row["weight_shape"], "candidate", source=row)
        ple = cfg.get("ple_layer_ids") or []
        if i + 1 in ple:
            for row in select("PLELayer"):
                emit(base + "ple.", row)
            for key in ("norm_key", "norm_query", "norm_conv"):
                norm(base + "ple." + key, h * cfg["hc_count"])
            put(base + "ple.conv1d.weight", [h * cfg["hc_count"], 1, cfg["ple_conv_kernel_size"]])
            put(base + "ple.ple_embedding.ngram_embedding.weight", _ngram_size(cfg, ple.index(i + 1)))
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
            if not select("Attention"):
                raise ValueError("Unresolved attention module")
            for row in select("Attention"):
                emit(prefix, row)
            if "q_norm" in attn_attrs and cfg.get("use_qk_norm", True):
                for key in ("q", "k"):
                    width = cfg["head_dim"]
                    if cfg.get("use_qk_norm"):
                        width = result[prefix + key + "_proj.weight"]["shape"][0]
                    norm(prefix + key + "_norm", width)
            if prefix + "kv_a_proj_with_mqa.weight" in result:
                norm(prefix + "kv_a_layernorm", cfg["kv_lora_rank"])
                if cfg["q_lora_rank"] is not None:
                    norm(prefix + "q_a_layernorm", cfg["q_lora_rank"])
            if "o_a_proj" in attn_attrs:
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
        sparse = (bool(experts) and i >= cfg.get("first_k_dense_replace", 0)
                  and i not in (cfg.get("mlp_only_layers") or [])
                  and (i + 1) % cfg.get("decoder_sparse_step", 1) == 0
                  and i % cfg.get("moe_layer_freq", 1) == 0)
        if cfg.get("mlp_layer_types"):
            kind = cfg["mlp_layer_types"][i]
            if kind not in ("dense", "sparse", "hash_moe", "moe"):
                raise ValueError(f"Unsupported MLP layer type {kind}")
            sparse = kind != "dense"
        if sparse:
            routers = [r for r in params if r["scope"].endswith("Router") and r["target"] == "self.weight"]
            if not routers or any(r["weight_shape"] != routers[0]["weight_shape"] for r in routers):
                raise ValueError("Missing or conflicting router shapes")
            if not experts:
                raise ValueError("Unresolved expert layout")
            put(mlp + "gate.weight", routers[0]["weight_shape"], "candidate",
                source=routers[0] if len(routers) == 1 else None)
            for row in experts:
                put(mlp + "experts." + row["target"][5:], row["weight_shape"], "candidate", source=row)
            for row in layers:
                if row["target"] == "self.shared_expert_gate":
                    emit(mlp, row)
            if "shared_experts" in attrs:
                mlp += "shared_experts."
            elif "shared_expert" in attrs:
                mlp += "shared_expert."
            else:
                continue
        if not select("MLP"):
            raise ValueError("Unresolved feed-forward module")
        for row in select("MLP"):
            emit(mlp, row, sparse)


def _direct_parameters(inv, bindings):
    rows = [r for k in ("layer_candidates", "parameter_candidates") for r in bindings[k]
            if r["status"] not in ("inactive", "different_config")]
    if not rows or len({r["scope"] for r in rows}) != 1:
        raise ValueError("No unambiguous single-module parameter layout")
    for row in rows:
        if row["status"] != "candidate" or not row["target"].startswith("self."):
            raise ValueError("Verify conditional or indirect parameter declaration")
        if row["kind"].endswith("Parameter"):
            inv.put(row["target"][5:], row["weight_shape"], "candidate", source=row)
        else:
            inv.layer("", row)


def parameter_inventory(tree, config, fields, bindings, modules, weight_dtype, trainer):
    """Return structural estimates only. Retain lexical evidence if an expansion is ambiguous."""
    assumptions, review = [], []
    trainer_tree = ast.parse(read_complete(trainer).decode("utf-8-sig")) if trainer else None
    dtype, source = _construction_dtype(trainer_tree, weight_dtype, fields, review, assumptions)
    inv = _Inventory(dtype, review)
    report = dict(scope="global_parameters_before_sharding", assumptions=assumptions, review=review,
                  dtype_source=source,
                  parameters={}, status="unresolved")
    # Effective scalars include constructor rewrites. Keep nonempty schedules from the JSON.
    cfg = {**{k: v for k, v in config.items() if isinstance(v, list) and v}, **fields}
    assignments = list(_assignments(tree))
    try:
        if modules or bindings["factory_candidates"]:
            report["layout"] = "decoder_factories"
            assumptions.append("Verify GPT factory choices and expert stacking. Shapes precede TP/EP placement.")
            _factory_parameters(inv, cfg, [bindings, *modules])
        elif any(attr == "embed_tokens" for _, attr, _ in assignments) and "num_hidden_layers" in cfg:
            report["layout"] = "decoder"
            if cfg.get("hc_count") and not {"hc_lowrank", "ple_layer_ids", "indexer_head_dim"} <= config.keys():
                raise ValueError("Incomplete hyper-connection configuration. Supply --base-model-config.")
            assumptions.append("Verify decoder entry, layer schedule, normalization, tied weights and custom modules.")
            nested = bindings["section"] == "text_config" and any(a == "language_model" for _, a, _ in assignments)
            if bindings["section"]:
                assumptions.append("Only the selected backbone and LM head are expanded.")
            if "tie_word_embeddings" not in cfg:
                assumptions.append("No explicit tie_word_embeddings. Assuming independent output weights.")
            if any(isinstance(n, ast.Name) and n.id == "_keep_in_fp32_modules_strict" for n in ast.walk(tree)):
                assumptions.append("Constructor dtype only. Verify FP32 policies separately for checkpoint loading.")
            _decoder_parameters(inv, cfg, bindings, assignments, trainer_tree, nested)
        else:
            report["layout"] = "direct"
            assumptions.append("Only direct declarations in one class. Check other modules and shared references.")
            _direct_parameters(inv, bindings)
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        review.append(f"Cannot expand {report['layout']}: {exc}")
        return report
    report.update(parameters=inv.parameters, status="candidate")
    return report
