"""Independent shape checks scoped to declarations in this input bundle, outside the Skill."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def expected(c, scope, name):
    """Compute dimensions directly from the original JSON, without the AST evaluator."""
    h, n = c["hidden_size"], c["num_attention_heads"]
    if name in ("embed_tokens", "lm_head"):
        return [c["vocab_size"], h]
    if name == "shared_expert_gate":
        return [1, h]
    if scope.endswith("MLP"):
        f = c["intermediate_size"]
        return {"up_proj": [f, h], "gate_proj": [f, h], "down_proj": [h, f],
                "gate_up_proj": [2 * f, h]}[name]
    if scope.endswith("GatedDeltaNet"):
        heads = c["linear_num_value_heads"]
        v = heads * c["linear_value_head_dim"]
        k = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        return {"out_proj": [h, v], "in_proj_qkv": [2 * k + v, h], "in_proj_z": [v, h],
                "in_proj_a": [heads, h], "in_proj_b": [heads, h]}[name]
    if scope.endswith("QSAIndexer"):
        return [(c["indexer_n_heads"] + c["indexer_kv_heads"]) * c["indexer_head_dim"], h]
    if scope.endswith("GatedResidual"):
        if name == "block_inject_weight":
            return [c["hc_count"], h * c["hc_count"]]
        width, rank = h * c["hc_count"], c["hc_lowrank"]
        return {"input_mix_weight_down": [rank, width], "input_mix_weight_up": [width, rank]}[name]
    if scope.endswith("PLELayer"):
        return {"key_proj": [h * c["hc_count"], c["ple_embed_dim"]],
                "value_proj": [h, c["ple_embed_dim"]]}[name]
    if scope == "GlmMoeDsaIndexer":
        dim, heads = c["index_head_dim"], c["index_n_heads"]
        return {"wq_b": [heads * dim, c["q_lora_rank"]], "wk": [dim, h], "weights_proj": [heads, h]}[name]
    if scope.startswith("DeepseekV4"):
        if name == "weights_proj":
            return [c["index_n_heads"], h]
        index = scope.endswith("Indexer")
        dim = c["index_head_dim" if index else "head_dim"]
        heads = c["index_n_heads"] if index else n
        kv = 2 * dim if index or scope.endswith("CSACompressor") else dim
        return {"kv_proj": [kv, h], "gate_proj": [kv, h], "q_a_proj": [c["q_lora_rank"], h],
                "q_b_proj": [heads * dim, c["q_lora_rank"]],
                "o_b_proj": [h, c["o_groups"] * c["o_lora_rank"]]}[name]
    if scope.startswith(("DeepseekV2", "DeepseekV3", "GlmMoeDsa")):
        if name == "q_proj":
            return [n * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"]), h]
        if name == "q_a_proj":
            return [c["q_lora_rank"], h]
        if name == "q_b_proj":
            return [n * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"]), c["q_lora_rank"]]
        rank = c["kv_lora_rank"]
        return {"kv_a_proj_with_mqa": [rank + c["qk_rope_head_dim"], h],
                "kv_b_proj": [n * (c["qk_nope_head_dim"] + c["v_head_dim"]), rank],
                "o_proj": [h, n * c["v_head_dim"]]}[name]
    if scope.endswith("Attention"):
        dim = c.get("head_dim") or h // n
        q, kv = n * dim, c["num_key_value_heads"] * dim
        gated = scope.startswith(("Qwen3_5", "Qwen4ExpText", "Qwen4MoeText"))
        return {"q_proj": [q * (2 if gated else 1), h], "k_proj": [kv, h],
                "v_proj": [kv, h], "o_proj": [h, q]}[name]
    raise ValueError((scope, name))


def expected_shapes(c, scope, name):
    # Reference formulas from the constructor callers and matching public config classes.
    # These test-only formulas never supply values to the parser.
    if scope.endswith("MLP"):
        if "shared_expert_intermediate_size" in c:
            widths = [c["shared_expert_intermediate_size"]]
        elif "n_shared_experts" in c and "intermediate_size" in c:
            widths = [c["intermediate_size"], c["n_shared_experts"] * c["moe_intermediate_size"]]
        elif "intermediate_size" in c:
            widths = [c["intermediate_size"]]
        else:
            widths = [c["moe_intermediate_size"]]
        return sorted(expected(dict(c, intermediate_size=f), scope, name) for f in set(widths))
    if scope.startswith("Qwen4MoeText"):
        c = dict({"hc_lowrank": 320, "indexer_n_heads": 4, "indexer_kv_heads": 1,
                  "indexer_head_dim": 256, "ple_embed_dim": 2048}, **c)
    return [expected(c, scope, name)]


def classify(site):
    # Scope filter for this experiment only. These files mix multiple model classes.
    if Path(site["source"]).name == "modeling_utils.py":
        return "resize_helper"
    scope = site["scope"]
    if "Vision" in scope or scope == "Glm4vMoeisionMlp":
        return "vision"
    if scope.endswith("ForConditionalGeneration"):
        return "multimodal_wrapper"
    return "text_candidate"


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_other_sites(out, configs):
    """Check expert matrices and factory arguments outside the Linear/Embedding census."""
    extra = []
    for file in sorted((out / "reports").glob("*.json")):
        report = json.loads(file.read_bytes())["model_source"]["config_bindings"]
        cfg = configs[file.name]
        h = cfg["hidden_size"]
        for s in report["parameter_candidates"]:
            name = s["target"].removeprefix("self.")
            if name not in ("gate_up_proj", "down_proj"):
                continue
            e = next(cfg[key] for key in ("num_experts", "n_routed_experts", "num_local_experts") if key in cfg)
            f = cfg.get("moe_intermediate_size", cfg.get("intermediate_size"))
            want = [e, 2 * f, h] if name == "gate_up_proj" else [e, h, f]
            extra.append(dict(report=file.name, group="expert", scope=s["scope"], name=name,
                              expected=want, actual=s["weight_shape"]))
        for s in report["factory_candidates"]:
            name = s["target"].removeprefix("self.")
            if not name.startswith("linear_"):
                continue
            f = cfg["moe_ffn_hidden_size"] if s["scope"] == "TEGroupedMLP" else cfg["ffn_hidden_size"]
            want = {"linear_fc1": [2 * f, h], "linear_fc2": [h, f], "linear_qkv": [3 * h, h],
                    "linear_q": [h, h], "linear_kv": [2 * h, h], "linear_proj": [h, h]}[name]
            extra.append(dict(report=file.name, group="factory", scope=s["scope"], name=name,
                              expected=want, actual=s["weight_shape"]))
    save(out / "extra_checks.csv", extra)
    totals = Counter(x["group"] for x in extra)
    if totals != {"expert": 38, "factory": 14} or any(x["actual"] != x["expected"] for x in extra):
        raise ValueError("Check extra_checks.csv for missing or incorrect matrices")
    print(totals)


def inactive(cfg, row):
    scope = row["scope"]
    if scope.endswith(("PLELayer", "NGramEmbedding")):
        # Text config normalizes absent/None ple_layer_ids to an empty list.
        return not cfg.get("ple_layer_ids")
    if scope.startswith(("DeepseekV2", "DeepseekV3")):
        if row["target"] in ("self.q_a_proj", "self.q_b_proj"):
            return cfg["q_lora_rank"] is None
        if row["target"] == "self.q_proj":
            return cfg["q_lora_rank"] is not None
    return False


def check(root, out):
    cases = json.loads((root / "index/cases_144.json").read_bytes())
    configs = {}
    for case in cases:
        cfg = json.loads((root / case["model_config_path"]).read_bytes())
        configs[str(case["id"])] = cfg.get("text_config", cfg)
    check_other_sites(out, {r["report"]: configs[r["id"]] for r in load(out / "files.csv")})
    sites = load(out / "sites.csv")
    groups, counts = Counter(), defaultdict(Counter)
    for site in sites:
        group = classify(site)
        groups[group, site["status"]] += 1
        site.update(group=group, expected="", check="")
        if group != "text_candidate":
            if group == "vision" and site["status"] == "resolved":
                raise ValueError("Vision declaration used text inputs")
            continue
        counts[site["report"]][site["status"]] += 1
        if site["status"] == "missed":
            continue
        data = json.loads((out / "reports" / site["report"]).read_bytes())
        candidates = data["model_source"]["config_bindings"]["layer_candidates"]
        row, = [v for v in candidates if v["line"] == int(site["line"]) and v["expression"] == site["expression"]]
        if inactive(configs[site["id"]], row) or site["status"] == "inactive":
            site["check"] = ("inactive_verified" if inactive(configs[site["id"]], row)
                             and site["status"] == "inactive" and row["guards"] else "mismatch")
            continue
        if site["status"] != "resolved":
            continue
        shape = expected_shapes(configs[site["id"]], site["scope"], row["target"].removeprefix("self."))
        site.update(expected=shape, check="match" if shape == json.loads(site["shape"]) else "mismatch")
    if sum(n for (group, _), n in groups.items() if group == "text_candidate") != 545:
        raise ValueError("The original text declaration census changed")
    print(groups, Counter(s["check"] for s in sites))
    save(out / "checks.csv", sites)
    files = defaultdict(set)
    for f in load(out / "files.csv"):
        files[f["id"]].add(f["report"])
    models = defaultdict(list)
    statuses = Counter()
    for case in load(out / "cases.csv"):
        reports = files[case["id"]]
        models[case["family"], case["model"], case["layers"], case["config_sha256"], tuple(sorted(reports))].append(case["id"])
        tally = sum((counts[x] for x in reports), Counter())
        statuses["empty" if not tally else "all" if tally.total() == tally["resolved"] + tally["inactive"] else "partial"] += 1
    summary = []
    for (family, model, depth, digest, reports), ids in models.items():
        tally = sum((counts[x] for x in reports), Counter())
        summary.append(dict(family=family, model=model, layers=depth, cases=len(ids), ids=" ".join(ids),
                            config_sha256=digest, reports=" ".join(reports), resolved=tally["resolved"],
                            unknown=tally["unknown"], missed=tally["missed"], inactive=tally["inactive"], total=tally.total()))
    save(out / "summary.csv", summary)
    print(statuses, len(summary))
    by_model = defaultdict(list)
    for item in summary:
        by_model[item["model"]].append(item)
    result = []
    for name, entries in by_model.items():
        fields = ("resolved", "unknown", "missed", "inactive", "total", "cases")
        totals = {k: sum(item[k] for item in entries) for k in fields}
        if totals["total"] == 0:
            status = "单列工厂调用"
        elif totals["total"] == totals["resolved"] + totals["inactive"]:
            status = "声明已核对"
        else:
            status = "部分推导"
        result.append(dict(模型=name, 训练样本=totals["cases"],
                           配置文件=len({item["config_sha256"] for item in entries}),
                           源码与配置组合=len(entries), 已推导=totals["resolved"], 未激活=totals["inactive"],
                           未解=totals["unknown"], 漏识别=totals["missed"],
                           声明总数=totals["total"], 状态=status))
    if sum(x["声明总数"] for x in result) != sum(groups["text_candidate", s]
                                                 for s in ("resolved", "unknown", "missed", "inactive")):
        raise ValueError("Repeated declaration across input groups, review deduplication")
    print(Counter(x["状态"] for x in result))
    save(out / "models.csv", result)
    if any(s["check"] == "mismatch" for s in sites):
        raise ValueError("See checks.csv for mismatches")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
