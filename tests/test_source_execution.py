"""End-to-end source lowering. All fixtures use invented shapes and source."""
import json
from dataclasses import replace

import pytest

from mempred import TrainingPlan, run_prediction
from mempred.ast_graph import graph_from_source
from mempred.cli import main
from mempred.facts import extract_facts
from mempred.framework_spec import FrameworkSpec, PHASES, AUDIT, _digest

SOURCE = """
import torch
from torch import nn
from torch.nn import functional as F
raise AssertionError("source input must not execute")

class Scale(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    def forward(self, x):
        original = x.dtype
        y = self._norm(x.float())
        return self.weight * y.to(original)

class Block(nn.Module):
    def __init__(self, cfg):
        self.scale = Scale(cfg.width)
        self.q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.dropout = nn.Dropout(cfg.p)
    def forward(self, x):
        q = self.q(self.scale(x))
        scores = q @ q.transpose(-1, -2)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return x + self.dropout(torch.matmul(probs, q))

class Net(nn.Module):
    def __init__(self, cfg):
        self.table = nn.Embedding(32, cfg.width)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
    def forward(self, tokens):
        x = self.table(tokens)
        for layer in self.layers:
            x = layer(x)
        return x
"""


@pytest.fixture
def model(tmp_path):
    src, config, signature = [tmp_path / n for n in ("net.py", "config.json", "signature.json")]
    src.write_text(SOURCE)
    config.write_text(json.dumps(dict(width=8, depth=2, p=0.2)))
    sig = dict(class_name="Net", inputs={"tokens": dict(shape=[1, 4], dtype="int64")},
               weight_dtype="bf16", loss="square_mean_loss")
    signature.write_text(json.dumps(sig))
    return src, config, signature


def test_nested_attention_norm_and_dropout_cli(model, tmp_path):
    src, config, signature = model
    args = ["--model-source", str(src), "--model-config", str(config), "--signature", str(signature)]
    assert main(["extract-graph", *args, "--out", str(tmp_path / "g.json")]) == 0
    g = json.loads((tmp_path / "g.json").read_bytes())
    ops = [op["op"] for op in g["blocks"][0]["ops"]]
    assert ops.count("mean_last") == ops.count("weight_mul") == ops.count("dropout") == 2
    assert ops.count("matmul") == 4
    assert [p["name"] for p in g["manifest"]["parameters"]] == [
        "table.weight", "layers.0.scale.weight", "layers.0.q.weight",
        "layers.1.scale.weight", "layers.1.q.weight"]
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"framework_profile": "pytorch_2.x_single", "sharding_strategy": "none"}))
    assert main(["predict", *args, "--plan", str(p), "--out", str(tmp_path / "out")]) == 0
    import csv
    with (tmp_path / "out/event_table.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["step"] == "2"]
    assert any("dropout" in r["op"] and int(r["alloc_bytes"]) == 96 for r in rows)
    assert any("cast" in r["op"] and int(r["alloc_bytes"]) == 128 for r in rows)
    assert any("weight_mul" in r["op"] and r["phase"] == "backward" for r in rows)


def test_source_dropout_identity_and_unknown_branch(model):
    src, config, sig = model
    config.write_text(json.dumps(dict(width=8, depth=2, p=0)))
    graph = graph_from_source(src, json.loads(sig.read_bytes()), model_config=config)
    rows = run_prediction(graph, TrainingPlan(framework_profile="pytorch_2.x_single",
                                              sharding_strategy="none", inference_only=True)).event_table
    assert all(not row["alloc_bytes"] for row in rows if "dropout" in row["op"])
    src.write_text(SOURCE.replace("q = self.q", "q = external"))
    with pytest.raises(ValueError, match="needs review"):
        graph_from_source(src, json.loads(sig.read_bytes()), model_config=config)


def test_multihead_views_follow_rank_local_sequence(model):
    src, config, sig = model
    src.write_text(SOURCE.replace("q = self.q(self.scale(x))",
                    "b, s, h = x.shape\n        q = self.q(self.scale(x)).view(b, s, 2, 4).transpose(1, 2)")
                   .replace("self.dropout(torch.matmul(probs, q))",
                            "torch.matmul(self.dropout(probs), q).transpose(1, 2).contiguous().view(b, s, h)"))
    graph = graph_from_source(src, json.loads(sig.read_bytes()), model_config=config)
    out = run_prediction(graph, TrainingPlan(framework_profile="pytorch_2.x_ddp", sharding_strategy="ddp",
                                             world_size=2, cp_size=2))
    gathers = [e for e in out.event_table if e["step"] == 2 and e["op"].startswith("cp.all_gather.")]
    assert len(gathers) == 4
    assert all(e["alloc_bytes"] == 64 for e in gathers)


def test_insert_attention_dropout_only_with_matching_implementation(model, tmp_path):
    src, config, sig = model
    src.write_text(SOURCE.replace("self.dropout(torch.matmul(probs, q))", "torch.matmul(probs, q)")
                   .replace("F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)",
                            "F.softmax(scores, dim=-1)"))
    graph = graph_from_source(src, json.loads(sig.read_bytes()), model_config=config)
    (tmp_path / "dot_product_attention.py").write_text("""
class DotProductAttention:
    def __init__(self):
        self.attention_dropout = torch.nn.Dropout(self.config.attention_dropout)
    def forward(self, scores):
        attention_probs = self.scale_mask_softmax(scores, mask)
        if self.config.sequence_parallel:
            attention_probs = self.attention_dropout(attention_probs)
        else:
            attention_probs = self.attention_dropout(attention_probs)
        return torch.bmm(attention_probs, value)
""")
    plan = TrainingPlan(framework_profile="custom:core", sharding_strategy="ddp",
                        runtime_spec={"framework": "Megatron", "version": "0.12.1",
                                      "persistent_grad_buffer": True})

    def predict(*extra):
        args = ["--use-mcore-models", "--transformer-impl", "local", *extra]
        (tmp_path / "trainer.json").write_text(json.dumps({"args": args}))
        facts = extract_facts(tmp_path, config="trainer.json", sources=["dot_product_attention.py"])
        return run_prediction(graph, plan, facts=facts, evidence_root=tmp_path)

    active = predict()
    audit = active.framework_profile["audit"]
    assert len(audit["attention_source"]["after"]) == 2
    assert audit["graph"]["effective_graph_sha256"] != audit["graph"]["graph_sha256"]
    trial = next(r for r in audit["release_impact"] if r["mutation"] == "omit_attention_dropout")
    zero = predict("--attention-dropout", "0")
    assert trial["peak_bytes"] == zero.steady_peak["peak_bytes"]
    assert all(n.op != "dropout" for b in graph.blocks for n in b.ops)
    assert "attention_source" not in zero.framework_profile["audit"]
    assert "attention_source" not in predict("--use-flash-attn").framework_profile["audit"]
    from mempred.graph_review import review_graph
    from mempred.source_attention import apply_attention
    explicit = apply_attention(graph, dict(audit["attention_source"], probability=0.0))
    graph = explicit
    guarded = predict()
    assert len(guarded.framework_profile["audit"]["attention_source"]["overrides"]) == 2
    assert guarded.steady_peak["peak_bytes"] == active.steady_peak["peak_bytes"]
    facts = extract_facts(tmp_path, config="trainer.json",
                          sources=["dot_product_attention.py", "net.py", "config.json"])
    assert "conflict/attention_dropout" in review_graph(graph.to_dict(), plan, facts, tmp_path)["checks"]
    assert "attention_source" not in predict("--attention-dropout=0").framework_profile["audit"]


def test_optimizer_source_wins_over_assumption_and_preserves_original(tmp_path):
    (tmp_path / "optimizer.py").write_text("""
class Optimizer:
    def _copy_model_grads_to_main_grads(self):
        main_param.grad = model_param.main_grad.float()
""")
    facts = extract_facts(tmp_path, sources=["optimizer.py"])
    from mempred import ModelGraphBuilder
    b = ModelGraphBuilder("sample")
    b.add_param("weight", "root", (32, 32))
    x = b.add_input("x", (1, 32), dtype="bf16")
    with b.block("root", wrap_unit="root", inputs=(x,)):
        y = b.linear(x, "weight")
    with b.block("loss", inputs=(y,), is_loss_block=True):
        b.square_mean_loss(y)
    graph = b.build()
    plan = TrainingPlan(framework_profile="custom:core", sharding_strategy="ddp", main_grad_dtype="fp32",
                        master_dtype="fp32", runtime_spec={"framework": "Megatron", "version": "0.12.1",
                                                           "persistent_grad_buffer": True})
    rules = {phase: [] for phase in PHASES}
    for phase in ("pre_forward", "pre_backward"):
        rules[phase] = [dict(action="bind", name="resident")]
    rules["post_backward"] = [dict(action="publish", name="full_grad")]
    rules["before_optimizer"] = [dict(action="allocate", name="fp32_grad", category="gradient",
                                      dtype="fp32", bytes="weight_bytes * 2")]
    rules["after_optimizer"] = [dict(action="release", name="fp32_grad")]
    spec = FrameworkSpec(dict(schema_version="mempred-framework-v1", framework="toy", version="1",
                              plan_sha256=_digest(plan.to_dict()), files={}, rules=rules,
                              evidence={k: dict(status="assumed", note="test") for k in AUDIT}), tmp_path)
    def predict():
        return run_prediction(graph, plan, framework_spec=spec, facts=facts, evidence_root=tmp_path)
    out = predict()
    audit = out.framework_profile["audit"]
    assert audit["optimizer_source"]["applied"]
    assert rules["before_optimizer"][0]["action"] == "allocate"
    assert any(r["op"].startswith("cast.fp32_grad.root.alias") for r in out.event_table)
    assert any(r["mutation"] == "restore_optimizer_events" for r in audit["release_impact"])
    rules["before_optimizer"].clear()
    rules["after_optimizer"].clear()
    plan = replace(plan, main_grad_dtype="bf16")
    spec.data["plan_sha256"] = _digest(plan.to_dict())
    out = predict()
    assert any(r["op"].startswith("cast.optimizer_main_grad") and r["alloc_bytes"] == 4096
               for r in out.event_table)
    assert any(r["op"].startswith("release.optimizer_main_grad") for r in out.event_table)
    (tmp_path / "optimizer.py").write_text("""
class Optimizer:
    def _copy_model_grads_to_main_grads(self):
        if dynamic:
            main_param.grad = model_param.main_grad.float()
""")
    facts = extract_facts(tmp_path, sources=["optimizer.py"])
    assert "optimizer_source" not in predict().framework_profile["audit"]
