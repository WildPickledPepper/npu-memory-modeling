"""Source-to-training-graph checks using a synthetic, non-importable decoder."""
import json

import pytest

from mempred import TrainingPlan, predict, prepare_prediction_context, run_prediction
from mempred.cli import main
from mempred.engine import _infer_pp_tensor_specs
from mempred.ir import ModelGraphSpec


SOURCE = """
import torch.nn as nn
raise RuntimeError("never import")
class TinyAttention(nn.Module):
    def __init__(self, config):
        self.q_proj = nn.Linear(config.hidden_size, 16, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, 8, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, 8, bias=False)
        self.o_proj = nn.Linear(16, config.hidden_size, bias=False)
    def forward(self, x):
        return self.o_proj(attention(self.q_proj(x), self.k_proj(x), self.v_proj(x)))
class TinyMLP(nn.Module):
    def __init__(self, config):
        self.gate_proj = nn.Linear(config.hidden_size, 32, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, 32, bias=False)
        self.down_proj = nn.Linear(32, config.hidden_size, bias=False)
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
class TinyDecoderLayer(nn.Module):
    def __init__(self, config):
        self.self_attn = TinyAttention(config)
        self.mlp = TinyMLP(config)
        self.input_layernorm = RMSNorm(16)
        self.post_attention_layernorm = RMSNorm(16)
    def forward(self, x):
        residual = x
        x = self.input_layernorm(x)
        x = residual + self.self_attn(x)
        residual = x
        x = self.post_attention_layernorm(x)
        x = residual + self.mlp(x)
        return x
class TinyModel(nn.Module):
    def __init__(self, config):
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(TinyDecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(16)
    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
class TinyForCausalLM(nn.Module):
    def __init__(self, config):
        self.model = TinyModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    def forward(self, input_ids):
        return self.lm_head(self.model(input_ids))
"""


@pytest.fixture
def source(tmp_path):
    model = tmp_path / "model.py"
    model.write_text(SOURCE)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(num_hidden_layers=2, hidden_size=16, num_attention_heads=4,
                                  num_key_value_heads=2, vocab_size=71, tie_word_embeddings=True,
                                  hidden_act="silu")))
    sig = dict(architecture="decoder", weight_dtype="bf16", checkpoint=True, loss="cross_entropy",
               inputs=dict(input_ids=dict(dtype="int64", shape=[2, 7])))
    return dict(model_source=model, model_config=cfg, signature=sig)


def test_decoder_cli_and_candidate_roundtrip(source, tmp_path):
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2)
    ctx = prepare_prediction_context(**source, plan=plan)
    sig, graph = tmp_path / "sig.json", tmp_path / "graph.json"
    sig.write_text(json.dumps(source["signature"]))
    assert main(["extract-graph", "--model-source", str(source["model_source"]), "--model-config",
                 str(source["model_config"]), "--signature", str(sig), "--out", str(graph)]) == 0
    raw = json.loads(graph.read_bytes())
    assert raw == ctx.graph
    ir = ModelGraphSpec.from_dict(raw)
    assert [b.name for b in ir.blocks if b.checkpoint] == ["layer.0", "layer.1"]
    assert ir.manifest.param_map()["lm_head.weight"].tied_to == "model.embed_tokens.weight"
    shapes = _infer_pp_tensor_specs(ir, TrainingPlan())
    assert shapes["layer.1.scores"][0] == (2, 4, 7, 7)
    assert shapes["lm_head.lm_head"][0] == (2, 7, 71)
    for choice in ({}, {"micro_batch": 1}, {"flash_attention": True}, {"loss_tile_tokens": 4},
                   {"checkpoint": "none"}, {"tp_size": 2, "fsdp_size": 1}):
        out = predict(ctx, choice)
        assert out["peak_bytes"] == run_prediction(raw, plan, options=choice).steady_peak["peak_bytes"]
    source["model_source"].write_text(SOURCE + "\n# changed")
    with pytest.raises(ValueError):
        predict(ctx)


def test_cache_rechecks_bytes_and_returns_independent_graphs(source):
    from mempred.ast_graph import _cached_graph, symbolic_graph_from_source

    def build():
        return symbolic_graph_from_source(source["model_source"], source["signature"],
                                          model_config=source["model_config"])

    first = build()
    first["blocks"][0]["ops"].clear()
    prior = _cached_graph.cache_info()
    second = build()
    assert second["blocks"][0]["ops"]
    assert _cached_graph.cache_info().hits == prior.hits + 1
    source["model_source"].write_text(SOURCE.replace("self.v_proj(x)", "x"))
    with pytest.raises(ValueError):
        build()
    source["model_source"].write_text(SOURCE)
    source["signature"]["inputs"]["input_ids"]["shape"][0] = 3
    assert build()["dims"]["B"] == 3


def test_nested_rotary_and_eager_scale_with_fusion(source):
    path = source["model_source"]
    path.write_text(SOURCE.replace("return self.o_proj(attention(", "return self.o_proj(eager_attention_forward(") + """
def eager_attention_forward(q, k, v, scaling):
    scores = torch.matmul(q, k.transpose(2, 3)) * scaling
    return torch.softmax(scores, dim=-1) @ v
class Rotary(nn.Module):
    def __init__(self):
        self.register_buffer("inv_freq", None)
""")
    cfg = source["model_config"]
    data = dict(json.loads(cfg.read_bytes()), rope_parameters={"partial_rotary_factor": 0.5})
    cfg.write_text(json.dumps(data))
    ctx = prepare_prediction_context(**source, plan=dict(framework_profile="pytorch_2.x_single",
                                                         sharding_strategy="none"))
    assert ctx.graph["manifest"]["buffers"][0]["shape"] == [1]
    ops = ctx.graph["blocks"][1]["ops"]
    rotary = [n["attrs"] for n in ops if n["id"].endswith(("q_rotary", "k_rotary"))]
    assert rotary == [dict(workspace_path="rotary", rotary_dim=2)] * 2
    score = next(n for n in ops if n["id"].endswith(".scaled_scores"))
    assert score["inputs"] == ["layer.0.scores"]
    assert next(n for n in ops if n["op"] == "softmax")["inputs"] == score["outputs"]
    assert predict(ctx, {"flash_attention": True})["peak_bytes"] > 0
    cfg.write_text(json.dumps(dict(data, partial_rotary_factor=1)))
    with pytest.raises(ValueError, match="Conflicting partial_rotary"):
        prepare_prediction_context(**source)


@pytest.mark.parametrize("old,new", [
    ("return x\nclass TinyModel", "return unknown(x)\nclass TinyModel"),
    ("self.self_attn(x)", "self.extra(x)"),
    ("self.v_proj(x)", "x"),
    ("residual + self.mlp(x)", "self.mlp(x)"),
    ("config.hidden_size, 8,", "config.hidden_size, 9,"),
    ("in self.layers:", "in self.layers[:1]:"),
    ("self.down_proj(self.act_fn", "self.down_proj(self.unrecognized"),
])
def test_reject_missing_or_unmodeled_edges(source, old, new):
    source["model_source"].write_text(SOURCE.replace(old, new))
    with pytest.raises(ValueError):
        prepare_prediction_context(**source)


def test_decoder_expert_and_dense_schedule(source):
    path = source["model_source"]
    path.write_text(SOURCE.replace("self.mlp = TinyMLP(config)",
        "self.mlp = TinySparse(config) if layer_idx else TinyMLP(config)") + """
class TinyRouter(nn.Module):
    def __init__(self, config):
        self.weight = nn.Parameter(torch.empty(4, 16))
class TinyExperts(nn.Module):
    def __init__(self, config):
        self.gate_up_proj = nn.Parameter(torch.empty(4, 64, 16))
        self.down_proj = nn.Parameter(torch.empty(4, 16, 32))
class TinySparse(nn.Module):
    def __init__(self, config):
        self.gate = TinyRouter(config)
        self.experts = TinyExperts(config)
    def forward(self, x):
        return self.experts(x, self.gate(x))
""")
    cfg = source["model_config"]
    cfg.write_text(json.dumps(dict(json.loads(cfg.read_bytes()), num_experts_per_tok=2,
                                   first_k_dense_replace=1, num_experts=4)))
    plan = TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=2, fsdp_size=2)
    ctx = prepare_prediction_context(**source, plan=plan)
    raw = ctx.graph
    assert [sum(n["op"] == "grouped_matmul" for n in b["ops"]) for b in raw["blocks"]] == [0, 0, 2, 0, 0, 0]
    for batch in (1, 2):
        graph = ModelGraphSpec.from_dict({**raw, "dims": dict(raw["dims"], B=batch)})
        shapes = _infer_pp_tensor_specs(graph, TrainingPlan())
        assert shapes["layer.1.expert.gate_up_proj"][0] == (batch*7*2, 64)
        assert shapes["layer.1.weighted_sum"][0] == (batch, 7, 16)
        assert shapes["layer.1.route_indices"][:2] == ((batch, 7, 2), "int64")
        assert shapes["layer.1.weighted_rows"][0] == (batch, 7, 2, 16)
        original = predict(ctx, {"micro_batch": batch})
        assert original["peak_bytes"] > original["resident_lower_bound"]
        comparison = predict(ctx, {"micro_batch": batch, "ep_size": 2, "fsdp_size": 1},
                             include_ep_upper_bound=True)
        for rank in comparison["ep_upper_bound"]["ranks"]:
            rows = rank["dispatches"]["layer.1.dispatch"]
            assert rows["rule"] == "distinct_top_k"
            assert rows["sent_rows"] == batch * 7 * 2
            assert rows["max_received_rows"] == batch * 7 * 4


def test_mindspeed_all_to_all_exchanges_and_restores_head_axis(source):
    from mempred.engine import _simulate_events
    from mempred.frameworks.baselines import get_baseline
    from mempred.parallel import lower_parallel

    source["signature"].update(attention="flash", checkpoint=False)
    source["signature"]["inputs"]["input_ids"]["shape"] = [2, 8]
    plan = TrainingPlan(world_size=2, cp_size=2, cp_comm_type="ulysses_cp_algo",
                        **get_baseline("mindspeed", "ddp").bind(TrainingPlan()))
    ctx = prepare_prediction_context(**source, plan=plan)
    graph = ModelGraphSpec.from_dict(ctx.graph)
    local, _, cp = lower_parallel(graph, plan)
    assert cp and local.inputs[0].shape == (2, 4)
    shapes = _infer_pp_tensor_specs(local, plan)
    assert shapes["__ulysses.layer.0.flash.0"][0] == (2, 2, 8, 4)
    assert shapes["__ulysses.layer.0.flash.1"][0] == (2, 1, 8, 4)
    assert shapes["layer.0.flash"][0] == (2, 4, 4, 4)
    memory, _, _ = _simulate_events(graph, plan, None, {})
    ops = [e.op for e in memory.events if "cp.all_to_all." in e.op]
    assert sum(op.endswith(".backward") for op in ops) == 2 * 4 * plan.num_steps
    assert not any("cp.all_gather." in e.op for e in memory.events)
    assert graph.inputs[0].shape == (2, 8)
