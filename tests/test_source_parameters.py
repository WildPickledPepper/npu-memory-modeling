"""Source-only parameter inventory checks, without importing PyTorch or target modules."""
import hashlib
import json

import pytest

from mempred.cli import main
from mempred.source_inspect import inspect_modeling_source


DECODER = """from torch import nn
raise RuntimeError("analysis must never import the model")
class Attention:
    def __init__(self, config):
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
class MLP:
    def __init__(self, config):
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
class DecoderLayer:
    def __init__(self, config):
        self.mlp = MLP(config)
        self.self_attn = Attention(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size)
class Backbone:
    def __init__(self, config):
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.RMSNorm(config.hidden_size)
class ForCausalLM:
    _keep_in_fp32_modules_strict = ["input_layernorm"]
    def __init__(self, config):
        self.model = Backbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
"""


def run(tmp_path, src, cfg, *options):
    source = tmp_path / "source.py"
    config = tmp_path / "config.json"
    out = tmp_path / "output.json"
    source.write_text(src)
    config.write_text(json.dumps(cfg))
    assert main(["inspect-source", "--model-source", str(source), "--model-config", str(config),
                 "--out", str(out), *map(str, options)], include_benchmarks=False) == 0
    return json.loads(out.read_bytes())["model_source"]["config_bindings"]


def test_decoder_expansion_overlay_and_init_dtype(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"text_config": dict(hidden_size=6, num_hidden_layers=2,
        vocab_size=9, tie_word_embeddings=True, intermediate_size=12, dtype="float32")}))
    trainer = tmp_path / "train.py"
    trainer.write_text("model = AutoModel.from_config(config, dtype=torch.bfloat16)")
    report = run(tmp_path, DECODER, {"text_config": {"hidden_size": 8}},
                 "--base-model-config", base, "--config-section", "text_config", "--train-script", trainer)
    assert report["base_config"]["sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()
    inv = report["parameter_inventory"]
    assert inv["status"] == "candidate" and inv["dtype_source"] == "trainer"
    params = inv["parameters"]
    assert len(params) == 11
    assert params["lm_head.weight"]["tied_to"] == "model.embed_tokens.weight"
    assert params["model.layers.1.mlp.up_proj.weight"]["shape"] == [12, 8]
    assert params["model.layers.1.mlp.up_proj.bias"]["shape"] == [12]
    assert params["model.layers.0.input_layernorm.weight"]["shape"] == [8]
    assert all(x["dtype"] == "bf16" for x in params.values())


def test_inconsistent_ownership_keeps_lexical_facts(tmp_path):
    cfg = dict(hidden_size=4, num_hidden_layers=1, vocab_size=9, tie_word_embeddings=True, intermediate_size=12)
    report = run(tmp_path, DECODER.replace("config.vocab_size, bias=False", "16, bias=False"), cfg)
    inv = report["parameter_inventory"]
    assert inv["status"] == "unresolved" and not inv["parameters"]
    assert "shared parameter" in str(inv["review"])
    assert report["layer_candidates"]


def test_direct_parameters_conflicting_trainer_dtypes(tmp_path):
    cfg = {"n": 3, "torch_dtype": "float32"}
    source = "from torch import nn\nclass Net:\n    def __init__(self, cfg): self.fc = nn.Linear(cfg.n, 4)"
    trainer = tmp_path / "trainer.py"
    trainer.write_text("A.from_config(cfg, dtype=torch.float16)\nB.from_config(cfg, dtype=torch.float32)")
    inv = run(tmp_path, source, cfg, "--train-script", trainer)["parameter_inventory"]
    assert inv["parameters"]["fc.bias"]["dtype"] is None and inv["review"]
    inv = run(tmp_path, source, cfg, "--train-script", trainer, "--weight-dtype", "bf16")["parameter_inventory"]
    assert inv["parameters"]["fc.weight"]["dtype"] == "bf16"


def test_split_factory_modules(tmp_path):
    cfg = dict(hidden_size=8, num_layers=2, vocab_size=32, normalization="RMSNorm", disable_bias_linear=True,
               untie_embeddings_and_output_weights=True, position_embedding_type="rope", dtype="bfloat16")
    import_line = "from megatron.core.transformer.spec_utils import build_module\n"
    attn = import_line + """class Attention:
    def __init__(self, config, spec):
        self.linear_proj = build_module(spec.linear_proj, 8, 8)
class SelfAttention:
    def __init__(self, config, spec):
        self.linear_qkv = build_module(spec.linear_qkv, 8, 24)
"""
    mlp = tmp_path / "mlp.py"
    mlp.write_text(import_line + """class MLP:
    def __init__(self, config, spec):
        self.linear_fc1 = build_module(spec.linear_fc1, 8, 32)
        self.linear_fc2 = build_module(spec.linear_fc2, 16, 8)
""")
    assert run(tmp_path, attn, cfg)["parameter_inventory"]["status"] == "unresolved"
    report = run(tmp_path, attn, cfg, "--module-source", mlp)
    assert report["module_sources"][0]["source_sha256"] == hashlib.sha256(mlp.read_bytes()).hexdigest()
    params = report["parameter_inventory"]["parameters"]
    assert params["decoder.layers.1.mlp.linear_fc1.weight"]["shape"] == [32, 8]
    assert params["decoder.layers.0.self_attention.linear_qkv.weight"]["shape"] == [24, 8]


def test_conflicting_base_model_type(tmp_path):
    model, cfg, base = [tmp_path / n for n in ("net.py", "cfg.json", "base.json")]
    model.write_text(DECODER)
    cfg.write_text('{"model_type":"other"}')
    base.write_text('{"model_type":"base"}')
    with pytest.raises(ValueError, match="Conflicting model_type"):
        inspect_modeling_source(model, model_config=cfg, base_model_config=base)


def test_per_parameter_dtype_and_unresolved_expression(tmp_path):
    src = """import torch as t
from torch import nn
class Net:
    def __init__(self, cfg):
        self.scale = nn.Parameter(t.zeros(4, dtype=t.float32))
        self.proj = nn.Linear(4, 6, dtype=t.float16)
        self.other = nn.Linear(6, 2, dtype=compute_dtype(), bias=False)
"""
    inv = run(tmp_path, src, {"dtype": "bfloat16"})["parameter_inventory"]
    params = inv["parameters"]
    assert params["scale"]["dtype"] == "fp32"
    assert params["proj.weight"]["dtype"] == params["proj.bias"]["dtype"] == "fp16"
    assert params["other.weight"]["dtype"] is None
    assert any("other.weight" in message for message in inv["review"])


def test_unresolved_layer_schedule_is_reported(tmp_path):
    cfg = dict(hidden_size=4, num_hidden_layers=2, vocab_size=9, intermediate_size=12,
               layer_types=["linear_attention"])
    inv = run(tmp_path, DECODER, cfg)["parameter_inventory"]
    assert inv["status"] == "unresolved" and "layer_types" in str(inv["review"])
