"""Offline model configuration and source binding through the public CLI."""
import hashlib
import json

import pytest

from mempred.ast_graph import graph_from_source
from mempred.cli import main

SOURCE = """from torch import nn
import torch
raise RuntimeError('never import this model')
class Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.h = cfg["dims"].width
        self.proj = nn.Linear(self.h, self.h * 2, bias=cfg.use_bias)
    def forward(self, x):
        if self.cfg.use_relu:
            x = torch.relu(x)
        return self.proj(x)
"""


@pytest.fixture
def inputs(tmp_path):
    source, config = tmp_path / "model.py", tmp_path / "config.json"
    source.write_text(SOURCE)
    config.write_text(json.dumps({"text_config": {"dims": {"width": 8}, "use_relu": True, "use_bias": False}}))
    sig = dict(weight_dtype="bf16", inputs={"x": {"shape": [2, 8], "dtype": "bf16"}}, loss="square_mean_loss")
    return source, config, sig


def inspect(source, config):
    out = source.parent / "inspection.json"
    assert main(["inspect-source", "--model-source", str(source), "--model-config", str(config),
                 "--config-section", "text_config", "--out", str(out)]) == 0
    return json.loads(out.read_bytes())["model_source"]["config_bindings"]


def test_config_to_candidates_graph_search_and_prediction(inputs, tmp_path, capsys):
    src, cfg, sig = inputs
    report = inspect(src, cfg)
    assert not report["review"]
    field = report["fields"]["dims.width"]
    assert field["value"] == 8 and field["sites"][0]["line"] == 8
    assert report["layer_candidates"][0]["weight_shape"] == [16, 8]
    assert report["config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert report["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()

    signature, graph, result = (tmp_path / name for name in ("sig.json", "graph.json", "search.json"))
    signature.write_text(json.dumps(sig))
    args = ["--model-source", str(src), "--model-config", str(cfg), "--config-section", "text_config",
            "--signature", str(signature)]
    assert main(["extract-graph", *args, "--out", str(graph)]) == 0
    raw = json.loads(graph.read_bytes())
    assert [p["shape"] for p in raw["manifest"]["parameters"]] == [[16, 8]]
    assert [n["op"] for n in raw["blocks"][0]["ops"]] == ["relu", "linear"]
    notes = raw["manifest"]["notes"]
    assert "model_config_sha256=" + report["config_sha256"] in notes
    assert "model.py:11 self.cfg.use_relu -> True" in notes
    assert main(["search", *args, "--cards", "1", "--budget", "1", "--out", str(result)]) == 0
    search = json.loads(result.read_bytes())
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(search["base_plan"]))
    pred = tmp_path / "pred"
    assert main(["predict", *args, "--plan", str(plan), "--out", str(pred)]) == 0
    summary = json.loads((pred / "prediction_summary.json").read_bytes())
    assert summary["framework_profile"]["audit"]["graph"]["source_notes"] == notes

    (tmp_path / "other.json").write_text("{}")
    (tmp_path / "trainer.json").write_text('{"model_config_path":"other.json"}')
    for command in (["search", "--cards", "1"], ["predict", "--plan", str(plan)]):
        with pytest.raises(SystemExit, match="2"):
            main([*command, *args, "--config", "trainer.json", "--evidence-root", str(tmp_path),
                  "--out", str(tmp_path / "conflict")])
        assert "conflicts with trainer model_config_path" in capsys.readouterr().err
        assert not (tmp_path / "conflict").exists()


def test_review_is_lexical_and_unverified_defaults_are_not_used(inputs):
    src, cfg, _ = inputs
    src.write_text("""import torch.nn as layers
class Other:
    def __init__(self, config):
        self.h = getattr(config, "missing", 16)
        self.fc = layers.Linear(self.h, 8)
        config.dims.width = 32
        self.m = config.get("missing2", 3)
        self.n = config.dims[key]
        setattr(config, "use_bias", True)
""")
    report = inspect(src, cfg)
    assert report["scope"] == "lexical_only"
    assert report["layer_candidates"][0]["weight_shape"] is None
    assert report["fields"]["dims"]["kind"] == "dict"
    assert [(r["line"], r["reason"]) for r in report["review"]] == [
        (4, "missing_from_json"), (5, "unresolved_layer_shape"), (6, "possible_override"),
        (7, "missing_from_json"), (8, "dynamic_config_access"), (9, "possible_override")]


@pytest.mark.parametrize("change", ["cfg.update(use_bias=True)", 'setattr(cfg, "use_bias", True)'])
def test_config_mutations_invalidate_declaration_shapes(inputs, change):
    src, cfg, _ = inputs
    src.write_text(SOURCE.replace("self.h =", change + "\n        self.h ="))
    report = inspect(src, cfg)
    assert report["layer_candidates"][0]["weight_shape"] is None
    assert any(r["reason"] == "possible_override" and r["line"] == 8 for r in report["review"])


def test_ambiguous_or_incomplete_sources_require_review(inputs):
    src, cfg, sig = inputs

    def build(**kwargs):
        return graph_from_source(src, {**sig, **kwargs}, model_config=cfg, config_section="text_config")

    with pytest.raises(ValueError, match="conflicts"):
        build(config={"width": 9})
    src.write_text(SOURCE + SOURCE.replace("class Net", "class Second"))
    with pytest.raises(ValueError, match="class_name"):
        build()
    assert build(class_name="Net").manifest.summary()["device_parameter_elements"] == 128
    src.write_text(SOURCE.replace("self.cfg.use_relu", "self.cfg.unresolved"))
    with pytest.raises(ValueError, match="model.py:11: needs review"):
        build()
    src.write_text(SOURCE.replace("self.h = ", "cfg.use_bias = "))
    with pytest.raises(ValueError, match="model.py:8: needs review"):
        build()
    cfg.write_text('{"text_config":{"width":8,"width":9}}')
    with pytest.raises(ValueError, match="Duplicate model config key"):
        build()
    cfg.write_text("{}")
    with pytest.raises(ValueError, match="Missing model config section"):
        build()


def test_cli_rejects_unused_config_and_input_overwrite(inputs):
    src, cfg, _ = inputs
    original = cfg.read_bytes()
    for args in (["inspect-source", "--model-source", str(src), "--config-section", "text_config"],
                 ["inspect-source", "--model-source", str(src), "--model-config", str(cfg), "--out", str(cfg)],
                 ["search", "--model-graph", "graph.json", "--cards", "1", "--out", "report.json",
                  "--model-config", str(cfg)]):
        with pytest.raises(SystemExit, match="2"):
            main(args)
    assert original == cfg.read_bytes()


def test_configuration_source_default_alias_and_graph(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"model_type":"demo","hidden_size":8,"heads":2,"old_count":3}')
    (tmp_path / "configuration_demo.py").write_text("""raise RuntimeError('never execute')
class DemoConfig:
    model_type = 'demo'
    attribute_map = {'experts':'old_count'}
    head_dim: int = None
    bias: bool = False
    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.heads
""")
    src = tmp_path / "model.py"
    src.write_text("""from configuration_demo import DemoConfig
from torch import nn
class Net(nn.Module):
    def __init__(self, config: DemoConfig):
        self.width: int = config.head_dim * config.experts
        self.p = nn.Linear(config.hidden_size, self.width, bias=config.bias)
    def forward(self, x):
        return self.p(x)
""")
    sig = dict(weight_dtype="bf16", inputs={"x": {"shape": [1, 8], "dtype": "bf16"}})
    graph = graph_from_source(src, sig, model_config=cfg)
    assert graph.manifest.summary()["device_parameter_elements"] == 96
    assert any(n.startswith("configuration_source_sha256=") for n in graph.manifest.notes)
    cfg.write_text('{"model_type":"demo","hidden_size":8,"heads":2,"experts":1,"old_count":3}')
    with pytest.raises(ValueError, match="Conflicting config alias"):
        graph_from_source(src, sig, model_config=cfg)


def test_local_constructor_bindings_and_independent_parameter_shapes(inputs):
    src, cfg, _ = inputs
    src.write_text("""import torch
from torch import nn
class Layer(nn.Module):
    def __init__(self, cfg, width=None):
        self.h = cfg.dims.width if width is None else width
        self.fc = nn.Linear(self.h, 8, bias=cfg.missing_bias)
        self.w = nn.Parameter(torch.empty((4, 2 * self.h, 8)))
class Decoder(nn.Module):
    def __init__(self, cfg):
        dim = cfg.dims.width // 2
        self.shared = Layer(cfg, width=dim)
        self.dense = Layer(cfg)
""")
    report = inspect(src, cfg)
    fc, = report["layer_candidates"]
    assert fc["weight_shape"] is None and fc["status"] == "multiple_shapes"
    assert [(r["caller_line"], r["weight_shape"]) for r in fc["variants"]] == [(11, [8, 4]), (12, [8, 8])]
    assert fc["bias_unknown"] and any(r["reason"] == "unresolved_bias" for r in report["review"])
    assert [r["weight_shape"] for r in report["parameter_candidates"][0]["variants"]] == [
        [4, 8, 8], [4, 16, 8]]


def test_vision_exclusion_and_conditional_scopes(inputs):
    src, cfg, _ = inputs
    cfg.write_text('{"text_config":{"width":12,"rank":null,"layers":[]}}')
    src.write_text("""from torch import nn
class Helper:
    def __init__(self, config):
        self.fc = nn.Linear(2, config.width)
class Other:
    def __init__(self, config: VisionConfig):
        self.helper = Helper(config)
        self.fc = nn.Linear(config.width, 3)
class Extra:
    def __init__(self, config):
        self.embed = nn.Embedding(4, config.width)
class Decoder:
    def __init__(self, config):
        self.q = nn.Linear(config.width, 4) if config.rank is None else None
        self.extra = Extra(config) if layer in config.layers else None
        if config.dynamic:
            self.a = nn.Linear(config.width, 4)
            width = 5
        else:
            self.b = nn.Linear(4, 4)
            width = 8
        self.out = nn.Linear(width, 3)
""")
    rows = inspect(src, cfg)["layer_candidates"]
    assert [r["status"] for r in rows] == ["different_config", "different_config", "inactive",
                                           "candidate", "conditional", "conditional", "candidate"]
    assert [r["weight_shape"] for r in rows] == [None, None, None, [4, 12], [4, 12], [4, 4], None]
    assert rows[2]["guards"][0]["test"] == "layer in config.layers"


def test_trainer_must_explicitly_select_config_class(tmp_path):
    from mempred.source_inspect import inspect_modeling_source
    src, cfg, trainer = (tmp_path / k for k in ("model.py", "config.json", "train.py"))
    cfg.write_text('{"model_type":"other","input_dim":8}')
    (tmp_path / "configuration_net.py").write_text("""class NetConfig:
    model_type = 'net'
    def __init__(self, input_dim=4):
        self.output_dim = input_dim * 2
""")
    src.write_text("""from configuration_net import NetConfig
import torch.nn as nn
class Net:
    def __init__(self, config):
        self.fc = nn.Linear(config.input_dim, config.output_dim)
""")
    trainer.write_text("""if config.get("model_type") == "other":
    from library import NetConfig
    cfg = NetConfig(**{k:v for k,v in config.items() if k != 'model_type'})
""")
    report = inspect_modeling_source(src, model_config=cfg).config_bindings
    assert report["layer_candidates"][0]["weight_shape"] is None
    report = inspect_modeling_source(src, model_config=cfg, trainer=trainer).config_bindings
    assert report["layer_candidates"][0]["weight_shape"] == (16, 8)
    assert report["configuration_source"]["trainer_selection"]["line"] == 3


def test_factory_candidates_are_logical_and_audited(inputs):
    src, cfg, _ = inputs
    cfg.write_text('{"text_config":{"hidden_size":12,"ffn_hidden_size":16,"swiglu":true}}')
    src.write_text("""from megatron.core.transformer.spec_utils import build_module
class MLP:
    def __init__(self, config, spec):
        self.config = config
        width = config.ffn_hidden_size
        if self.config.gated_linear_unit:
            width *= 2
        self.fc = build_module(spec.linear_fc1, config.hidden_size, width, config=config)
        self.other = build_module(spec.norm, config.hidden_size, width)
""")
    b = inspect(src, cfg)
    assert not b["layer_candidates"]
    assert [r["weight_shape"] for r in b["factory_candidates"]] == [[32, 12], None]
    assert {"verify_factory_dispatch_and_partition", "assumed_factory_config"} <= {r["reason"] for r in b["review"]}


def test_unbound_submodule_and_unknown_factory_are_not_inferred(inputs):
    src, cfg, _ = inputs
    src.write_text("""from torch import nn
from other import build_module
class Child:
    def __init__(self, config):
        self.p = nn.Linear(2, config.dims.width)
class Parent:
    def __init__(self, config):
        self.child = Child(make_other_config())
        self.norm = build_module(spec.linear, 8, 12)
""")
    report = inspect(src, cfg)
    assert report["layer_candidates"][0]["weight_shape"] is None
    assert report["layer_candidates"][0]["status"] == "unbound_config"
    assert report["factory_candidates"][0]["weight_shape"] is None


def test_external_configuration_source_and_audited_getattr_fallback(tmp_path):
    source, cfg = tmp_path / "net.py", tmp_path / "config.json"
    external = tmp_path / "library" / "configuration_demo.py"
    external.parent.mkdir()
    external.write_text("class DemoConfig:\n    model_type = 'demo'\n")
    cfg.write_text('{"model_type":"demo","width":12,"n":3}')
    source.write_text("""from library.configuration_demo import DemoConfig
import torch.nn as nn
class Net(nn.Module):
    def __init__(self, config: DemoConfig):
        self.head = getattr(config, "head", config.width // config.n)
        self.fc = nn.Linear(config.width, self.head, bias=False)
    def forward(self, x):
        return self.fc(x)
""")
    sig = dict(weight_dtype="bf16", inputs={"x": {"shape": [1, 12], "dtype": "bf16"}})
    graph = graph_from_source(source, sig, model_config=cfg, config_source=external)
    assert graph.manifest.summary()["device_parameter_elements"] == 48
    assert any("assumed getattr" in note for note in graph.manifest.notes)
    cfg.write_text('{"model_type":"another","width":12,"n":3}')
    with pytest.raises(ValueError, match="matching --config-source"):
        graph_from_source(source, sig, model_config=cfg, config_source=external)
