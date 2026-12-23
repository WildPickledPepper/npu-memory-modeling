import ast
from hashlib import sha256
import json

import pytest

from mempred import ModelGraphSpec, TrainingPlan
from mempred.decoder_source import bind_signature, expert_sites, sparse_sites
from mempred.graph import MemoryGraph
from mempred.ir import OpNode
from mempred.ops import GraphExecContext, TensorState, emit_backward, emit_forward


def test_trainer_settings_only_from_indexed_model_section(tmp_path):
    pytest.importorskip("yaml")
    config = tmp_path / "params.json"
    yaml = tmp_path / "recipe.yaml"
    config.write_text(json.dumps(dict(trainer_yaml_path=yaml.name)))
    yaml.write_text("other:\n  qsa_implementation: unused\nmodel:\n  qsa_implementation: flash_attention_2\n")
    sig = {"architecture": "decoder"}
    facts = dict(files={p.name: sha256(p.read_bytes()).hexdigest() for p in (config, yaml)},
                 request=dict(config=config.name))
    bound = bind_signature(sig, facts, tmp_path)
    assert bound["qsa_implementation"] == "flash_attention_2" and "qsa_implementation" not in sig
    assert set(bound["trainer_settings_digests"]) == set(facts["files"].values())
    from mempred.decoder_source import selection_conflicts
    def check(settings, digests):
        notes = ["decoder_settings=" + json.dumps(settings), *["trainer_settings_sha256=" + d for d in digests]]
        graph = ModelGraphSpec.from_dict(dict(manifest=dict(name="test", parameters=[], notes=notes)))
        return selection_conflicts(graph, facts, tmp_path)
    assert "settings/qsa_implementation" in check({"qsa_implementation": "eager"}, [])
    assert "settings/evidence" in check({"qsa_implementation": "flash_attention_2"}, [])
    assert not check({"qsa_implementation": "flash_attention_2"}, bound["trainer_settings_digests"])
    with pytest.raises(ValueError, match="Signature conflicts"):
        bind_signature(dict(sig, qsa_implementation="eager"), facts, tmp_path)
    yaml.write_text("model:\n  qsa_implementation: eager\n  qsa_implementation: flash_attention_2\n")
    with pytest.raises(ValueError):
        bind_signature(sig, facts, tmp_path)
    facts["files"][yaml.name] = sha256(yaml.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Duplicate keys"):
        bind_signature(sig, facts, tmp_path)


def test_router_and_shared_branch_from_owner():
    text = """
class Gate:
    def forward(self, x):
        return torch.sigmoid(x)
class Unused:
    def forward(self, x):
        return torch.softmax(x)
class Experts:
    def __init__(self):
        self.gate = Gate()
    def forward(self, x):
        shared = self.shared_expert(x)
        return self.experts(x, self.gate(x)) + shared
"""
    assert expert_sites(ast.parse(text))[:2] == ({"shared_expert"}, "sigmoid")
    late = text.replace("        shared = self.shared_expert(x)\n", "").replace("+ shared", "+ self.shared_expert(x)")
    assert expert_sites(ast.parse(late))[:2] == (set(), "sigmoid")


def test_dead_router_and_docstring_are_not_execution_evidence():
    from mempred.source_integrity import active_tree, source_tree
    text = b'''
class Gate:
    def forward(self, x):
        """torch.softmax(x)"""
        if False:
            return torch.softmax(x)
        return torch.sigmoid(x)
        return torch.softmax(x)
class Layer:
    def __init__(self):
        self.gate = Gate()
    def forward(self, x):
        if False:
            self.shared_expert(x)
        return self.experts(x, self.gate(x)) + self.shared_expert(x)
'''
    orig = ast.dump(source_tree(text))
    assert expert_sites(active_tree(text))[:2] == (set(), "sigmoid")
    assert "softmax" not in ast.unparse(active_tree(text))
    assert orig == ast.dump(source_tree(text)) and "softmax" in orig


def test_sparse_branch_and_index_tail_require_source_evidence():
    text = """
class Attention:
    def forward(self, x):
        ids = self.indexer(x)
        if getattr(self.config, 'qsa_implementation', 'eager') == 'flash_attention_2':
            return torch_npu.npu_fusion_attention(x, ids)
class ChoiceIndexer:
    @torch.no_grad()
    def forward(self, x):
        group_size = self.compress_ratio
        return select(x, self.token_budget, group_size=group_size)
def select(x, budget, group_size, include_tail=True):
    offsets = torch.arange(group_size)
    indices = F.pad(x, (0, budget - x.shape[-1]))
    if include_tail:
        indices = torch.cat((indices, offsets[:-1]), dim=-1)
    return torch.searchsorted(x, indices, out_int32=True)
"""
    cfg = dict(indexer_budget=24, indexer_compress_ratio=3, qsa_implementation="flash_attention_2")
    result = sparse_sites(ast.parse(text), cfg)
    assert result["width"] == 26 and result["flash"] and result["dtype"] == "int32"
    assert not sparse_sites(ast.parse(text), dict(cfg, qsa_implementation="eager"))["flash"]
    assert "width" not in sparse_sites(ast.parse(text.replace("include_tail=True", "include_tail=False")), cfg)
    assert "width" not in sparse_sites(ast.parse(text), dict(cfg, qsa_indexer_implementation="triton"))


def test_mask_storage_retained_to_flash_backward_without_index_gradient():
    graph = ModelGraphSpec.from_dict(dict(manifest=dict(name="test", parameters=[])))
    memory = MemoryGraph()
    ctx = GraphExecContext(memory, graph.manifest, TrainingPlan())
    for key, heads in (("q", 4), ("k", 2), ("v", 2)):
        shape = (2, heads, 7, 8)
        ctx.tensors[key] = TensorState(memory.temp(key, ctx.nbytes(shape, "bf16")), shape, "bf16")
    ctx.tensors["ids"] = TensorState(memory.temp("idx", 168), (2, 7, 3), "int32", False)
    mask = emit_forward(ctx, OpNode("build", "index_mask", ("ids",), ("m",)), module="test")
    attn = emit_forward(ctx, OpNode("attn", "flash_attention", ("q", "k", "v", "m"), ("out",)), module="test")
    block = memory.blocks[ctx.tensors["m"].block_id]
    assert block.nbytes == 98 and block.block_id in attn.saved_ids
    ctx.grads["out"] = memory.temp("dy", 896)
    emit_backward(ctx, attn, module="test")
    emit_backward(ctx, mask, module="test")
    assert memory.events[block.last_event].op == "attn.flash.backward"
    assert set(ctx.grads) == {"q", "k", "v"}


def test_registered_collator_fallback_requires_all_guards(tmp_path):
    from mempred.vision_source import fallback_image
    from mempred.graph_review import _blockers
    path = tmp_path / "collator.py"
    path.write_text("""
@collator_register.register("mixed")
class Wrapper:
    def __init__(self):
        self.data_collator = Collator()
class Collator:
    text_only: bool = False
    def __call__(self, batch_imglens, batch_vidlens):
        if (not self.text_only and self.image_token is not None and
                sum(batch_imglens) == 0 and sum(batch_vidlens) == 0):
            batch_images = [Image.new("RGB", (48, 32))]
""")
    files = {path.name: sha256(path.read_bytes()).hexdigest()}
    select = dict(collator_id="mixed")
    doc = dict(data=dict(collate_param=select))
    result = fallback_image(doc, files, tmp_path)
    assert result["height"] == 32 and result["width"] == 48
    assert _blockers(dict(decisions={"conditional/image": dict(status="unresolved")})) == ["conditional/image"]
    select["text_only"] = True
    assert fallback_image(doc, files, tmp_path) is None
    select.update(text_only=False, collator_id="other")
    assert fallback_image(doc, files, tmp_path) is None


def test_patch_grid_owners_and_storage_flow():
    from mempred.decoder_graph import _Decoder
    from mempred.vision_source import add_vision
    from mempred.graph_patch import check_flow
    from mempred.engine import _infer_pp_tensor_specs

    cfg = dict(hidden_size=12, intermediate_size=16, out_hidden_size=8, in_channels=3, depth=2, num_heads=3,
               patch_size=8, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64, hidden_act="gelu")
    dec = _Decoder({}, dict(parameters={}, layout="decoder", assumptions=[], review=[]),
                   dict(weight_dtype="bf16"), dict(B=1, S=10, H=8, NH=2), False)
    out, pixels = add_vision(dec, cfg, dict(grid=[1, 4, 6]), "text", "net.")
    graph = ModelGraphSpec.from_dict(dict(dims=dec.dims, blocks=dec.blocks,
        manifest=dict(name="mixed", parameters=list(dec.weights.values())),
        inputs=[dict(name="input_ids", shape=[1, 10], dtype="int64"),
                dict(name="text", shape=[1, 10, 8], dtype="bf16"), pixels]))
    check_flow(graph)
    shapes = _infer_pp_tensor_specs(graph, TrainingPlan())
    assert pixels["shape"] == [24, 384] and shapes[out][0] == (1, 10, 8)
    assert shapes["visual.merge.merger.linear_fc2"][0] == (6, 8)
    assert len(dec.weights) == 33
    assert dec.weights["net.visual.merger.norm.weight"]["module_group"] == "visual"
    assert dec.weights["net.visual.blocks.1.attn.qkv.weight"]["module_group"] == "visual.blocks.1"
    with pytest.raises(ValueError, match="divisible"):
        add_vision(dec, cfg, dict(grid=[1, 3, 6]), "text", "net.")
