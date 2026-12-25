"""Lower source-identified text decoder blocks to the symbolic training IR.

No imports of target code. A parameter inventory is necessary but insufficient:
check the forward sites, the active layout and the resulting data flow separately.
"""
from __future__ import annotations

import ast
import hashlib
import json

from .ir import ModelGraphSpec
from .model_config import config_subtree, overlay_config, read_model_config
from .schema import normalize_dtype
from .source_inspect import inspect_modeling_source
from .source_integrity import active_tree, read_complete, source_tree
from .decoder_source import IMPLEMENTATIONS, eager_scale_site, expert_sites, rotary_width, sparse_sites


def _positive(n, key):
    if type(n) is not int or n <= 0:
        raise ValueError(f"Expected a positive integer for {key}")
    return n


def _methods(path):
    for cls in active_tree(read_complete(path)).body:
        if isinstance(cls, ast.ClassDef) and "Vision" not in cls.name:
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "forward":
                    yield cls.name, fn


def _calls(fn):
    return sorted((n for n in ast.walk(fn) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                   and n.func.value.id == "self"), key=lambda n: (n.lineno, n.col_offset))


def _vocab_layout(path, sig):
    """Recognize the factory head and its default gather policy in the same constructor."""
    constructors = [f for c in active_tree(read_complete(path)).body if isinstance(c, ast.ClassDef)
                    for f in c.body if getattr(f, "name", "") == "__init__"
                    and any(isinstance(n, ast.Attribute) and ast.unparse(n) == "self.output_layer"
                            for n in ast.walk(f))]
    if len(constructors) != 1:
        raise ValueError("Review ambiguous output layer ownership")
    init = constructors[0]
    defaults = {a.arg: v for a, v in zip(reversed(init.args.args), reversed(init.args.defaults))}
    calls = {}
    for stmt in ast.walk(init):
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and len(stmt.targets) == 1:
            calls.setdefault(ast.unparse(stmt.targets[0]), []).append(stmt.value)
    if any(len(calls.get(k, ())) != 1 for k in ("self.embedding", "self.output_layer")):
        raise ValueError("Review ambiguous vocabulary placement")
    embed, = calls["self.embedding"]
    head, = calls["self.output_layer"]
    gather = next((ast.unparse(k.value) for k in head.keywords if k.arg == "gather_output"), None)
    if (ast.unparse(embed.func).split(".")[-1] not in ("LanguageModelEmbedding", "VocabParallelEmbedding")
            or ast.unparse(head.func).split(".")[-1] != "ColumnParallelLinear"
            or gather != "not self.parallel_output"):
        raise ValueError("Review factory embedding, output projection and gather policy")
    default = defaults.get("parallel_output")
    parallel = sig.get("parallel_output", default.value if isinstance(default, ast.Constant) else None)
    if type(parallel) is not bool:
        raise ValueError("Resolve parallel_output from the active constructor")
    return parallel, f"{path.name}:{embed.lineno},{head.lineno} vocab TP, parallel_output={parallel}"


def _sites(path, modules, factory, params, signature):
    methods = list(_methods(path))
    sites = []

    def select(suffix, required, candidates=methods):
        hits = [(name, f) for name, f in candidates if name.endswith(suffix)
                and required <= {n.func.attr for n in _calls(f)}]
        if len(hits) != 1:
            raise ValueError(f"{path.name}: verify unique {suffix}.forward calling {sorted(required)}")
        name, fn = hits[0]
        sites.append(f"{name}.forward:{fn.lineno}-{fn.end_lineno}")
        return name, fn

    if factory:
        name, _ = select("GPTModel", {"decoder", "output_layer"})
        parts = [item for p in modules for item in _methods(p)]
        select("MLP", {"linear_fc1", "linear_fc2"}, [(k, f) for k, f in parts if k == "MLP"])
        select("Attention", {"linear_proj"}, parts)
    else:
        name, layer = select("DecoderLayer", {"mlp", "self_attn"})
        _, backbone = select("Model", {"embed_tokens"})
        loops = []
        for n in ast.walk(backbone):
            if not isinstance(n, ast.For):
                continue
            iterator = n.iter
            if isinstance(iterator, ast.Call) and ast.unparse(iterator.func) == "enumerate":
                iterator = iterator.args[0]
            if not any(isinstance(a, ast.Attribute) and ast.unparse(a) == "self.layers"
                       for a in ast.walk(iterator)):
                continue
            variables = {a.id for a in ast.walk(n.target) if isinstance(a, ast.Name)}
            if any(isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id in variables
                   for a in ast.walk(n)):
                loops.append((n, iterator))
        if len(loops) != 1:
            raise ValueError(f"{path.name}:{backbone.lineno}: verify decoder layer iteration")
        loop, iterator = loops[0]
        if (any(isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(loop))
                or isinstance(iterator, ast.Subscript) and ast.unparse(iterator.slice) not in (
                    ":self.config.num_hidden_layers", ":self.num_hidden_layers")):
            raise ValueError(f"{path.name}:{loop.lineno}: verify partial decoder execution")
        allowed = {"input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm",
                   "post_mlp_layernorm", "linear_attn", "self_attn", "mlp", "ple", "_inject",
                   "attn_hyper_connection", "mlp_hyper_connection", "attn_hc", "ffn_hc"}
        calls = _calls(layer)
        order = [n.func.attr for n in calls]
        for n in calls:
            if n.func.attr not in allowed:
                raise ValueError(f"{path.name}:{n.lineno}: unsupported decoder call {ast.unparse(n.func)}")
        if (order.count("mlp") != 1 or order.count("self_attn") != 1
                or order.index("self_attn") > order.index("mlp")):
            raise ValueError(f"{path.name}:{layer.lineno}: verify decoder execution order")
        if "input_layernorm" in order and "attn_hc" not in order and not (
                "post_attention_layernorm" in order and order.index("input_layernorm")
                < order.index("self_attn") < order.index("post_attention_layernorm") < order.index("mlp")):
            raise ValueError(f"{path.name}:{layer.lineno}: unsupported normalization order")
        if not {"attn_hyper_connection", "attn_hc"}.intersection(order):
            for stmt in layer.body:
                for n in ast.walk(stmt):
                    if (isinstance(n, ast.Call) and n not in calls
                            and ast.unparse(n.func) not in {"isinstance", "is_flash_attention_requested"}):
                        raise ValueError(f"{path.name}:{n.lineno}: unsupported decoder call {ast.unparse(n.func)}")
                    if isinstance(n, (ast.For, ast.While, ast.Try, ast.With)):
                        raise ValueError(f"{path.name}:{n.lineno}: unsupported decoder control flow")
            adds = [n for n in ast.walk(layer) if isinstance(n, (ast.BinOp, ast.AugAssign))
                    and isinstance(n.op, ast.Add)]
            if len(adds) != 2:
                raise ValueError(f"{path.name}:{layer.lineno}: expected two residual additions")
        if any(".linear_attn." in p for p in params):
            if "linear_attn" not in order:
                raise ValueError("Missing linear attention call")
            select("GatedDeltaNet", {"in_proj_qkv", "out_proj"})
        if any(".self_attn." in p for p in params):
            required = {"o_b_proj", "kv_proj"} if any(".o_b_proj." in p for p in params) else {"o_proj"}
            required.update(k for k in ("q_proj", "k_proj", "v_proj", "kv_a_proj_with_mqa", "q_b_proj")
                            if any(f".self_attn.{k}.weight" in p for p in params))
            _, attn = select("Attention", required)
            for n in _calls(attn):
                if n.func.attr not in required | {"q_norm", "k_norm", "q_proj", "q_b_proj", "q_a_proj", "q_a_layernorm",
                        "kv_a_layernorm", "kv_b_proj", "expand_kv", "indexer", "compressor", "o_a_proj",
                        "q_a_norm", "q_b_norm", "kv_norm"}:
                    raise ValueError(f"{path.name}:{n.lineno}: unsupported attention call {ast.unparse(n.func)}")
        if any(p.endswith(".down_proj.weight") for p in params):
            required = {"down_proj", "gate_up_proj"} if any(p.endswith(".gate_up_proj.weight")
                       for p in params) else {"down_proj", "up_proj", "gate_proj"}
            _, mlp = select("MLP", required)
            if not any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) for n in ast.walk(mlp)):
                raise ValueError(f"{path.name}:{mlp.lineno}: unsupported MLP activation")
            for n in _calls(mlp):
                if n.func.attr not in required | {"act_fn", "activation_fn"}:
                    raise ValueError(f"{path.name}:{n.lineno}: unsupported MLP call {ast.unparse(n.func)}")
        if not any(n.func.attr == "lm_head" for _, f in methods for n in _calls(f)) and not any(
                x["origin"] == "trainer" for x in params.values()):
            raise ValueError("No source for output projection")
    entry = signature.get("class_name")
    if entry and not any(k == entry and any(n.func.attr in ("lm_head", "embed_tokens", "decoder")
                                         for n in _calls(f)) for k, f in methods):
        raise ValueError(f"Unsupported decoder entry {entry}")
    indexers = [f for k, f in methods if k.endswith("Indexer")]
    frozen = bool(indexers) and all(any(ast.unparse(d) == "torch.no_grad()" for d in f.decorator_list)
                                    for f in indexers)
    if not frozen and any(".indexer." in p for p in params):
        raise ValueError("Verify gradient flow through trainable indexer")
    return entry or name, sites, frozen


def _buffer_names(path):
    names = set()
    for cls in active_tree(read_complete(path)).body:
        if not isinstance(cls, ast.ClassDef) or "Vision" in cls.name:
            continue
        for n in ast.walk(cls):
            if (isinstance(n, ast.Call) and ast.unparse(n.func) == "self.register_buffer" and n.args
                    and isinstance(n.args[0], ast.Constant)):
                names.add(n.args[0].value)
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and ast.unparse(n.value.func).endswith(".Buffer")):
                names.update(t.attr for t in n.targets if isinstance(t, ast.Attribute))
    return names


def _eager_mixer(path, cfg):
    """Require both the selected implementation and its grouped eager body."""
    if (cfg.get("qhc_implementation", "eager") != "eager"
            or cfg.get("rmsnorm_implementation", "eager") != "eager"
            or cfg.get("qhc_residual_injection", "eager") != "eager"):
        return False
    from .source_storage import _implementation
    tree = active_tree(read_complete(path))
    if not {"mix", "upcast"} <= _implementation(tree)[0]:
        return False
    for _, fn in _methods(path):
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        names = {ast.unparse(n.func) for n in calls}
        if ({"self.hc_norm", "self.input_mix_weight_up", "self.input_mix_weight_down",
             "self.block_inject_weight", "F.silu", "torch.sigmoid"} <= names
                and any(isinstance(n.func, ast.Attribute) and n.func.attr == "mean" and
                        any(k.arg == "dim" and ast.unparse(k.value) == "-2" for k in n.keywords)
                        for n in calls)):
            if "qhc_implementation" not in cfg and any(isinstance(n, ast.Attribute)
                    and n.attr == "qhc_implementation" for n in ast.walk(fn)):
                return False
            for cls in tree.body:
                if not isinstance(cls, ast.ClassDef) or not cls.name.endswith("DecoderLayer"):
                    continue
                for method in cls.body:
                    if not isinstance(method, ast.FunctionDef) or method.name not in ("forward", "_inject"):
                        continue
                    for v in ast.walk(method):
                        if (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult)
                                and all(isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute)
                                        and t.func.attr == "unsqueeze" and len(t.args) == 1
                                        and ast.unparse(t.args[0]) == axis
                                        for t, axis in ((v.left, "-2"), (v.right, "-1")))):
                            return True
    return False


class _Decoder:
    def __init__(self, cfg, inventory, sig, dims, frozen):
        self.cfg, self.sig, self.dims = cfg, sig, dims
        self.h, self.n = dims["H"], dims["NH"]
        self.params = inventory["parameters"]
        self.factory = inventory["layout"] == "decoder_factories"
        self.parallel_output = False
        self.eager_mixer = False
        self.shared_before, self.router_method, self.sparse = set(), None, {}
        self.scale_site = None
        self.delta_contract = None
        self.ngram = False
        self.grouped = dict(sliding=set(), hash=set(), mix=False)
        self.image = self.vision_cfg = None
        self.frozen = frozen
        self.blocks, self.weights, self.buffers = [], {}, []
        self.unknown = list(inventory["assumptions"]) + list(inventory["review"])
        self.unknown.append("Text-only training, no KV cache. Verify rotary/mask internals, kernel workspaces, "
                            "wrapper boundaries and any runtime patches.")
        self.used = set()

    def block(self, group, x, checkpoint=False):
        self.group = group
        self.ops = []
        self.blocks.append(dict(name=group, wrap_unit=group, checkpoint=checkpoint,
                                inputs=[x], outputs=[], ops=self.ops))

    def emit(self, key, op, *inputs, params=(), **attrs):
        name = self.group + "." + key
        for p in params:
            row = self.params[p]
            tied = row["tied_to"]
            group = self.weights[tied]["module_group"] if tied else self.group
            expert = ".experts." in p
            axis = None
            if op in ("linear", "grouped_matmul"):
                if key.endswith(("down_proj", "linear_fc2", "o_proj", "linear_proj")):
                    axis = None if p.endswith(".bias") else "row"
                elif key.endswith(("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "linear_fc1",
                                   "linear_qkv", "gate_up_proj")):
                    axis = "col"
            if self.factory and p in ("embedding.word_embeddings.weight", "output_layer.weight"):
                axis = "col"
            if self.sig.get("tp_scope") == "mlp" and ".mlp." not in p:
                axis = None
            role = "norm" if "norm" in p else "bias" if p.endswith(".bias") else "weight"
            if self.group == "lm_head" or (self.group == "embed_tokens" and any(
                    v["tied_to"] == p for v in self.params.values())):
                role = "head"
            host = self.sig.get("host_ngram", False) and p.endswith(".ngram_embedding.weight")
            self.weights[p] = dict(name=p, module_group=group, dtype=row["dtype"], shape=row["shape"],
                                   tied_to=tied, tp_axis=axis, is_expert=expert, role=role,
                                   host_only=host,
                                   trainable=not (self.frozen and ".indexer." in p))
        self.used.update(params)
        self.ops.append(dict(id=name, op=op, inputs=list(inputs), outputs=[name], params=list(params), attrs=attrs))
        self.blocks[-1]["outputs"] = [name]
        return name

    def custom(self, key, inputs, shape, params=(), *, save=True, dtype="compute", grad=True):
        out = dict(name=self.group + "." + key, shape=shape, dtype=dtype, requires_grad=grad)
        local = {"cp_token_axis": int(key == "weighted_sum")} if key in ("route", "weighted_sum") else {}
        return self.emit(key, "custom_op", *inputs, params=params, outputs=[out],
                         save_inputs=list(inputs) if save else [], **local)

    def linear(self, prefix, slot, x, label=None):
        base = prefix + slot
        names = [base + ".weight"]
        if base + ".bias" in self.params:
            names.append(base + ".bias")
        return self.emit(label or slot, "linear", x, params=names)

    def norm(self, base, x):
        return self.emit(base.split(".")[-1], "rmsnorm", x, params=[base + ".weight"], upcast_dtype="fp32")

    def split(self, name, x, start, end):
        return self.emit(name, "slice", x, dim=-1, start=start, end=end, scatter_backward=True)

    def width(self, base):
        return self.params[base + ".weight"]["shape"][0]

    def heads(self, tag, x, count, width, norm=None):
        if norm and self.width(norm) != width:
            if self.width(norm) != count * width:
                raise ValueError(f"Check normalization width at {norm}")
            x, norm = self.norm(norm, x), None
        x = self.emit(tag + "_view", "view", x, shape=["B", "S", count, width])
        if norm:
            x = self.norm(norm, x)
        return self.emit(tag + "_heads", "transpose", x, dim0=1, dim1=2)

    def attention(self, prefix, x):
        n, kv = self.n, self.dims["KV_H"]
        gate = None
        query_residual = None
        p = prefix + ("self_attention." if self.factory else "self_attn.")
        if prefix + "linear_attn.in_proj_qkv.weight" in self.params:
            p = prefix + "linear_attn."
            inputs = [self.linear(p, "in_proj_" + k, x) for k in ("qkv", "z", "b", "a")]
            if self.delta_contract:
                from .delta_scan import lower
                y = lower(self, p, inputs, self.delta_contract)
                return self.linear(p, "out_proj", y)
            rest = [k for k in self.params if k.startswith(p) and k not in self.used and ".out_proj." not in k]
            self.unknown.append("Gated delta rule groups convolution, recurrent state and gated norm. "
                                "Chunk intermediates and backward scratch are unresolved.")
            y = self.custom("gated_delta", inputs, ["B", "S", self.width(p + "in_proj_z")], rest)
            return self.linear(p, "out_proj", y)
        if p + "sinks" in self.params:
            if self.layer_index in self.grouped["sliding"] and self.sig.get("attention", "eager") == "eager":
                from .grouped_decoder import attention
                return attention(self, p, x)
            self.unknown.append("Grouped low-rank attention with sinks is aggregate. Verify sparse attention storage.")
            return self.custom("grouped_attention", [x], ["B", "S", self.h],
                               [k for k in self.params if k.startswith(p)])
        if self.factory:
            packed = self.linear(p, "linear_qkv", x)
            d, rem = divmod(self.width(p + "linear_qkv"), n + 2 * kv)
            if rem:
                raise ValueError("Inconsistent packed QKV width")
            q, k, v = [self.heads(tag, self.split(tag, packed, a*d, b*d), b-a, d)
                       for tag, a, b in (("q", 0, n), ("k", n, n+kv), ("v", n+kv, n+2*kv))]
            vd = d
            self.unknown.append("Factory QKV splits are storage views. Verify grouped ordering and packing copies.")
        elif p + "kv_a_proj_with_mqa.weight" in self.params:
            if p + "q_a_proj.weight" in self.params:
                query = self.norm(p + "q_a_layernorm", self.linear(p, "q_a_proj", x))
                query_residual = query
                query = self.linear(p, "q_b_proj", query)
                dq = self.width(p + "q_b_proj")
            else:
                query, dq = self.linear(p, "q_proj", x), self.width(p + "q_proj")
            a = self.linear(p, "kv_a_proj_with_mqa", x)
            rank = self.width(p + "kv_a_layernorm")
            low = self.norm(p + "kv_a_layernorm", self.split("kv_low", a, 0, rank))
            high = self.linear(p, "kv_b_proj", low)
            kd = self.width(p + "kv_a_proj_with_mqa") - rank
            vd = self.params[p + "o_proj.weight"]["shape"][1] // n
            if dq % n or self.width(p + "kv_b_proj") != dq + (vd - kd) * n:
                raise ValueError("Inconsistent latent attention expansion")
            q = self.heads("q", query, n, dq // n)
            plain = dq // n - kd
            if min(plain, kd, vd) <= 0:
                raise ValueError("Check low-rank key/value head dimensions")
            packed = self.heads("kv", high, n, plain + vd)
            base_key = self.split("key_plain", packed, 0, plain)
            v = self.split("value", packed, plain, plain + vd)
            rope = self.heads("rope", self.split("key_rope", a, rank, rank + kd), 1, kd)
            rope = self.emit("k_rotary", "scalar_pointwise", rope, workspace_path="rotary")
            rope = self.emit("key_broadcast", "expand", rope, shape=["B", n, "S", kd])
            k = self.emit("key_expand", "cat", base_key, rope, dim=-1)
            kv = n
            self.unknown.append("Latent attention uses packed views and a materialized expanded key.")
        else:
            d = self.width(p + "k_proj") // kv
            vd = self.width(p + "v_proj") // kv
            qwidth = self.width(p + "q_proj")
            if (d * kv != self.width(p + "k_proj") or vd * kv != self.width(p + "v_proj")
                    or qwidth not in (n*d, 2*n*d) or self.cfg.get("head_dim") not in (None, d)):
                raise ValueError(f"Inconsistent attention dimensions at {p}")
            parts = []
            for tag, count, width in (("q", n, d), ("k", kv, d), ("v", kv, vd)):
                y = self.linear(p, tag + "_proj", x)
                if tag == "q" and qwidth == 2*n*d:
                    gate = self.split("output_gate", y, n*d, qwidth)
                    y = self.split("query", y, 0, n*d)
                norm = p + tag + "_norm"
                parts.append(self.heads(tag, y, count, width, norm if norm + ".weight" in self.params else None))
            q, k, v = parts
        indexer = [k for k in self.params if k.startswith(p + "indexer.")]
        latent = p + "kv_a_proj_with_mqa.weight" in self.params and not self.factory
        rotation = dict(workspace_path="rotary", rotary_dim=kd if latent else rotary_width(self.cfg, d))
        q = self.emit("q_rotary", "scalar_pointwise", q, **rotation)
        if not latent:
            k = self.emit("k_rotary", "scalar_pointwise", k, **rotation)
        mask = []
        flash = self.sig.get("attention", "eager") == "flash"
        if indexer:
            flash = self.sparse.get("flash", flash)
            top = self.sparse.get("width")
            if top is None:
                top = min(self.dims["S"], self.cfg.get("index_topk", self.dims["S"]))
            args = [x]
            if query_residual and any(k.endswith(".wq_b.weight") for k in indexer):
                args.append(query_residual)
            from .index_score import lower
            idx = lower(self, p, args, indexer, top)
            if idx is None:
                idx = self.custom("indexer", args, ["B", "S", top], indexer, save=False,
                                  dtype=self.sparse.get("dtype", "int64"), grad=False)
            mask = [self.emit("index_mask", "index_mask", idx)]
            self.unknown.append("Assume token indices, no KV cache and one dense bool mask shared across heads. "
                                "Verify indexer score temporaries, block masks and sparse dispatch.")
        if flash:
            if indexer and self.sparse.get("flash"):
                q, k, v = [self.emit(t + "_contiguous", "contiguous", value)
                           for t, value in zip("qkv", (q, k, v))]
                mask = [self.emit("blocked", "scalar_pointwise", *mask, workspace_path="blocked")]
            y = self.emit("flash", "flash_attention", q, k, v, *mask, num_heads=n)
        else:
            if n != kv:
                k, v = [self.emit(t + "_repeat", "repeat_kv", a, num_heads=n, num_kv_heads=kv)
                        for t, a in (("k", k), ("v", v))]
            score = self.emit("scores", "matmul", q, k, transpose_b=True)
            if self.scale_site:
                score = self.emit("scaled_scores", "scalar_pointwise", score, attention_scale=True)
            if mask:
                score = self.emit("masked_scores", "scalar_pointwise", score, *mask, identity_grad=True,
                                  workspace_path="masked_scores")
            probs = self.emit("probabilities", "softmax", score, upcast_dtype=None if self.factory else "fp32")
            if not self.factory:
                probs = self.emit("probs_cast", "cast", probs, dtype="compute")
            if self.cfg.get("attention_dropout"):
                probs = self.emit("dropout", "dropout", probs, p=self.cfg["attention_dropout"])
            y = self.emit("context", "matmul", probs, v)
        y = self.emit("merge_heads", "transpose", y, dim0=1, dim1=2)
        y = self.emit("context_copy", "contiguous", y)
        y = self.emit("context_view", "view", y, shape=["B", "S", n * vd])
        if gate:
            y = self.emit("gated_context", "mul", y, self.emit("sigmoid", "sigmoid", gate))
        return self.linear(p, "linear_proj" if self.factory else "o_proj", y)

    def dense(self, p, x):
        if p + "gate_proj.weight" in self.params:
            gate, up = (self.linear(p, t + "_proj", x) for t in ("gate", "up"))
        else:
            slot = "linear_fc1" if self.factory else "gate_up_proj"
            y = self.linear(p, slot, x)
            gate, up = self.halves(y, self.width(p + slot), "dense")
        y = self.emit("swiglu", "silu_mul", gate, up)
        return self.linear(p, "linear_fc2" if self.factory else "down_proj", y)

    def halves(self, y, width, key):
        if width % 2:
            raise ValueError("Invalid SwiGLU projection width")
        return (self.split(key + "_gate", y, 0, width//2), self.split(key + "_up", y, width//2, width))

    def mlp(self, prefix, x):
        p = prefix + "mlp."
        first, last = (("linear_fc1.weight", "linear_fc2.weight") if self.factory
                       else ("gate_up_proj", "down_proj"))
        w1, w2 = p + "experts." + first, p + "experts." + last
        if w1 not in self.params:
            return self.dense(p, x)
        top = _positive(self.cfg.get("num_experts_per_tok", self.cfg.get("moe_router_topk")), "router top-k")
        e, width, h = self.params[w1]["shape"]
        router = "router" if self.factory else "gate"
        if (top > e or h != self.h or e != self.width(p + router)
                or self.params[w2]["shape"] != [e, h, width//2]):
            raise ValueError(f"Inconsistent expert dimensions at {p}")
        shared_slots = [slot for slot in ("shared_expert", "shared_experts")
                        if p + slot + ".down_proj.weight" in self.params]
        early = {slot: self.dense(p + slot + ".", x) for slot in shared_slots if slot in self.shared_before}
        scores = self.linear(p, router, x)
        # Represent the selected rows, routing weights and index storage independently.
        # A grouped permutation and a per-expert loop need separate runtime review.
        method = self.router_method or self.cfg.get("scoring_func")
        if method is None:
            self.unknown.append("Router scoring function unavailable. Assume softmax before top-k.")
            method = "softmax"
        table = self.layer_index in self.grouped["hash"] and method == "sqrtsoftplus"
        if table:
            self.blocks[-1]["inputs"].append("input_ids")
            indices = self.emit("route_indices", "lookup_ids", "input_ids", top=top)
            self.ops[-1]["buffers"] = [p + "gate.tid2eid"]
            scores = self.emit("router_scores", "sqrt_softplus", scores)
            weights = self.emit("selected_weights", "gather_last", scores, indices)
            weights = self.emit("normalized_weights", "divide_sum", weights, dim=-1)
            weights = self.emit("route_weights", "scalar_pointwise", weights, workspace_path="scale")
            rows = self.emit("route", "gather_rows", x, indices)
            self.unknown.append("Hash routing uses the token-to-expert table. Verify scoring precision and scale.")
        elif method in ("sigmoid", "softmax"):
            fp = self.emit("router_fp32", "cast", scores, dtype="fp32")
            probs = self.emit("router_probs", method, fp)
            weights = self.emit("route_weights", "topk", probs, k=top)
            indices = self.group + ".route_indices"
            self.ops[-1]["outputs"].append(indices)
            rows = self.emit("route", "gather_rows", x, indices)
            self.unknown.append("Verify router activation, normalization, selection order, index dtype "
                                "and whether a fused permutation reuses the weighted output.")
        else:
            rows = self.custom("route", [x, scores], [f"B*S*{top}", h])
        rows = self.emit("dispatch", "ep_all_to_all", rows, direction="dispatch")
        y = self.emit("expert.gate_up_proj", "grouped_matmul", rows, params=[w1], out_dim=width,
                      top_k=top, already_routed=True)
        y = self.emit("expert.swiglu", "silu_mul", *self.halves(y, width, "expert"))
        y = self.emit("expert.down_proj", "grouped_matmul", y, params=[w2], out_dim=h)
        y = self.emit("combine", "ep_all_to_all", y, direction="combine")
        if table or method in ("sigmoid", "softmax"):
            rows = self.emit("route_view", "view", y, shape=["B", "S", top, h])
            scale = self.emit("route_cast", "cast", weights, dtype="compute")
            scale = self.emit("route_scale", "view", scale, shape=["B", "S", top, 1])
            weighted = self.emit("weighted_rows", "mul", rows, scale)
            y = self.emit("weighted_sum", "sum_dim", weighted, dim=2)
        else:
            y = self.custom("weighted_sum", [y, scores], ["B", "S", h])
        for slot in shared_slots:
            shared = early.get(slot) or self.dense(p + slot + ".", x)
            if p + "shared_expert_gate.weight" in self.params:
                prob = self.emit("shared_sigmoid", "sigmoid", self.linear(p, "shared_expert_gate", x))
                shared = self.emit("shared_mul", "mul", shared, prob)
            y = self.emit("shared_add", "add", shared, y)
        self.unknown.append("Expert routing assumes dropless top-k and grouped execution. "
                            "Verify router scratch, expert skew, auxiliary loss and dispatch implementation.")
        return y

    def mix(self, tag, x, weights, streams, inject=True):
        if self.grouped["mix"]:
            from .grouped_decoder import mix
            result = mix(self, tag, x, weights, streams, inject)
            if result:
                return result
        suffix = "hc_norm.weight"
        bases = [w.removesuffix(suffix) for w in weights if w.endswith(suffix)]
        if self.eager_mixer and len(bases) == 1:
            base = bases[0]
            slots = ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"]
            if inject:
                slots.append("block_inject_weight")
            if set(weights) == {base + slot + ".weight" for slot in slots}:
                return self.grouped_mix(tag, x, base, streams, inject)
        self.unknown.append("Hyper-connection mixing and injection use aggregate output shapes.")
        return self.custom(tag, [x], ["B", "S", self.h], weights), None

    def grouped_norm(self, tag, x, weight, streams):
        grouped = ["B", "S", streams, self.h]
        flat = ["B", "S", streams * self.h]

        def op(key, kind, *args, **attrs):
            return self.emit(tag + "." + key, kind, *args, **attrs)

        fp = op("input_float", "cast", x, dtype="fp32")
        g = op("groups", "view", fp, shape=grouped)
        var = op("variance", "mean_last", op("square", "square", g))
        inv = op("inverse", "rsqrt", op("eps", "scalar_pointwise", var, identity_grad=True,
                                       workspace_path="epsilon"))
        norm = op("flatten", "view", op("norm", "mul", g, inv), shape=flat)
        scaled = op("hc_norm", "weight_mul", norm, params=[weight])
        return op("cast", "cast", scaled, dtype="compute")

    def grouped_mix(self, tag, x, base, streams, inject):
        grouped = ["B", "S", streams, self.h]

        def op(key, kind, *args, **attrs):
            return self.emit(tag + "." + key, kind, *args, **attrs)

        def project(slot, value):
            return self.linear(base, slot, value, tag + "." + slot)

        z = self.grouped_norm(tag, x, base + "hc_norm.weight", streams)
        down = op("scale", "scalar_pointwise", project("input_mix_weight_down", z), workspace_path="scale")
        up = project("input_mix_weight_up", op("silu", "silu", down))
        gate = op("gate", "view", op("sigmoid", "sigmoid", up), shape=grouped)
        product = op("product", "mul", gate, op("features", "view", z, shape=grouped))
        mixed = self.emit(tag, "mean_dim", product, dim=-2)
        if not inject:
            return mixed, None
        raw = op("inject_scale", "scalar_pointwise", project("block_inject_weight", z), workspace_path="scale")
        return mixed, op("injection", "scalar_pointwise", op("inject_gate", "sigmoid", raw), workspace_path="scale")

    def layer(self, i, x, prefix, streams):
        self.layer_index = i
        self.block(f"layer.{i}", x, self.sig.get("checkpoint", False))
        if any(k.startswith(prefix + "ple.") for k in self.params):
            if self.ngram:
                from .ngram import lower
                branch = lower(self, prefix + "ple.", x, streams)
            else:
                branch = self.custom("ple", [x], ["B", "S", streams*self.h],
                                     [k for k in self.params if k.startswith(prefix + "ple.")])
                self.unknown.append("PLE embedding, convolution and injection are aggregate. Check n-gram buffers.")
            x = self.emit("ple_residual", "add", x, branch)
        for part, fn, pre, post in (("attn", self.attention, "input_layernorm", "post_self_attn_layernorm"),
                                    ("mlp", self.mlp, "pre_mlp_layernorm" if self.factory else
                                     "post_attention_layernorm", "post_mlp_layernorm")):
            y = x
            if streams > 1:
                hc = (part + "_hyper_connection.", "attn_hc." if part == "attn" else "ffn_hc.")
                weights = [k for k in self.params if k.startswith(tuple(prefix + a for a in hc))]
                y, injection = self.mix(part + "_mix", x, weights, streams)
            if prefix + pre + ".weight" in self.params:
                y = self.norm(prefix + pre, y)
            y = fn(prefix, y)
            if prefix + post + ".weight" in self.params:
                y = self.norm(prefix + post, y)
            if streams > 1:
                if isinstance(injection, tuple):
                    from .grouped_decoder import inject
                    x = inject(self, part, x, y, injection, streams)
                    continue
                if injection is None:
                    y = self.custom(part + "_inject", [y], ["B", "S", streams*self.h])
                else:
                    features = self.emit(part + "_features", "reshape", y, shape=["B", "S", 1, self.h])
                    gate = self.emit(part + "_gate", "view", injection, shape=["B", "S", streams, 1])
                    product = self.emit(part + "_product", "mul", features, gate)
                    y = self.emit(part + "_inject", "view", product, shape=["B", "S", streams*self.h])
            x = self.emit(part + "_residual", "add", x, y)
        return x

    def build(self, buffer_names):
        embed = next(p for p in self.params if p.endswith(("embed_tokens.weight", "word_embeddings.weight")))
        root = embed.removesuffix("embed_tokens.weight") if not self.factory else "decoder."
        rotary = self.cfg.get("qk_rope_head_dim") or self.cfg.get("head_dim") or self.h // self.n
        width = rotary_width(self.cfg, rotary)
        for key in sorted(buffer_names & {"inv_freq", "original_inv_freq"}):
            self.buffers.append(dict(name=root + "rotary_emb." + key, shape=[(width+1)//2],
                                     module_group="embed_tokens", dtype="fp32"))
        if "e_score_correction_bias" in buffer_names or self.grouped["hash"]:
            for k, v in self.params.items():
                if k.endswith(".mlp.gate.weight"):
                    index = int(k.split(".layers.")[1].split(".")[0])
                    if index in self.grouped["hash"]:
                        self.buffers.append(dict(name=k.removesuffix("weight")+"tid2eid",
                            module_group=f"layer.{index}", dtype="int64",
                            shape=[self.dims["V"], self.cfg["num_experts_per_tok"]]))
                        continue
                    if "e_score_correction_bias" not in buffer_names:
                        continue
                    self.buffers.append(dict(name=k.removesuffix("weight")+"e_score_correction_bias",
                        module_group="layer." + k.split(".layers.")[1].split(".")[0],
                        dtype="fp32", shape=[v["shape"][0]]))
        extra = buffer_names - {"inv_freq", "original_inv_freq", "e_score_correction_bias"}
        if self.ngram:
            extra -= {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"}
        if extra:
            self.unknown.append(f"Verify additional or inactive registered buffers: {sorted(extra)}")
        self.block("embed_tokens", "input_ids")
        x = self.emit("embedding", "embedding", "input_ids", params=[embed])
        inputs = [dict(name="input_ids", shape=["B", "S"], dtype=self.sig["inputs"]["input_ids"]["dtype"])]
        if self.image:
            from .vision_source import add_vision
            x, pixels = add_vision(self, self.vision_cfg, self.image, x, root.removesuffix("language_model."))
            inputs.append(pixels)
        streams = _positive(self.cfg.get("hc_count", self.cfg.get("hc_mult", 1)), "streams")
        if streams > 1:
            x = self.emit("stream_axis", "view", x, shape=["B", "S", 1, "H"])
            x = self.emit("stream_broadcast", "expand", x, shape=["B", "S", streams, "H"])
            x = self.emit("expand_streams", "reshape", x, shape=["B", "S", streams*self.h])
        for i in range(self.dims["L"]):
            x = self.layer(i, x, root + f"layers.{i}.", streams)
        self.block("norm", x)
        if streams > 1:
            weights = [k for k in self.params if k.startswith((root+"hyper_connection_mixer.", root+"hc_head."))]
            x, _ = self.mix("collapse", x, weights, streams, inject=False)
        norm = root + ("final_layernorm" if self.factory else "norm")
        if norm + ".weight" in self.params:
            x = self.norm(norm, x)
        if not self.ops:
            raise ValueError("Unresolved final norm")
        self.block("lm_head", x)
        logits = self.linear("", "output_layer" if self.factory else "lm_head", x)
        head = self.weights[self.ops[0]["params"][0]]
        self.blocks[-1]["wrap_unit"] = head["module_group"]
        if self.sig.get("loss"):
            inputs.append(dict(name="__labels", shape=["B", "S"], dtype="int64"))
            self.block("__loss", logits)
            self.blocks[-1].update(inputs=[logits, "__labels"], wrap_unit=None, is_loss_block=True)
            self.emit("ce", "cross_entropy", logits, "__labels", upcast_dtype="fp32",
                      release_logits_before_backward=self.sig.get("release_logits_before_backward", False))
            if self.parallel_output:
                self.ops[-1]["attrs"]["vocab_parallel"] = True
            self.ops[-1]["phase"] = "loss"
        missing = self.params.keys() - self.used
        if missing:
            raise ValueError(f"No active operation for parameters {sorted(missing)[:4]}")
        return dict(schema_version="mempred-graph-v2", dims=self.dims, inputs=inputs, blocks=self.blocks,
                    unknown_items=list(dict.fromkeys(self.unknown)))


def _validate(raw):
    from .config import TrainingPlan
    from .engine import _infer_pp_tensor_specs
    graph = ModelGraphSpec.from_dict(raw)
    available = {t.name for t in graph.inputs}
    ops = [n for b in graph.blocks for n in b.ops]
    for node in ops:
        if set(node.inputs) - available or available.intersection(node.outputs):
            raise ValueError(f"{node.id}: missing input or duplicate output")
        available.update(node.outputs)
    live = set(graph.blocks[-1].outputs)
    for node in reversed(ops):
        if not live.intersection(node.outputs):
            raise ValueError(f"{node.id}: operation disconnected from model output")
        live.update(node.inputs)
    _infer_pp_tensor_specs(graph, TrainingPlan())


def decoder_graph(path, signature, *, model_config, config_section=None, config_source=None,
                  base_model_config=None, module_sources=(), trainer=None):
    """Return raw IR so all symbolic shapes survive serialization and candidate changes."""
    if not model_config or "config" in signature:
        raise ValueError("Provide the decoder model JSON separately via model_config")
    if set(signature.get("inputs", {})) != {"input_ids"}:
        raise ValueError("Expected a text-only input_ids signature")
    tokens = signature["inputs"]["input_ids"]
    shape = tokens["shape"]
    if len(shape) != 2 or tokens["dtype"] not in ("int32", "int64"):
        raise ValueError("Expected integer input_ids [B, S]")
    if signature.get("loss") not in (None, "cross_entropy") or signature.get("labels_shape", shape) != shape:
        raise ValueError("Expected external token cross_entropy with aligned labels_shape")
    if signature.get("attention", "eager") not in ("eager", "flash"):
        raise ValueError("Specify eager or flash attention")
    if signature.get("tp_scope", "all") not in ("all", "mlp"):
        raise ValueError("Expected tp_scope=all or mlp")
    for key in ("checkpoint", "release_logits_before_backward", "host_ngram", "vision_checkpoint"):
        if type(signature.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    cfg, digest = read_model_config(model_config)
    if base_model_config:
        cfg = overlay_config(read_model_config(base_model_config)[0], cfg)
    vision_cfg = cfg.get("vision_config")
    cfg = config_subtree(cfg, config_section)
    binding = inspect_modeling_source(path, model_config=model_config, config_section=config_section,
        config_source=config_source, base_model_config=base_model_config, module_sources=module_sources,
        trainer=trainer, weight_dtype=normalize_dtype(signature["weight_dtype"])).config_bindings
    inv = binding["parameter_inventory"]
    if inv["status"] != "candidate" or inv["layout"] not in ("decoder", "decoder_factories"):
        raise ValueError(f"{path.name}: unresolved decoder parameters {inv['review']}")
    cfg.update({k: v["effective_value"] for k, v in binding["fields"].items() if "effective_value" in v})
    for field in IMPLEMENTATIONS:
        if field in signature:
            cfg[field] = signature[field]
    if cfg.get("hidden_act", "silu") not in ("silu", "swish") or not cfg.get("swiglu", True):
        raise ValueError("Verify non-SwiGLU activation")
    factory = inv["layout"] == "decoder_factories"
    name, sites, frozen = _sites(path, module_sources, factory, inv["parameters"], signature)
    n = _positive(cfg["num_attention_heads"], "heads")
    kv = _positive(cfg.get("num_key_value_heads") or cfg.get("num_query_groups", n), "KV heads")
    if n % kv:
        raise ValueError("KV heads must divide query heads")
    dims = dict(B=_positive(shape[0], "batch"), S=_positive(shape[1], "sequence"),
                H=cfg["hidden_size"], V=cfg["vocab_size"], NH=n, KV_H=kv,
                L=cfg.get("num_hidden_layers", cfg.get("num_layers")))
    builder = _Decoder(cfg, inv, signature, dims, frozen)
    tree = active_tree(read_complete(path))
    if any(k.endswith(".sinks") for k in builder.params):
        from .grouped_decoder import contracts
        source = binding.get("configuration_source")
        config_tree = None
        if source:
            config_tree = active_tree(read_complete(config_source or path.with_name(source["file"]), source["sha256"]))
        builder.grouped = contracts(tree, cfg, config_tree, dims["L"])
        sites.append(f"grouped attention layers={sorted(builder.grouped['sliding'])}, "
                     f"table routers={sorted(builder.grouped['hash'])}")
    if any(".ple.ple_embedding." in p for p in builder.params):
        from .ngram import supported
        builder.ngram = supported(tree, cfg)
        if builder.ngram:
            sites.append("hashed n-gram lookup and grouped dilated convolution")
    if any(".linear_attn.in_proj_qkv." in p for p in builder.params):
        from .delta_scan import scan_contract
        builder.delta_contract = scan_contract(tree, cfg)
        if builder.delta_contract:
            sites.append(f"eager delta scan {builder.delta_contract}")
            builder.unknown.append("Delta scan assumes eager no-cache training and no hub or fused replacement. "
                                   "Check dispatch, packed sequences, transient gradients and backward scratch.")
    image = (dict(grid=signature["image_grid_thw"]) if "image_grid_thw" in signature
             else signature.get("fallback_image"))
    if image:
        from .vision_source import vision_chain
        if not vision_cfg or not vision_chain(tree):
            raise ValueError("Cannot establish active vision patch, transformer and scatter path")
        builder.vision_cfg, builder.image = vision_cfg, image
        builder.unknown = [item for item in builder.unknown if not item.startswith("Text-only training,")]
        builder.unknown.append("Assume no KV cache. Verify text rotary, masking, wrappers and kernel workspaces.")
        if "source" in image:
            sites.append(f"conditional image fallback {image['source']}:{image['line']}")
            builder.unknown.append("Conditional empty-media fallback. Verify collator, image token, text_only, "
                                   "real batch contents and processed grid before using this scenario.")
    builder.scale_site = eager_scale_site(tree) if not factory else None
    if builder.scale_site:
        sites.append(f"eager score scaling:{builder.scale_site}")
    builder.shared_before, builder.router_method, router_line = expert_sites(tree)
    if router_line:
        sites.append(f"expert forward:{router_line}, early={sorted(builder.shared_before)}")
    if any(".indexer." in p for p in builder.params):
        builder.sparse = sparse_sites(tree, cfg)
        sites.append(f"sparse attention {builder.sparse}")
    builder.eager_mixer = _eager_mixer(path, cfg)
    if builder.eager_mixer:
        sites.append("eager grouped residual mixer")
        builder.unknown.append("Verify eager mixer dispatch and small per-feature scale casts.")
    if factory and signature.get("tp_scope", "all") == "all":
        builder.parallel_output, site = _vocab_layout(path, signature)
        sites.append(site)
        builder.unknown.append("Verify factory vocabulary placement, parallel_output, loss fusion, "
                               "sequence-parallel collectives and label smoothing against trainer overrides.")
    elif "parallel_output" in signature:
        raise ValueError("parallel_output requires a vocabulary-parallel GPT factory")
    try:
        raw = builder.build(_buffer_names(path))
    except (KeyError, StopIteration, IndexError) as exc:
        raise ValueError(f"{path.name}: unresolved decoder operation or weight {exc}") from exc
    notes = ["source_sha256=" + binding["source_sha256"], "model_config_sha256=" + digest,
             "model_config_section=" + (config_section or "<root>"),
             "signature_sha256=" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
             "decoder_forward_sites=" + ", ".join(sites)]
    files = [path.name, model_config.name]
    settings = {k: signature[k] for k in (*IMPLEMENTATIONS, "host_ngram", "host_vocab_layout",
                                         "image_grid_thw", "fallback_image") if k in signature}
    notes.append("decoder_settings=" + json.dumps(settings, sort_keys=True))
    notes.extend("trainer_settings_sha256=" + h for h in signature.get("trainer_settings_digests", ()))
    if any(".indexer." in p for p in builder.params) and not builder.sparse.get("width"):
        notes.append("shape_guard=" + json.dumps(["input_ids", 1, dims["S"]]))
    for key, p in [("base_config", base_model_config), ("trainer", trainer),
                   *(("module", p) for p in module_sources)]:
        if p:
            files.append(p.name)
            notes.append(f"{key}_sha256={hashlib.sha256(read_complete(p)).hexdigest()}")
    if trace := binding.get("configuration_source"):
        files.append(trace["file"])
        notes.append("configuration_source_sha256=" + trace["sha256"])
    raw["manifest"] = dict(name=name, parameters=list(builder.weights.values()), buffers=builder.buffers,
                           source_files=files, notes=notes)
    _validate(raw)
    return raw
