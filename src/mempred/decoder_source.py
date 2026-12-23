"""Static evidence for decoder branch selection and storage geometry."""
import ast
import json

from .framework_spec import _file
from .source_integrity import read_complete


IMPLEMENTATIONS = ("qhc_implementation", "rmsnorm_implementation", "qhc_residual_injection",
                   "qsa_implementation", "qsa_indexer_implementation", "qsa_id2mask_implementation",
                   "gdn_implementation", "causal_conv1d_implementation", "rmsnormgated_implementation",
                   "use_grouped_expert_matmul")


def indexed_settings(facts, root, *, collator=False):
    files = facts.get("files", {})
    config = facts.get("request", {}).get("config")
    if not config or config not in files:
        return {}, {}
    settings = json.loads(read_complete(_file(root, config), files[config]))
    sources = {config: files[config]}
    values = {}
    vp = settings.get("vp_plan") or {}
    if vp.get("host_by_cpu") is True and vp.get("apply_modules"):
        values["host_ngram"] = True
        candidates = [name for name in files if name.endswith("/vocab_parallel.py")]
        if len(candidates) == 1:
            path = candidates[0]
            code = ast.unparse(ast.parse(read_complete(_file(root, path), files[path])))
            if ("chunk_rows = (module.num_embeddings + vp_size - 1) // vp_size" in code
                    and "local_rows = min(chunk_rows, module.num_embeddings - start)" in code):
                values["host_vocab_layout"] = dict(patterns=vp["apply_modules"],
                                                  size=settings.get("vocab_parallel_size"))
                sources[path] = files[path]
    name = settings.get("trainer_yaml_path")
    if name and name in files:
        try:
            import yaml
        except ImportError:
            raise ValueError("Install PyYAML to inspect the indexed model settings") from None

        class UniqueLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                keys = [k.value for k, _ in node.value if isinstance(k, yaml.ScalarNode) and k.value != "<<"]
                if len(set(keys)) != len(keys):
                    raise ValueError(f"Duplicate keys in indexed training YAML {name}")
                return super().construct_mapping(node, deep)

        try:
            document = yaml.load(read_complete(_file(root, name), files[name]), Loader=UniqueLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid training YAML {name}") from exc
        model = document.get("model", {}) if isinstance(document, dict) else None
        if not isinstance(model, dict):
            raise ValueError("Expected a model mapping in the indexed training YAML")
        values.update({k: model[k] for k in IMPLEMENTATIONS if k in model})
        sources[name] = files[name]
        if collator:
            from .vision_source import fallback_image
            fallback = fallback_image(document, files, root)
            if fallback:
                values["fallback_image"] = fallback
                for path in (fallback["source"], fallback["registry"]):
                    sources[path] = files[path]
    for k in IMPLEMENTATIONS:
        if k in settings:
            if k in values and settings[k] != values[k]:
                raise ValueError(f"Conflicting training YAML and resolved setting for {k}")
            values[k] = settings[k]
    return values, sources


def eager_scale_site(tree):
    """Only recognize an out-of-place multiply feeding the local eager softmax."""
    matches = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != "eager_attention_forward":
            continue
        for stmt in fn.body:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and
                    isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.Mult)):
                continue
            left, right = stmt.value.left, stmt.value.right
            if (not isinstance(left, ast.Call) or ast.unparse(left.func) != "torch.matmul"
                    or ast.unparse(right) != "scaling"):
                continue
            name = ast.unparse(stmt.targets[0])
            if any(isinstance(c, ast.Call) and ast.unparse(c.func).endswith(".softmax")
                   and c.lineno > stmt.lineno and c.args and ast.unparse(c.args[0]) == name
                   for c in ast.walk(fn)):
                matches.append(stmt.lineno)
    referenced = any(isinstance(n, ast.Name) and n.id == "eager_attention_forward"
                     for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name.endswith("Attention")
                     for n in ast.walk(cls))
    return matches[0] if referenced and len(matches) == 1 else None


def bind_signature(signature, facts, root):
    if not facts or signature.get("architecture") != "decoder":
        return signature
    values, sources = indexed_settings(facts, root, collator="image_grid_thw" not in signature)
    for k in ("host_vocab_layout", "fallback_image"):
        if k in signature and k not in values:
            raise ValueError(f"No indexed evidence for {k}. Supply the actual input or index the implementation.")
    if not values:
        return signature
    for k, v in values.items():
        if k in signature and signature[k] != v:
            raise ValueError(f"Signature conflicts with indexed trainer setting for {k}")
    return {**signature, **values, "trainer_settings_digests": sorted(sources.values())}


def selection_conflicts(graph, facts, root):
    """A graph may have been extracted separately, before binding the actual workload."""
    notes = [n.partition("=")[2] for n in graph.manifest.notes if n.startswith("decoder_settings=")]
    if not notes:
        return {}
    if len(notes) != 1:
        raise ValueError("Ambiguous decoder settings. Regenerate the draft.")
    recorded = json.loads(notes[0])
    values, sources = indexed_settings(facts, root, collator="image_grid_thw" not in recorded)
    issues = {}
    for k in values.keys() | ({"host_vocab_layout", "fallback_image"} & recorded.keys()):
        if recorded.get(k) != values.get(k):
            issues["settings/" + k] = f"Rebuild the source graph with indexed trainer evidence for {k}."
    if values and not set(sources.values()) <= {
            n.partition("=")[2] for n in graph.manifest.notes if n.startswith("trainer_settings_sha256=")}:
        issues["settings/evidence"] = "Regenerate with --facts and --evidence-root to bind active training sources."
    return issues


def rotary_width(cfg, head):
    nested = cfg.get("rope_parameters") or {}
    if not isinstance(nested, dict):
        raise ValueError("Review rotary configuration")
    outer = cfg.get("partial_rotary_factor")
    inner = nested.get("partial_rotary_factor")
    if inner is not None and outer is not None and outer != inner:
        raise ValueError("Conflicting partial_rotary_factor values")
    factor = inner if inner is not None else outer if outer is not None else 1
    if type(factor) not in (float, int) or not 0 < factor <= 1 or int(head * factor) < 1:
        raise ValueError("Invalid partial_rotary_factor")
    return int(head * factor)


def expert_sites(tree):
    """Find the actual router constructor and sibling call order in a single owner."""
    from .review_checks import _calls
    classes = {cls.name: cls for cls in tree.body if isinstance(cls, ast.ClassDef)}
    choices = []
    for cls in classes.values():
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        if not {"forward", "__init__"} <= methods.keys():
            continue
        calls = [ast.unparse(c.func) for c in _calls(methods["forward"].body)]
        if "self.experts" not in calls or "self.gate" not in calls:
            continue
        shared = [k for k in ("shared_expert", "shared_experts") if "self." + k in calls]
        before = {slot for slot in shared if calls.index("self." + slot) < calls.index("self.gate")}
        constructors = [ast.unparse(s.value.func) for s in methods["__init__"].body
                        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                        and any(ast.unparse(t) == "self.gate" for t in s.targets)]
        router = classes.get(constructors[0]) if len(constructors) == 1 else None
        scores = set()
        if router:
            for fn in router.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "forward":
                    scores.update(c.func.attr for c in _calls(fn.body) if isinstance(c.func, ast.Attribute)
                                  and c.func.attr in ("softmax", "sigmoid"))
        choices.append((before, next(iter(scores)) if len(scores) == 1 else None, methods["forward"].lineno))
    return choices[0] if len(choices) == 1 else (set(), None, None)


def sparse_sites(tree, cfg):
    """Distinguish token indices from a backend-specific block-mask result."""
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    methods = [(c.name, n) for c in tree.body if isinstance(c, ast.ClassDef)
               for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    consumers = [fn for _, fn in methods if any(isinstance(n, ast.Call) and ast.unparse(n.func) == "self.indexer"
                                                for n in ast.walk(fn))]
    if len(consumers) != 1:
        return {}
    result = {}
    for branch in ast.walk(consumers[0]):
        if (isinstance(branch, ast.If) and isinstance(branch.test, ast.Compare)
                and ast.unparse(branch.test) == "getattr(self.config, 'qsa_implementation', 'eager') == 'flash_attention_2'"
                and any(isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".npu_fusion_attention")
                        for stmt in branch.body for n in ast.walk(stmt))):
            mode = cfg.get("qsa_implementation", "eager")
            if mode not in ("eager", "flash_attention_2"):
                raise ValueError("Review the selected sparse attention implementation")
            result.update(flash=mode == "flash_attention_2", line=branch.lineno)
    indexers = [fn for name, fn in methods if name.endswith("Indexer")]
    if len(indexers) != 1:
        return result
    fn = indexers[0]
    calls = {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    if not any(ast.unparse(d) == "torch.no_grad()" for d in fn.decorator_list):
        return result
    if any(isinstance(n, ast.Return) and isinstance(n.value, ast.Call)
           and ast.unparse(n.value.func).endswith(".indices.to")
           and [ast.unparse(a) for a in n.value.args] == ["torch.int32"] for n in fn.body):
        result["dtype"] = "int32"
        if {"self.wq_b", "self.wk", "self.k_norm", "self.weights_proj", "torch.matmul",
                "F.relu", "index_scores.topk"} <= calls:
            result["score"] = "weighted"
    if cfg.get("qsa_indexer_implementation", "eager") != "eager":
        return result
    for ret in fn.body:
        if not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.Call):
            continue
        candidates = [f for f in functions if f.name == ast.unparse(ret.value.func)]
        if len(candidates) != 1 or not any(ast.unparse(a) == "self.token_budget" for a in ret.value.args):
            continue
        helper = candidates[0]
        defaults = {a.arg: ast.unparse(v) for a, v in zip(reversed(helper.args.args), reversed(helper.args.defaults))}
        args = {k.arg: ast.unparse(k.value) for k in ret.value.keywords}
        if (args.get("include_tail", defaults.get("include_tail")) != "True"
                or args.get("group_size") != "group_size"
                or not any(isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.searchsorted" and
                           any(k.arg == "out_int32" and ast.unparse(k.value) == "True" for k in n.keywords)
                           for n in ast.walk(helper))):
            continue
        body = ast.unparse(helper)
        if "offsets[:-1]" not in body or "torch.cat" not in body or "F.pad" not in body:
            continue
        budget, group = cfg.get("indexer_budget"), cfg.get("indexer_compress_ratio")
        if type(budget) is int and type(group) is int and min(budget, group) > 0:
            result.update(width=budget + group - 1, dtype="int32", tail_line=helper.lineno)
            if ({"self.index_qk_proj", "self.q_layernorm", "self.k_layernorm", "prepare_compression_groups",
                 "torch.matmul", "scores.relu"} <= calls and cfg.get("indexer_kv_heads") == 1
                    and cfg.get("qsa_id2mask_implementation", "eager") == "eager" and budget % group == 0):
                result.update(score="compressed", group=group, budget=budget)
    return result
