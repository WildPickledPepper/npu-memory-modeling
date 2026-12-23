"""Build compact, hash-pinned review hints. Hints never certify a branch."""
import ast
from functools import lru_cache
import re

from .framework_spec import _digest, _file
from .source_integrity import active_tree, read_complete


TOPICS = {
    "execution": r"forward|checkpoint|loss|train_step|backward",
    "storage": r"save_for_backward|saved_tensors|contiguous|reshape|clone|backward|offload",
    "placement": r"shard|device_mesh|parallel|prefetch|reduce_scatter|all_gather",
    "pp_schedule": r"1f1b|fill_drain|pipeline|forward_backward|microbatch",
    "conditional/image": r"image_token|batch_imglens|pixel_values|masked_scatter|image\.new",
    "delta_scan": r"gated_delta|gdn_implementation|solve_triangular|chunk_size",
    "tile_loop": r"tile_vocab|vocab_tile|wait_event|save_for_backward|chunkloss",
    "prefetch_scope": r"set_modules_to_.*prefetch|num_to_.*prefetch",
    "token_history": r"ngram|vocab_parallel|host_by_cpu",
    "table_routing": r"tid2eid|hash_moe",
    "stream_mixing": r"hc_sinkhorn|self\.hc_|attn_hc",
    "grouped_attention": r"compressor|sinks|o_groups",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in TOPICS.items()}


@lru_cache(maxsize=128)
def _sites(data):
    tree = active_tree(data)
    rows = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("forward", "backward"):
            rows.setdefault("implementation", []).append(node.lineno)
        if isinstance(node, (ast.FunctionDef, ast.If, ast.Call, ast.Assign, ast.For, ast.Return)):
            rows.setdefault("code", set()).add(node.lineno)
    lines = data.decode("utf-8-sig").splitlines()
    for i in sorted(rows.pop("code", set())):
        for topic, regex in PATTERNS.items():
            if regex.search(lines[i-1]):
                rows.setdefault(topic, []).append(i)
    return {key: [(i, lines[i-1].strip()[:184]) for i in sorted(set(indices))] for key, indices in rows.items()}


def hints(facts, raw, root, catalog):
    """Index each file once across a batch. Keep the full source available on request."""
    from .graph_review import _source_paths
    model = _source_paths(raw, facts)
    request = facts["request"]
    refs = {}
    for path, digest in facts["files"].items():
        if not path.endswith(".py"):
            continue
        key = _digest([path, digest])[:16]
        if key not in catalog:
            data = read_complete(_file(root, path), digest)
            try:
                rows = _sites(data)
            except (SyntaxError, UnicodeError):
                rows = {}
            if rows:
                catalog[key] = dict(path=path, sha256=digest, topics={
                    topic: [dict(line=i, text=line) for i, line in hits[:8]]
                    for topic, hits in rows.items()}, omitted={topic: len(hits)-8
                    for topic, hits in rows.items() if len(hits) > 8})
            else:
                catalog[key] = dict(path=path, sha256=digest, topics={})
        for topic in catalog[key]["topics"]:
            if topic == "implementation" and path not in model:
                continue
            framework = topic in ("placement", "pp_schedule", "prefetch_scope", "tile_loop")
            priority = 0 if path == request.get("trainer") or (path in model) != framework else 1
            refs.setdefault(topic, []).append((priority, key))
    return {topic: [ref for _, ref in sorted(items)[:5]] for topic, items in refs.items()}


def _schedule_evidence(value, sources, facts, root):
    """A trainer calling train_step or naming a schedule in a comment cannot prove it."""
    tokens = {"1f1b": r"(?:1f1b|one_forward_one_backward)", "fill_drain": r"(?:fill_drain|gpipe)"}
    if value not in tokens:
        return False
    match = re.compile(r"(?:^|_)" + tokens[value] + r"(?:_|$)", re.I)
    for cite in sources:
        name, _, number = str(cite).rpartition(":")
        if not name.endswith(".py") or name not in facts["files"] or not number.isdecimal():
            continue
        tree = active_tree(read_complete(_file(root, name), facts["files"][name]))
        for node in ast.walk(tree):
            if getattr(node, "lineno", None) != int(number):
                continue
            if isinstance(node, ast.Call):
                if match.search(ast.unparse(node.func).split(".")[-1]):
                    return True
                if any(k.arg in ("pp_schedule", "pipeline_schedule") and
                       isinstance(k.value, ast.Constant) and k.value.value == value for k in node.keywords):
                    return True
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant):
                names = node.targets if isinstance(node, ast.Assign) else [node.target]
                if node.value.value == value and any(ast.unparse(n).split(".")[-1] in
                                                       ("pp_schedule", "pipeline_schedule") for n in names):
                    return True
    return False


def validate_claim(key, answer, sheet, facts, root):
    """Separate evidence strength from the impact of deviations."""
    status = answer.get("status")
    basis, impact = answer.get("basis"), answer.get("impact")
    if status not in ("checked", "inactive", "unresolved"):
        raise ValueError(f"{key}: expected a review decision")
    if status == "unresolved":
        if basis not in ("assumption", "missing", "partial") or impact not in ("bounded", "unknown", "material"):
            raise ValueError(f"{key}: describe the unresolved basis and impact")
        if impact == "bounded" and not str(answer.get("bound") or "").strip():
            raise ValueError(f"{key}: give the bound and derivation")
    elif basis not in ("direct", "derived") or impact != "none":
        raise ValueError(f"{key}: a hypothesized or divergent path must be unresolved")
    if basis == "derived" and not str(answer.get("derivation") or "").strip():
        raise ValueError(f"{key}: explain the derivation")
    if status == "checked" and key == "override/pp_schedule":
        target = sheet["plan_changes"]["pp_schedule"][1]
        if not _schedule_evidence(target, answer.get("sources", []), facts, root):
            raise ValueError(f"{key}: cite an explicit {target} selection or leave it unresolved")
    if status == "checked" and key == "conditional/image":
        if answer.get("scenario") != "conditional_fallback":
            raise ValueError(f"{key}: confirm conditional_fallback or regenerate with the observed grid")
        for ref in answer.get("sources", ()):
            name, _, line = str(ref).rpartition(":")
            if not name.endswith(".py") or name not in facts["files"] or not line.isdecimal():
                continue
            tree = active_tree(read_complete(_file(root, name), facts["files"][name]))
            if any(isinstance(n, ast.Call) and n.lineno == int(line) and ast.unparse(n.func) == "Image.new"
                   for n in ast.walk(tree)):
                return
        raise ValueError(f"{key}: cite the actual empty-media branch")
