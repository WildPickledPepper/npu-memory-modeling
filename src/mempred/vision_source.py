"""Resolve an optional image branch from indexed collator and model definitions."""
import ast

from .framework_spec import _file
from .source_integrity import active_tree, read_complete


def fallback_image(document, files, root):
    """An empty-media fallback is a scenario, never proof about the actual batch."""
    data = document.get("data", {})
    if not isinstance(data, dict):
        return None
    choices = [v["collate_param"] for v in (data, *data.values()) if isinstance(v, dict) and "collate_param" in v]
    if len(choices) != 1 or not isinstance(choices[0], dict) or choices[0].get("text_only"):
        return None
    selected = choices[0].get("collator_id")
    if not selected:
        return None
    definitions = []
    for source, digest in files.items():
        if not source.endswith(".py"):
            continue
        raw = read_complete(_file(root, source), digest)
        if b"collator" not in raw.lower() or not (b"Image.new" in raw or b".register(" in raw):
            continue
        definitions.extend((source, c) for c in active_tree(raw).body if isinstance(c, ast.ClassDef))
    active = [(path, c) for path, c in definitions if any(isinstance(d, ast.Call)
              and ast.unparse(d.func).endswith(".register") and d.args and isinstance(d.args[0], ast.Constant)
              and d.args[0].value == selected for d in c.decorator_list)]
    if len(active) != 1:
        return None
    registry, owner = active[0]
    targets = [n.value for n in ast.walk(owner) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
               and any(ast.unparse(t) == "self.data_collator" for t in n.targets)]
    if len(targets) != 1 or any(k.arg == "text_only" for k in targets[0].keywords):
        return None
    classes = [(p, c) for p, c in definitions if c.name == ast.unparse(targets[0].func)]
    if len(classes) != 1:
        return None
    path, cls = classes[0]
    if not any(isinstance(n, ast.AnnAssign) and ast.unparse(n.target) == "text_only"
               and isinstance(n.value, ast.Constant) and n.value.value is False for n in cls.body):
        return None
    matches = []
    for guard in ast.walk(cls):
        if not isinstance(guard, ast.If):
            continue
        test = ast.unparse(guard.test)
        if not all(k in test for k in ("not self.text_only", "image_token is not None",
                                        "sum(batch_imglens) == 0", "sum(batch_vidlens) == 0")):
            continue
        for stmt in guard.body:
            for n in ast.walk(stmt):
                if (isinstance(n, ast.Call) and ast.unparse(n.func) == "Image.new" and len(n.args) >= 2
                        and isinstance(n.args[1], ast.Tuple) and len(n.args[1].elts) == 2
                        and all(isinstance(a, ast.Constant) and type(a.value) is int and a.value > 0
                                for a in n.args[1].elts)):
                    w, h = (a.value for a in n.args[1].elts)
                    matches.append(dict(height=h, width=w, source=path, line=n.lineno, registry=registry))
    return matches[0] if len(matches) == 1 else None


def vision_chain(tree):
    """Only accept the connected, pre-merge-normalized patch transformer."""
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    constructors = {}
    for name, cls in classes.items():
        constructors[name] = {ast.unparse(s.targets[0]): s.value for fn in cls.body
                              if isinstance(fn, ast.FunctionDef) and fn.name == "__init__"
                              for s in fn.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                              and isinstance(s.value, ast.Call)}
    owners = [name for name, init in constructors.items() if "self.visual" in init
              and "self.language_model" in init and ".masked_scatter(" in ast.unparse(classes[name])
              and any(isinstance(n, ast.Call) and ast.unparse(n.func) == "self.visual"
                      for n in ast.walk(classes[name]))]
    if len(owners) != 1:
        return False
    def child(name, key):
        call = constructors.get(name, {}).get("self." + key)
        if call is None:
            return ""
        if ast.unparse(call.func).endswith(".ModuleList"):
            if not call.args or not isinstance(call.args[0], ast.ListComp):
                return ""
            call = call.args[0].elt
            if not isinstance(call, ast.Call):
                return ""
        return ast.unparse(call.func).removesuffix("._from_config")

    tower = child(owners[0], "visual")
    block = child(tower, "blocks")
    merger = child(tower, "merger")
    patch = child(tower, "patch_embed")
    attn, mlp = child(block, "attn"), child(block, "mlp")
    if not all(k in classes for k in (tower, block, merger, patch, attn, mlp)):
        return False
    for name, fields, kind in ((patch, ["proj"], "Conv3d"), (tower, ["pos_embed"], "Embedding"),
                                (block, ["norm1", "norm2"], "LayerNorm"), (merger, ["norm"], "LayerNorm"),
                                (attn, ["qkv", "proj"], "Linear"), (mlp, ["linear_fc1", "linear_fc2"], "Linear"),
                                (merger, ["linear_fc1", "linear_fc2"], "Linear")):
        for field in fields:
            if child(name, field).split(".")[-1] != kind:
                return False
            if any(k.arg == "bias" and ast.unparse(k.value) != "True"
                   for k in constructors[name]["self." + field].keywords):
                return False
    stack = constructors[tower]["self.blocks"].args[0]
    return (len(stack.generators) == 1 and not stack.generators[0].ifs
            and ast.unparse(stack.generators[0].iter) == "range(config.depth)"
            and "use_postshuffle_norm=False" in ast.unparse(constructors[tower]["self.merger"])
            and "stride=kernel_size" in ast.unparse(constructors[patch]["self.proj"])
            and "self.dim * 3" in ast.unparse(constructors[attn]["self.qkv"]))


def add_vision(dec, cfg, image, text, owner):
    """Emit one image per local batch. Keep visual root and per-block units distinct."""
    fields = ("hidden_size", "intermediate_size", "out_hidden_size", "in_channels", "depth", "num_heads",
              "patch_size", "temporal_patch_size", "spatial_merge_size", "num_position_embeddings")
    if not all(type(cfg.get(k)) is int and cfg[k] > 0 for k in fields):
        raise ValueError("Incomplete vision dimensions")
    h, mid, out, channels, depth, heads, patch, temporal, merge, positions = (cfg[k] for k in fields)
    if (h % heads or out != dec.h or cfg.get("deepstack_visual_indexes")
            or not str(cfg.get("hidden_act", "")).startswith("gelu")):
        raise ValueError("Verify vision activation, head geometry and merge projection")
    if "grid" in image:
        grid = image["grid"]
    else:
        if image["height"] % patch or image["width"] % patch:
            raise ValueError("Resolve the processed image grid before lowering")
        grid = [1, image["height"] // patch, image["width"] // patch]
    if (not isinstance(grid, list) or len(grid) != 3 or not all(type(v) is int and v > 0 for v in grid)
            or any(v % merge for v in grid[1:])):
        raise ValueError("Expected one positive image grid divisible by spatial_merge_size")
    patches = grid[0] * grid[1] * grid[2]
    tokens = patches // merge**2
    if tokens > dec.dims["B"] * dec.dims["S"]:
        raise ValueError("Image features exceed available text positions")
    root = owner + "visual."
    dtype = dec.sig["weight_dtype"]

    def parameter(slot, shape):
        name = root + slot
        dec.params[name] = dict(shape=shape, dtype=dtype, tied_to=None)
        return name

    def pair(slot, shape):
        return [parameter(slot + ".weight", shape), parameter(slot + ".bias", shape[:1])]

    def linear(slot, x, width, input_width):
        return dec.emit(slot, "linear", x, params=pair(slot, [width, input_width]))

    dec.block("visual", "pixel_values")
    if cfg.get("rope_parameters", {}).get("rope_type") == "axial":
        for key in ("inv_freq", "original_inv_freq"):
            dec.buffers.append(dict(name=root + "rotary_emb." + key, shape=[(h // heads + 3)//4],
                                    module_group="visual", dtype="fp32"))
    patch_weight = pair("patch_embed.proj", [h, channels, temporal, patch, patch])
    pixels = dec.emit("patch_view", "view", "pixel_values", shape=[patches, channels, temporal, patch, patch])
    x = dec.emit("patch", "conv3d", pixels, params=patch_weight, stride=[temporal, patch, patch])
    x = dec.emit("patch_tokens", "view", x, shape=[1, patches, h])
    ids = dec.emit("interp_indices", "bilinear_grid", "pixel_values")
    weights = "visual.interp_weights"
    dec.ops[-1]["outputs"].append(weights)
    pos = dec.emit("position", "embedding", ids, params=[parameter("pos_embed.weight", [positions, h])])
    pos = dec.emit("position_float", "cast", pos, dtype="fp32")
    pos = dec.emit("weighted", "mul", pos, weights)
    pos = dec.emit("interpolated", "sum_dim", pos, dim=1)
    pos = dec.emit("position_cast", "cast", pos, dtype="compute")
    pos = dec.emit("position_view", "view", pos, shape=[1, patches, h])
    x = dec.emit("position_add", "add", x, pos)
    for i in range(depth):
        p = f"blocks.{i}."
        dec.block("visual.blocks." + str(i), x, dec.sig.get("vision_checkpoint", False))
        a = dec.emit("norm1", "layer_norm", x, params=pair(p + "norm1", [h]))
        qkv = linear(p + "attn.qkv", a, 3*h, h)
        parts = []
        for j, tag in enumerate("qkv"):
            part = dec.split(tag, qkv, j*h, (j+1)*h)
            part = dec.emit(tag + "_view", "view", part, shape=[1, patches, heads, h//heads])
            part = dec.emit(tag + "_heads", "transpose", part, dim0=1, dim1=2)
            if j < 2:
                part = dec.emit(tag + "_rope", "scalar_pointwise", part, workspace_path="rotary")
            parts.append(part)
        q, k, v = parts
        scores = dec.emit("scores", "matmul", q, k, transpose_b=True)
        probs = dec.emit("probabilities", "softmax", scores, upcast_dtype="fp32")
        a = dec.emit("context", "matmul", dec.emit("cast", "cast", probs, dtype="compute"), v)
        a = dec.emit("transpose", "transpose", a, dim0=1, dim1=2)
        a = dec.emit("reshape", "reshape", a, shape=[1, patches, h])
        x = dec.emit("residual", "add", x, linear(p + "attn.proj", a, h, h))
        a = dec.emit("norm2", "layer_norm", x, params=pair(p + "norm2", [h]))
        a = dec.emit("activation", "gelu", linear(p + "mlp.linear_fc1", a, mid, h))
        x = dec.emit("output", "add", x, linear(p + "mlp.linear_fc2", a, h, mid))
    dec.block("visual.merge", x)
    dec.blocks[-1].update(wrap_unit="visual", inputs=[x, text, "input_ids"])
    x = dec.emit("norm", "layer_norm", x, params=pair("merger.norm", [h]))
    wide = h * merge**2
    x = dec.emit("group", "view", x, shape=[tokens, wide])
    x = dec.emit("activation", "gelu", linear("merger.linear_fc1", x, wide, wide))
    x = linear("merger.linear_fc2", x, out, wide)
    for row in dec.weights.values():
        if row["name"].startswith(root):
            row["tp_axis"] = None
            if row["module_group"] == "visual.merge":
                row["module_group"] = "visual"
    mask = dec.emit("placeholder_mask", "token_mask", "input_ids")
    result = dec.emit("masked_scatter", "masked_scatter", text, mask, x)
    dec.unknown.append(f"Vision grid {grid} per local batch. Verify real media, preprocessing, active scatter, "
                       "eager attention, checkpoint boundary, four-corner FP32 interpolation and rotary buffers.")
    return result, dict(name="pixel_values", shape=[patches, channels * temporal * patch**2], dtype=dtype)
