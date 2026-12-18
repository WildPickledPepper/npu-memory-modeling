import json
from dataclasses import asdict, replace

import pytest

from mempred import ModelGraphBuilder, TrainingPlan, run_prediction
from mempred.cli import main
from mempred.facts import extract_facts
from mempred.review import review_framework
from mempred.source_audit import CallIndex
from mempred.source_integrity import read_complete


def tiny(vocab=128):
    b = ModelGraphBuilder("aliases")
    b.add_param("table", "embed", (vocab, 16))
    b.add_param("weight", "projection", (256, 16))
    ids = b.add_input("ids", (1, 8), dtype="int64")
    with b.block("embed", wrap_unit="embed", inputs=(ids,)):
        y = b.embedding(ids, "table", id="lookup")
    with b.block("projection", wrap_unit="projection", inputs=(y,)):
        z = b.linear(y, "weight", id="project")
    with b.block("loss", inputs=(z,), is_loss_block=True):
        b.square_mean_loss(z)
    return b.build()


def base(**kwargs):
    return TrainingPlan(framework_profile="pytorch_2.10_fsdp2", world_size=4, fsdp_size=4,
                        reduce_dtype="fp32", grad_dtype="bf16", **kwargs)


def test_source_window_recovers_gaps_and_rejects_stale_source(tmp_path):
    source = tmp_path / "train.py"
    source.write_text("".join(f"x = {i}\n" for i in range(1, 7)))
    assert read_complete(source, chunk_size=2) == source.read_bytes()
    facts = extract_facts(tmp_path, trainer=source.name)
    (tmp_path / "facts.json").write_text(json.dumps(facts))
    shown = tmp_path / "shown.txt"
    shown.write_text("2: x = 2\n[output truncated]\n4: different text\n5 | x = 5\n")
    out = tmp_path / "recovered.json"
    args = ["source-window", "--facts", str(tmp_path / "facts.json"), "--evidence-root", str(tmp_path),
            "--source", source.name, "--lines", "1", "6", "--excerpt", str(shown), "--out", str(out)]
    assert main(args) == 0
    recovered = json.loads(out.read_text())
    assert recovered["missing_count"] == 4
    assert [r["line"] for r in recovered["recovered"]] == [1, 3, 4, 6]
    assert recovered["sha256"] == facts["files"][source.name]
    source.write_text("pass\n")
    with pytest.raises(SystemExit):
        main([*args[:-1], str(tmp_path / "stale.json")])
    source.write_text("pass\n# [output truncated]\n")
    with pytest.raises(ValueError, match="Truncated source"):
        extract_facts(tmp_path, trainer=source.name)


def test_reference_through_tuple_rebind_helper_and_callback(tmp_path):
    package = tmp_path / "vendor/pkg"
    package.mkdir(parents=True)
    (package / "owner.py").write_text("""from pkg.helper import prepare
class Runtime:
    def post_backward(self):
        new, old = prepare()
        self.keep(old)
    def keep(self, arg):
        self.pending = State(arg)
    def finalize_backward(self):
        if ready:
            self.pending = None

class Other:
    def finalize_backward(self):
        del self.pending
""")
    (package / "helper.py").write_text("""def prepare():
    buf = allocate()
    kept = buf
    buf = convert(buf)
    return buf, kept
""")
    name = "vendor/pkg/owner.py"
    facts = extract_facts(tmp_path, sources=[name])
    assert "vendor/pkg/helper.py" in facts["files"]
    info = review_framework(base(), None, facts, tmp_path)["source_analysis"]
    ref = next(r for r in info["reference_paths"] if r["path"][0]["expression"] == "allocate()")
    expressions = [item["expression"] for item in ref["path"]]
    assert "kept = buf" in expressions and "buf = convert(buf)" not in expressions
    assert ref["member"] == "self.pending" and ref["status"] == "candidate"
    assert [(s["line"], s["guards"]) for s in ref["clear_sites"]] == [(10, ["ready"])]
    partial = CallIndex({name: (package / "owner.py").read_bytes()}).trace(
        {"post_backward": {"status": "source_verified", "file": name, "lines": [5, 5]}},
        {"post_backward": []}, lambda nodes: [])
    assert partial["source_coverage"]["expanded_ranges"][0]["analyzed"] == [3, 5]


@pytest.mark.parametrize("shape, dim", [("(4,)", 1), ("(1, 4)", 2)])
def test_mesh_from_selected_entry(tmp_path, shape, dim):
    (tmp_path / "train.py").write_text(f"""def unused():
    fully_shard(model, mesh=init_device_mesh("npu", (4,)))
def go():
    if False:
        fully_shard(model, mesh=init_device_mesh("npu", (1, 4)))
    mesh = init_device_mesh("npu", {shape})
    opts = dict(mesh=mesh)
    fully_shard(model, **opts)
""")
    facts = extract_facts(tmp_path, trainer="train.py", entry="go")
    assert facts["derived"]["fsdp_mesh_ndim"]["value"] == dim
    result = run_prediction(tiny(), base(), facts=facts, evidence_root=tmp_path)
    mesh = result.framework_profile["audit"]["mesh"]
    assert mesh["replicas"] == 1 and mesh["replica_group"] == (dim == 2)
    assert any(r["op"] == "dp.all_reduce.projection" for r in result.event_table) == (dim == 2)
    with pytest.raises(ValueError, match="fsdp_mesh_ndim conflicts"):
        run_prediction(tiny(), base(fsdp_mesh_ndim=3-dim), facts=facts, evidence_root=tmp_path)


def test_mesh_requires_active_wrapper_and_use(tmp_path):
    (tmp_path / "runtime.py").write_text("""
state.add_sub_device_mesh(('dp', 'fsdp'), 'dp_fsdp', flatten=False)
fully_shard_parallel_modules(model, state.get_device_mesh('dp_fsdp'))
""")
    trainer = tmp_path / "train.py"
    for arg in ("other", "config"):
        trainer.write_text(f"""plan = FSDPPlanConfig(fsdp_implementation="native")
dist = DistributedConfig(fsdp_plan=plan)
config = FSDPTurboConfig(distributed=dist)
FSDPTurbo({arg}, model)
""")
        facts = extract_facts(tmp_path, trainer=trainer.name, sources=["runtime.py"])
        assert facts["derived"].get("fsdp_mesh_ndim", {}).get("value") == (2 if arg == "config" else None)
    for invalid in (True, 0, 3):
        with pytest.raises(ValueError):
            base(fsdp_mesh_ndim=invalid)


@pytest.mark.parametrize("extra", [{}, {"grad_dtype": "fp32"}, {"cpu_offload_params": True}])
def test_callback_before_optimizer_and_no_double_free(extra):
    plan = replace(base(fsdp_mesh_ndim=2, grad_accum_steps=2), **extra)
    rows = [r for r in run_prediction(tiny(), plan).event_table if r["step"] == 2]
    drops = [r for r in rows if r["op"] == "fsdp.drop_all_reduce_state.projection"]
    assert [r["microbatch"] for r in drops] == ([2] if "grad_dtype" in extra else [1, 2])
    for drop in drops:
        assert drop["free_bytes"] == 4096
        assert drop["event_id"] < next(r["event_id"] for r in rows if r["phase"] == "optimizer")
        assert any(r["op"] == "lookup.backward" and r["microbatch"] == drop["microbatch"]
                   and r["event_id"] < drop["event_id"] for r in rows)


def test_preset_joint_review_matches_full_replay(tmp_path):
    graph, plan = tiny(), base(fsdp_mesh_ndim=1)
    result = run_prediction(graph, plan)
    audit = result.framework_profile["audit"]
    assert audit["release_review"] == "preset"
    trial = next(r for r in audit["joint_impact"] if r["window"] == "steady" and
                 r["release"] == "retain_shards_until_callback" and r["allocation"] == "lookup.embedding_backward")
    assert trial["allocation_only_delta_bytes"] == trial["release_only_delta_bytes"] == 0
    assert trial["delta_bytes"] == 4096 and trial["trigger_changed"]
    assert any(r["kind"] == "joint" and not r["stress_test"] for r in audit["review_queue"])
    backend = dict(hardware="910B2", cann="9.2.0", torch_npu="2.10", dispatch="aclnn")
    replay = run_prediction(graph, base(fsdp_mesh_ndim=2, backend=backend))
    assert trial["peak_bytes"] == replay.steady_peak["peak_bytes"]
    assert trial["op"] == replay.steady_peak["op"]
    graph_file, plan_file, out = (tmp_path / name for name in ("g.json", "p.json", "s.json"))
    graph_file.write_text(json.dumps(graph.to_dict()))
    plan_file.write_text(json.dumps(asdict(plan)))
    assert main(["sensitivity", "--model-graph", str(graph_file), "--plan", str(plan_file),
                 "--check-releases", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["joint_checks"] == audit["joint_impact"]


def test_expand_shares_storage_but_reduces_gradient():
    def expanded(shape):
        b = ModelGraphBuilder("broadcast")
        b.add_param("table", "embed", (128, 16))
        ids = b.add_input("ids", (1, 8), dtype="int64")
        with b.block("embed", wrap_unit="embed", inputs=(ids,)):
            y = b.embedding(ids, "table", id="lookup")
            z = b.expand(y, shape, id="broadcast")
        with b.block("loss", inputs=(z,), is_loss_block=True):
            b.square_mean_loss(z)
        return run_prediction(b.build(), base())

    rows = expanded((4, -1, -1)).event_table
    assert next(r["alloc_bytes"] for r in rows if r["op"] == "broadcast(expand)") == 0
    assert next(r["alloc_bytes"] for r in rows if r["op"] == "broadcast.sum_to_size") == 8 * 16 * 2
    with pytest.raises(ValueError, match="cannot expand"):
        expanded((1, 16, 16))
