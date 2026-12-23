from copy import deepcopy
import json

import pytest

from mempred.cli import main
from mempred.graph_review import review_graph
from mempred.review_batch import review_batch
from mempred.review_evidence import validate_claim
from mempred import TrainingPlan, extract_facts


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def job(tmp_path):
    (tmp_path/"model.py").write_text("""import torch
raise RuntimeError('parse only')
class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(8, 8)
    def forward(self, x):
        return self.fc(x).sigmoid()
""")
    sig = dict(class_name="Example", weight_dtype="bf16", loss="square_mean_loss",
               inputs=dict(x=dict(shape=[2, 8], dtype="bf16", requires_grad=True)))
    return dict(defaults=dict(source=dict(model_source="model.py", signature=sig),
                              extract=dict(sources=["model.py"]),
                              plan=dict(framework_profile="pytorch_2.x_single", sharding_strategy="none")),
                cases=[dict(id="a"), dict(id="b", options={"micro_batch": 1})])


def answer(queue):
    answers = {}
    for qid, item in queue["questions"].items():
        key = item["check"]
        answers[qid] = dict(status="checked", basis="direct", impact="none", note=f"Test fixture {key}",
                            sources=["model.py:8"])
        if key.startswith("replacement/"):
            answers[qid].update(saved="sigmoid output", temporaries="gradient", workspace="unknown")
    return dict(queue=queue["queue"], answers=answers)


def test_cli_review_batch_candidate_seal_and_resume(job, tmp_path):
    out = tmp_path / "work"
    (tmp_path/"jobs.json").write_text(json.dumps(job))
    args = ["review-batch", "--manifest", str(tmp_path/"jobs.json"), "--out", str(out),
            "--evidence-root", str(tmp_path)]
    assert main(args) == 0
    q = read(out/"queue.json")
    assert q["counts"] == {"base": 2}, q
    assert len([v for v in q["questions"].values() if v["check"] == "implementation"]) == 1
    assert any(x["topics"]["implementation"][0]["line"] == 7 for x in read(out/"evidence.json").values())
    response = tmp_path / "answers.json"
    response.write_text(json.dumps(answer(q)))
    assert main([*args, "--responses", str(response), "--seal"]) == 0
    q = read(out/"queue.json")
    assert q["counts"] == {"prediction": 1, "candidate": 1}, q
    with pytest.raises(ValueError, match="Stale"):
        review_batch(job, tmp_path, out, responses=read(response))
    assert (out/"cases/b/effective.json").exists()
    a = out/"cases/a/prediction/seal.json"
    original = a.read_bytes()
    q = review_batch(job, tmp_path, out, responses=answer(q), seal=True)
    assert q["counts"] == {"prediction": 2}, q
    assert a.read_bytes() == original
    assert read(out/"cases/b/prediction/seal.json")["purpose"] == "prediction"
    assert q["cases"]["a"]["resumed"]
    assert len(read(out/"timing.json")) == 3
    a.write_text("{}")
    q = review_batch(job, tmp_path, out)
    assert q["cases"]["a"]["status"] == "error"
    assert a.read_bytes() == b"{}"


def test_unresolved_material_diagnostic_only_and_no_overwrite(job, tmp_path):
    job["cases"] = [job["cases"][0]]
    out = tmp_path/"work"
    queue = review_batch(job, tmp_path, out)
    response = answer(queue)
    key = next(k for k, v in queue["questions"].items() if v["check"] == "placement")
    response["answers"][key].update(impact="material", basis="partial")
    q = review_batch(job, tmp_path, out, responses=response, seal=True)
    assert list(q["invalid"]) == [key]
    assert not (out/"cases/a/prediction").exists()
    q = review_batch(job, tmp_path, out, responses={"queue": q["queue"], "answers": {
        key: dict(response["answers"][key], status="unresolved")}}, seal=True)
    assert q["counts"] == {"blocked": 1} and q["cases"]["a"]["blockers"] == ["placement"]
    q = review_batch(job, tmp_path, out, diagnostic=True)
    assert q["counts"] == {"diagnostic": 1}
    assert read(out/"cases/a/diagnostic/seal.json")["purpose"] == "diagnostic"
    assert not (out/"cases/a/prediction").exists()


def test_automatic_revision_recheck_and_immutable_inputs(job, tmp_path):
    out = tmp_path/"work"
    q = review_batch(job, tmp_path, out)
    node = read(out/"cases/a/draft.json")["blocks"][0]["ops"][-1]
    edit = dict(op_id=node["id"], expect_op="sigmoid", replace=[dict(node, op="relu")])
    q = review_batch(job, tmp_path, out, responses=dict(queue=q["queue"], revisions={"a": {"edits": [edit]}}))
    assert "revision" in read(out/"cases/a/base.json")["checks"]
    assert "revision" not in read(out/"cases/b/base.json")["checks"]
    assert read(out/"cases/a/graph.json")["blocks"][0]["ops"][-1]["op"] == "relu"
    assert read(out/"cases/a/draft.json")["blocks"][0]["ops"][-1]["op"] == "sigmoid"
    with pytest.raises(ValueError, match="workload coordinates"):
        review_batch(job, tmp_path, out, responses=dict(queue=q["queue"], revisions={"a": {"plan": {"rank": 2}}}))
    (tmp_path/"model.py").write_text((tmp_path/"model.py").read_text()+"\n# modified")
    q = review_batch(job, tmp_path, out, responses=answer(q), seal=True)
    assert q["counts"] == {"error": 2}
    assert not list(out.glob("cases/*/prediction"))


def test_schedule_caller_and_comment_are_not_proof(tmp_path):
    (tmp_path/"trainer.py").write_text("train_step()  # 1f1b\npp_schedule = 'fill_drain'\nrun_1f1b()\n")
    facts = extract_facts(tmp_path, sources=["trainer.py"])
    sheet = dict(plan_changes={"pp_schedule": ["fill_drain", "1f1b"]})
    for i in (1, 2, 3):
        case = dict(status="checked", basis="direct", impact="none", sources=[f"trainer.py:{i}"])
        if i < 3:
            with pytest.raises(ValueError, match="explicit 1f1b"):
                validate_claim("override/pp_schedule", case, sheet, facts, tmp_path)
        else:
            validate_claim("override/pp_schedule", case, sheet, facts, tmp_path)


def test_local_storage_key_depends_on_incoming_edges_but_not_unrelated_tail(tmp_path):
    (tmp_path/"source.py").write_text("def forward(x): return x\n")
    facts = extract_facts(tmp_path, sources=["source.py"])
    graph = dict(manifest=dict(name="test", parameters=[]), inputs=[dict(name="x", dtype="bf16", shape=[2, 3])],
                 blocks=[dict(name="input", inputs=["x"], outputs=["a"], ops=[
                     dict(id="a", op="clone", inputs=["x"], outputs=["a"])]),
                         dict(name="op", inputs=["a"], outputs=["b"], ops=[
                             dict(id="b", op="custom_op", inputs=["a"], outputs=["b"],
                                  attrs=dict(outputs=[dict(name="b", shape=[2, 3])]))]),
                         dict(name="tail", inputs=["b"], outputs=["z"], ops=[
                             dict(id="z", op="clone", inputs=["b"], outputs=["z"])])])
    def key(data):
        sheet = review_graph(data, TrainingPlan(), facts, tmp_path)
        return sheet["dependencies"][next(iter(sheet["sites"]))]
    edited = deepcopy(graph)
    edited["blocks"][2]["ops"][0]["op"] = "relu"
    assert key(graph) == key(edited)
    edited["blocks"][0]["ops"][0]["op"] = "relu"
    assert key(graph) != key(edited)


def test_partial_submission_and_reopening_retain_unrelated_answers(job, tmp_path):
    out = tmp_path/"work"
    q = review_batch(job, tmp_path, out)
    initial = read(out/"answers-template.json")
    shared, = [k for k, item in q["questions"].items() if item["check"] == "implementation"]
    assert q["shared_checks_saved"] == 1
    initial["answers"][shared] = answer(q)["answers"][shared]
    updated = review_batch(job, tmp_path, out, responses=initial)
    assert len(updated["answered"][shared]) == 2
    assert shared not in updated["questions"]
    assert all("graph_s" not in t for t in read(out/"timing.json")[-1]["cases"].values())
    assert review_batch(job, tmp_path, out) == updated
    with pytest.raises(ValueError, match="already answered"):
        review_batch(job, tmp_path, out, responses=dict(queue=updated["queue"],
                                                        answers={shared: initial["answers"][shared]}))
    reopened = review_batch(job, tmp_path, out, responses=dict(queue=updated["queue"], reopen=[shared]))
    assert shared in reopened["questions"] and not reopened["answered"]
    (out/"cases/a/draft.json").write_text("{}")
    checked = review_batch(job, tmp_path, out)
    assert checked["cases"]["a"]["status"] == "error"
    assert checked["cases"]["b"]["status"] == "base"


def test_manifest_scope_and_bad_ids(job, tmp_path):
    out = tmp_path/"work"
    for key in ("../x", ".", "/tmp", "", "A"):
        with pytest.raises(ValueError, match="duplicate case id"):
            review_batch(dict(job, cases=[dict(id="a"), dict(id=key)]), tmp_path, out)
    review_batch(job, tmp_path, out)
    with pytest.raises(ValueError, match="Manifest"):
        review_batch(dict(job, cases=job["cases"][:1]), tmp_path, out)


def test_batch_rejects_guesses_as_evidence_and_tampered_queue(job, tmp_path):
    out = tmp_path/"work"
    q = review_batch(job, tmp_path, out)
    response = answer(q)
    qid = next(k for k, v in q["questions"].items() if v["check"] == "implementation")
    response["answers"][qid].update(basis="missing")
    invalid = review_batch(job, tmp_path, out, responses=response, seal=True)
    assert qid in invalid["invalid"] and len(invalid["questions"][qid]["targets"]) == 2
    assert not list(out.glob("cases/*/prediction"))
    invalid["questions"].clear()
    (out/"queue.json").write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="Changed review queue"):
        review_batch(job, tmp_path, out, seal=True)


def test_batch_no_import_and_independent_materialization(job, tmp_path):
    out = tmp_path/"work"
    job["defaults"]["extract"] = {}
    q = review_batch(job, tmp_path, out)
    assert q["counts"] == {"base": 2}
    q = review_batch(job, tmp_path, out, responses=answer(q))
    assert q["counts"] == {"ready": 1, "candidate": 1}
    assert not list(out.glob("cases/*/prediction"))
    candidate = read(out/"cases/b/effective.json")
    assert candidate["graph"]["dims"]["B"] == 1
    assert read(out/"cases/b/draft.json")["dims"]["B"] == 2
    final = review_batch(job, tmp_path, out, seal=True, responses=answer(q))
    assert final["counts"] == {"prediction": 2}
    assert read(out/"cases/a/prediction/seal.json")["bundle_sha256"] != read(
        out/"cases/b/prediction/seal.json")["bundle_sha256"]
