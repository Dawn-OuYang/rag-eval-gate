import json
import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from rag_eval_gate.api import create_app
from rag_eval_gate.config import CSRF_HEADER, CSRF_VALUE, Settings
from rag_eval_gate.diagnosis import classify_item
from rag_eval_gate.evaluator import run_eval
from rag_eval_gate.ingest import ingest_path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {CSRF_HEADER: CSRF_VALUE}


def test_classify_item_all_six_failure_classes():
    assert classify_item({"error": "boom", "answerable": True, "refused": True, "gold_hit_ranks": []})[1] == "exec_error"
    assert classify_item({"answerable": True, "refused": False, "gold_hit_ranks": [1]}, gold_stale=True)[1] == "gold_stale"
    assert classify_item({"answerable": False, "refused": False})[1] == "missed_refusal"
    assert classify_item({"answerable": True, "refused": True, "gold_hit_ranks": [None]})[1] == "false_refusal"
    assert classify_item({"answerable": True, "refused": False, "gold_hit_ranks": [None, None]})[1] == "retrieval_miss"
    assert classify_item({"answerable": True, "refused": False, "gold_hit_ranks": [1, None]})[1] == "partial_recall"
    assert classify_item({"answerable": True, "refused": False, "gold_hit_ranks": [1, 2]})[1] == "ok"


def _prep_eval_workspace(tmp_path):
    shutil.copytree(ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    (tmp_path / "policies").mkdir()
    pol_text = (tmp_path / "tests/fixtures/policy_mini.yaml").read_text(encoding="utf-8")
    (tmp_path / "policies/default.yaml").write_text(pol_text, encoding="utf-8", newline="\n")
    cfg = Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")
    client = TestClient(create_app(cfg))
    ingest_path(cfg.db, "tests/fixtures/mini_corpus", root=tmp_path)
    client.post("/api/v1/index/rebuild", json={})
    return cfg, client


def test_eval_board_grouping_diagnosis_and_replay(tmp_path):
    cfg, client = _prep_eval_workspace(tmp_path)
    # Run 2 strategies in group 1 and 1 strategy with distinct policy in group 2
    r_bm = client.post("/api/v1/eval/runs", json={"strategy": "bm25", "policy_path": "policies/default.yaml", "out_dir": "dist/e"}).json()
    client.post("/api/v1/eval/runs", json={"strategy": "hybrid_rerank", "policy_path": "policies/default.yaml", "out_dir": "dist/e"}).json()

    pol_alt = tmp_path / "policies/alt.yaml"
    pol_alt.write_text((tmp_path / "policies/default.yaml").read_text(encoding="utf-8").replace("0.7", "0.65"), encoding="utf-8", newline="\n")
    r_alt = client.post("/api/v1/eval/runs", json={"strategy": "vector", "policy_path": "policies/alt.yaml", "out_dir": "dist/e"}).json()

    runs_res = client.get("/api/v1/eval/runs").json()
    assert len(runs_res["groups"]) == 2
    assert runs_res["groups"][0]["group_key"] == runs_res["default_group_key"]
    assert runs_res["groups"][0]["n_strategies"] == 2

    rid = r_bm["run_id"]
    assert client.get(f"/api/v1/eval/runs/{rid}/report").json()["run_id"] == rid
    assert client.post(f"/api/v1/eval/runs/{rid}/verify").json()["exit_code"] == 0

    items_all = client.get(f"/api/v1/eval/runs/{rid}/items?only_failed=false").json()
    assert items_all["alignment"] == {"dataset": "ok", "index": "same"} and items_all["total"] == 12
    detail = client.get(f"/api/v1/eval/runs/{rid}/items/M001").json()
    assert detail["question"] and len(detail["gold"][0]["located"]) >= 1
    replay = client.post(f"/api/v1/eval/runs/{rid}/items/M001/replay").json()
    assert set(replay["strategies"]) == {"bm25", "vector", "hybrid", "hybrid_rerank"} and len(replay["gold_verdicts"]) == 1

    # Missing chunk & dataset mismatch degradation
    doc_id = detail["retrieved"][0]["doc_id"]
    client.delete(f"/api/v1/documents/{doc_id}")
    det_after = client.get(f"/api/v1/eval/runs/{rid}/items/M001").json()
    assert any(r["state"] == "missing" for r in det_after["retrieved"])

    (tmp_path / "tests/fixtures/mini_bench.json").write_text(json.dumps({"version": "bench-v2", "items": []}), encoding="utf-8")
    det_mis = client.get(f"/api/v1/eval/runs/{r_alt['run_id']}/items/M001").json()
    assert det_mis["alignment"]["dataset"] == "mismatch" and det_mis["question"] is None
    assert client.post(f"/api/v1/eval/runs/{r_alt['run_id']}/items/M001/replay").status_code == 409


def test_eval_jobs_progress_and_cancel(tmp_path, monkeypatch):
    cfg, client = _prep_eval_workspace(tmp_path)
    assert client.post("/api/v1/eval/jobs", json={"strategy": "bm25"}).status_code == 403
    j_resp = client.post("/api/v1/eval/jobs", headers=HEADERS, json={"strategy": "bm25", "top_k": 5})
    assert j_resp.status_code == 202
    jid = j_resp.json()["job_id"]
    for _ in range(50):
        st = client.get(f"/api/v1/eval/jobs/{jid}").json()
        if st["state"] == "succeeded":
            break
        time.sleep(0.05)
    assert st["state"] == "succeeded" and st["done"] == 12 and st["total"] == 12
    assert client.post(f"/api/v1/eval/jobs/{jid}/cancel", headers=HEADERS).status_code == 409

    # Test cooperative cancel produces no zip and no eval_runs increase
    before_runs = client.get("/api/v1/eval/runs").json()["total"]
    orig_eval = run_eval

    def slow_eval(*args, **kwargs):
        on_item = kwargs.get("on_item")

        def wrapped(done, total):
            time.sleep(0.05)
            if on_item:
                on_item(done, total)

        kwargs["on_item"] = wrapped
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr("rag_eval_gate.jobs.run_eval", slow_eval)
    j2 = client.post("/api/v1/eval/jobs", headers=HEADERS, json={"strategy": "bm25"}).json()["job_id"]
    assert client.post(f"/api/v1/eval/jobs/{j2}/cancel", headers=HEADERS).status_code == 202
    for _ in range(50):
        st2 = client.get(f"/api/v1/eval/jobs/{j2}").json()
        if st2["state"] == "cancelled":
            break
        time.sleep(0.05)
    assert st2["state"] == "cancelled"
    assert client.get("/api/v1/eval/runs").json()["total"] == before_runs
    # Can start another job immediately after cancel
    j3 = client.post("/api/v1/eval/jobs", headers=HEADERS, json={"strategy": "bm25"})
    assert j3.status_code == 202
