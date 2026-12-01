import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_eval_gate.api import create_app
from rag_eval_gate.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def _make_client(tmp_path):
    settings = Settings(root=ROOT, db=tmp_path / "api.db", embed_backend="lsa")
    return TestClient(create_app(settings)), settings


def test_api_health_unloaded(tmp_path):
    client, _ = _make_client(tmp_path)
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["index_loaded"] is False


@pytest.mark.parametrize("endpoint", ["/api/v1/search", "/api/v1/ask"])
def test_api_query_unloaded_503(tmp_path, endpoint):
    client, _ = _make_client(tmp_path)
    resp = client.post(endpoint, json={"query": "Depends"})
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "index_unloaded"


def test_api_documents_validation_and_crud(tmp_path):
    client, _ = _make_client(tmp_path)
    assert client.post("/api/v1/documents", json={"title": "", "text": "a", "source_path": "a.md"}).status_code == 422
    assert client.post("/api/v1/documents", json={"title": "x", "text": "正文", "source_path": "../x.md"}).status_code == 400
    created = client.post("/api/v1/documents", json={
        "title": "FastAPI 路由", "text": "# FastAPI 路由\n使用 @app.get 注册路径。", "source_path": "docs/r.md", "license": "MIT",
    })
    assert created.status_code == 201
    doc_id = created.json()["doc_id"]
    assert client.post("/api/v1/documents", json={
        "title": "FastAPI 路由", "text": "# FastAPI 路由\n使用 @app.get 注册路径。", "source_path": "docs/r.md",
    }).status_code == 409
    assert client.get(f"/api/v1/documents/{doc_id}").json()["license"] == "MIT"
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 404


def test_api_rebuild_and_409_busy(tmp_path):
    client, _ = _make_client(tmp_path)
    client.post("/api/v1/documents", json={"title": "Doc", "text": "# Doc\nFastAPI Depends 依赖注入。", "source_path": "d.md"})
    assert client.post("/api/v1/index/rebuild", json={}).status_code == 200
    assert client.get("/api/v1/health").json()["index_loaded"] is True
    mgr = client.app.state.manager
    mgr.rebuild_lock.acquire()
    try:
        assert client.post("/api/v1/index/rebuild", json={}).status_code == 409
    finally:
        mgr.rebuild_lock.release()


def test_api_search_ask_and_sse_order(tmp_path):
    client, _ = _make_client(tmp_path)
    client.post("/api/v1/documents", json={
        "title": "Deps", "text": "# FastAPI\n通过 Depends 声明依赖项并用 yield 管理资源释放。", "source_path": "deps.md",
    })
    client.post("/api/v1/index/rebuild", json={})
    assert len(client.post("/api/v1/search", json={"query": "Depends 依赖", "strategy": "hybrid_rerank"}).json()["hits"]) == 1
    assert client.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "hybrid_rerank"}).json()["refused"] is False
    assert client.post("/api/v1/ask", json={"query": "火星税率是多少", "strategy": "bm25"}).json()["refused"] is True

    with client.stream("POST", "/api/v1/ask", json={"query": "Depends 依赖", "stream": True}) as resp:
        assert resp.status_code == 200
        events, cur = [], None
        for line in resp.iter_lines():
            if line.startswith("event: "):
                cur = line.split("event: ", 1)[1]
            elif line.startswith("data: "):
                events.append((cur, json.loads(line.split("data: ", 1)[1])))
        names = [e[0] for e in events]
        assert names[0] == "hits" and names[-1] == "done"
        tokens = [e[1] for e in events if e[0] == "token"]
        assert tokens and all("text" in tok for tok in tokens)


def test_api_eval_runs_and_bundle_download(tmp_path):
    import shutil
    shutil.copytree(ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    settings = Settings(root=tmp_path, db=tmp_path / "api.db", embed_backend="lsa")
    client = TestClient(create_app(settings))
    for p in sorted((tmp_path / "tests" / "fixtures" / "mini_corpus").glob("*.md")):
        client.post("/api/v1/documents", json={
            "title": p.stem, "text": p.read_text(encoding="utf-8"), "source_path": p.relative_to(tmp_path).as_posix(),
        })
    client.post("/api/v1/index/rebuild", json={})
    assert client.post("/api/v1/eval/runs", json={"policy_path": "../outside.yaml"}).status_code == 400

    mgr = client.app.state.manager
    mgr.eval_lock.acquire()
    try:
        assert client.post("/api/v1/eval/runs", json={"policy_path": "tests/fixtures/policy_mini.yaml"}).status_code == 409
    finally:
        mgr.eval_lock.release()

    run_resp = client.post("/api/v1/eval/runs", json={
        "strategy": "hybrid_rerank", "policy_path": "tests/fixtures/policy_mini.yaml", "out_dir": "dist/test_api",
    })
    assert run_resp.status_code == 201
    run_id = run_resp.json()["run_id"]
    assert client.get(f"/api/v1/eval/runs/{run_id}").status_code == 200
    assert client.get("/api/v1/eval/runs/missing").status_code == 404
    z_resp = client.get(f"/api/v1/eval/runs/{run_id}/bundle")
    assert z_resp.status_code == 200 and z_resp.headers["content-type"] == "application/zip"
    Path(run_resp.json()["bundle_path"]).unlink()
    assert client.get(f"/api/v1/eval/runs/{run_id}/bundle").status_code == 404


def test_api_model_unavailable_and_sse_error(tmp_path, monkeypatch):
    client, _ = _make_client(tmp_path)
    client.post("/api/v1/documents", json={"title": "Doc", "text": "# Doc\nFastAPI Depends。", "source_path": "d.md"})
    client.post("/api/v1/index/rebuild", json={})
    snap = client.app.state.manager.get_index()
    monkeypatch.setattr(snap.reranker, "score", lambda _q, _t: (_ for _ in ()).throw(RuntimeError("boom")))
    assert client.post("/api/v1/search", json={"query": "Depends", "strategy": "hybrid_rerank"}).status_code == 503
    with client.stream("POST", "/api/v1/ask", json={"query": "Depends", "strategy": "hybrid_rerank", "stream": True}) as r:
        body = "".join(r.iter_text())
        assert "event: error" in body and "model_unavailable" in body
