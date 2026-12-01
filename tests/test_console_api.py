import mimetypes
import time
from pathlib import Path

from fastapi.testclient import TestClient

from rag_eval_gate.api import create_app
from rag_eval_gate.config import CSRF_HEADER, CSRF_VALUE, Settings
from rag_eval_gate.webapp import register_mime_types

HEADERS = {CSRF_HEADER: CSRF_VALUE}


def test_openapi_preserves_all_ten_v1_endpoints(tmp_path):
    app = create_app(Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa"))
    paths = app.openapi()["paths"]
    expected = {
        "/api/v1/health": "get",
        "/api/v1/documents": "post",
        "/api/v1/documents/{doc_id}": "get",
        "/api/v1/index/rebuild": "post",
        "/api/v1/search": "post",
        "/api/v1/ask": "post",
        "/api/v1/eval/runs": "post",
        "/api/v1/eval/runs/{run_id}": "get",
        "/api/v1/eval/runs/{run_id}/bundle": "get",
    }
    for path, method in expected.items():
        assert method in paths[path]
    assert "delete" in paths["/api/v1/documents/{doc_id}"]


def test_console_docs_chunks_stale_and_preload(tmp_path):
    register_mime_types()
    assert mimetypes.guess_type("app.js")[0] in ("application/javascript", "text/javascript")

    cfg = Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")
    client = TestClient(create_app(cfg))
    r_up = client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("notes.md", ("# 标题\n" + "长段落内容" * 160).encode("utf-8"), "text/markdown")})
    assert r_up.status_code == 201
    doc_id = r_up.json()["doc_id"]
    assert client.get("/api/v1/status").json()["kbs"]["playground"]["index_state"] == "unloaded"

    assert client.post("/api/v1/index/rebuild", json={"kb": "playground"}).status_code == 200
    assert client.get("/api/v1/status").json()["kbs"]["playground"]["index_state"] == "ready"

    docs = client.get("/api/v1/documents?kb=playground&limit=10&offset=0").json()
    assert docs["total"] == 1 and docs["items"][0]["source_type"] == "md"
    chunks = client.get(f"/api/v1/documents/{doc_id}/chunks?kb=playground").json()
    assert chunks["total"] >= 2
    cid0 = chunks["items"][0]["chunk_id"]
    c0 = client.get(f"/api/v1/chunks/{cid0}?kb=playground").json()
    assert c0["prev_id"] is None and c0["next_id"] == chunks["items"][1]["chunk_id"]

    # Search on playground returns doc_title
    s_res = client.post("/api/v1/search", json={"query": "长段落内容", "strategy": "bm25", "kb": "playground"}).json()
    assert s_res["hits"][0]["doc_title"] == "标题"

    # Benchmark explicit delete returns 403, playground delete transitions index to stale
    assert client.delete(f"/api/v1/documents/{doc_id}?kb=benchmark").status_code == 403
    assert client.delete(f"/api/v1/documents/{doc_id}?kb=playground").status_code == 204
    assert client.get("/api/v1/status").json()["kbs"]["playground"]["index_state"] == "stale"

    # Preload background worker reaches ready on benchmark
    app_pre = create_app(Settings(root=tmp_path / "pre", db=tmp_path / "pre" / "rag.db", embed_backend="lsa"), preload=True)
    c_pre = TestClient(app_pre)
    for _ in range(40):
        if c_pre.get("/api/v1/status").json()["kbs"]["benchmark"]["index_state"] == "ready":
            break
        time.sleep(0.05)
    assert c_pre.get("/api/v1/status").json()["kbs"]["benchmark"]["index_state"] == "ready"
