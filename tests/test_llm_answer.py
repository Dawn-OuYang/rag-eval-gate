import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from rag_eval_gate.answer import REFUSAL_TEXT
from rag_eval_gate.api import create_app
from rag_eval_gate.config import Settings

SECRET_KEY = "sk-secret-never-leak"


def _parse_sse(text):
    events, cur = [], None
    for line in text.splitlines():
        if line.startswith("event: "):
            cur = line.split("event: ", 1)[1]
        elif line.startswith("data: "):
            events.append((cur, json.loads(line.split("data: ", 1)[1])))
    return events


def _sse_body(chunks):
    lines = [f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}\n\n' for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _setup_client(tmp_path, monkeypatch, transport=None, set_llm=True, offline="0"):
    monkeypatch.setenv("RAG_OFFLINE", offline)
    if set_llm:
        monkeypatch.setenv("RAG_LLM_BASE_URL", "https://llm.example.test/v1")
        monkeypatch.setenv("RAG_LLM_API_KEY", SECRET_KEY)
        monkeypatch.setenv("RAG_LLM_MODEL", "mock-chat")
    cfg = Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")
    client = TestClient(create_app(cfg, llm_transport=transport))
    client.post("/api/v1/documents", json={
        "title": "FastAPI 依赖指南",
        "text": "# FastAPI 依赖注入\n通过 Depends 声明依赖项并支持 yield 释放资源。",
        "source_path": "deps.md",
    })
    client.post("/api/v1/index/rebuild", json={})
    return client


def test_llm_streaming_and_citations_and_no_key_leak(tmp_path, monkeypatch):
    seen_calls = []

    def handler(req):
        seen_calls.append(req.url.path)
        return httpx.Response(200, content=_sse_body(["FastAPI 使用 ", "Depends 管理依赖 [1]。"]))

    client = _setup_client(tmp_path, monkeypatch, transport=httpx.MockTransport(handler))
    st = client.get("/api/v1/status").json()
    assert st["llm"] == {"enabled": True, "model": "mock-chat", "mode": "llm"}
    assert SECRET_KEY not in json.dumps(st)

    with client.stream("POST", "/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25", "stream": True}) as resp:
        raw = "".join(resp.iter_text())
    assert SECRET_KEY not in raw and len(seen_calls) == 1
    events = _parse_sse(raw)
    names = [n for n, _ in events]
    assert names[:2] == ["hits", "meta"] and names[-1] == "done"
    assert events[1][1]["mode"] == "llm"
    assert events[-1][1]["grounded"] is True and len(events[-1][1]["citations"]) == 1


def test_llm_no_key_v1_exact_and_offline_and_retrieval_refusal(tmp_path, monkeypatch):
    calls = []
    client_no_key = _setup_client(tmp_path, monkeypatch, set_llm=False, offline="0")
    r_v1 = client_no_key.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25"}).json()
    assert r_v1["mode"] == "extractive" and r_v1["fallback_reason"] == "no_key" and r_v1["grounded"] is True

    client_off = _setup_client(tmp_path / "off", monkeypatch,
                               transport=httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200)),
                               set_llm=True, offline="1")
    r_off = client_off.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25"}).json()
    assert r_off["mode"] == "extractive" and r_off["fallback_reason"] == "offline" and calls == []

    client_ref = _setup_client(tmp_path / "ref", monkeypatch,
                               transport=httpx.MockTransport(lambda req: calls.append(req) or httpx.Response(200)),
                               set_llm=True, offline="0")
    r_ref = client_ref.post("/api/v1/ask", json={"query": "外太空汇率是多少", "strategy": "bm25"}).json()
    assert r_ref["refused"] is True and r_ref["refusal_source"] == "retrieval" and calls == []


def test_llm_fallbacks_midstream_interrupt_and_refusal_guard(tmp_path, monkeypatch):
    # Pre-first-token failure -> clean fallback to extractive
    c_fail = _setup_client(tmp_path / "f1", monkeypatch,
                           transport=httpx.MockTransport(lambda _: httpx.Response(500, text=SECRET_KEY)))
    with c_fail.stream("POST", "/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25", "stream": True}) as resp:
        raw = "".join(resp.iter_text())
    assert SECRET_KEY not in raw
    evs = _parse_sse(raw)
    assert evs[1][1]["mode"] == "extractive" and evs[1][1]["fallback_reason"] == "llm_unavailable" and evs[-1][0] == "done"

    # Mid-stream failure after first token -> error event
    class MidFailStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n'
            raise RuntimeError(f"boom {SECRET_KEY}")

    c_mid = _setup_client(tmp_path / "f2", monkeypatch,
                          transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=MidFailStream())))
    with c_mid.stream("POST", "/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25", "stream": True}) as resp:
        raw_mid = "".join(resp.iter_text())
    assert SECRET_KEY not in raw_mid
    evs_mid = _parse_sse(raw_mid)
    assert evs_mid[-1][0] == "error" and evs_mid[-1][1]["code"] == "llm_stream_interrupted"

    # Out-of-range citation [99] -> grounded=false
    c_oob = _setup_client(tmp_path / "f3", monkeypatch,
                          transport=httpx.MockTransport(lambda _: httpx.Response(200, content=_sse_body(["Answer [99]"]))))
    res_oob = c_oob.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25"}).json()
    assert res_oob["grounded"] is False and res_oob["citations"] == []

    # LLM outputs refusal sentence -> refused=true, refusal_source='llm'
    c_lref = _setup_client(tmp_path / "f4", monkeypatch,
                           transport=httpx.MockTransport(lambda _: httpx.Response(200, content=_sse_body([REFUSAL_TEXT]))))
    res_lref = c_lref.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25"}).json()
    assert res_lref["refused"] is True and res_lref["refusal_source"] == "llm" and res_lref["grounded"] is None
