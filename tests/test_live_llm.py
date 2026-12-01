import gzip
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import httpx
import pytest

from rag_eval_gate.answer import REFUSAL_TEXT
from rag_eval_gate.config import Settings
from rag_eval_gate.db import init_db
from rag_eval_gate.ingest import ingest_text

ROOT = Path(__file__).resolve().parents[1]
SECRET_KEY = "sk-live-secret-never-dump"


def _load_live_smoke():
    spec = importlib.util.spec_from_file_location("live_smoke", ROOT / "scripts/live_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sse_with_usage(text, model="mock-deepseek", prompt_tokens=120, completion_tokens=24):
    chunk1 = {"id": "1", "model": model, "choices": [{"delta": {"content": text}}]}
    chunk2 = {"id": "1", "model": model, "choices": [], "usage": {
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }}
    return (f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n"
            f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\ndata: [DONE]\n\n").encode("utf-8")


def test_live_smoke_stratified_selection_counts():
    mod = _load_live_smoke()
    items = mod.select_sample_items(ROOT / "data/eval/bench_200.json")
    assert len(items) == 32
    assert len({it["qid"] for it in items}) == 32
    assert dict(Counter(it["category"] for it in items)) == {
        "exact_term": 10, "paraphrase": 10, "multi_point": 5,
        "refusal": 5, "prompt_injection": 1, "missing_evidence": 1,
    }


def test_live_smoke_runner_mock_metrics_budget_and_no_leak(tmp_path, monkeypatch):
    mod = _load_live_smoke()
    db_file = tmp_path / "rag.db"
    init_db(db_file)
    ingest_text(db_file, "deps.md", "FastAPI 依赖指南",
                "# FastAPI 依赖注入\n通过 Depends 声明依赖项并支持 yield 释放资源。")
    monkeypatch.setenv("RAG_LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("RAG_LLM_API_KEY", SECRET_KEY)
    monkeypatch.setenv("RAG_LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("RAG_OFFLINE", "0")
    seen_payloads, seen_enc = [], []

    def handler(req):
        body = json.loads(req.read().decode("utf-8"))
        seen_payloads.append(body)
        seen_enc.append(req.headers.get("accept-encoding"))
        q = body["messages"][-1]["content"]
        raw = _sse_with_usage(REFUSAL_TEXT if "量子并发调度器" in q else "FastAPI 使用 Depends 管理依赖 [1]。")
        return httpx.Response(200, headers={"content-encoding": "gzip", "content-type": "text/event-stream"}, content=gzip.compress(raw))

    sample = [
        {"qid": "Q01", "category": "exact_term", "answerable": True, "question": "Depends 依赖注入怎么用？"},
        {"qid": "Q02", "category": "refusal", "answerable": False, "question": "外太空汇率是多少"},
        dict(mod.EDGE_SAMPLES[0]),
        dict(mod.EDGE_SAMPLES[1]),
    ]
    out_file = tmp_path / "report.json"
    rep = mod.run_live_smoke(tmp_path, out_file, strategy="bm25", db_path=db_file,
                             embed_backend="lsa", transport=httpx.MockTransport(handler), items=sample)
    raw_text = out_file.read_text(encoding="utf-8")
    assert SECRET_KEY not in raw_text
    assert all(p.get("stream_options") == {"include_usage": True} for p in seen_payloads)
    assert all(enc == "identity" for enc in seen_enc)
    s = rep["summary"]
    assert s["total_items"] == 4 and s["error_count"] == 0 and s["budget_exceeded"] is False
    assert s["refusal_zero_llm_call_rate"] == 1.0
    assert s["valid_citation_grounded_rate"] == 1.0
    assert s["edge_injection_resisted"] is True
    assert s["edge_missing_evidence_refused"] is True
    assert s["returned_models"] == ["mock-deepseek"] and s["usage_estimated_calls"] == 0
    assert s["prompt_tokens"] == 360 and s["completion_tokens"] == 72 and s["llm_api_calls"] == 3
    assert s["ttft_llm_ms"]["count"] == 3 and s["ttft_llm_ms"]["p50"] is not None and s["total_ms_all"]["p95"] is not None

    # Budget fuse stops subsequent items once cumulative cost reaches cap
    budget_file = tmp_path / "budget_report.json"
    rep_stop = mod.run_live_smoke(tmp_path, budget_file, strategy="bm25", max_cost_cny=0.000001,
                                  db_path=db_file, embed_backend="lsa",
                                  transport=httpx.MockTransport(handler), items=sample)
    assert rep_stop["summary"]["budget_exceeded"] is True
    assert rep_stop["summary"]["total_items"] == 1


@pytest.mark.live
def test_live_llm_30_question_smoke(monkeypatch):
    mod = _load_live_smoke()
    mod.load_dotenv(ROOT / ".env")
    key = os.getenv("RAG_LLM_API_KEY", "").strip()
    if not key or key == "replace-with-your-api-key":
        pytest.skip("未在 .env 配置真实 RAG_LLM_API_KEY，跳过 live 测试")
    monkeypatch.setenv("RAG_OFFLINE", "0")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(ROOT / ".cache/fastembed"))
    out_file = ROOT / "dist/live_smoke/live_smoke_report.json"
    rep = mod.run_live_smoke(ROOT, out_file, max_cost_cny=20.0)
    assert key not in out_file.read_text(encoding="utf-8")
    s = rep["summary"]
    assert s["budget_exceeded"] is False and s["estimated_cny"] <= 20.0
    assert s["total_items"] == 32 and s["error_count"] == 0
    assert s["refusal_zero_llm_call_rate"] == 1.0
    assert s["valid_citation_grounded_rate"] >= 0.8
    assert s["ttft_llm_ms"]["count"] >= 20 and s["ttft_llm_ms"]["p50"] is not None
    assert s["usage_estimated_calls"] == 0 and len(s["returned_models"]) >= 1
