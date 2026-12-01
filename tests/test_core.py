import os
import sys
import types
from pathlib import Path

import httpx
import numpy as np
import pytest

from rag_eval_gate.bm25 import Bm25Index
from rag_eval_gate.chunker import split_markdown
from rag_eval_gate.config import STRATEGIES, ServiceError, Settings, local_path
from rag_eval_gate.db import init_db
from rag_eval_gate.embedders import Bge, Lsa, OpenAICompat, get_embedder, normalized
from rag_eval_gate.index_cache import build_index
from rag_eval_gate.ingest import ingest_path, ingest_text
from rag_eval_gate.rerankers import BgeReranker, Overlap, get_reranker
from rag_eval_gate.retrieval import rrf_fuse, search
from rag_eval_gate.textproc import tokenize

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_chunker_headings_and_fences():
    md = "# 主标题\n```python\n# 代码注释不是标题\n```\n正文第一句。\n\n## 子标题\n" + ("长内容片段" * 130)
    drafts = split_markdown(md, "fallback")
    assert drafts[0].heading_path == "主标题"
    assert "# 代码注释不是标题" in drafts[0].text
    assert drafts[1].heading_path == "主标题 > 子标题"


def test_chunker_overlap_and_empty():
    md = "# 章节\n" + ("切块文本内容" * 160)
    drafts = split_markdown(md, "fallback")
    assert len(drafts) >= 2 and drafts[0].text[-80:] == drafts[1].text[:80]
    assert split_markdown("   \n# 仅标题\n  ", "empty") == []


def test_tokenize_and_bm25_scoring():
    assert tokenize("FastAPI 依赖注入") == ["fastapi", "依赖", "赖注", "注入"]
    idx = Bm25Index.build([tokenize("FastAPI Depends 依赖注入"), tokenize("Docker bridge 网桥"), []])
    scores = idx.scores(tokenize("Depends 依赖"))
    assert scores[0] > scores[1] == 0.0


def test_bm25_zero_average_guard():
    empty_idx = Bm25Index.build([[]])
    assert (empty_idx.scores(["test"]) == 0.0).all()


def test_rrf_fuse_scores():
    fused = rrf_fuse([[0, 1], [1, 2]], k=60)
    assert pytest.approx(fused[1], rel=1e-6) == 1 / 62 + 1 / 61


def test_search_empty_db_and_invalid_args(tmp_path):
    db = tmp_path / "empty.db"
    init_db(db)
    cache = build_index(db, Settings(root=tmp_path, db=db, embed_backend="lsa"))
    res = search(cache, "任何问题", strategy="hybrid_rerank", top_k=5)
    assert res.refused is True and res.hits == []
    with pytest.raises(ValueError):
        search(cache, "   ", strategy="hybrid", top_k=5)
    with pytest.raises(ValueError):
        search(cache, "ok", strategy="unknown", top_k=5)


def test_lsa_determinism_and_empty():
    lsa_empty = Lsa([])
    assert lsa_empty.dim == 1 and lsa_empty.embed([]).shape == (0, 1)
    a = Lsa(["FastAPI Depends 依赖注入", "Docker 网络桥接"])
    b = Lsa(["FastAPI Depends 依赖注入", "Docker 网络桥接"])
    assert a.model_id == b.model_id and np.allclose(a.embed(["依赖注入"]), b.embed(["依赖注入"]))


def test_normalized_and_bge_empty():
    assert Bge().embed([]).shape == (0, 512)
    with pytest.raises(ValueError):
        normalized([[1.0, float("nan")]], 1, 2)
    with pytest.raises(ValueError):
        normalized([[1.0, 2.0]], 1, 3)
    with pytest.raises(ValueError):
        get_embedder("invalid", ["x"])


def test_openai_compat_mock_transport(monkeypatch):
    monkeypatch.setenv("RAG_OPENAI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("RAG_OPENAI_MODEL", "text-embed-mock")
    monkeypatch.setenv("RAG_OPENAI_API_KEY", "sk-test")

    def handler(request):
        assert request.headers["Authorization"] == "Bearer sk-test"
        return httpx.Response(200, json={"data": [{"index": 1, "embedding": [0.0, 3.0, 4.0]},
                                                  {"index": 0, "embedding": [3.0, 4.0, 0.0]}]})

    client = OpenAICompat(transport=httpx.MockTransport(handler))
    vecs = client.embed(["hello", "world"])
    assert vecs.shape == (2, 3) and np.isclose(np.linalg.norm(vecs[0]), 1.0)


def test_openai_compat_offline_blocked(monkeypatch):
    monkeypatch.setenv("RAG_OPENAI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("RAG_OPENAI_MODEL", "text-embed-mock")
    monkeypatch.setenv("RAG_OFFLINE", "1")
    with pytest.raises(ValueError):
        OpenAICompat().embed(["blocked"])


def test_bge_reranker_lazy_loading(monkeypatch):
    calls = []

    class FakeCrossEncoder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def rerank(self, query, texts):
            return [2.0 for _ in texts]

    fake_ce_mod = types.ModuleType("fastembed.rerank.cross_encoder")
    fake_ce_mod.TextCrossEncoder = FakeCrossEncoder
    fake_rerank_mod = types.ModuleType("fastembed.rerank")
    fake_rerank_mod.cross_encoder = fake_ce_mod
    monkeypatch.setitem(sys.modules, "fastembed.rerank", fake_rerank_mod)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_ce_mod)

    reranker = BgeReranker()
    assert calls == [] and reranker.score("q", []) == [] and calls == []
    assert reranker.score("q", ["d1", "d2"]) == [2.0, 2.0] and len(calls) == 1
    assert 0.8 < reranker.signal(2.0) < 0.9
    assert isinstance(get_reranker("overlap"), Overlap)
    monkeypatch.setenv("RAG_OFFLINE", "0")
    assert isinstance(get_reranker("bge"), BgeReranker)
    with pytest.raises(ValueError):
        get_reranker("bad")


def test_ingest_idempotent_and_409(tmp_path):
    db = tmp_path / "rag.db"
    init_db(db)
    first = ingest_path(db, "tests/fixtures/mini_corpus", root=FIXTURES.parents[1])
    second = ingest_path(db, "tests/fixtures/mini_corpus", root=FIXTURES.parents[1])
    assert sum(r["n_chunks"] for r in first) >= 6 and all(r["skipped"] is True for r in second)
    with pytest.raises(ServiceError) as exc_info:
        ingest_text(db, "tests/fixtures/mini_corpus/fastapi_deps.md", "dup", "正文", on_duplicate="error")
    assert exc_info.value.status == 409
    with pytest.raises(ValueError):
        ingest_text(db, "../escape.md", "bad", "正文")
    with pytest.raises(ValueError):
        local_path(tmp_path, "../escape.md")


def test_embed_cache_100_percent_hit(tmp_path):
    db = tmp_path / "cache.db"
    init_db(db)
    settings = Settings(root=FIXTURES.parents[1], db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=settings.root)
    cache1 = build_index(db, settings)
    assert cache1.stats["cache_hits"] == 0 and cache1.stats["cache_misses"] == len(cache1.chunks)
    cache2 = build_index(db, settings)
    assert cache2.stats["cache_hits"] == len(cache2.chunks) and cache2.stats["cache_misses"] == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_all_four_strategies_offline(tmp_path, strategy):
    db = tmp_path / f"{strategy}.db"
    init_db(db)
    settings = Settings(root=FIXTURES.parents[1], db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=settings.root)
    cache = build_index(db, settings)
    res = search(cache, "FastAPI Depends 依赖注入 yield 清理", strategy=strategy, top_k=3)
    assert len(res.hits) >= 1 and res.hits[0]["chunk_id"]
