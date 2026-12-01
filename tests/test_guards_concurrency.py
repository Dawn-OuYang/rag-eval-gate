from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_eval_gate.bench import BenchItem
from rag_eval_gate.config import Settings
from rag_eval_gate.db import init_db
from rag_eval_gate.gitinfo import git_state
from rag_eval_gate.guards import find_question_leaks
from rag_eval_gate.index_cache import IndexManager
from rag_eval_gate.ingest import ingest_path
from rag_eval_gate.retrieval import search
from rag_eval_gate.store import Chunk

ROOT = Path(__file__).resolve().parents[1]


def test_leak_guard_positive_and_negative():
    chunks = [Chunk("c1", "d1", "Title", "FastAPI 使用 Depends 实现依赖注入功能。", "sha1")]
    clean = [BenchItem("Q1", "exact_term", "FastAPI 如何声明依赖注入", True, ({"doc_id": "d1", "anchor": "Depends 实现依赖注入"},))]
    assert find_question_leaks(chunks, clean) == []
    leaked = [BenchItem("Q2", "exact_term", "Depends 实现依赖注入", True, ({"doc_id": "d1", "anchor": "Depends 实现依赖注入"},))]
    assert find_question_leaks(chunks, leaked) == [("Q2", "c1")]


def test_concurrent_search_during_rebuild(tmp_path):
    db = tmp_path / "conc.db"
    init_db(db)
    settings = Settings(root=ROOT, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=ROOT)
    mgr = IndexManager(settings)
    mgr.rebuild("lsa")

    def query_worker(n):
        for _ in range(15):
            res = search(mgr.get_index(), f"FastAPI Depends Docker WAL {n % 3}", strategy="hybrid_rerank", top_k=3)
            assert len(res.hits) >= 1

    def rebuild_worker():
        for _ in range(4):
            mgr.rebuild("lsa")

    with ThreadPoolExecutor(max_workers=9) as pool:
        futures = [pool.submit(query_worker, i) for i in range(8)]
        futures.append(pool.submit(rebuild_worker))
        for fut in futures:
            fut.result()


def test_git_state_fallback(tmp_path):
    commit, dirty = git_state(tmp_path)
    assert commit == "unknown" and dirty is True
    repo_commit, _ = git_state(ROOT)
    assert isinstance(repo_commit, str)
