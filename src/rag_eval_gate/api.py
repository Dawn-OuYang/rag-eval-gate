import threading
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, Query, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from . import __version__
from .answer import answer_question, iter_sse
from .api_console import register_console_routes
from .api_eval import register_eval_routes
from .api_models import AskRequest, DocumentCreate, EvalRunRequest, KbName, RebuildRequest, SearchRequest
from .config import ServiceError, load_settings, local_path
from .db import init_db
from .evaluator import run_eval
from .index_cache import IndexManager
from .ingest import ingest_text
from .jobs import JobStore
from .retrieval import search
from .store import db_counts, delete_document, get_doc_titles, get_document, get_run
from .webapp import mount_web


def _register_handlers(app):
    @app.exception_handler(ServiceError)
    def handle_service_error(_req, exc):
        return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": str(exc)}})

    @app.exception_handler(ValueError)
    def handle_value_error(_req, exc):
        return JSONResponse(status_code=400, content={"error": {"code": "bad_request", "message": str(exc)}})


def _enrich_hits(db, res):
    titles = get_doc_titles(db, [h["doc_id"] for h in res.hits])
    enriched = [{**h, "doc_title": titles.get(h["doc_id"], ""), "score": float(h["score"])} for h in res.hits]
    return replace(res, hits=enriched, refused=bool(res.refused), refusal_signal=float(res.refusal_signal))


def _register_core_routes(app, settings, mgrs):
    bench_mgr = mgrs["benchmark"]

    @app.get("/api/v1/health")
    def health():
        snap = bench_mgr.snapshot
        return {
            "status": "ok",
            "index_loaded": snap is not None,
            "chunk_count": snap.manifest["chunk_count"] if snap else 0,
            "embed_model_id": snap.manifest["embed_model_id"] if snap else None,
            "version": __version__,
        }

    @app.post("/api/v1/documents", status_code=201)
    def create_document(body: DocumentCreate):
        return ingest_text(settings.db, body.source_path, body.title, body.text, body.license)

    @app.get("/api/v1/documents/{doc_id}")
    def read_document(doc_id: str, kb: KbName | None = Query(None)):
        return get_document(mgrs[kb or "benchmark"].db, doc_id)

    @app.delete("/api/v1/documents/{doc_id}", status_code=204)
    def remove_document(doc_id: str, kb: KbName | None = Query(None)):
        if kb == "benchmark":
            raise ServiceError(403, "kb_readonly", "基准库只读，不能删除")
        target = mgrs[kb or "benchmark"]
        delete_document(target.db, doc_id)
        if kb == "playground":
            target.mark_stale()
        return Response(status_code=204)

    @app.post("/api/v1/index/rebuild")
    def rebuild_index(body: RebuildRequest = RebuildRequest()):
        snap = mgrs[body.kb or "benchmark"].rebuild(body.embed_backend)
        return {
            "chunk_count": snap.manifest["chunk_count"],
            "cache_hits": snap.stats["cache_hits"],
            "cache_misses": snap.stats["cache_misses"],
            "index_sha256": snap.manifest["index_sha256"],
        }


def _register_query_routes(app, mgrs, llm_transport):
    @app.post("/api/v1/search")
    def search_docs(body: SearchRequest):
        target = mgrs[body.kb or "benchmark"]
        cache = target.get_index()
        return _enrich_hits(target.db, search(cache, body.query, body.strategy, body.top_k)).public()

    @app.post("/api/v1/ask")
    def ask_docs(body: AskRequest):
        target = mgrs[body.kb or "benchmark"]
        cache = target.get_index()
        full_texts = {c.chunk_id: c.text for c in cache.chunks}

        def run_search():
            return _enrich_hits(target.db, search(cache, body.query, body.strategy, body.top_k))

        if body.stream:
            return StreamingResponse(
                iter_sse(run_search, body.query, full_texts, body.answer_mode, body.strategy, llm_transport),
                media_type="text/event-stream",
            )
        return answer_question(run_search(), body.query, full_texts, body.answer_mode, body.strategy, llm_transport)


def _register_eval_v1_routes(app, settings, bench_mgr):
    @app.post("/api/v1/eval/runs", status_code=201)
    def trigger_eval(body: EvalRunRequest):
        cache = bench_mgr.get_index()
        pol_path = local_path(settings.root, body.policy_path)
        out_path = local_path(settings.root, body.out_dir)
        if not bench_mgr.eval_lock.acquire(blocking=False):
            raise ServiceError(409, "eval_busy", "已有评测任务正在运行")
        try:
            out = run_eval(settings, body.strategy, body.top_k, str(pol_path), str(out_path), cache=cache)
            return {"run_id": out["run_id"], "decision": out["decision"]["decision"],
                    "metrics": out["metrics"], "bundle_path": out["bundle_path"]}
        finally:
            bench_mgr.eval_lock.release()

    @app.get("/api/v1/eval/runs/{run_id}")
    def read_run(run_id: str):
        return get_run(settings.db, run_id)

    @app.get("/api/v1/eval/runs/{run_id}/bundle")
    def download_bundle(run_id: str):
        record = get_run(settings.db, run_id)
        bundle_file = Path(record["bundle_path"])
        if not bundle_file.exists():
            raise ServiceError(404, "bundle_missing", "证据包文件不存在")
        return FileResponse(bundle_file, media_type="application/zip", filename=bundle_file.name)


def _preload_worker(mgrs):
    try:
        snap = mgrs["benchmark"].rebuild()
        if snap.chunks:
            snap.embedder.query("预热")
            snap.reranker.score("预热", [snap.chunks[0].passage])
    except Exception:
        pass
    try:
        if db_counts(mgrs["playground"].db)[1] > 0:
            mgrs["playground"].rebuild()
    except Exception:
        pass


def create_app(settings=None, preload=False, llm_transport=None):
    cfg = settings or load_settings()
    init_db(cfg.db)
    init_db(cfg.playground_db)
    bench_mgr = IndexManager(cfg, db=cfg.db)
    pg_mgr = IndexManager(cfg, db=cfg.playground_db)
    mgrs = {"benchmark": bench_mgr, "playground": pg_mgr}
    job_store = JobStore()
    app = FastAPI(title="rag-eval-gate", version=__version__)
    app.state.settings = cfg
    app.state.manager = bench_mgr
    app.state.managers = mgrs
    app.state.job_store = job_store
    _register_handlers(app)
    _register_core_routes(app, cfg, mgrs)
    _register_query_routes(app, mgrs, llm_transport)
    _register_eval_v1_routes(app, cfg, bench_mgr)
    register_console_routes(app, cfg, mgrs, job_store)
    register_eval_routes(app, cfg, bench_mgr, job_store)
    mount_web(app)
    if preload:
        threading.Thread(target=_preload_worker, args=(mgrs,), daemon=True).start()
    return app
