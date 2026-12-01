from fastapi import File, Form, Query, Request, UploadFile

from .api_models import KbName
from .config import ALLOWED_EXTS, CSRF_HEADER, CSRF_VALUE, MAX_PDF_PAGES, MAX_UPLOAD_BYTES, ServiceError, llm_config, offline
from .store import get_chunk_with_neighbors, list_doc_chunks, list_documents
from .uploads import handle_upload


def check_console_csrf(request: Request):
    if request.headers.get(CSRF_HEADER) != CSRF_VALUE:
        raise ServiceError(403, "csrf_header_missing", "缺少控制台校验请求头")


def register_console_routes(app, settings, mgrs, job_store):
    from . import __version__

    @app.get("/api/v1/status")
    def console_status():
        is_off = offline()
        cfg = llm_config()
        enabled = bool(cfg["enabled"] and not is_off)
        mode = "offline" if is_off else ("llm" if enabled else "extractive")
        model = cfg["model"][:64] if enabled and cfg["model"] else None
        return {
            "version": __version__,
            "offline": is_off,
            "llm": {"enabled": enabled, "model": model, "mode": mode},
            "limits": {
                "max_upload_bytes": MAX_UPLOAD_BYTES,
                "max_pdf_pages": MAX_PDF_PAGES,
                "allowed_ext": list(ALLOWED_EXTS),
            },
            "kbs": {
                "benchmark": mgrs["benchmark"].status_dict(True),
                "playground": mgrs["playground"].status_dict(False),
            },
            "eval_job": job_store.latest(),
        }

    @app.get("/api/v1/documents")
    def list_docs(kb: KbName = Query("benchmark"), limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return list_documents(mgrs[kb].db, limit=limit, offset=offset)

    @app.post("/api/v1/documents/upload", status_code=201)
    def upload_document(request: Request, file: UploadFile = File(...), kb: str = Form("playground")):
        check_console_csrf(request)
        try:
            mgr = mgrs["playground"] if kb == "playground" else mgrs["benchmark"]
            out = handle_upload(mgr.db, file.filename or "", file.file, kb=kb)
            mgr.mark_stale()
            return out
        finally:
            file.file.close()

    @app.get("/api/v1/documents/{doc_id}/chunks")
    def document_chunks(doc_id: str, kb: KbName = Query("benchmark"),
                        limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return list_doc_chunks(mgrs[kb].db, doc_id, limit=limit, offset=offset)

    @app.get("/api/v1/chunks/{chunk_id}")
    def read_chunk(chunk_id: str, kb: KbName = Query("benchmark")):
        return get_chunk_with_neighbors(mgrs[kb].db, chunk_id)
