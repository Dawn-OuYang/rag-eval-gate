import threading
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from .bm25 import Bm25Index
from .config import CHUNK_SIZE, OVERLAP, ServiceError
from .db import connect
from .embed_cache import embed_with_cache
from .embedders import get_embedder
from .rerankers import get_reranker
from .store import db_counts, load_chunks
from .textproc import sha, tokenize


@dataclass(frozen=True)
class IndexCache:
    chunks: tuple
    vectors: np.ndarray
    bm25: Bm25Index
    embedder: object
    reranker: object
    manifest: dict
    stats: dict


def build_index(db, settings, backend=None):
    with closing(connect(db)) as conn:
        conn.execute("BEGIN")
        chunks = load_chunks(conn)
        count = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    texts = [chunk.passage for chunk in chunks]
    try:
        embedder = get_embedder(backend or settings.embed_backend, texts)
        vectors, stats = embed_with_cache(db, embedder, texts)
        reranker = get_reranker("bge")
    except Exception as exc:
        raise ServiceError(503, "model_unavailable", f"模型或向量缓存不可用: {exc}") from exc
    vectors.setflags(write=False)
    digest = sha("".join(f"{c.chunk_id}:{c.text_sha}\n" for c in chunks))
    manifest = dict(doc_count=count, chunk_count=len(chunks), index_sha256=digest,
                    embed_model_id=embedder.model_id, dim=vectors.shape[1],
                    rerank_model_id=reranker.model_id, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
    return IndexCache(chunks, vectors, Bm25Index([tokenize(t) for t in texts]),
                      embedder, reranker, manifest, stats)


class IndexManager:
    def __init__(self, settings, db=None):
        self.settings = settings
        self.db = db or settings.db
        self.snapshot = None
        self.stale = False
        self.loading = False
        self.last_error = None
        self.rebuild_lock = threading.Lock()
        self.eval_lock = threading.Lock()

    def mark_stale(self):
        self.stale = True

    def rebuild(self, backend=None):
        if not self.rebuild_lock.acquire(blocking=False):
            raise ServiceError(409, "rebuild_busy", "正在重建索引")
        self.loading = True
        try:
            snapshot = build_index(self.db, self.settings, backend)
            self.snapshot = snapshot
            self.stale = False
            self.last_error = None
            return snapshot
        except Exception as exc:
            self.last_error = getattr(exc, "code", "model_unavailable")
            raise
        finally:
            self.loading = False
            self.rebuild_lock.release()

    def get_index(self):
        if self.snapshot is None:
            raise ServiceError(503, "index_unloaded", "请先重建索引")
        return self.snapshot

    def status_dict(self, readonly):
        doc_count, chunk_count = db_counts(self.db)
        snap = self.snapshot
        if self.loading:
            state = "loading"
        elif snap is None:
            state = "failed" if self.last_error else "unloaded"
        elif self.stale:
            state = "stale"
        else:
            state = "ready"
        return {
            "readonly": readonly,
            "index_state": state,
            "doc_count": doc_count,
            "chunk_count": chunk_count,
            "embed_model_id": snap.manifest["embed_model_id"] if snap else None,
            "index_sha256": snap.manifest["index_sha256"] if snap else None,
            "error_code": self.last_error,
        }
