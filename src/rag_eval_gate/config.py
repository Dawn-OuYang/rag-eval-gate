import os
from dataclasses import dataclass, field
from pathlib import Path

STRATEGIES = ("bm25", "vector", "hybrid", "hybrid_rerank")
RRF_K = 60
RERANK_CANDIDATES = 20
CHUNK_SIZE = 500
OVERLAP = 80
REFUSAL_MIN_SCORE = {"bm25": 0.34, "vector": 0.63, "hybrid": 0.63, "hybrid_rerank": 0.15}
BGE = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 300
MAX_DOC_CHUNKS = 2000
ALLOWED_EXTS = (".pdf", ".md", ".txt")
CSRF_HEADER = "X-Requested-With"
CSRF_VALUE = "rag-console"


class ServiceError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class Settings:
    root: Path = field(default_factory=Path.cwd)
    db: Path = field(default_factory=lambda: Path(os.getenv("RAG_DB", "data/rag.db")))
    embed_backend: str = field(default_factory=lambda: os.getenv("RAG_EMBED_BACKEND", "bge"))
    playground_db: Path | None = None

    def __post_init__(self):
        root = self.root.resolve()
        db_path = root / self.db
        pg = (root / self.playground_db) if self.playground_db is not None else db_path.with_name("playground.db")
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "db", db_path)
        object.__setattr__(self, "playground_db", pg)


def offline():
    return os.getenv("RAG_OFFLINE") == "1"


def local_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"路径越出仓库: {value}")
    return path


def model_dir():
    return os.getenv("FASTEMBED_CACHE_PATH", ".cache/fastembed")


def llm_config():
    base = os.getenv("RAG_LLM_BASE_URL", "").strip().rstrip("/")
    key = os.getenv("RAG_LLM_API_KEY", "").strip()
    model = os.getenv("RAG_LLM_MODEL", "").strip()
    enabled = bool(base and key and model)
    return {"enabled": enabled, "base_url": base, "api_key": key, "model": model if enabled else None}


def load_settings():
    return Settings()
