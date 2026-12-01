import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path

WRITE_LOCK = threading.Lock()
DDL = """
CREATE TABLE IF NOT EXISTS documents(
 doc_id TEXT PRIMARY KEY, source_path TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
 license TEXT NOT NULL, content_sha TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
 chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
 ord INTEGER NOT NULL, heading_path TEXT NOT NULL, text TEXT NOT NULL,
 text_sha TEXT NOT NULL, n_chars INTEGER NOT NULL, UNIQUE(doc_id, ord));
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_sha ON chunks(text_sha);
CREATE TABLE IF NOT EXISTS embeddings(
 text_sha TEXT NOT NULL, model_id TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,
 PRIMARY KEY(text_sha, model_id));
CREATE TABLE IF NOT EXISTS eval_runs(
 run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, strategy TEXT NOT NULL, top_k INTEGER NOT NULL,
 dataset_sha256 TEXT NOT NULL, index_sha256 TEXT NOT NULL, git_commit TEXT NOT NULL,
 git_dirty INTEGER NOT NULL, metrics_json TEXT NOT NULL,
 decision TEXT NOT NULL CHECK(decision IN ('PASS','REJECT','HOLD')), bundle_path TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_runs_created ON eval_runs(created_at);
CREATE TABLE IF NOT EXISTS eval_items(
 run_id TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE, qid TEXT NOT NULL,
 category TEXT NOT NULL, item_json TEXT NOT NULL, PRIMARY KEY(run_id,qid));
"""


def connect(path):
    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, closing(connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(DDL)


@contextmanager
def write_tx(path):
    with WRITE_LOCK, closing(connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
