import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .config import ServiceError
from .db import connect, write_tx
from .textproc import sha


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    heading_path: str
    text: str
    text_sha: str

    @property
    def passage(self):
        return self.heading_path + "\n" + self.text


def load_chunks(conn):
    sql = "SELECT chunk_id, doc_id, heading_path, text, text_sha FROM chunks ORDER BY chunk_id"
    return tuple(Chunk(**row) for row in conn.execute(sql))


def get_document(db, doc_id):
    sql = """SELECT d.doc_id,title,source_path,license,count(c.chunk_id) AS n_chunks
             FROM documents d LEFT JOIN chunks c ON c.doc_id=d.doc_id
             WHERE d.doc_id=? GROUP BY d.doc_id"""
    with closing(connect(db)) as conn:
        row = conn.execute(sql, (doc_id,)).fetchone()
    if row is None:
        raise ServiceError(404, "document_missing", "文档不存在")
    return dict(row)


def delete_document(db, doc_id):
    with write_tx(db) as conn:
        if not conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,)).rowcount:
            raise ServiceError(404, "document_missing", "文档不存在")


def save_run(conn, record, items):
    conn.execute("INSERT INTO eval_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
        record["run_id"], record["created_at"], record["strategy"], record["top_k"],
        record["dataset_sha256"], record["index_sha256"], record["git_commit"],
        record["git_dirty"], json.dumps(record["metrics"]), record["decision"], record["bundle_path"]))
    conn.executemany("INSERT INTO eval_items VALUES (?,?,?,?)", (
        (record["run_id"], item["qid"], item["category"], json.dumps(item, ensure_ascii=False))
        for item in items))


def get_run(db, run_id):
    with closing(connect(db)) as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        raise ServiceError(404, "run_missing", "运行记录不存在")
    record = dict(row)
    record["metrics"] = json.loads(record.pop("metrics_json"))
    record["git_dirty"] = bool(record["git_dirty"])
    return record


def source_type_of(source_path):
    ext = Path(source_path).suffix.lower()
    return ext[1:] if ext in (".pdf", ".txt", ".md") else "md"


def db_counts(db):
    if not Path(db).exists():
        return 0, 0
    with closing(connect(db)) as conn:
        docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return int(docs), int(chunks)


def compute_db_index_sha(db):
    with closing(connect(db)) as conn:
        chunks = load_chunks(conn)
    return sha("".join(f"{c.chunk_id}:{c.text_sha}\n" for c in chunks))


def get_doc_titles(db, doc_ids):
    ids = [d for d in dict.fromkeys(doc_ids) if d]
    if not ids or not Path(db).exists():
        return {}
    marks = ",".join("?" for _ in ids)
    with closing(connect(db)) as conn:
        rows = conn.execute(f"SELECT doc_id, title FROM documents WHERE doc_id IN ({marks})", ids).fetchall()
    return {row["doc_id"]: row["title"] for row in rows}


def list_documents(db, limit=50, offset=0):
    with closing(connect(db)) as conn:
        total = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        sql = """SELECT d.doc_id, d.title, d.source_path, d.license, d.created_at, count(c.chunk_id) AS n_chunks
                 FROM documents d LEFT JOIN chunks c ON c.doc_id=d.doc_id
                 GROUP BY d.doc_id ORDER BY d.created_at DESC, d.doc_id LIMIT ? OFFSET ?"""
        rows = conn.execute(sql, (limit, offset)).fetchall()
    items = [{**dict(r), "source_type": source_type_of(r["source_path"])} for r in rows]
    return {"items": items, "total": int(total), "limit": limit, "offset": offset}


def list_doc_chunks(db, doc_id, limit=50, offset=0):
    doc = get_document(db, doc_id)
    doc_info = {"doc_id": doc["doc_id"], "title": doc["title"],
                "source_type": source_type_of(doc["source_path"]), "n_chunks": doc["n_chunks"]}
    with closing(connect(db)) as conn:
        sql = "SELECT chunk_id, ord, heading_path, n_chars, text FROM chunks WHERE doc_id=? ORDER BY ord LIMIT ? OFFSET ?"
        items = [dict(r) for r in conn.execute(sql, (doc_id, limit, offset)).fetchall()]
    return {"doc": doc_info, "items": items, "total": int(doc["n_chunks"]), "limit": limit, "offset": offset}


def get_chunk_with_neighbors(db, chunk_id):
    sql = """SELECT c.chunk_id, c.doc_id, d.title AS doc_title, c.ord, c.heading_path, c.text
             FROM chunks c JOIN documents d ON d.doc_id=c.doc_id WHERE c.chunk_id=?"""
    with closing(connect(db)) as conn:
        row = conn.execute(sql, (chunk_id,)).fetchone()
        if row is None:
            raise ServiceError(404, "chunk_missing", "片段不存在")
        prev_r = conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=? AND ord=?", (row["doc_id"], row["ord"] - 1)).fetchone()
        next_r = conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=? AND ord=?", (row["doc_id"], row["ord"] + 1)).fetchone()
    return {**dict(row), "prev_id": prev_r["chunk_id"] if prev_r else None, "next_id": next_r["chunk_id"] if next_r else None}


def list_eval_runs(db):
    if not Path(db).exists():
        return []
    with closing(connect(db)) as conn:
        rows = conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC, run_id DESC").fetchall()
    out = []
    for row in rows:
        rec = dict(row)
        rec["metrics"] = json.loads(rec.pop("metrics_json"))
        rec["git_dirty"] = bool(rec["git_dirty"])
        out.append(rec)
    return out


def load_eval_items(db, run_id):
    get_run(db, run_id)
    with closing(connect(db)) as conn:
        rows = conn.execute("SELECT item_json FROM eval_items WHERE run_id=? ORDER BY qid", (run_id,)).fetchall()
    return [json.loads(r["item_json"]) for r in rows]


def get_eval_item(db, run_id, qid):
    get_run(db, run_id)
    with closing(connect(db)) as conn:
        row = conn.execute("SELECT item_json FROM eval_items WHERE run_id=? AND qid=?", (run_id, qid)).fetchone()
    if row is None:
        raise ServiceError(404, "item_missing", "评测题目不存在")
    return json.loads(row["item_json"])
