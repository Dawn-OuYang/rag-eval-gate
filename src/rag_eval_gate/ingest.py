import re
import sqlite3
from pathlib import Path

from .chunker import split_markdown
from .config import ServiceError, local_path
from .db import write_tx
from .textproc import sha, utc_now


def ingest_text(db, source_path, title, text, license="unknown", on_duplicate="error", drafts=None):
    path = Path(source_path)
    if path.is_absolute() or path.drive or ".." in path.parts or path == Path("."):
        raise ValueError("source_path 必须为仓库内相对路径")
    source = path.as_posix()
    doc_id = sha(source)[:16]
    drafts = list(drafts) if drafts is not None else split_markdown(text, title)
    if not drafts:
        raise ValueError("文档缺少正文")
    with write_tx(db) as conn:
        try:
            conn.execute(
                "INSERT INTO documents VALUES(?,?,?,?,?,?)",
                (doc_id, source, title, license, sha(text), utc_now()),
            )
        except sqlite3.IntegrityError as exc:
            if on_duplicate == "skip":
                return {"doc_id": doc_id, "n_chunks": 0, "skipped": True}
            raise ServiceError(409, "duplicate_document", "路径或文档内容重复") from exc
        for i, draft in enumerate(drafts):
            digest = sha(draft.heading_path + "\n" + draft.text)
            conn.execute(
                "INSERT INTO chunks VALUES(?,?,?,?,?,?,?)",
                (sha(f"{doc_id}:{i}")[:16], doc_id, i, draft.heading_path, draft.text, digest, len(draft.text)),
            )
    return {"doc_id": doc_id, "n_chunks": len(drafts), "skipped": False}


def ingest_path(db, path, glob="**/*.md", license="unknown", root=None):
    root = (Path.cwd() if root is None else Path(root)).resolve()
    target = local_path(root, path)
    if not target.exists():
        raise ValueError(f"路径不存在: {target}")
    files = sorted(f for f in target.glob(glob) if f.is_file()) if target.is_dir() else [target]
    results = []
    for file in files:
        source = local_path(root, file).relative_to(root).as_posix()
        text = file.read_text(encoding="utf-8-sig")
        if not text.strip():
            continue
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match[1].strip() if title_match else file.stem
        try:
            results.append(ingest_text(db, source, title, text, license, on_duplicate="skip"))
        except ValueError:
            continue
    return results
