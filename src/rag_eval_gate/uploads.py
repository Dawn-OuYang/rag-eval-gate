import re
from pathlib import Path

from .config import ALLOWED_EXTS, MAX_UPLOAD_BYTES, ServiceError
from .ingest import ingest_text
from .parsers import parse_upload

INVALID_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')


def sanitize_filename(name):
    base = (name or "").replace("\\", "/").split("/")[-1]
    clean = INVALID_CHARS.sub("", base).strip().strip(".")
    clean = clean[:120].strip()
    if not clean or clean in (".", ".."):
        raise ServiceError(400, "bad_request", "文件名非法")
    stem = Path(clean).stem.strip(".")
    if not stem:
        raise ServiceError(400, "bad_request", "文件名缺少主干名称")
    return clean


def read_limited_bytes(stream_or_bytes, max_bytes=MAX_UPLOAD_BYTES):
    if isinstance(stream_or_bytes, (bytes, bytearray)):
        if len(stream_or_bytes) > max_bytes:
            raise ServiceError(413, "file_too_large", "文件超过大小上限")
        return bytes(stream_or_bytes)
    chunks, total = [], 0
    while True:
        piece = stream_or_bytes.read(65536)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise ServiceError(413, "file_too_large", "文件超过大小上限")
        chunks.append(piece)
    return b"".join(chunks)


def handle_upload(db, filename, stream_or_bytes, kb="playground", max_bytes=MAX_UPLOAD_BYTES):
    if kb == "benchmark":
        raise ServiceError(403, "kb_readonly", "基准库只读，请切到演示库上传")
    if kb != "playground":
        raise ServiceError(400, "bad_request", f"未知知识库: {kb}")
    clean = sanitize_filename(filename)
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise ServiceError(415, "unsupported_type", "仅支持 PDF、Markdown 与 TXT 文件")
    raw = read_limited_bytes(stream_or_bytes, max_bytes=max_bytes)
    if ext == ".pdf" and not raw.startswith(b"%PDF-"):
        raise ServiceError(415, "bad_file_signature", "文件内容与 PDF 标识不符")
    title, text, drafts, n_pages, empty_pages = parse_upload(clean, raw)
    source_path = f"uploads/{clean}"
    res = ingest_text(db, source_path, title, text, license="uploaded", on_duplicate="error", drafts=drafts)
    return {
        "doc_id": res["doc_id"],
        "title": title,
        "source_path": source_path,
        "source_type": ext[1:],
        "n_chunks": res["n_chunks"],
        "n_pages": n_pages,
        "empty_pages": empty_pages,
        "kb": kb,
    }
