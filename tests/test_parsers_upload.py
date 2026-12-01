import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag_eval_gate.api import create_app
from rag_eval_gate.config import CSRF_HEADER, CSRF_VALUE, ServiceError, Settings
from rag_eval_gate.parsers import _pdf_garbled, parse_upload
from rag_eval_gate.uploads import handle_upload, read_limited_bytes, sanitize_filename

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {CSRF_HEADER: CSRF_VALUE}


def _make_pdf(pages_text, password=None):
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=400, height=400)
        if text:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 40 350 Td ({safe}) Tj ET".encode("latin1", errors="ignore"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_parsers_pdf_md_txt_and_error_cases():
    raw_pdf = _make_pdf(["FastAPI Depends injection and SQLite WAL architecture notes page one."])
    title, _, drafts, n_pages, empty = parse_upload("guide.pdf", raw_pdf)
    assert title == "guide" and n_pages == 1 and empty == []
    assert drafts[0].heading_path == "guide > 第 1 页" and "FastAPI Depends" in drafts[0].text

    t_gbk, _, d_gbk, n_p, _ = parse_upload("notes.txt", "# Not heading\n中文 GB18030 文档测试。".encode("gb18030"))
    assert t_gbk == "notes" and n_p is None and d_gbk[0].heading_path == "notes"

    t_md, _, d_md, _, _ = parse_upload("doc.md", "\ufeff# 标题一\n正文内容说明。".encode("utf-8"))
    assert t_md == "标题一" and d_md[0].heading_path == "标题一"

    assert _pdf_garbled("\ufffd" * 20 + "abc") is True
    with pytest.raises(ServiceError) as e:
        parse_upload("scan.pdf", _make_pdf([""]))
    assert e.value.code == "pdf_no_text"

    with pytest.raises(ServiceError) as e:
        parse_upload("enc.pdf", _make_pdf(["Hello world text PDF content here."], password="123"))
    assert e.value.code == "pdf_encrypted"

    with pytest.raises(ServiceError) as e:
        parse_upload("bad.pdf", b"%PDF-1.4\nnot-real-pdf-objects")
    assert e.value.code == "pdf_unreadable"

    with pytest.raises(ServiceError) as e:
        parse_upload("big.pdf", _make_pdf([""] * 301))
    assert e.value.code == "too_many_pages"

    with pytest.raises(ServiceError) as e:
        parse_upload("bad.txt", b"\xff\xfe\x80\x81")
    assert e.value.code == "bad_encoding"

    with pytest.raises(ServiceError) as e:
        parse_upload("empty.txt", b"   \n  ")
    assert e.value.code == "empty_document"


def test_upload_sanitize_limit_and_api_codes(tmp_path):
    assert sanitize_filename("../../dir\\sub:name?.md") == "subname.md"
    with pytest.raises(ServiceError) as e:
        sanitize_filename("..")
    assert e.value.code == "bad_request"
    with pytest.raises(ServiceError) as e:
        read_limited_bytes(io.BytesIO(b"a" * 20), max_bytes=10)
    assert e.value.code == "file_too_large"
    with pytest.raises(ServiceError) as e:
        handle_upload(tmp_path / "p.db", "a.pdf", b"NOTPDF", kb="playground")
    assert e.value.code == "bad_file_signature"

    cfg = Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")
    client = TestClient(create_app(cfg))
    client.post("/api/v1/documents", json={"title": "Base", "text": "# Base\n基准文档", "source_path": "base.md"})
    client.post("/api/v1/index/rebuild", json={})
    before_sha = client.get("/api/v1/status").json()["kbs"]["benchmark"]["index_sha256"]

    pdf_bytes = _make_pdf(["Upload playground PDF guide text content with enough characters."])
    assert client.post("/api/v1/documents/upload", files={"file": ("a.pdf", pdf_bytes, "application/pdf")}).status_code == 403
    assert client.post("/api/v1/documents/upload", headers=HEADERS, data={"kb": "benchmark"},
                       files={"file": ("a.pdf", pdf_bytes, "application/pdf")}).status_code == 403
    assert client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("a.docx", b"abc", "application/octet-stream")}).status_code == 415
    assert client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("fake.pdf", b"NOTPDF", "application/pdf")}).status_code == 415
    assert client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("scan.pdf", _make_pdf([""]), "application/pdf")}).status_code == 422

    r_ok = client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("../pg_guide.pdf", pdf_bytes, "application/pdf")})
    assert r_ok.status_code == 201 and r_ok.json()["source_path"] == "uploads/pg_guide.pdf"
    assert client.post("/api/v1/documents/upload", headers=HEADERS,
                       files={"file": ("pg_guide.pdf", pdf_bytes, "application/pdf")}).status_code == 409

    status = client.get("/api/v1/status").json()
    assert status["kbs"]["benchmark"]["doc_count"] == 1
    assert status["kbs"]["benchmark"]["index_sha256"] == before_sha
    assert status["kbs"]["playground"]["doc_count"] == 1
    assert status["kbs"]["playground"]["index_state"] == "unloaded"
