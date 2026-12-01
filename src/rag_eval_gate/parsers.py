import io
import re
from pathlib import Path

from pypdf import PdfReader

from .chunker import split_markdown, split_sections
from .config import MAX_DOC_CHUNKS, MAX_PDF_PAGES, ServiceError

TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def _decode_text(raw):
    for enc in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(enc)
            if "\x00" in text:
                raise ServiceError(422, "bad_encoding", "文件包含非法空字节")
            ctrl = sum(1 for c in text if ord(c) < 32 and c not in "\t\n\r")
            if text and ctrl / len(text) > 0.01:
                raise ServiceError(422, "bad_encoding", "文件包含过多控制字符")
            return text.replace("\r\n", "\n")
        except UnicodeDecodeError:
            continue
    raise ServiceError(422, "bad_encoding", "文件编码无法识别")


def _pdf_garbled(text):
    if not text:
        return False
    bad = sum(
        1 for c in text
        if c == "\ufffd" or "\uE000" <= c <= "\uF8FF" or (ord(c) < 32 and c not in "\t\n\r")
    )
    return bad / len(text) > 0.10


def _parse_pdf(raw, stem):
    if not raw.startswith(b"%PDF-"):
        raise ServiceError(415, "bad_file_signature", "文件内容与 PDF 标识不符")
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise ServiceError(422, "pdf_encrypted", "PDF 受密码保护")
        n_pages = len(reader.pages)
        if n_pages > MAX_PDF_PAGES:
            raise ServiceError(413, "too_many_pages", "PDF 页数超过上限")
        pages = [(i + 1, (page.extract_text() or "").replace("\x00", "")) for i, page in enumerate(reader.pages)]
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError(422, "pdf_unreadable", "PDF 文件损坏或无法解析") from exc
    if n_pages == 0 or sum(len(re.sub(r"\s+", "", txt)) for _, txt in pages) < 20 * n_pages:
        raise ServiceError(422, "pdf_no_text", "PDF 无足够可提取文字（疑似扫描件）")
    joined = "\n".join(txt for _, txt in pages)
    if _pdf_garbled(joined):
        raise ServiceError(422, "pdf_garbled", "PDF 文字提取乱码比例过高")
    empty_pages = [num for num, txt in pages if not txt.strip()]
    sections = [(f"{stem} > 第 {num} 页", txt) for num, txt in pages if txt.strip()]
    return stem, joined, split_sections(sections), n_pages, empty_pages


def parse_upload(filename, raw):
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem or "document"
    if ext == ".pdf":
        title, text, drafts, n_pages, empty_pages = _parse_pdf(raw, stem)
    else:
        text = _decode_text(raw)
        if not text.strip():
            raise ServiceError(422, "empty_document", "文件缺少正文")
        if ext == ".md":
            match = TITLE_RE.search(text)
            title = match[1].strip() if match else stem
            drafts = split_markdown(text, title)
        else:
            title = stem
            drafts = split_sections([(title, text)])
        n_pages, empty_pages = None, []
    if not drafts:
        raise ServiceError(422, "empty_document", "文件缺少可切分正文")
    if len(drafts) > MAX_DOC_CHUNKS:
        raise ServiceError(413, "file_too_large", "文档切块数超出上限")
    return title, text, drafts, n_pages, empty_pages
