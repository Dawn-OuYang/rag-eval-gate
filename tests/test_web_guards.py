import re
import threading
import time
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from rag_eval_gate.answer import compose_answer
from rag_eval_gate.api import create_app
from rag_eval_gate.config import CSRF_HEADER, CSRF_VALUE, Settings
from rag_eval_gate.retrieval import search

WEB_DIR = Path(__file__).resolve().parents[1] / "src" / "rag_eval_gate" / "web"
ROOT = Path(__file__).resolve().parents[1]

EXPECTED_WEB_FILES = {
    "index.html",
    "styles.css",
    "app.js",
    "api.js",
    "sse.js",
    "dom.js",
    "messages.js",
    "charts.js",
    "views/ask.js",
    "views/docs.js",
    "views/eval.js",
    "views/diagnosis.js",
}

BANNED_WEB_TOKENS = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "new Function",
    "http://",
    "https://",
)


def test_web_manifest_csp_and_static_security_guards():
    actual = {p.relative_to(WEB_DIR).as_posix() for p in WEB_DIR.rglob("*") if p.is_file()}
    assert actual == EXPECTED_WEB_FILES
    assert list(WEB_DIR.rglob("*.py")) == []

    fetch_files = set()
    for rel in sorted(actual):
        raw = (WEB_DIR / rel).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel}"
        text = raw.decode("utf-8")
        for token in BANNED_WEB_TOKENS:
            assert token not in text, f"Forbidden token {token!r} found in {rel}"
        assert 'style="' not in text and "style:" not in text, f"Inline CSP style attr found in {rel}"
        if "fetch(" in text:
            fetch_files.add(rel)

    assert fetch_files == {"api.js", "sse.js"}

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for directive in ("Content-Security-Policy", "default-src 'self'", "object-src 'none'", "base-uri 'none'", "form-action 'none'"):
        assert directive in html


def test_web_static_mime_types_and_index_served(tmp_path):
    client = TestClient(create_app(Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")))
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.headers["content-type"].startswith("text/html")
    assert "Content-Security-Policy" in root_resp.text

    for js_path in ("/app.js", "/views/ask.js", "/messages.js"):
        resp = client.get(js_path)
        assert resp.status_code == 200
        ctype = resp.headers["content-type"]
        assert ctype.startswith(("application/javascript", "text/javascript")), f"{js_path} bad MIME: {ctype}"

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert css_resp.headers["content-type"].startswith("text/css")


def test_no_key_ask_matches_v1_and_eval_job_concurrency_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_OFFLINE", "0")
    cfg = Settings(root=tmp_path, db=tmp_path / "rag.db", embed_backend="lsa")
    app = create_app(cfg)
    client = TestClient(app)

    client.post("/api/v1/documents", json={
        "title": "Depends 指南",
        "text": "# 依赖注入\n通过 Depends 声明依赖并支持 yield 释放资源。",
        "source_path": "deps.md",
    })
    client.post("/api/v1/index/rebuild", json={})

    ask_json = client.post("/api/v1/ask", json={"query": "Depends 依赖", "strategy": "bm25"}).json()
    mgr = app.state.manager
    cache = mgr.get_index()
    direct = compose_answer(search(cache, "Depends 依赖", strategy="bm25", top_k=5))
    assert ask_json["mode"] == "extractive" and ask_json["fallback_reason"] == "no_key"
    assert ask_json["answer"] == direct["answer"]
    assert ask_json["citations"] == direct["citations"]
    assert ask_json["refused"] == direct["refused"]
    assert [h["chunk_id"] for h in ask_json["hits"]] == [h["chunk_id"] for h in direct["hits"]]

    # Hold eval_lock to verify concurrent POST /api/v1/eval/jobs returns 409 eval_busy
    assert mgr.eval_lock.acquire(blocking=False)
    try:
        busy = client.post("/api/v1/eval/jobs", headers={CSRF_HEADER: CSRF_VALUE}, json={"strategy": "bm25"})
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "eval_busy"
    finally:
        mgr.eval_lock.release()


def test_eval_chart_thresholds_match_default_policy():
    policy = yaml.safe_load((ROOT / "policies" / "default.yaml").read_text(encoding="utf-8"))
    abs_gate = policy["absolute"]
    eval_js = (WEB_DIR / "views" / "eval.js").read_text(encoding="utf-8")
    m = re.search(r"const POLICY = \{([^}]+)\}", eval_js)
    assert m, "views/eval.js 必须集中定义 POLICY 常量"
    pairs = dict(re.findall(r"(recall_at_5|mrr_at_5|refusal_accuracy):\s*([0-9.]+)", m.group(1)))
    assert float(pairs["recall_at_5"]) == float(abs_gate["recall_at_5_min"])
    assert float(pairs["mrr_at_5"]) == float(abs_gate["mrr_at_5_min"])
    assert float(pairs["refusal_accuracy"]) == float(abs_gate["refusal_accuracy_min"])


def test_web_numeric_alignment_and_lining_figures_guard():
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    for bad_font in ("Georgia", "Constantia", "Palatino", "Hoefler Text"):
        assert bad_font not in css, (
            f"styles.css 禁用带旧式高低数字的字体 {bad_font!r}，请改用 Cambria / Times New Roman 或 var(--mono)。"
        )
    for cls_name in ("verdict-kpi-val", "metric-value"):
        m = re.search(rf"\.{re.escape(cls_name)}\s*\{{([^}}]+)\}}", css)
        assert m, f"styles.css 缺少 .{cls_name} 样式声明"
        block = m.group(1)
        assert "var(--mono)" in block and "tabular-nums" in block, (
            f".{cls_name} 必须使用 var(--mono) 与 tabular-nums 保证数字平直齐线，禁止使用 var(--serif)。"
        )
    stamp_m = re.search(r"\.gate-stamp\s*\{([^}]+)\}", css)
    assert stamp_m and "rotate(" not in stamp_m.group(1), (
        ".gate-stamp 必须水平端正排布，禁止使用 rotate() 造成视觉歪斜。"
    )
    eval_js = (WEB_DIR / "views" / "eval.js").read_text(encoding="utf-8")
    mc_m = re.search(r"function metricCell\([^)]*\)\s*\{(.*?)\n\}", eval_js, re.DOTALL)
    assert mc_m, "views/eval.js 缺少 metricCell 函数"
    mc_body = mc_m.group(1)
    assert mc_body.rindex("fail ?") < mc_body.index("fmtFixed("), (
        "右对齐数值列须把失败标记放在 fmtFixed() 之前，禁止尾随字符顶偏小数点对齐。"
    )
