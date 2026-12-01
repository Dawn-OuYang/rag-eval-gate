import json
import re
from time import perf_counter

from .config import REFUSAL_MIN_SCORE, llm_config, offline
from .llm import LlmError, OpenAIChatClient, build_messages, extract_citations

REFUSAL_TEXT = "现有文档中没有足够证据。"


def compose_answer(result):
    if result.refused:
        return dict(answer=REFUSAL_TEXT, citations=[], refused=True, hits=result.hits)
    hit = result.hits[0]
    sentence = re.split(r"(?<=[。！？.!?])\s*", hit["snippet"], maxsplit=1)[0]
    return dict(answer=f"{sentence} [{hit['chunk_id']}]", citations=[hit["chunk_id"]],
                refused=False, hits=result.hits)


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def decide_mode(result, answer_mode="auto"):
    if result.refused:
        return "extractive", None, "retrieval", None
    if answer_mode == "extractive":
        return "extractive", None, None, None
    if offline():
        return "extractive", "offline", None, None
    cfg = llm_config()
    if not cfg["enabled"]:
        return "extractive", "no_key", None, None
    return "llm", None, None, cfg


def _finalize_llm_reply(full_text, result):
    if full_text.strip().startswith(REFUSAL_TEXT):
        return REFUSAL_TEXT, [], True, "llm", None
    citations = extract_citations(full_text, result.hits)
    return full_text, citations, False, None, bool(citations)


def _extractive_payload(result, strategy, fallback_reason, refusal_source):
    base = compose_answer(result)
    base.update({
        "mode": "extractive",
        "grounded": None if result.refused else True,
        "refusal_source": refusal_source,
        "fallback_reason": fallback_reason,
        "refusal_signal": float(result.refusal_signal),
        "threshold": REFUSAL_MIN_SCORE[strategy],
    })
    return base


def _open_llm_stream(result, query, full_texts, cfg, transport):
    client = OpenAIChatClient(cfg["base_url"], cfg["api_key"], cfg["model"], transport=transport)
    stream = client.stream_chat(build_messages(query, result.hits, full_texts))
    try:
        first = next(stream, None)
    except LlmError:
        stream.close()
        return None, None
    if not first:
        stream.close()
        return None, None
    return first, stream


def answer_question(result, query, full_texts=None, answer_mode="auto", strategy="hybrid_rerank", llm_transport=None):
    mode, fb_reason, ref_src, cfg = decide_mode(result, answer_mode)
    if mode == "extractive":
        return _extractive_payload(result, strategy, fb_reason, ref_src)
    first, stream = _open_llm_stream(result, query, full_texts or {}, cfg, llm_transport)
    if first is None:
        return _extractive_payload(result, strategy, "llm_unavailable", None)
    parts = [first]
    try:
        for tok in stream:
            parts.append(tok)
    except LlmError:
        stream.close()
        return _extractive_payload(result, strategy, "llm_unavailable", None)
    ans, cits, refused, ref_src, grounded = _finalize_llm_reply("".join(parts), result)
    return {
        "answer": ans, "citations": cits, "refused": refused, "hits": result.hits,
        "mode": "llm", "grounded": grounded, "refusal_source": ref_src,
        "fallback_reason": None, "refusal_signal": result.refusal_signal,
        "threshold": REFUSAL_MIN_SCORE[strategy],
    }


def _meta_payload(mode, cfg, result, strategy, fb_reason, ref_src):
    return {
        "mode": mode, "model": cfg["model"][:64] if mode == "llm" and cfg else None,
        "refused": bool(result.refused), "refusal_source": ref_src,
        "refusal_signal": float(result.refusal_signal), "threshold": REFUSAL_MIN_SCORE[strategy],
        "fallback_reason": fb_reason, "retrieve_ms": round(float(result.retrieve_ms), 3),
        "rerank_ms": round(float(result.rerank_ms), 3),
    }


def iter_sse(fetch, query="", full_texts=None, answer_mode="auto", strategy="hybrid_rerank", llm_transport=None):
    stream = None
    try:
        result = fetch()
        yield event("hits", result.hits)
        mode, fb_reason, ref_src, cfg = decide_mode(result, answer_mode)
        first = None
        if mode == "llm":
            first, stream = _open_llm_stream(result, query, full_texts or {}, cfg, llm_transport)
            if first is None:
                mode, fb_reason = "extractive", "llm_unavailable"
        yield event("meta", _meta_payload(mode, cfg, result, strategy, fb_reason, ref_src))
        t0 = perf_counter()
        if mode == "extractive":
            ans = compose_answer(result)
            for off in range(0, len(ans["answer"]), 16):
                yield event("token", {"text": ans["answer"][off:off + 16]})
            done = {"refused": bool(result.refused), "citations": ans["citations"], "mode": "extractive",
                    "grounded": None if result.refused else True, "refusal_source": ref_src,
                    "fallback_reason": fb_reason, "gen_ms": round((perf_counter() - t0) * 1000, 2)}
            yield event("done", done)
            return
        parts = [first]
        yield event("token", {"text": first})
        for tok in stream:
            parts.append(tok)
            yield event("token", {"text": tok})
        _, cits, refused, ref_src, grounded = _finalize_llm_reply("".join(parts), result)
        done = {"refused": refused, "citations": cits, "mode": "llm", "grounded": grounded,
                "refusal_source": ref_src, "fallback_reason": None, "gen_ms": round((perf_counter() - t0) * 1000, 2)}
        yield event("done", done)
    except LlmError:
        yield event("error", {"code": "llm_stream_interrupted", "message": "回答生成中断"})
    except Exception as exc:
        yield event("error", {"code": getattr(exc, "code", "stream_error"), "message": str(exc)})
    finally:
        if stream is not None:
            stream.close()
