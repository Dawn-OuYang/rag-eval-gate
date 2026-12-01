import json
from dataclasses import dataclass
from pathlib import Path

from .textproc import sha

CATEGORIES = ("exact_term", "paraphrase", "multi_point", "refusal")


@dataclass(frozen=True)
class BenchItem:
    qid: str
    category: str
    question: str
    answerable: bool
    gold: tuple
    note: str = ""


def file_sha256(path):
    return sha(Path(path).read_bytes())


def _parse_gold(qid, category, answerable, raw_gold):
    if not isinstance(raw_gold, list):
        raise ValueError(f"{qid}: gold 必须为列表")
    if category == "refusal" and (answerable or raw_gold):
        raise ValueError(f"{qid}: refusal 题必须 answerable=false 且 gold=[]")
    if category != "refusal" and not answerable:
        raise ValueError(f"{qid}: 非 refusal 题必须 answerable=true")
    min_gold = 2 if category == "multi_point" else (0 if category == "refusal" else 1)
    if len(raw_gold) < min_gold:
        raise ValueError(f"{qid}: gold 数量不足 ({len(raw_gold)} < {min_gold})")
    parsed = []
    for entry in raw_gold:
        doc_id = str(entry.get("doc_id", "")).strip()
        anchor = str(entry.get("anchor", ""))
        if not doc_id or len(anchor) < 8:
            raise ValueError(f"{qid}: gold 需含有效 doc_id 与长度≥8 的 anchor")
        parsed.append({"doc_id": doc_id, "anchor": anchor})
    return tuple(parsed)


def load_bench(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"评测集缺少 items 列表: {path}")
    items, seen = [], set()
    for row in raw_items:
        qid = str(row.get("qid", "")).strip()
        cat = str(row.get("category", "")).strip()
        question = str(row.get("question", "")).strip()
        answerable = row.get("answerable")
        if not qid or qid in seen or cat not in CATEGORIES or not question or not isinstance(answerable, bool):
            raise ValueError(f"评测题字段非法或重复 qid: {row}")
        seen.add(qid)
        gold = _parse_gold(qid, cat, answerable, row.get("gold", []))
        items.append(BenchItem(qid, cat, question, answerable, gold, str(row.get("note", ""))))
    return sorted(items, key=lambda item: item.qid)
