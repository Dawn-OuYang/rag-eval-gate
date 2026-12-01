import argparse
import json
from contextlib import closing
from pathlib import Path

from rag_eval_gate.bench import load_bench
from rag_eval_gate.db import connect
from rag_eval_gate.guards import find_question_leaks
from rag_eval_gate.store import load_chunks


def check_bench(bench_path: Path, db_path: Path, expected_counts: dict | None = None,
                other_bench: Path | None = None) -> dict:
    items = load_bench(bench_path)
    counts = {}
    for it in items:
        counts[it.category] = counts.get(it.category, 0) + 1
    if expected_counts and counts != expected_counts:
        raise SystemExit(f"题量分布不符: actual={counts}, expected={expected_counts}")

    with closing(connect(db_path)) as conn:
        chunks = load_chunks(conn)
    by_doc = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_id, []).append(ch.text)

    for it in items:
        for g in it.gold:
            doc_chunks = by_doc.get(g["doc_id"], [])
            if not doc_chunks:
                raise SystemExit(f"{it.qid}: doc_id={g['doc_id']} 未在库中")
            if not any(g["anchor"] in txt for txt in doc_chunks):
                raise SystemExit(f"{it.qid}: anchor '{g['anchor']}' 不在 doc {g['doc_id']} 任意 chunk 中")

    leaks = find_question_leaks(chunks, items)
    if leaks:
        raise SystemExit(f"发现题集泄漏进知识库: {leaks[:5]}")

    if other_bench and other_bench.exists():
        other_qs = {x.question.strip() for x in load_bench(other_bench)}
        overlap = [it.qid for it in items if it.question.strip() in other_qs]
        if overlap:
            raise SystemExit(f"与 {other_bench} 存在题目重叠: {overlap}")

    return {"bench": str(bench_path), "total": len(items), "counts": counts, "leaks": 0, "ok": True}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark integrity, anchors, and leak guard.")
    parser.add_argument("bench")
    parser.add_argument("--db", default="data/rag.db")
    parser.add_argument("--expected", default=None, help="exact_term:70,paraphrase:70,multi_point:40,refusal:20")
    parser.add_argument("--other", default=None)
    args = parser.parse_args()
    expected = None
    if args.expected:
        expected = {k: int(v) for part in args.expected.split(",") for k, v in [part.split(":")]}
    elif Path(args.bench).name == "bench_200.json":
        expected = {"exact_term": 70, "paraphrase": 70, "multi_point": 40, "refusal": 20}
    elif Path(args.bench).name == "dev_40.json":
        expected = {"exact_term": 12, "paraphrase": 12, "multi_point": 8, "refusal": 8}
    res = check_bench(Path(args.bench), Path(args.db), expected, Path(args.other) if args.other else None)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
