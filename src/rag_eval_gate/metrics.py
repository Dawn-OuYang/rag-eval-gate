from collections import defaultdict


def _round6(value):
    return round(float(value), 6)


def judge_item(item, result, cache, strategy="hybrid_rerank", top_k=5):
    by_id = cache if isinstance(cache, dict) else {c.chunk_id: c for c in cache.chunks}
    retrieved = [h["chunk_id"] for h in result.hits[:top_k]]
    top5 = [by_id[cid] for cid in retrieved[:5] if cid in by_id]
    gold_hit_ranks = []
    if item.answerable:
        for g in item.gold:
            rank = next(
                (idx for idx, chunk in enumerate(top5, 1)
                 if chunk.doc_id == g["doc_id"] and g["anchor"] in chunk.text),
                None,
            )
            gold_hit_ranks.append(rank)
        hits_ranks = [r for r in gold_hit_ranks if r is not None]
        first_rank = min(hits_ranks) if hits_ranks else None
        recall = _round6(len(hits_ranks) / len(item.gold))
        rr = _round6(1.0 / first_rank) if first_rank else 0.0
        refusal_ok = not result.refused
    else:
        first_rank = None
        recall = 0.0
        rr = 0.0
        refusal_ok = bool(result.refused)
    return {
        "qid": item.qid,
        "category": item.category,
        "answerable": item.answerable,
        "strategy": strategy,
        "top_k": top_k,
        "retrieved": retrieved,
        "gold_hit_ranks": gold_hit_ranks,
        "first_hit_rank": first_rank,
        "recall_at_5": recall,
        "rr_at_5": rr,
        "refusal_signal": _round6(result.refusal_signal),
        "refused": bool(result.refused),
        "refusal_correct": bool(refusal_ok),
        "error": None,
    }


def _category_stats(rows):
    ans = [r for r in rows if r["answerable"]]
    ref = [r for r in rows if not r["answerable"]]
    recall = _round6(sum(r["recall_at_5"] for r in ans) / len(ans)) if ans else 0.0
    mrr = _round6(sum(r["rr_at_5"] for r in ans) / len(ans)) if ans else 0.0
    if ref:
        ref_acc = _round6(sum(1 for r in ref if r["refusal_correct"]) / len(ref))
    else:
        ref_acc = _round6(sum(1 for r in rows if r["refusal_correct"]) / len(rows)) if rows else 0.0
    return {"n": len(rows), "recall_at_5": recall, "mrr_at_5": mrr, "refusal_accuracy": ref_acc}


def compute_metrics(items):
    ordered = sorted(items, key=lambda r: r["qid"])
    ans = [r for r in ordered if r["answerable"]]
    ref = [r for r in ordered if not r["answerable"]]
    grouped = defaultdict(list)
    for row in ordered:
        grouped[row["category"]].append(row)
    return {
        "n_total": len(ordered),
        "n_answerable": len(ans),
        "n_refusal": len(ref),
        "recall_at_5": _round6(sum(r["recall_at_5"] for r in ans) / len(ans)) if ans else 0.0,
        "mrr_at_5": _round6(sum(r["rr_at_5"] for r in ans) / len(ans)) if ans else 0.0,
        "refusal_accuracy": _round6(sum(1 for r in ref if r["refusal_correct"]) / len(ref)) if ref else 0.0,
        "false_refusal_rate": _round6(sum(1 for r in ans if r["refused"]) / len(ans)) if ans else 0.0,
        "error_rate": _round6(sum(1 for r in ordered if r.get("error")) / len(ordered)) if ordered else 0.0,
        "by_category": {cat: _category_stats(grouped[cat]) for cat in sorted(grouped)},
    }
