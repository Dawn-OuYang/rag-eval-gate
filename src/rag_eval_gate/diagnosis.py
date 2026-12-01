import zipfile
from contextlib import closing
from pathlib import Path

import yaml

from .bench import file_sha256, load_bench
from .config import REFUSAL_MIN_SCORE, STRATEGIES, ServiceError, local_path
from .db import connect
from .retrieval import search
from .store import compute_db_index_sha, get_eval_item, get_run, load_eval_items

FAILURE_TYPES = ("exec_error", "gold_stale", "missed_refusal", "false_refusal", "retrieval_miss", "partial_recall")


def classify_item(item, gold_stale=False):
    flags = []
    if item.get("error"):
        flags.append("exec_error")
    if gold_stale:
        flags.append("gold_stale")
    ans = bool(item.get("answerable"))
    refused = bool(item.get("refused"))
    if not ans and not refused:
        flags.append("missed_refusal")
    elif ans and refused:
        flags.append("false_refusal")
    if ans:
        ranks = item.get("gold_hit_ranks") or []
        hits = [r for r in ranks if r is not None]
        if ranks and not hits:
            flags.append("retrieval_miss")
        elif 0 < len(hits) < len(ranks):
            flags.append("partial_recall")
    return flags, (flags[0] if flags else "ok")


def _align_dataset(settings, record):
    candidates = []
    bpath = Path(record["bundle_path"])
    if bpath.exists():
        try:
            with zipfile.ZipFile(bpath, "r") as zf:
                pol = yaml.safe_load(zf.read("policy.yaml").decode("utf-8")) or {}
            rel = pol.get("dataset_path")
            if rel:
                candidates.append(local_path(settings.root, rel))
        except (zipfile.BadZipFile, yaml.YAMLError, KeyError, ValueError, UnicodeDecodeError):
            pass
    eval_dir = settings.root / "data" / "eval"
    if eval_dir.is_dir():
        candidates.extend(sorted(eval_dir.glob("*.json")))
    seen, existing = set(), []
    for cand in candidates:
        res = cand.resolve()
        if res not in seen and res.is_file():
            seen.add(res)
            existing.append(res)
            if file_sha256(res) == record["dataset_sha256"]:
                return "ok", {it.qid: it for it in load_bench(res)}
    return ("mismatch" if existing else "missing"), {}


def _db_chunks_map(db):
    by_id, by_doc = {}, {}
    sql = """SELECT c.chunk_id, c.doc_id, d.title AS doc_title, c.ord, c.heading_path, c.text
             FROM chunks c JOIN documents d ON d.doc_id=c.doc_id ORDER BY c.doc_id, c.ord"""
    with closing(connect(db)) as conn:
        for r in conn.execute(sql):
            rec = dict(r)
            by_id[rec["chunk_id"]] = rec
            by_doc.setdefault(rec["doc_id"], []).append(rec)
    return by_id, by_doc


def _locate_golds(bench_item, item, by_doc):
    if not bench_item or not bench_item.answerable:
        return [], False
    golds, stale = [], False
    ranks = item.get("gold_hit_ranks") or []
    for idx, g in enumerate(bench_item.gold):
        doc_chunks = by_doc.get(g["doc_id"], [])
        matches = [c for c in doc_chunks if g["anchor"] in c["text"]]
        if not matches:
            stale = True
        doc_title = doc_chunks[0]["doc_title"] if doc_chunks else None
        golds.append({
            "doc_id": g["doc_id"], "doc_title": doc_title, "anchor": g["anchor"],
            "located": [{"chunk_id": c["chunk_id"], "ord": c["ord"], "heading_path": c["heading_path"]} for c in matches],
            "hit_rank": ranks[idx] if idx < len(ranks) else None,
        })
    return golds, stale


def list_run_items(settings, run_id, failure_type=None, category=None, only_failed=True, limit=50, offset=0):
    rec = get_run(settings.db, run_id)
    ds_state, bench_map = _align_dataset(settings, rec)
    idx_state = "same" if compute_db_index_sha(settings.db) == rec["index_sha256"] else "changed"
    _, by_doc = _db_chunks_map(settings.db) if ds_state == "ok" else ({}, {})
    counts = {k: 0 for k in (*FAILURE_TYPES, "ok")}
    filtered = []
    for it in load_eval_items(settings.db, run_id):
        b_item = bench_map.get(it["qid"]) if ds_state == "ok" else None
        _, stale = _locate_golds(b_item, it, by_doc)
        ftypes, primary = classify_item(it, gold_stale=stale)
        for ft in ftypes:
            counts[ft] += 1
        if not ftypes:
            counts["ok"] += 1
        if only_failed and not ftypes:
            continue
        if failure_type and failure_type not in ftypes:
            continue
        if category and it["category"] != category:
            continue
        filtered.append({
            "qid": it["qid"], "category": it["category"], "answerable": it["answerable"],
            "question": b_item.question if b_item else None, "failure_types": ftypes,
            "primary_failure": primary, "first_hit_rank": it.get("first_hit_rank"),
            "refused": it["refused"], "refusal_signal": it["refusal_signal"],
        })
    return {
        "alignment": {"dataset": ds_state, "index": idx_state}, "counts": counts,
        "items": filtered[offset:offset + limit], "total": len(filtered), "limit": limit, "offset": offset,
    }


def get_run_item_detail(settings, run_id, qid):
    rec = get_run(settings.db, run_id)
    item = get_eval_item(settings.db, run_id, qid)
    ds_state, bench_map = _align_dataset(settings, rec)
    idx_state = "same" if compute_db_index_sha(settings.db) == rec["index_sha256"] else "changed"
    by_id, by_doc = _db_chunks_map(settings.db)
    b_item = bench_map.get(qid) if ds_state == "ok" else None
    golds, stale = _locate_golds(b_item, item, by_doc)
    ftypes, primary = classify_item(item, gold_stale=stale)
    retrieved = []
    for rank, cid in enumerate(item.get("retrieved") or [], 1):
        ch = by_id.get(cid)
        if not ch:
            retrieved.append({"rank": rank, "chunk_id": cid, "state": "missing",
                              "doc_id": None, "doc_title": None, "heading_path": None, "text": None, "gold_indexes": []})
        else:
            gidx = [i for i, g in enumerate(b_item.gold) if ch["doc_id"] == g["doc_id"] and g["anchor"] in ch["text"]] if b_item else []
            retrieved.append({"rank": rank, "chunk_id": cid, "state": "present", "doc_id": ch["doc_id"],
                              "doc_title": ch["doc_title"], "heading_path": ch["heading_path"],
                              "text": ch["text"], "gold_indexes": gidx})
    return {
        "qid": qid, "category": item["category"], "answerable": item["answerable"],
        "question": b_item.question if b_item else None,
        "alignment": {"dataset": ds_state, "index": idx_state},
        "failure_types": ftypes, "primary_failure": primary, "refused": item["refused"],
        "refusal_signal": item["refusal_signal"],
        "threshold": REFUSAL_MIN_SCORE[item["strategy"]], "error": item.get("error"),
        "gold": golds, "retrieved": retrieved,
    }


def replay_run_item(settings, mgr, run_id, qid):
    rec = get_run(settings.db, run_id)
    get_eval_item(settings.db, run_id, qid)
    ds_state, bench_map = _align_dataset(settings, rec)
    if ds_state != "ok" or qid not in bench_map:
        raise ServiceError(409, "dataset_mismatch", "题库已变更，无法按原题面重放")
    cache = mgr.get_index()
    b_item = bench_map[qid]
    by_id = {c.chunk_id: c for c in cache.chunks}
    strat_out, ranks_by_strat, refused_by = {}, {}, {}
    for strat in STRATEGIES:
        res = search(cache, b_item.question, strategy=strat, top_k=20)
        refused_by[strat] = bool(res.refused)
        g_ranks = []
        for g in b_item.gold:
            r = next((idx for idx, h in enumerate(res.hits, 1)
                      if by_id[h["chunk_id"]].doc_id == g["doc_id"] and g["anchor"] in by_id[h["chunk_id"]].text), None)
            g_ranks.append(r)
        ranks_by_strat[strat] = g_ranks
        top5 = []
        for h in res.hits[:5]:
            ch = by_id[h["chunk_id"]]
            is_g = any(ch.doc_id == g["doc_id"] and g["anchor"] in ch.text for g in b_item.gold)
            top5.append({"rank": h["rank"], "chunk_id": h["chunk_id"], "heading_path": h["heading_path"],
                         "score": round(float(h["score"]), 4), "is_gold": is_g})
        strat_out[strat] = {
            "refused": bool(res.refused), "refusal_signal": round(float(res.refusal_signal), 6),
            "threshold": REFUSAL_MIN_SCORE[strat], "latency_ms": round(float(res.total_ms), 2),
            "gold_ranks": g_ranks, "top": top5,
        }
    verdicts = _compute_verdicts(b_item, ranks_by_strat, refused_by)
    return {
        "qid": qid, "top_k": 20, "index_matches_run": cache.manifest["index_sha256"] == rec["index_sha256"],
        "strategies": strat_out, "gold_verdicts": verdicts,
    }


def _compute_verdicts(b_item, ranks_by_strat, refused_by):
    if not b_item.answerable:
        return []
    out = []
    for i in range(len(b_item.gold)):
        bm, vec = ranks_by_strat["bm25"][i], ranks_by_strat["vector"][i]
        hyb, rr = ranks_by_strat["hybrid"][i], ranks_by_strat["hybrid_rerank"][i]
        if bm is None and vec is None:
            out.append("recall_stage")
        elif hyb is None:
            out.append("fusion_stage")
        elif rr is None or rr > 5:
            out.append("rerank_stage")
        elif refused_by["hybrid_rerank"]:
            out.append("threshold")
        else:
            out.append("found")
    return out
