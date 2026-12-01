import json
import zipfile
from pathlib import Path

from .config import ServiceError
from .evaluator import _percentile
from .store import get_run, list_eval_runs
from .textproc import sha
from .verify import verify_bundle


def _bundle_stats(bundle_path):
    path = Path(bundle_path)
    if not path.exists():
        return False, None, None, None
    try:
        with zipfile.ZipFile(path, "r") as zf:
            dec = json.loads(zf.read("decision.json").decode("utf-8"))
            timings = [json.loads(ln) for ln in zf.read("timings.jsonl").decode("utf-8").splitlines() if ln.strip()]
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, KeyError):
        return False, None, None, None
    totals = [t["total_ms"] for t in timings]
    return True, dec.get("policy_sha256"), _percentile(totals, 50), _percentile(totals, 95)


def build_run_list(db, limit=50, offset=0):
    rows = list_eval_runs(db)
    enriched, grouped = [], {}
    for rec in rows:
        ok, pol_sha, p50, p95 = _bundle_stats(rec["bundle_path"])
        if ok and pol_sha:
            raw_key = f"{rec['dataset_sha256']}:{rec['index_sha256']}:{rec['top_k']}:{pol_sha}"
            gkey = sha(raw_key)[:12]
        else:
            gkey = f"solo-{rec['run_id']}"
        item = {
            "run_id": rec["run_id"], "created_at": rec["created_at"], "strategy": rec["strategy"],
            "top_k": rec["top_k"], "decision": rec["decision"], "metrics": rec["metrics"],
            "git_commit": rec["git_commit"], "git_dirty": rec["git_dirty"],
            "dataset_sha256": rec["dataset_sha256"], "index_sha256": rec["index_sha256"],
            "policy_sha256": pol_sha, "group_key": gkey,
            "bundle_available": ok, "p50_ms": p50, "p95_ms": p95,
        }
        enriched.append(item)
        grp = grouped.setdefault(gkey, {"group_key": gkey, "latest_created_at": rec["created_at"], "by_strat": {}})
        grp["by_strat"].setdefault(rec["strategy"], rec["run_id"])
    groups = [
        {"group_key": g["group_key"], "n_strategies": len(g["by_strat"]),
         "latest_created_at": g["latest_created_at"], "run_ids": list(g["by_strat"].values())}
        for g in grouped.values()
    ]
    groups.sort(key=lambda g: (g["n_strategies"], g["latest_created_at"]), reverse=True)
    default_key = groups[0]["group_key"] if groups else None
    return {"items": enriched[offset:offset + limit], "total": len(enriched), "limit": limit,
            "offset": offset, "groups": groups, "default_group_key": default_key}


def get_run_report(db, run_id):
    rec = get_run(db, run_id)
    path = Path(rec["bundle_path"])
    if not path.exists():
        raise ServiceError(404, "bundle_missing", "证据包文件不存在")
    with zipfile.ZipFile(path, "r") as zf:
        dec = json.loads(zf.read("decision.json").decode("utf-8"))
        idx = json.loads(zf.read("index_manifest.json").decode("utf-8"))
        timings = [json.loads(ln) for ln in zf.read("timings.jsonl").decode("utf-8").splitlines() if ln.strip()]
    totals = [t["total_ms"] for t in timings]
    return {
        "run_id": run_id,
        "decision": dec["decision"],
        "checks": dec.get("checks", []),
        "reasons": dec.get("reasons", []),
        "policy_sha256": dec.get("policy_sha256"),
        "dataset_sha256": dec.get("dataset_sha256"),
        "p50_ms": _percentile(totals, 50),
        "p95_ms": _percentile(totals, 95),
        "index_manifest": {
            "doc_count": idx.get("doc_count"),
            "chunk_count": idx.get("chunk_count"),
            "embed_model_id": idx.get("embed_model_id"),
            "rerank_model_id": idx.get("rerank_model_id"),
        },
    }


def verify_run_bundle(db, run_id):
    rec = get_run(db, run_id)
    path = Path(rec["bundle_path"])
    if not path.exists():
        raise ServiceError(404, "bundle_missing", "证据包文件不存在")
    rep = verify_bundle(path)
    return {
        "ok": rep.ok,
        "exit_code": rep.exit_code,
        "findings": [{"name": n, "status": s, "detail": d} for n, s, d in rep.findings],
    }
