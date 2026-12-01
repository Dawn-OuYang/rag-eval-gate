import json
from contextlib import closing
from pathlib import Path

from .bench import file_sha256, load_bench
from .bundle import write_bundle
from .config import ServiceError, local_path
from .db import connect, write_tx
from .gate import decide
from .gitinfo import git_state
from .index_cache import build_index
from .metrics import compute_metrics, judge_item
from .policy import load_baseline, load_policy, policy_bytes, resolve_policy
from .retrieval import search
from .store import save_run
from .textproc import sha, utc_now


def _resolve_repo_file(root, value):
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return local_path(root, value)


def _unique_run_id(db, strategy):
    base = f"{utc_now()}-{strategy}"
    with closing(connect(db)) as conn:
        rows = conn.execute("SELECT run_id FROM eval_runs WHERE run_id LIKE ?", (f"{base}%",)).fetchall()
    existing = {row["run_id"] for row in rows}
    if base not in existing:
        return base
    seq = 1
    while f"{base}-{seq}" in existing:
        seq += 1
    return f"{base}-{seq}"


def _eval_one(cache, item, strategy, top_k):
    try:
        res = search(cache, item.question, strategy=strategy, top_k=top_k)
        row = judge_item(item, res, cache, strategy=strategy, top_k=top_k)
        timing = {
            "qid": item.qid,
            "retrieve_ms": round(res.retrieve_ms, 3),
            "rerank_ms": round(res.rerank_ms, 3),
            "total_ms": round(res.total_ms, 3),
        }
        return row, timing
    except Exception as exc:
        row = {
            "qid": item.qid,
            "category": item.category,
            "answerable": item.answerable,
            "strategy": strategy,
            "top_k": top_k,
            "retrieved": [],
            "gold_hit_ranks": [None] * len(item.gold) if item.answerable else [],
            "first_hit_rank": None,
            "recall_at_5": 0.0,
            "rr_at_5": 0.0,
            "refusal_signal": 0.0,
            "refused": True,
            "refusal_correct": False,
            "error": str(exc),
        }
        return row, {"qid": item.qid, "retrieve_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0}


def _finalize_run(settings, outcome, out_dir, index_sha):
    bundle_path = write_bundle(outcome, _resolve_repo_file(settings.root, out_dir))
    outcome["bundle_path"] = str(bundle_path)
    record = {
        "run_id": outcome["run_id"],
        "created_at": outcome["created_at"],
        "strategy": outcome["strategy"],
        "top_k": outcome["top_k"],
        "dataset_sha256": outcome["dataset_sha256"],
        "index_sha256": index_sha,
        "git_commit": outcome["git_commit"],
        "git_dirty": int(bool(outcome["git_dirty"])),
        "metrics": outcome["metrics"],
        "decision": outcome["decision"]["decision"],
        "bundle_path": str(bundle_path),
    }
    with write_tx(settings.db) as conn:
        save_run(conn, record, outcome["items"])
    return outcome


def run_eval(settings, strategy="hybrid_rerank", top_k=5, policy_path="policies/default.yaml",
             out_dir="dist", cache=None, extra_ctx=None, *, on_item=None):
    pol_path = _resolve_repo_file(settings.root, policy_path)
    if not pol_path.exists():
        raise ServiceError(400, "policy_missing", f"策略文件不存在: {policy_path}")
    policy = load_policy(pol_path)
    ds_path = _resolve_repo_file(settings.root, policy["dataset_path"])
    if not ds_path.exists():
        raise ServiceError(400, "dataset_missing", f"评测集不存在: {policy['dataset_path']}")
    dataset_sha = file_sha256(ds_path)
    bench = load_bench(ds_path)
    base_rel = (policy.get("relative") or {}).get("baseline_path")
    baseline = load_baseline(_resolve_repo_file(settings.root, base_rel)) if base_rel else None
    resolved_policy = resolve_policy(policy, baseline)
    active_cache = cache if cache is not None else build_index(settings.db, settings)
    items, timings = [], []
    total = len(bench)
    for idx, item in enumerate(bench, 1):
        row, timing = _eval_one(active_cache, item, strategy, top_k)
        items.append(row)
        timings.append(timing)
        if on_item is not None:
            on_item(idx, total)
    metrics = compute_metrics(items)
    commit, dirty = git_state(settings.root)
    ctx = {
        "dataset_sha256": dataset_sha,
        "git_dirty": dirty,
        "chunk_count": active_cache.manifest["chunk_count"],
        "policy_sha256": sha(policy_bytes(resolved_policy)),
    }
    if extra_ctx:
        ctx.update(extra_ctx)
    outcome = {
        "run_id": _unique_run_id(settings.db, strategy),
        "created_at": utc_now(),
        "strategy": strategy,
        "top_k": top_k,
        "dataset_sha256": dataset_sha,
        "git_commit": commit,
        "git_dirty": ctx["git_dirty"],
        "index_manifest": active_cache.manifest,
        "resolved_policy": resolved_policy,
        "metrics": metrics,
        "decision": decide(metrics, resolved_policy, ctx),
        "items": items,
        "timings": timings,
    }
    return _finalize_run(settings, outcome, out_dir, active_cache.manifest["index_sha256"])


def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int((len(ordered) * pct + 99) // 100) - 1))
    return round(ordered[idx], 2)


def run_ablation(settings, strategies, top_k=5, policy_path="policies/default.yaml",
                 out_dir="dist/ablation", cache=None):
    target_dir = _resolve_repo_file(settings.root, out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_cache = cache if cache is not None else build_index(settings.db, settings)
    summary = []
    for strat in strategies:
        out = run_eval(settings, strat, top_k=top_k, policy_path=policy_path,
                       out_dir=target_dir / "bundles", cache=active_cache)
        totals = [t["total_ms"] for t in out["timings"]]
        m = out["metrics"]
        summary.append({
            "strategy": strat,
            "decision": out["decision"]["decision"],
            "recall_at_5": m["recall_at_5"],
            "mrr_at_5": m["mrr_at_5"],
            "refusal_accuracy": m["refusal_accuracy"],
            "false_refusal_rate": m["false_refusal_rate"],
            "p50_ms": _percentile(totals, 50),
            "p95_ms": _percentile(totals, 95),
            "by_category": m["by_category"],
            "bundle_path": out["bundle_path"],
        })
    (target_dir / "ablation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "| strategy | decision | recall@5 | mrr@5 | refusal_acc | false_refusal | p50(ms) | p95(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {row['strategy']} | {row['decision']} | {row['recall_at_5']:.4f} | "
            f"{row['mrr_at_5']:.4f} | {row['refusal_accuracy']:.4f} | {row['false_refusal_rate']:.4f} | "
            f"{row['p50_ms']:.2f} | {row['p95_ms']:.2f} |"
        )
    (target_dir / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary
