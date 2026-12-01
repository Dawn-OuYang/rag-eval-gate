from .policy import policy_bytes
from .textproc import sha


def _reason(code, metric, actual, threshold, message):
    return {"code": code, "metric": metric, "actual": actual, "threshold": threshold, "message": message}


def _check_holds(resolved, ctx):
    checks, reasons = [], []
    ds_ok = ctx["dataset_sha256"] == resolved["dataset_sha256"]
    checks.append({"name": "dataset_sha256", "status": "PASS" if ds_ok else "FAIL"})
    if not ds_ok:
        reasons.append(_reason("dataset_sha_mismatch", "dataset_sha256", ctx["dataset_sha256"],
                               resolved["dataset_sha256"], "评测集 SHA256 与策略锁定不一致"))
    git_ok = not (resolved.get("require_clean_git") and ctx["git_dirty"])
    checks.append({"name": "require_clean_git", "status": "PASS" if git_ok else "FAIL"})
    if not git_ok:
        reasons.append(_reason("dirty_workspace", "git_dirty", True, False, "策略要求工作区干净，当前存在未提交改动"))
    chunks_ok = ctx["chunk_count"] >= int(resolved["min_corpus_chunks"])
    checks.append({"name": "min_corpus_chunks", "status": "PASS" if chunks_ok else "FAIL"})
    if not chunks_ok:
        reasons.append(_reason("insufficient_corpus_chunks", "chunk_count", ctx["chunk_count"],
                               resolved["min_corpus_chunks"], "语料切块数低于策略下限"))
    rel = resolved.get("relative") or {}
    base_ds = rel.get("baseline_dataset_sha256")
    base_ok = rel.get("baseline_metrics") is None or (bool(base_ds) and base_ds == ctx["dataset_sha256"])
    checks.append({"name": "baseline_dataset_sha256", "status": "PASS" if base_ok else "FAIL"})
    if not base_ok:
        reasons.append(_reason("baseline_dataset_mismatch", "baseline_dataset_sha256", base_ds,
                               ctx["dataset_sha256"], "基线与当前评测集 SHA256 缺失或不一致"))
    return checks, reasons


def _check_absolute(metrics, absolute):
    rules = [
        ("recall_at_5", metrics["recall_at_5"], absolute["recall_at_5_min"], ">="),
        ("mrr_at_5", metrics["mrr_at_5"], absolute["mrr_at_5_min"], ">="),
        ("refusal_accuracy", metrics["refusal_accuracy"], absolute["refusal_accuracy_min"], ">="),
        ("error_rate", metrics["error_rate"], absolute["error_rate_max"], "<="),
    ]
    checks, reasons = [], []
    for name, actual, limit, op in rules:
        ok = (actual >= limit) if op == ">=" else (actual <= limit)
        checks.append({"name": f"abs_{name}", "status": "PASS" if ok else "FAIL"})
        if not ok:
            reasons.append(_reason(f"abs_{name}_fail", name, actual, limit,
                                   f"绝对指标 {name}={actual} 未满足 {op} {limit}"))
    return checks, reasons


def _check_relative(metrics, relative):
    base_metrics = relative.get("baseline_metrics")
    if base_metrics is None:
        return [{"name": f"rel_{m}", "status": "SKIP"} for m in relative.get("metrics", [])], []
    tol = float(relative["max_regression_rate"])
    checks, reasons = [], []
    for name in relative.get("metrics", []):
        base, cur = float(base_metrics[name]), float(metrics[name])
        drop = round((base - cur) / base, 9) if base > 0 else 0.0
        ok = drop <= tol
        checks.append({"name": f"rel_{name}", "status": "PASS" if ok else "FAIL"})
        if not ok:
            reasons.append(_reason(f"rel_{name}_regressed", name, drop, tol,
                                   f"相对基线回退 {name}: {base}->{cur} (降幅 {drop:.4f} > {tol})"))
    return checks, reasons


def decide(metrics, resolved_policy, ctx):
    policy_sha = ctx.get("policy_sha256") or sha(policy_bytes(resolved_policy))
    hold_checks, hold_reasons = _check_holds(resolved_policy, ctx)
    if hold_reasons:
        return {
            "decision": "HOLD",
            "reasons": hold_reasons,
            "checks": hold_checks,
            "policy_sha256": policy_sha,
            "dataset_sha256": ctx["dataset_sha256"],
        }
    abs_checks, abs_reasons = _check_absolute(metrics, resolved_policy["absolute"])
    rel_checks, rel_reasons = _check_relative(metrics, resolved_policy["relative"])
    reasons = abs_reasons + rel_reasons
    return {
        "decision": "REJECT" if reasons else "PASS",
        "reasons": reasons,
        "checks": hold_checks + abs_checks + rel_checks,
        "policy_sha256": policy_sha,
        "dataset_sha256": ctx["dataset_sha256"],
    }
