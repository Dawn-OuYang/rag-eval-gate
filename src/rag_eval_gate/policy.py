import copy
from pathlib import Path

import yaml

from .textproc import sha

REQUIRED_KEYS = ("policy_version", "dataset_path", "dataset_sha256", "min_corpus_chunks", "absolute", "relative")


def load_policy(path):
    raw = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"策略文件格式非法: {path}")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"策略文件缺少字段: {missing}")
    return data


def load_baseline(path):
    target = Path(path)
    if not target.exists():
        return None
    raw = target.read_bytes()
    data = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(data, dict) or "metrics" not in data:
        raise ValueError(f"基线文件非法: {path}")
    return {
        "metrics": data["metrics"],
        "dataset_sha256": data.get("dataset_sha256"),
        "sha256": sha(raw),
    }


def resolve_policy(policy, baseline=None):
    resolved = copy.deepcopy(policy)
    rel = dict(resolved.get("relative") or {})
    if baseline is None:
        rel["baseline_metrics"] = None
        rel["baseline_sha256"] = None
        rel["baseline_dataset_sha256"] = None
    else:
        rel["baseline_metrics"] = baseline["metrics"]
        rel["baseline_sha256"] = baseline["sha256"]
        rel["baseline_dataset_sha256"] = baseline.get("dataset_sha256")
    resolved["relative"] = rel
    return resolved


def policy_bytes(resolved_policy):
    return yaml.safe_dump(resolved_policy, sort_keys=True, allow_unicode=True).encode("utf-8")
