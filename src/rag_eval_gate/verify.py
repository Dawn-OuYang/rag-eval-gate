import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from .gate import decide
from .metrics import compute_metrics
from .textproc import sha

REQUIRED_FILES = (
    "decision.json", "eval-results.csv", "index_manifest.json",
    "items.jsonl", "metrics.json", "policy.yaml", "timings.jsonl",
)


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    exit_code: int
    findings: list


def _check_files(zf, manifest):
    files_map = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files_map, dict):
        return [("manifest.json", "MISMATCH", "manifest 缺少 files 字典")], True
    actual_names = set(zf.namelist()) - {"manifest.json"}
    expected_names = set(files_map) | set(REQUIRED_FILES)
    findings, tampered = [], False
    for name in sorted(expected_names | actual_names):
        if name not in actual_names:
            findings.append((name, "MISSING", "文件缺失"))
            tampered = True
        elif name not in files_map:
            findings.append((name, "EXTRA", "存在未记录文件"))
            tampered = True
        else:
            digest = sha(zf.read(name))
            if digest == files_map[name]:
                findings.append((name, "OK", digest[:12]))
            else:
                findings.append((name, "MISMATCH", f"sha 不符: {digest[:12]} != {files_map[name][:12]}"))
                tampered = True
    return findings, tampered


def _recompute_check(zf, manifest):
    items = [json.loads(line) for line in zf.read("items.jsonl").decode("utf-8").splitlines() if line.strip()]
    stored_metrics = json.loads(zf.read("metrics.json").decode("utf-8"))
    stored_decision = json.loads(zf.read("decision.json").decode("utf-8"))
    index_manifest = json.loads(zf.read("index_manifest.json").decode("utf-8"))
    raw_policy = zf.read("policy.yaml")
    resolved_policy = yaml.safe_load(raw_policy.decode("utf-8"))
    if not isinstance(resolved_policy, dict) or not all(isinstance(r, dict) for r in items):
        raise ValueError("证据包内部结构非对象")

    recalc_metrics = compute_metrics(items)
    diffs = []
    if recalc_metrics != stored_metrics:
        diffs.append(("metrics.json", "RECOMPUTE_MISMATCH", "由 items.jsonl 重算的指标与 metrics.json 不一致"))
    ctx = {
        "dataset_sha256": manifest.get("dataset_sha256"),
        "git_dirty": bool(manifest.get("git_dirty")),
        "chunk_count": int(index_manifest.get("chunk_count", 0)),
        "policy_sha256": sha(raw_policy),
    }
    recalc_decision = decide(recalc_metrics, resolved_policy, ctx)
    if recalc_decision != stored_decision:
        diffs.append(("decision.json", "RECOMPUTE_MISMATCH", "由指标与策略重算的门禁结论与 decision.json 不一致"))
    return diffs


def verify_bundle(zip_path):
    target = Path(zip_path)
    if not target.exists():
        return VerifyReport(False, 30, [(str(target), "MISSING", "ZIP 文件不存在")])
    try:
        with zipfile.ZipFile(target, "r") as zf:
            if "manifest.json" not in zf.namelist():
                return VerifyReport(False, 30, [("manifest.json", "MISSING", "缺少 manifest.json")])
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            findings, tampered = _check_files(zf, manifest)
            if tampered:
                return VerifyReport(False, 30, findings)
            diffs = _recompute_check(zf, manifest)
            if diffs:
                return VerifyReport(False, 31, findings + diffs)
            return VerifyReport(True, 0, findings)
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError,
            KeyError, ValueError, TypeError, AttributeError) as exc:
        return VerifyReport(False, 30, [(str(target), "MISMATCH", f"证据包损坏或格式非法: {exc}")])
