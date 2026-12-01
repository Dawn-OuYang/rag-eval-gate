import csv
import io
import json
import platform
import zipfile
from pathlib import Path

from . import __version__
from .policy import policy_bytes
from .textproc import sha

FIXED_DT = (1980, 1, 1, 0, 0, 0)
CSV_COLS = [
    "qid", "category", "answerable", "first_hit_rank", "recall_at_5",
    "rr_at_5", "refused", "refusal_correct", "error", "retrieved",
]


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def items_jsonl_bytes(items):
    ordered = sorted(items, key=lambda r: r["qid"])
    lines = [canonical_json(row).decode("utf-8") for row in ordered]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def timings_jsonl_bytes(timings):
    ordered = sorted(timings, key=lambda r: r["qid"])
    lines = [canonical_json(row).decode("utf-8") for row in ordered]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def eval_csv_bytes(items):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(items, key=lambda r: r["qid"]):
        writer.writerow({
            "qid": row["qid"],
            "category": row["category"],
            "answerable": row["answerable"],
            "first_hit_rank": "" if row["first_hit_rank"] is None else row["first_hit_rank"],
            "recall_at_5": row["recall_at_5"],
            "rr_at_5": row["rr_at_5"],
            "refused": row["refused"],
            "refusal_correct": row["refusal_correct"],
            "error": "" if row["error"] is None else row["error"],
            "retrieved": ";".join(row["retrieved"]),
        })
    return buf.getvalue().encode("utf-8-sig")


def write_bundle(outcome, out_dir):
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"{outcome['run_id']}.zip"
    payloads = {
        "decision.json": canonical_json(outcome["decision"]) + b"\n",
        "eval-results.csv": eval_csv_bytes(outcome["items"]),
        "index_manifest.json": canonical_json(outcome["index_manifest"]) + b"\n",
        "items.jsonl": items_jsonl_bytes(outcome["items"]),
        "metrics.json": canonical_json(outcome["metrics"]) + b"\n",
        "policy.yaml": policy_bytes(outcome["resolved_policy"]),
        "timings.jsonl": timings_jsonl_bytes(outcome["timings"]),
    }
    manifest = {
        "bundle_format": "rag-eval-gate/bundle-v2",
        "tool_version": __version__,
        "python": platform.python_version(),
        "created_at": outcome["created_at"],
        "run_id": outcome["run_id"],
        "git_commit": outcome["git_commit"],
        "git_dirty": bool(outcome["git_dirty"]),
        "dataset_sha256": outcome["dataset_sha256"],
        "strategy": outcome["strategy"],
        "embed_model_id": outcome["index_manifest"]["embed_model_id"],
        "rerank_model_id": outcome["index_manifest"]["rerank_model_id"],
        "files": {name: sha(raw) for name, raw in sorted(payloads.items())},
    }
    payloads["manifest.json"] = canonical_json(manifest) + b"\n"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(payloads):
            info = zipfile.ZipInfo(name, date_time=FIXED_DT)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, payloads[name])
    return zip_path
