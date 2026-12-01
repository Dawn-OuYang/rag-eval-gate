import json
import shutil
import zipfile
from pathlib import Path

import pytest

from rag_eval_gate.bench import load_bench
from rag_eval_gate.cli import main as cli_main
from rag_eval_gate.config import Settings
from rag_eval_gate.db import init_db
from rag_eval_gate.evaluator import run_eval
from rag_eval_gate.gate import decide
from rag_eval_gate.ingest import ingest_path
from rag_eval_gate.textproc import sha
from rag_eval_gate.verify import verify_bundle

ROOT = Path(__file__).resolve().parents[1]


def _base_policy(ds_sha="abc"):
    return {
        "policy_version": 2,
        "dataset_path": "mini.json",
        "dataset_sha256": ds_sha,
        "require_clean_git": False,
        "min_corpus_chunks": 5,
        "absolute": {"recall_at_5_min": 0.75, "mrr_at_5_min": 0.60, "refusal_accuracy_min": 0.80, "error_rate_max": 0.0},
        "relative": {"baseline_path": None, "max_regression_rate": 0.02, "metrics": ["recall_at_5"],
                     "baseline_metrics": None, "baseline_sha256": None, "baseline_dataset_sha256": None},
    }


def _metrics(recall=0.9, mrr=0.8, ref_acc=1.0, err=0.0):
    return {"recall_at_5": recall, "mrr_at_5": mrr, "refusal_accuracy": ref_acc, "error_rate": err}


def test_bench_validation_errors(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"items": [{"qid": "Q1", "category": "refusal", "question": "q", "answerable": True, "gold": []}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bench(p)
    p.write_text(json.dumps({"items": [{"qid": "Q1", "category": "multi_point", "question": "q", "answerable": True,
                                        "gold": [{"doc_id": "d1", "anchor": "12345678"}]}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bench(p)
    p.write_text(json.dumps({"items": [{"qid": "Q1", "category": "exact_term", "question": "q", "answerable": True,
                                        "gold": [{"doc_id": "d1", "anchor": "short"}]}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bench(p)


def test_gate_hold_conditions():
    pol = _base_policy("sha1")
    assert decide(_metrics(0.0, 0.0, 0.0, 1.0), pol, {"dataset_sha256": "wrong", "git_dirty": False, "chunk_count": 10})["decision"] == "HOLD"
    pol["require_clean_git"] = True
    assert decide(_metrics(), pol, {"dataset_sha256": "sha1", "git_dirty": True, "chunk_count": 10})["decision"] == "HOLD"
    assert decide(_metrics(), pol, {"dataset_sha256": "sha1", "git_dirty": False, "chunk_count": 2})["decision"] == "HOLD"


def test_gate_baseline_mismatch_and_regression_threshold():
    pol = _base_policy("sha1")
    pol["relative"]["baseline_metrics"] = _metrics(1.0, 1.0, 1.0, 0.0)
    pol["relative"]["baseline_dataset_sha256"] = "other"
    assert decide(_metrics(), pol, {"dataset_sha256": "sha1", "git_dirty": False, "chunk_count": 10})["decision"] == "HOLD"

    pol["relative"]["baseline_dataset_sha256"] = "sha1"
    ctx = {"dataset_sha256": "sha1", "git_dirty": False, "chunk_count": 10}
    assert decide(_metrics(recall=0.981), pol, ctx)["decision"] == "PASS"
    assert decide(_metrics(recall=0.980), pol, ctx)["decision"] == "PASS"
    assert decide(_metrics(recall=0.979), pol, ctx)["decision"] == "REJECT"
    assert decide(_metrics(err=0.1), pol, ctx)["decision"] == "REJECT"


def _rewrite_zip(src_zip, dst_zip, mutate):
    with zipfile.ZipFile(src_zip, "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}
    mutate(files)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(files):
            zout.writestr(name, files[name])


def test_bundle_determinism_twice_run(tmp_path):
    db = tmp_path / "rag.db"
    init_db(db)
    settings = Settings(root=ROOT, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=ROOT)

    out1 = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b1"))
    out2 = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b2"))
    assert out1["decision"]["decision"] == "PASS"
    assert verify_bundle(out1["bundle_path"]).exit_code == 0

    with zipfile.ZipFile(out1["bundle_path"]) as z1, zipfile.ZipFile(out2["bundle_path"]) as z2:
        for fname in ("items.jsonl", "metrics.json", "decision.json"):
            assert sha(z1.read(fname)) == sha(z2.read(fname))


@pytest.mark.parametrize("fname", [
    "decision.json", "eval-results.csv", "index_manifest.json",
    "items.jsonl", "metrics.json", "policy.yaml", "timings.jsonl", "manifest.json",
])
def test_bundle_tamper_single_byte_per_file(tmp_path, fname):
    db = tmp_path / "rag.db"
    init_db(db)
    settings = Settings(root=ROOT, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=ROOT)
    out = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b"))
    tampered = tmp_path / f"tamper_{fname}.zip"

    def flip(files):
        raw = bytearray(files[fname])
        raw[0] = (raw[0] ^ 0x01) or ord("X")
        files[fname] = bytes(raw)

    _rewrite_zip(out["bundle_path"], tampered, flip)
    rep = verify_bundle(tampered)
    assert rep.exit_code == 30
    if fname != "manifest.json":
        assert any(row[0] == fname and row[1] == "MISMATCH" for row in rep.findings)


def test_bundle_extra_file_and_recompute_mismatch(tmp_path):
    db = tmp_path / "rag.db"
    init_db(db)
    settings = Settings(root=ROOT, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=ROOT)
    out = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b"))

    extra_zip = tmp_path / "extra.zip"
    _rewrite_zip(out["bundle_path"], extra_zip, lambda f: f.update({"rogue.txt": b"1"}))
    assert verify_bundle(extra_zip).exit_code == 30

    recompute_zip = tmp_path / "recompute.zip"

    def cheat_items(files):
        items = [json.loads(line) for line in files["items.jsonl"].decode("utf-8").splitlines() if line]
        items[0]["recall_at_5"] = 0.0 if items[0]["recall_at_5"] else 1.0
        new_bytes = ("\n".join(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")) for x in items) + "\n").encode("utf-8")
        files["items.jsonl"] = new_bytes
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
        manifest["files"]["items.jsonl"] = sha(new_bytes)
        files["manifest.json"] = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

    _rewrite_zip(out["bundle_path"], recompute_zip, cheat_items)
    assert verify_bundle(recompute_zip).exit_code == 31


def test_cli_end_to_end_commands(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    monkeypatch.chdir(tmp_path)
    db_rel = "dist/cli_test.db"
    out_rel = "dist/cli_out"
    assert cli_main(["--db", db_rel, "init-db"]) == 0
    assert cli_main(["--db", db_rel, "ingest", "tests/fixtures/mini_corpus"]) == 0
    assert cli_main(["--db", db_rel, "ingest", "tests/fixtures/mini_corpus"]) == 0
    assert cli_main(["--db", db_rel, "index", "build"]) == 0
    assert cli_main(["--db", db_rel, "search", "Depends 依赖注入", "--json"]) == 0
    assert cli_main(["--db", db_rel, "ask", "Depends 依赖注入"]) == 0
    assert cli_main(["--db", db_rel, "guard", "leak", "--bench", "tests/fixtures/mini_bench.json"]) == 0
    assert cli_main(["--db", db_rel, "eval", "run", "--strategy", "hybrid_rerank",
                     "--policy", "tests/fixtures/policy_mini.yaml", "--out", out_rel]) == 0
    zips = list((tmp_path / out_rel).glob("*.zip"))
    assert len(zips) == 1 and cli_main(["--db", db_rel, "verify", str(zips[0])]) == 0
    assert cli_main(["--db", db_rel, "baseline", "set", str(zips[0])]) == 0
    base_bytes = (tmp_path / "data" / "baselines" / "hybrid_rerank.json").read_bytes()
    assert b"\r\n" not in base_bytes
    assert cli_main(["--db", db_rel, "eval", "ablation", "--strategies", "bm25,vector",
                     "--policy", "tests/fixtures/policy_mini.yaml", "--out", f"{out_rel}/ab"]) == 0
    assert b"\r\n" not in (tmp_path / out_rel / "ab" / "ablation.json").read_bytes()
    assert b"\r\n" not in (tmp_path / out_rel / "ab" / "ablation.md").read_bytes()


def test_gate_missing_baseline_sha_and_corrupt_verify(tmp_path):
    pol = _base_policy("sha1")
    pol["relative"]["baseline_metrics"] = _metrics()
    pol["relative"]["baseline_dataset_sha256"] = None
    assert decide(_metrics(), pol, {"dataset_sha256": "sha1", "git_dirty": False, "chunk_count": 10})["decision"] == "HOLD"

    db = tmp_path / "v.db"
    init_db(db)
    settings = Settings(root=ROOT, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=ROOT)
    out = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b"))

    for bad_name, bad_bytes in (("policy.yaml", b"a: [\n"), ("items.jsonl", b"123\n")):
        bad_zip = tmp_path / f"bad_{bad_name}.zip"

        def inject(files, name=bad_name, data=bad_bytes):
            files[name] = data
            mf = json.loads(files["manifest.json"].decode("utf-8"))
            mf["files"][name] = sha(data)
            files["manifest.json"] = (json.dumps(mf, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

        _rewrite_zip(out["bundle_path"], bad_zip, inject)
        assert verify_bundle(bad_zip).exit_code == 30


def test_error_rate_reject_and_baseline_regression_e2e(tmp_path):
    shutil.copytree(ROOT / "tests" / "fixtures", tmp_path / "tests" / "fixtures")
    db = tmp_path / "err.db"
    init_db(db)
    settings = Settings(root=tmp_path, db=db, embed_backend="lsa")
    ingest_path(db, "tests/fixtures/mini_corpus", root=tmp_path)

    out_ok = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b1"))
    assert out_ok["decision"]["decision"] == "PASS"

    from rag_eval_gate.cli_cmds import cmd_baseline_set
    import types
    cmd_baseline_set(settings, types.SimpleNamespace(bundle=out_ok["bundle_path"]))
    pol_text = (tmp_path / "tests/fixtures/policy_mini.yaml").read_text(encoding="utf-8")
    pol2 = tmp_path / "pol_rel.yaml"
    pol2.write_text(pol_text.replace("mini_baseline_missing.json", "../../data/baselines/hybrid_rerank.json"), encoding="utf-8")
    out_rel = run_eval(settings, "bm25", 5, str(pol2.relative_to(tmp_path)), str(tmp_path / "b2"))
    rel_checks = [c for c in out_rel["decision"]["checks"] if c["name"].startswith("rel_")]
    assert rel_checks and all(c["status"] in ("PASS", "FAIL") for c in rel_checks)
    assert out_rel["decision"]["decision"] in ("PASS", "REJECT")

    from rag_eval_gate.index_cache import build_index
    cache = build_index(db, settings)
    cache_broken = types.SimpleNamespace(**{**cache.__dict__, "reranker": types.SimpleNamespace(model_id="bad", score=lambda q, t: [float("nan")])})
    out_err = run_eval(settings, "hybrid_rerank", 5, "tests/fixtures/policy_mini.yaml", str(tmp_path / "b3"), cache=cache_broken)
    assert out_err["metrics"]["error_rate"] > 0.0 and out_err["decision"]["decision"] == "REJECT"
