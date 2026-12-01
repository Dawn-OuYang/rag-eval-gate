import json
import zipfile
from contextlib import closing
from pathlib import Path

import uvicorn

from .answer import compose_answer
from .api import create_app
from .bench import load_bench
from .config import local_path
from .db import connect, init_db
from .evaluator import run_ablation, run_eval
from .guards import find_question_leaks
from .index_cache import build_index
from .ingest import ingest_path
from .retrieval import search
from .store import load_chunks
from .verify import verify_bundle

DECISION_CODES = {"PASS": 0, "REJECT": 10, "HOLD": 20}


def cmd_init_db(settings, _args):
    init_db(settings.db)
    print(f"initialized: {settings.db}")
    return 0


def cmd_ingest(settings, args):
    init_db(settings.db)
    results = ingest_path(settings.db, args.path, glob=args.glob, license=args.license, root=settings.root)
    added = sum(1 for r in results if not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    chunks = sum(r["n_chunks"] for r in results)
    print(json.dumps({"docs_added": added, "docs_skipped": skipped, "chunks_added": chunks}, ensure_ascii=False))
    return 0


def cmd_index_build(settings, args):
    cache = build_index(settings.db, settings, backend=args.embed_backend)
    payload = {
        "doc_count": cache.manifest["doc_count"],
        "chunk_count": cache.manifest["chunk_count"],
        "cache_hits": cache.stats["cache_hits"],
        "cache_misses": cache.stats["cache_misses"],
        "index_sha256": cache.manifest["index_sha256"],
        "embed_model_id": cache.manifest["embed_model_id"],
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def cmd_search(settings, args):
    cache = build_index(settings.db, settings)
    out = search(cache, args.query, args.strategy, args.top_k).public()
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"refused={out['refused']} signal={out['refusal_signal']:.4f}")
        for h in out["hits"]:
            print(f"[{h['rank']}] {h['chunk_id']} ({h['score']:.4f}) {h['heading_path']}")
    return 0


def cmd_ask(settings, args):
    cache = build_index(settings.db, settings)
    out = compose_answer(search(cache, args.query, args.strategy, args.top_k))
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(out["answer"])
    return 0


def cmd_eval_run(settings, args):
    out = run_eval(settings, args.strategy, args.top_k, args.policy, args.out)
    print(out["bundle_path"])
    print(json.dumps({"run_id": out["run_id"], "decision": out["decision"]["decision"], "metrics": out["metrics"]}, ensure_ascii=False))
    return DECISION_CODES[out["decision"]["decision"]]


def cmd_eval_ablation(settings, args):
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    summary = run_ablation(settings, strategies, args.top_k, args.policy, args.out)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def cmd_baseline_set(settings, args):
    zpath = Path(args.bundle)
    with zipfile.ZipFile(zpath, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        metrics = json.loads(zf.read("metrics.json").decode("utf-8"))
    strategy = manifest["strategy"]
    out_path = settings.root / "data" / "baselines" / f"{strategy}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy": strategy,
        "source_run_id": manifest["run_id"],
        "dataset_sha256": manifest["dataset_sha256"],
        "metrics": metrics,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(str(out_path))
    return 0


def cmd_verify(_settings, args):
    report = verify_bundle(args.zip_path)
    for name, status, detail in report.findings:
        print(f"{name} {status} {detail}")
    return report.exit_code


def cmd_guard_leak(settings, args):
    bench = load_bench(local_path(settings.root, args.bench))
    with closing(connect(settings.db)) as conn:
        chunks = load_chunks(conn)
    leaks = find_question_leaks(chunks, bench)
    for qid, cid in leaks:
        print(f"LEAK {qid} -> {cid}")
    print(json.dumps({"checked_chunks": len(chunks), "checked_questions": len(bench), "leaks": len(leaks)}))
    return 1 if leaks else 0


def cmd_serve(settings, args):
    uvicorn.run(create_app(settings, preload=bool(args.preload)), host=args.host, port=args.port)
    return 0
