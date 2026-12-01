import argparse
import os
from pathlib import Path

from . import cli_cmds
from .config import STRATEGIES, Settings


def _add_query_args(sub):
    sub.add_argument("query")
    sub.add_argument("--strategy", default="hybrid_rerank", choices=STRATEGIES)
    sub.add_argument("--top-k", type=int, default=5)
    sub.add_argument("--json", action="store_true")


def _add_eval_and_ops(sub):
    p_eval = sub.add_parser("eval")
    eval_sub = p_eval.add_subparsers(dest="subcmd", required=True)
    p_erun = eval_sub.add_parser("run")
    p_erun.add_argument("--strategy", default="hybrid_rerank", choices=STRATEGIES)
    p_erun.add_argument("--top-k", type=int, default=5)
    p_erun.add_argument("--policy", default="policies/default.yaml")
    p_erun.add_argument("--out", default="dist")
    p_erun.set_defaults(fn=cli_cmds.cmd_eval_run)

    p_eab = eval_sub.add_parser("ablation")
    p_eab.add_argument("--strategies", default="bm25,vector,hybrid,hybrid_rerank")
    p_eab.add_argument("--top-k", type=int, default=5)
    p_eab.add_argument("--policy", default="policies/default.yaml")
    p_eab.add_argument("--out", default="dist/ablation")
    p_eab.set_defaults(fn=cli_cmds.cmd_eval_ablation)

    p_base = sub.add_parser("baseline")
    base_sub = p_base.add_subparsers(dest="subcmd", required=True)
    p_bset = base_sub.add_parser("set")
    p_bset.add_argument("bundle")
    p_bset.set_defaults(fn=cli_cmds.cmd_baseline_set)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("zip_path")
    p_ver.set_defaults(fn=cli_cmds.cmd_verify)

    p_grd = sub.add_parser("guard")
    grd_sub = p_grd.add_subparsers(dest="subcmd", required=True)
    p_leak = grd_sub.add_parser("leak")
    p_leak.add_argument("--bench", default="data/eval/bench_200.json")
    p_leak.set_defaults(fn=cli_cmds.cmd_guard_leak)

    p_srv = sub.add_parser("serve")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--preload", action="store_true")
    p_srv.set_defaults(fn=cli_cmds.cmd_serve)


def build_parser():
    parser = argparse.ArgumentParser(prog="rag-gate", description="RAG 检索评测与回归门禁 CLI")
    parser.add_argument("--db", default=os.getenv("RAG_DB", "data/rag.db"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db").set_defaults(fn=cli_cmds.cmd_init_db)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("path")
    p_ing.add_argument("--glob", default="**/*.md")
    p_ing.add_argument("--license", default="unknown")
    p_ing.set_defaults(fn=cli_cmds.cmd_ingest)

    p_idx = sub.add_parser("index")
    idx_sub = p_idx.add_subparsers(dest="subcmd", required=True)
    p_bld = idx_sub.add_parser("build")
    p_bld.add_argument("--embed-backend", choices=("bge", "lsa", "openai_compat"), default=None)
    p_bld.set_defaults(fn=cli_cmds.cmd_index_build)

    p_search = sub.add_parser("search")
    _add_query_args(p_search)
    p_search.set_defaults(fn=cli_cmds.cmd_search)

    p_ask = sub.add_parser("ask")
    _add_query_args(p_ask)
    p_ask.set_defaults(fn=cli_cmds.cmd_ask)

    _add_eval_and_ops(sub)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    settings = Settings(db=Path(args.db))
    return int(args.fn(settings, args))


if __name__ == "__main__":
    raise SystemExit(main())
