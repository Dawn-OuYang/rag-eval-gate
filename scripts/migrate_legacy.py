import argparse
import json
import os
from pathlib import Path


def export_legacy(src_dir: Path, out_dir: Path) -> dict:
    """只读读取旧版 JSON 知识库，导出为 Markdown 目录（绝不改动原目录）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    kb = json.loads((src_dir / "knowledge_base.json").read_text(encoding="utf-8"))
    exp_path = src_dir / "knowledge_expansion.json"
    if exp_path.exists():
        kb.extend(json.loads(exp_path.read_text(encoding="utf-8")))
    dedup = {item["id"]: item for item in kb}
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, item in sorted(dedup.items()):
        md = (
            f"# {item['title']}\n\n"
            f"- 学科：{item.get('specialty', '')} / {item.get('subject', '')}\n"
            f"- 来源：{item.get('source', '')}\n\n"
            f"{item['content']}\n"
        )
        (docs_dir / f"{doc_id}.md").write_text(md, encoding="utf-8", newline="\n")
    return {"exported_docs": len(dedup), "out_dir": str(out_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only migration helper for legacy JSON KB.")
    parser.add_argument("--src", default=os.getenv("RAG_LEGACY_DIR", ""), help="Legacy data directory path")
    parser.add_argument("--out", default="dist/legacy_export")
    args = parser.parse_args()
    if not args.src:
        parser.error("请通过 --src 或环境变量 RAG_LEGACY_DIR 指定源数据目录。")
    print(json.dumps(export_legacy(Path(args.src), Path(args.out)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
