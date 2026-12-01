import argparse
import re
from pathlib import Path

REF_RE = re.compile(r"`((?:src|tests|scripts|policies|data)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+):(\d+)(?:-(\d+))?`")


def check_refs(doc_path: Path, root: Path) -> tuple[int, list[str]]:
    text = doc_path.read_text(encoding="utf-8")
    matches = REF_RE.findall(text)
    if not matches:
        return 0, ["未找到任何 文件:行号 引用"]
    errors = []
    line_cache = {}
    for rel, start_s, end_s in matches:
        target = root / rel
        if not target.exists():
            errors.append(f"文件不存在: {rel}:{start_s}")
            continue
        if rel not in line_cache:
            line_cache[rel] = len(target.read_text(encoding="utf-8").splitlines())
        total = line_cache[rel]
        start = int(start_s)
        end = int(end_s) if end_s else start
        if start < 1 or end < start or end > total:
            errors.append(f"行号越界: {rel}:{start}" + (f"-{end}" if end_s else "") + f" (总行数 {total})")
    return len(matches), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify every file:line reference in docs.")
    parser.add_argument("doc", default="docs/INTERVIEW_QA.md", nargs="?")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    count, errors = check_refs(Path(args.doc), root)
    if errors:
        for err in errors:
            print("ERROR:", err)
        return 1
    print(f"OK: verified {count} file:line references in {args.doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
