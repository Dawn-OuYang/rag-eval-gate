import argparse
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import yaml


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_zip(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "rag-eval-gate/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _is_valid_md(rel_path: str, text: str, min_chars: int) -> bool:
    parts = Path(rel_path).parts
    if any(p.startswith("_") or p.startswith(".") for p in parts):
        return False
    name_low = Path(rel_path).name.lower()
    if name_low in {"readme.md", "summary.md", "changelog.md", "contributing.md"}:
        return False
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False
    cjk_count = sum(1 for ch in stripped if "\u4e00" <= ch <= "\u9fff")
    return cjk_count >= 30


def build_corpus(sources_path: Path, out_dir: Path) -> dict:
    cfg = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    seen_hashes = set()
    notice_lines = [
        "# Third-Party Corpus Notice",
        "",
        "本语料由 `scripts/build_corpus.py` 从公开开源仓库固定版本拉取并本地过滤构建（原始文件位于被 `.gitignore` 忽略的 `data/corpus/raw/`）：",
        "",
    ]
    for src in cfg["sources"]:
        name = src["name"]
        raw_zip = _download_zip(src["url"])
        zip_sha = _sha256(raw_zip)
        subdir = src.get("subdir", "").strip("/")
        min_chars = int(src.get("min_chars", 150))
        kept = 0
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".md"):
                    continue
                inner = member.split("/", 1)[1] if "/" in member else member
                if subdir:
                    prefix = subdir + "/"
                    if not inner.startswith(prefix):
                        continue
                    rel = inner[len(prefix):]
                else:
                    rel = inner
                raw_text = zf.read(member).decode("utf-8", errors="ignore").replace("\r\n", "\n")
                if not _is_valid_md(rel, raw_text, min_chars):
                    continue
                body_bytes = raw_text.encode("utf-8")
                digest = _sha256(body_bytes)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                dest = out_dir / name / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body_bytes)
                manifest_entries.append({
                    "source": name,
                    "repo": src["repo"],
                    "ref": src["ref"],
                    "license": src["license"],
                    "rel_path": f"{name}/{rel}",
                    "sha256": digest,
                    "bytes": len(body_bytes),
                })
                kept += 1
        notice_lines.append(f"- **{name}** (`{src['repo']}` @ `{src['ref']}`): 许可 `{src['license']}`，保留 {kept} 篇文档，归档 SHA256 `{zip_sha[:16]}...`")

    manifest_path = sources_path.parent / "MANIFEST.json"
    manifest_payload = {
        "total_docs": len(manifest_entries),
        "total_bytes": sum(e["bytes"] for e in manifest_entries),
        "files": manifest_entries,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (sources_path.parent / "NOTICE.md").write_text("\n".join(notice_lines) + "\n", encoding="utf-8", newline="\n")
    return manifest_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build reproducible Chinese technical markdown corpus.")
    parser.add_argument("--sources", default="data/corpus/sources.yaml")
    parser.add_argument("--out", default="data/corpus/raw")
    args = parser.parse_args()
    summary = build_corpus(Path(args.sources), Path(args.out))
    print(json.dumps({"total_docs": summary["total_docs"], "total_bytes": summary["total_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
