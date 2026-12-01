import re
from dataclasses import dataclass

from .config import CHUNK_SIZE, OVERLAP


@dataclass(frozen=True)
class ChunkDraft:
    heading_path: str
    text: str


def sections(text, title):
    headings, lines = [], []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        heading = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*$", line)
        if heading and not fence:
            yield " > ".join(name for _, name in headings) or title, "\n".join(lines)
            level = len(heading[1])
            headings = [(n, name) for n, name in headings if n < level]
            headings.append((level, heading[2]))
            lines = []
        else:
            lines.append(line)
        if marker and not fence:
            fence = marker[1]
        elif fence and re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line):
            fence = ""
    yield " > ".join(name for _, name in headings) or title, "\n".join(lines)


def split_sections(pairs):
    drafts = []
    for path, body in pairs:
        body = body.strip()
        for start in range(0, len(body), CHUNK_SIZE - OVERLAP):
            drafts.append(ChunkDraft(path, body[start:start + CHUNK_SIZE]))
            if start + CHUNK_SIZE >= len(body):
                break
    return drafts


def split_markdown(text, title):
    return split_sections(sections(text, title))
