import hashlib
import re
from datetime import datetime, timezone

WORDS = re.compile(r"[a-zA-Z0-9_]+|[\u3400-\u9fff]+")


def sha(value):
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def tokenize(text):
    result = []
    for word in WORDS.findall(text.lower()):
        if word.isascii() or len(word) == 1:
            result.append(word)
        else:
            result.extend(word[i:i + 2] for i in range(len(word) - 1))
    return result
