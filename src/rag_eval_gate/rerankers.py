import math
import threading

from .config import RERANK_MODEL, model_dir, offline
from .textproc import tokenize


class Overlap:
    model_id = "overlap"

    def score(self, query, texts):
        terms = set(tokenize(query))
        return [len(terms.intersection(tokenize(text))) / max(1, len(terms)) for text in texts]

    def signal(self, score):
        return score


class BgeReranker:
    model_id = RERANK_MODEL

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                    self._model = TextCrossEncoder(
                        model_name=RERANK_MODEL, cache_dir=model_dir(), providers=["CPUExecutionProvider"]
                    )
        return self._model

    def score(self, query, texts):
        if not texts:
            return []
        return list(self._get_model().rerank(query, texts))

    def signal(self, score):
        return 1 / (1 + math.exp(-max(-700, min(700, score))))


_RERANK_CACHE = {}
_RERANK_LOCK = threading.Lock()


def get_reranker(backend):
    if offline() or backend == "overlap":
        return Overlap()
    if backend == "bge":
        key = model_dir()
        with _RERANK_LOCK:
            if key not in _RERANK_CACHE:
                _RERANK_CACHE[key] = BgeReranker()
            return _RERANK_CACHE[key]
    raise ValueError(f"未知精排后端: {backend}")
