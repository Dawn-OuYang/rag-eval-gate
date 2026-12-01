import os
import threading
from collections import Counter

import httpx
import numpy as np

from .config import BGE, model_dir, offline
from .textproc import sha, tokenize


def normalized(vectors, count, dim=0):
    if count == 0:
        return np.empty((0, dim), dtype="<f4")
    result = np.asarray(vectors, dtype="<f4")
    if result.ndim != 2 or result.shape[0] != count or result.shape[1] == 0:
        raise ValueError("向量行数或维度非法")
    if dim and result.shape[1] != dim:
        raise ValueError("向量维度不一致")
    if not np.isfinite(result).all():
        raise ValueError("向量含非有限数值")
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    return result / np.where(lengths > 0, lengths, 1)


class Lsa:
    def __init__(self, corpus):
        rows = [Counter(tokenize(text)) for text in corpus]
        df = Counter(token for row in rows for token in row)
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        self.idf = np.array([1 + np.log((1 + len(rows)) / (1 + df[t])) for t in self.vocab])
        if not rows or not self.vocab:
            self.basis = np.empty((0, 0), dtype=np.float32)
            self.dim = 1
        else:
            matrix = self.matrix(rows)
            _, _, basis = np.linalg.svd(matrix, full_matrices=False)
            self.basis = basis[:256].copy()
            if self.basis.size:
                peaks = np.abs(self.basis).argmax(axis=1)
                self.basis *= np.sign(self.basis[np.arange(len(peaks)), peaks])[:, None]
            self.dim = max(1, len(self.basis))
        fingerprint = sha("".join(sha(text) for text in corpus))[:12]
        self.model_id = f"lsa-{fingerprint}-d{self.dim}"

    def matrix(self, rows):
        matrix = np.zeros((len(rows), len(self.vocab)), dtype=np.float32)
        for i, row in enumerate(rows):
            for token, count in row.items():
                if token in self.vocab:
                    j = self.vocab[token]
                    matrix[i, j] = (1 + np.log(count)) * self.idf[j]
        return matrix

    def embed(self, texts):
        if not texts:
            return np.empty((0, self.dim), dtype="<f4")
        rows = [Counter(tokenize(text)) for text in texts]
        values = self.matrix(rows) @ self.basis.T if self.basis.size else np.zeros((len(rows), self.dim))
        return normalized(values, len(texts), self.dim)

    def query(self, text):
        return self.embed([text])[0]


class Bge:
    model_id = BGE
    dim = 512

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding
                    self._model = TextEmbedding(model_name=BGE, cache_dir=model_dir(), providers=["CPUExecutionProvider"])
        return self._model

    def embed(self, texts):
        if not texts:
            return np.empty((0, self.dim), dtype="<f4")
        return normalized(list(self._get_model().passage_embed(texts)), len(texts), self.dim)

    def query(self, text):
        return normalized(list(self._get_model().query_embed(text)), 1, self.dim)[0]


class OpenAICompat:
    def __init__(self, transport=None):
        self.base = os.environ["RAG_OPENAI_BASE_URL"].rstrip("/")
        self.model = os.environ["RAG_OPENAI_MODEL"]
        self.model_id = f"openai_compat:{sha(self.base)[:16]}:{self.model}"
        self.transport = transport
        self.dim = 0

    def embed(self, texts):
        if not texts:
            return np.empty((0, self.dim or 1), dtype="<f4")
        if offline() and not isinstance(self.transport, httpx.MockTransport):
            raise ValueError("离线模式禁止网络请求")
        key = os.getenv("RAG_OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(transport=self.transport, headers=headers, timeout=30) as client:
            response = client.post(self.base + "/embeddings", json={"model": self.model, "input": texts})
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("服务返回的向量序号不完整")
        values = normalized([row["embedding"] for row in rows], len(texts), self.dim)
        self.dim = values.shape[1]
        return values

    def query(self, text):
        return self.embed([text])[0]


_BGE_CACHE = {}
_BGE_LOCK = threading.Lock()


def get_embedder(backend, corpus):
    if backend not in ("lsa", "bge", "openai_compat"):
        raise ValueError(f"未知向量后端: {backend}")
    if offline() or backend == "lsa":
        return Lsa(corpus)
    if backend == "bge":
        key = model_dir()
        with _BGE_LOCK:
            if key not in _BGE_CACHE:
                _BGE_CACHE[key] = Bge()
            return _BGE_CACHE[key]
    return OpenAICompat()
