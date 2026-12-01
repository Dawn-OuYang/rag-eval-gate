from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .config import REFUSAL_MIN_SCORE, RERANK_CANDIDATES, RRF_K, STRATEGIES, ServiceError
from .textproc import tokenize


def rrf_fuse(rank_lists, k=RRF_K):
    scores = defaultdict(float)
    for ranking in rank_lists:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (k + rank)
    return scores


def ranked(scores, limit, chunks=None):
    if chunks is not None:
        return sorted(scores, key=lambda key: (-scores[key], chunks[key].chunk_id))[:limit]
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


@dataclass(frozen=True)
class SearchResult:
    hits: list
    refused: bool
    refusal_signal: float
    retrieve_ms: float
    rerank_ms: float
    total_ms: float

    def public(self):
        return dict(hits=self.hits, refused=self.refused,
                    refusal_signal=self.refusal_signal, latency_ms=self.total_ms)


def candidates(cache, query, strategy, limit):
    terms = tokenize(query)
    sparse, dense = {}, {}
    if strategy != "vector":
        values = cache.bm25.scores(terms)
        sparse = {i: float(v) for i, v in enumerate(values) if v > 0}
    if strategy == "bm25":
        denominator = sum(cache.bm25.idf.get(term, 0) for term in terms)
        return sparse, max(sparse.values(), default=0) / denominator if denominator else 0
    if cache.chunks:
        values = cache.vectors @ cache.embedder.query(query)
        dense = {i: float(score) for i, score in enumerate(values)}
    signal = max(dense.values(), default=0)
    if strategy == "vector":
        return dense, signal
    return rrf_fuse([ranked(sparse, limit, cache.chunks), ranked(dense, limit, cache.chunks)]), signal


def search(cache, query, strategy="hybrid_rerank", top_k=5):
    if strategy not in STRATEGIES or not 1 <= top_k <= 20 or not 1 <= len(query.strip()) <= 500:
        raise ValueError("非法策略、查询长度或 top_k")
    start = perf_counter()
    limit = max(RERANK_CANDIDATES, top_k)
    try:
        scores, signal = candidates(cache, query, strategy, limit)
        middle = perf_counter()
        if strategy == "hybrid_rerank" and scores:
            ids = ranked(scores, limit, cache.chunks)
            logits = cache.reranker.score(query, [cache.chunks[i].passage for i in ids])
            if len(logits) != len(ids) or not np.isfinite(logits).all():
                raise ValueError("精排分数缺失或非法")
            scores = dict(zip(ids, map(float, logits)))
            signal = cache.reranker.signal(max(scores.values()))
    except Exception as exc:
        raise ServiceError(503, "model_unavailable", f"检索模型不可用: {exc}") from exc
    hits = []
    for rank, i in enumerate(ranked(scores, top_k, cache.chunks), 1):
        chunk = cache.chunks[i]
        hits.append(dict(rank=rank, chunk_id=chunk.chunk_id, doc_id=chunk.doc_id,
                         heading_path=chunk.heading_path, score=scores[i], snippet=chunk.text[:240]))
    end = perf_counter()
    return SearchResult(hits, not hits or signal < REFUSAL_MIN_SCORE[strategy], float(signal),
                        (middle-start)*1000, (end-middle)*1000 if strategy == "hybrid_rerank" else 0,
                        (end-start)*1000)
