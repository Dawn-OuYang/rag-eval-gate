from contextlib import closing

import numpy as np

from .db import connect, write_tx
from .embedders import normalized
from .textproc import sha


def embed_with_cache(db, embedder, texts):
    keys = [sha(text) for text in texts]
    unique = dict(zip(keys, texts))
    vectors = {}
    with closing(connect(db)) as conn:
        for key in unique:
            row = conn.execute("SELECT dim,vec FROM embeddings WHERE text_sha=? AND model_id=?",
                               (key, embedder.model_id)).fetchone()
            if row:
                vectors[key] = np.frombuffer(row["vec"], dtype="<f4").reshape(row["dim"])
    missing = [key for key in unique if key not in vectors]
    dim = len(next(iter(vectors.values()))) if vectors else embedder.dim
    for start in range(0, len(missing), 64):
        batch = missing[start:start + 64]
        data = embedder.embed([unique[key] for key in batch])
        values = normalized(data, len(batch), dim)
        dim = values.shape[1]
        with write_tx(db) as conn:
            conn.executemany("INSERT OR IGNORE INTO embeddings VALUES(?,?,?,?)", (
                (key, embedder.model_id, dim, vec.astype("<f4").tobytes())
                for key, vec in zip(batch, values)))
        vectors.update(zip(batch, values))
    result = np.stack([vectors[key] for key in keys]) if keys else np.empty((0, dim), dtype="<f4")
    return result, {"cache_hits": len(keys) - len(missing), "cache_misses": len(missing)}
