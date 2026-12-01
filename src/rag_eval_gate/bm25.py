from collections import Counter, defaultdict

import numpy as np


class Bm25Index:
    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.lengths = np.array([len(row) for row in documents])
        self.average = self.lengths.mean() if len(documents) else 0
        for i, row in enumerate(documents):
            for token, count in Counter(row).items():
                self.postings[token].append((i, count))
        self.idf = {t: np.log1p((len(documents) - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    @classmethod
    def build(cls, documents):
        return cls(documents)

    def scores(self, terms):
        scores = np.zeros(len(self.lengths))
        avg = self.average or 1.0
        for term in terms:
            for i, count in self.postings.get(term, ()):
                norm = 1.5 * (0.25 + 0.75 * self.lengths[i] / avg)
                scores[i] += self.idf[term] * count * 2.5 / (count + norm)
        return scores
