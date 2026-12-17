"""Offline retrieval with caller-provided embeddings."""
from math import hypot, isfinite, fsum
from collections import defaultdict

from retrieval import Index


def unit(vector: list[float]) -> list[float]:
    """Normalize a nonzero finite embedding."""
    norm = hypot(*vector)
    if not norm or not isfinite(norm):
        raise ValueError("Invalid norm")
    return [v/norm for v in vector]


class Hybrid:
    """Pair each text with an embedding at the same index."""

    def __init__(self, docs: list[str], vectors: list[list[float]]):
        if not docs or len(docs) != len(vectors):
            raise ValueError("Provide one vector per document")
        self.lexical = Index(docs)
        self.vectors = [unit(v) for v in vectors]
        self.width = len(vectors[0])
        if any(len(v) != self.width for v in vectors):
            raise ValueError("Inconsistent dimensions")

    def search(self, query: str, vector: list[float], k: int = 5,
               alpha: float = .5) -> list[tuple[int, float]]:
        """Set alpha to one for dense retrieval or zero for lexical."""
        if not 0 <= alpha <= 1 or k < 0 or len(vector) != self.width:
            raise ValueError("Invalid mix, limit or dimension")
        q = unit(vector)
        dense = [(i, fsum(a*b for a, b in zip(q, row)))
                 for i, row in enumerate(self.vectors)]
        dense.sort(key=lambda pair: -pair[1])
        sparse = self.lexical.search(query, len(dense))
        scores = defaultdict(float)
        for weight, ranking in ((alpha, dense), (1-alpha, sparse)):
            for rank, (i, score) in enumerate(ranking, 1):
                if weight and score > 0:
                    scores[i] += weight/(60+rank)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
