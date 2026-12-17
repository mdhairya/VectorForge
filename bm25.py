"""Okapi BM25 with corpus-local document IDs."""
from collections import defaultdict
from math import log1p, isfinite

from retrieval import terms


class BM25:
    """Precompute length penalties for a static corpus."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = .75):
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid saturation or length weight")
        rows = [terms(doc) for doc in docs]
        self.n = len(rows)
        avg = sum(r.total() for r in rows)/max(self.n, 1)
        self.postings = defaultdict(list)
        for i, row in enumerate(rows):
            if not row:
                continue
            penalty = k1*(1-b+b*row.total()/avg)
            for term, count in row.items():
                weight = count*(k1+1)/(count+penalty)
                self.postings[term].append((i, weight))

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Return positive scores ordered by descending relevance."""
        if k < 0:
            raise ValueError("Negative limit")
        scores = defaultdict(float)
        for term in terms(query):
            matches = self.postings.get(term, ())
            df = len(matches)
            idf = log1p((self.n-df+.5)/(df+.5))
            for i, weight in matches:
                scores[i] += idf*weight
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
