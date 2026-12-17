"""Sparse lexical retrieval with a term-to-document index."""
from collections import Counter, defaultdict
from math import hypot, log
import re


def terms(text: str) -> Counter[str]:
    """Count Unicode word tokens ignoring case."""
    return Counter(re.findall(r"\w+", text.casefold()))


class Index:
    """Use input positions as stable document IDs."""

    def __init__(self, documents: list[str]):
        rows = [terms(text) for text in documents]
        df = Counter(word for row in rows for word in row)
        self.idf = {w: 1 + log((1 + len(rows))/(1 + n)) for w, n in df.items()}
        self.postings = defaultdict(list)
        for i, row in enumerate(rows):
            for word, weight in self.vector(row).items():
                self.postings[word].append((i, weight))

    def vector(self, row: Counter[str]) -> dict[str, float]:
        """Normalize sublinear term weights in the corpus vocabulary."""
        weights = {w: (1 + log(n))*self.idf[w] for w, n in row.items()
                   if w in self.idf and n > 0}
        norm = hypot(*weights.values())
        return {w: x/norm for w, x in weights.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Return positive cosine scores, breaking ties by document ID."""
        if k < 0:
            raise ValueError("Negative result limit")
        scores = defaultdict(float)
        for word, weight in self.vector(terms(query)).items():
            for i, x in self.postings[word]:
                scores[i] += weight*x
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def demo() -> float:
    """Compute mean reciprocal rank with one relevant document per query."""
    index = Index(["neural network training", "network cable", "coffee beans"])
    cases = [("neural", 0), ("network", 1), ("beans", 2)]
    total = 0.
    for query, target in cases:
        for rank, (i, _) in enumerate(index.search(query), 1):
            if i == target:
                total += 1/rank
                break
    return total/len(cases)
