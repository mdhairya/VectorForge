"""Evaluate ranked document IDs against per-query relevance grades."""
from math import log2, isfinite
from statistics import mean


def evaluate(cases: list[tuple[list[int], dict[int, float]]], k: int) -> dict[str, float]:
    """Average per-query metrics including zero scores for unanswerable queries."""
    if k < 1 or not cases:
        raise ValueError("Expected queries and a positive cutoff")

    def dcg(values: list[float]) -> float:
        return sum(g/log2(i+2) for i, g in enumerate(values))

    rows = []
    for ranking, labels in cases:
        top = ranking[:k]
        if len(set(top)) != len(top):
            raise ValueError("Duplicate document")
        if any(not isfinite(v) or v < 0 for v in labels.values()):
            raise ValueError("Invalid relevance")
        gains = [labels.get(i, 0.) for i in top]
        hits = [i for i, v in enumerate(gains, 1) if v > 0]
        relevant = sum(v > 0 for v in labels.values())
        ideal = dcg(sorted(labels.values(), reverse=True)[:k])
        rows.append({"precision": len(hits)/k, "recall": len(hits)/max(1, relevant),
                     "mrr": 1/hits[0] if hits else 0.,
                     "ndcg": dcg(gains)/ideal if ideal else 0.})
    return {key: mean(row[key] for row in rows) for key in rows[0]}
