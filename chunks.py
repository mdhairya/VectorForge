"""Portable source-backed chunk index."""
import json
from pathlib import Path

from retrieval import Index


class Chunks:
    """Retain document IDs and half-open source offsets."""

    def __init__(self, docs: list[str], size: int, overlap: int = 0):
        if type(size) != int or type(overlap) != int or not 0 <= overlap < size:
            raise ValueError("Require 0 <= overlap < size")
        if not isinstance(docs, list) or not all(isinstance(d, str) for d in docs):
            raise ValueError("Expected a list of documents")
        self.docs = tuple(docs)
        self.size, self.overlap = size, overlap
        self.spans = []
        for i, text in enumerate(docs):
            for start in range(0, len(text), size-overlap):
                end = min(start+size, len(text))
                self.spans.append((i, start, end))
                if end == len(text):
                    break
        self.index = Index([docs[i][a:b] for i, a, b in self.spans])

    def search(self, query: str, k: int = 5) -> list[tuple[int, int, int, float]]:
        """Return document ID, start, end and cosine score."""
        return [(*self.spans[i], score) for i, score in self.index.search(query, k)]

    def save(self, path: Path) -> None:
        """Write source data without executable serialization."""
        path.write_text(json.dumps([1, self.docs, self.size, self.overlap]), encoding="utf8")

    @classmethod
    def load(cls, path: Path) -> "Chunks":
        """Rebuild from version one source data."""
        version, docs, size, overlap = json.loads(path.read_text(encoding="utf8"))
        if version != 1:
            raise ValueError("Unsupported version")
        return cls(docs, size, overlap)
