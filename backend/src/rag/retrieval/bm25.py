import json
import os
from dataclasses import asdict
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag.models import Chunk
from rag.text_utils import tokenize


class BM25Index:
    """Keyword index. Catches exact tokens (policy IDs, error codes, names) that embeddings miss."""

    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self.chunks: list[Chunk] = []
        self._bm25 = None
        if self.path and self.path.exists():
            self.load()

    def add(self, chunks):
        self.chunks.extend(chunks)
        self._bm25 = None          # lazy rebuild on next search

    def remove_document(self, doc_id):
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._bm25 = None

    def search(self, query, k=20, doc_ids=None):
        if not self.chunks:
            return []
        if self._bm25 is None:
            self._bm25 = BM25Okapi([tokenize(c.embedding_text) or ["<empty>"] for c in self.chunks])
        scores = self._bm25.get_scores(tokenize(query))
        allowed = set(doc_ids) if doc_ids else None
        idx = [i for i in range(len(scores))
               if scores[i] > 0 and (allowed is None or self.chunks[i].doc_id in allowed)]
        top = sorted(idx, key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    # JSON, not pickle: unpickling an untrusted file can execute arbitrary code
    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(c) for c in self.chunks]), encoding="utf-8")
        os.replace(tmp, self.path)   # atomic swap, no half-written index on crash

    def load(self):
        self.chunks = [Chunk(**d) for d in json.loads(self.path.read_text(encoding="utf-8"))]
        self._bm25 = None
