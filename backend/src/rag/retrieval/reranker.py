import math

from rag.text_utils import tokenize


def _sigmoid(s):
    return 1 / (1 + math.exp(-s))


class Reranker:
    """Cross-encoder: reads (query, chunk) together. Slower than a bi-encoder but much more accurate,
    so it only re-orders the top candidates from the fast retrievers (two-stage retrieval)."""

    def __init__(self, model_name):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query, chunks, top_k=5):
        if not chunks:
            return []
        pairs = [(query, c.embedding_text) for c in chunks]
        scores = [float(s) for s in self.model.predict(pairs)]
        # some versions return raw logits -> squash to 0-1 so the relevance threshold means something
        if any(s < 0 or s > 1 for s in scores):
            scores = [_sigmoid(s) for s in scores]
        ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
        return ranked[:top_k]


class LexicalReranker:
    """No-model fallback (tests/CI, RAG_RERANKER=none): keeps the fused order,
    score = fraction of query terms present in the chunk, so the relevance gate still works."""

    def rerank(self, query, chunks, top_k=5):
        q = set(tokenize(query))
        return [(c, len(q & set(tokenize(c.embedding_text))) / max(len(q), 1)) for c in chunks[:top_k]]
