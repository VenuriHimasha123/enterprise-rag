import hashlib

from rag.text_utils import tokenize


class Embedder:
    """Sentence-transformers bi-encoder (default: BAAI/bge-small-en-v1.5, 384 dims, CPU friendly)."""

    def __init__(self, model_name, query_prefix=""):
        from sentence_transformers import SentenceTransformer   # heavy import, only when actually used

        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix   # BGE was trained with an instruction on the query side
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts):
        # normalized -> dot product == cosine similarity
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True).tolist()


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. No model download: used in tests and CI."""

    def __init__(self, dim=256):
        self.dim = dim

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)

    def _v(self, text):
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        n = sum(x * x for x in v) ** 0.5 or 1
        return [x / n for x in v]
