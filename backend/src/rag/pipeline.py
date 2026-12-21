import threading
import time
from dataclasses import asdict

from rag.config import Settings
from rag.generation.guardrails import extract_citations, lexical_groundedness
from rag.generation.prompts import REFUSAL, build_messages
from rag.ingestion.chunking import DocumentChunker
from rag.ingestion.loaders import load_bytes
from rag.retrieval.hybrid import reciprocal_rank_fusion


def _ms(t):
    return round((time.perf_counter() - t) * 1000, 1)


class RAGPipeline:
    """All components are injected, so tests can pass fakes (HashEmbedder, FakeLLM, in-memory Qdrant)."""

    def __init__(self, settings, embedder, store, bm25, reranker, llm, chunker):
        self.s = settings
        self.embedder, self.store, self.bm25 = embedder, store, bm25
        self.reranker, self.llm, self.chunker = reranker, llm, chunker
        self._write_lock = threading.Lock()

    # ---------- INGEST ----------
    def ingest(self, data: bytes, filename: str):
        doc = load_bytes(data, filename)
        with self._write_lock:
            if self.store.has_document(doc.doc_id):
                return {"doc_id": doc.doc_id, "source": doc.source, "status": "duplicate"}
            chunks = self.chunker.chunk(doc)
            vectors = self.embedder.embed_documents([c.embedding_text for c in chunks])
            self.store.upsert(chunks, vectors)
            self.bm25.add(chunks)
            self.bm25.save()
        return {"doc_id": doc.doc_id, "source": doc.source, "status": "ingested", "chunks": len(chunks)}

    def list_documents(self):
        docs = {}
        for c in self.bm25.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "source": c.source, "chunks": 0})
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["source"].lower())

    def delete(self, doc_id):
        with self._write_lock:
            existed = any(c.doc_id == doc_id for c in self.bm25.chunks)
            self.store.delete_document(doc_id)
            self.bm25.remove_document(doc_id)
            self.bm25.save()
        return existed

    # ---------- RETRIEVE ----------
    def retrieve(self, question, timings, doc_ids=None):
        t = time.perf_counter()
        k = self.s.top_k_retrieve
        lists = []
        if self.s.retrieval_mode in ("vector", "hybrid"):
            lists.append(self.store.search(self.embedder.embed_query(question), k, doc_ids))
        if self.s.retrieval_mode in ("bm25", "hybrid"):
            lists.append(self.bm25.search(question, k, doc_ids))
        fused = reciprocal_rank_fusion(lists, k=60)[:k] if len(lists) > 1 else lists[0]
        timings["retrieval_ms"] = _ms(t)

        t = time.perf_counter()
        reranked = self.reranker.rerank(question, [c for c, _ in fused], self.s.top_k_final)
        timings["rerank_ms"] = _ms(t)
        return reranked

    def _is_relevant(self, reranked):
        # relevance gate: no good chunks -> don't call the LLM at all (no hallucination, no cost)
        return bool(reranked) and reranked[0][1] >= self.s.min_relevance_score

    @staticmethod
    def _source(c, score=None):
        d = asdict(c)
        if score is not None:
            d["score"] = round(float(score), 4)
        return d

    def _postprocess(self, answer, chunks):
        valid, invalid = extract_citations(answer, chunks)
        refused = answer.strip().startswith(REFUSAL[:40])
        score, unsupported = (1.0, []) if refused else lexical_groundedness(answer, chunks)
        return {
            "citations": [{"n": n, "source": chunks[n - 1].source, "page": chunks[n - 1].page,
                           "section": chunks[n - 1].section, "snippet": chunks[n - 1].text[:300]}
                          for n in valid],
            "groundedness": {"score": round(score, 3), "unsupported": unsupported, "invalid_citations": invalid},
            "flagged": score < self.s.groundedness_threshold,
            "refused": refused,
        }

    # ---------- QUERY ----------
    def query(self, question, doc_ids=None):
        timings = {}
        reranked = self.retrieve(question, timings, doc_ids)

        if not self._is_relevant(reranked):
            return {"answer": REFUSAL, "refused": True, "citations": [], "sources": [],
                    "groundedness": {"score": 1.0, "unsupported": [], "invalid_citations": []},
                    "flagged": False, "latency": timings, "usage": {}}

        chunks = [c for c, _ in reranked]
        t = time.perf_counter()
        answer, usage = self.llm.complete(build_messages(question, chunks))
        timings["llm_ms"] = _ms(t)

        return {"answer": answer, **self._postprocess(answer, chunks),
                "sources": [self._source(c, s) for c, s in reranked],
                "latency": timings, "usage": usage,
                "retrieved_contexts": [c.text for c in chunks]}

    def stream_query(self, question, doc_ids=None):
        """Yields (event, data) tuples: sources -> token* -> done."""
        timings = {}
        reranked = self.retrieve(question, timings, doc_ids)

        if not self._is_relevant(reranked):
            yield "sources", []
            yield "token", REFUSAL
            yield "done", {"refused": True, "groundedness": 1.0, "unsupported": [],
                           "invalid_citations": [], "flagged": False, "latency": timings}
            return

        chunks = [c for c, _ in reranked]
        yield "sources", [self._source(c, s) for c, s in reranked]

        t = time.perf_counter()
        full = ""
        for token in self.llm.stream(build_messages(question, chunks)):
            full += token
            yield "token", token
        timings["llm_ms"] = _ms(t)

        post = self._postprocess(full, chunks)
        yield "done", {"refused": post["refused"], "groundedness": post["groundedness"]["score"],
                       "unsupported": post["groundedness"]["unsupported"],
                       "invalid_citations": post["groundedness"]["invalid_citations"],
                       "flagged": post["flagged"], "latency": timings}


def build_pipeline(settings: Settings, qdrant_client=None, **overrides) -> RAGPipeline:
    """Builds the real (or offline, via RAG_*_PROVIDER settings) pipeline. `overrides` replace components."""
    from qdrant_client import QdrantClient

    from rag.embeddings import Embedder, HashEmbedder
    from rag.generation.llm import FakeLLM, LLMClient
    from rag.retrieval.bm25 import BM25Index
    from rag.retrieval.reranker import LexicalReranker, Reranker
    from rag.retrieval.vector_store import QdrantStore

    s = settings
    embedder = overrides.get("embedder") or (
        HashEmbedder() if s.embedding_provider == "hash" else Embedder(s.embedding_model, s.query_prefix))
    if qdrant_client is None:
        qdrant_client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=s.qdrant_path)
    store = QdrantStore(qdrant_client, s.collection, embedder.dim)
    bm25 = overrides.get("bm25") or BM25Index(s.bm25_path)
    reranker = overrides.get("reranker") or (
        LexicalReranker() if s.reranker == "none" else Reranker(s.reranker_model))
    llm = overrides.get("llm") or (
        FakeLLM() if s.llm_provider == "fake"
        else LLMClient(s.llm_base_url, s.llm_api_key, s.llm_model, timeout=s.llm_timeout))
    chunker = overrides.get("chunker") or DocumentChunker(s.chunker, s.chunk_size, s.chunk_overlap)
    return RAGPipeline(s, embedder, store, bm25, reranker, llm, chunker)
