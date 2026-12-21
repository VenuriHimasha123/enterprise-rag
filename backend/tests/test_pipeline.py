from conftest import IT_MD, LEAVE_MD

from rag.generation.guardrails import extract_citations, lexical_groundedness
from rag.generation.prompts import REFUSAL
from rag.models import Chunk


def test_end_to_end(pipeline):
    pipeline.ingest(LEAVE_MD, "leave.md")
    out = pipeline.query("How many days of annual leave do employees get?")
    assert not out["refused"]
    assert "14 days" in out["answer"]
    assert out["citations"][0]["source"] == "leave.md"
    assert out["citations"][0]["section"] == "HR Policy > Annual Leave"
    assert out["groundedness"]["score"] > 0.6
    assert set(out["latency"]) >= {"retrieval_ms", "rerank_ms", "llm_ms"}


def test_duplicate_upload_is_idempotent(pipeline):
    first = pipeline.ingest(LEAVE_MD, "leave.md")
    second = pipeline.ingest(LEAVE_MD, "leave-copy.md")
    assert first["status"] == "ingested"
    assert second == {"doc_id": first["doc_id"], "source": "leave-copy.md", "status": "duplicate"}
    assert len(pipeline.list_documents()) == 1


def test_refuses_when_irrelevant(pipeline):
    pipeline.ingest(LEAVE_MD, "leave.md")
    out = pipeline.query("What is the capital of Mongolia?")
    assert out["refused"] and out["answer"] == REFUSAL


def test_exact_keyword_found_by_bm25(pipeline):
    pipeline.ingest(LEAVE_MD, "leave.md")
    pipeline.ingest(IT_MD, "it.md")
    top_chunk = pipeline.retrieve("POL-2024-07", {})[0][0]
    assert top_chunk.source == "it.md"


def test_doc_filter(pipeline):
    leave = pipeline.ingest(LEAVE_MD, "leave.md")
    pipeline.ingest(IT_MD, "it.md")
    hits = pipeline.retrieve("passwords characters policy", {}, doc_ids=[leave["doc_id"]])
    assert hits and all(c.source == "leave.md" for c, _ in hits)


def test_delete_removes_from_both_indexes(pipeline):
    doc = pipeline.ingest(LEAVE_MD, "leave.md")
    assert pipeline.delete(doc["doc_id"])
    assert pipeline.list_documents() == []
    assert not pipeline.store.has_document(doc["doc_id"])
    assert pipeline.query("How many annual leave days?")["refused"]


def test_bm25_persists_as_json(pipeline, settings):
    from rag.retrieval.bm25 import BM25Index

    pipeline.ingest(LEAVE_MD, "leave.md")
    reloaded = BM25Index(settings.bm25_path)
    assert len(reloaded.chunks) == len(pipeline.bm25.chunks)
    assert reloaded.search("sick leave medical certificate")


def test_stream_events(pipeline):
    pipeline.ingest(LEAVE_MD, "leave.md")
    events = list(pipeline.stream_query("How many days of annual leave?"))
    kinds = [e for e, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "done" and "token" in kinds
    answer = "".join(d for e, d in events if e == "token")
    assert "[1]" in answer and events[-1][1]["groundedness"] > 0.6


def _chunk(i, text):
    return Chunk(id=str(i), doc_id="d", text=text, source="s.md", page=None, chunk_index=i)


def test_citations_valid_and_invalid():
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    assert extract_citations("Foo [1]. Bar [2][7].", chunks) == ([1, 2], [7])


def test_groundedness_flags_unsupported_sentence():
    chunks = [_chunk(0, "Employees get 14 days of annual leave per year.")]
    score, unsupported = lexical_groundedness(
        "Employees get 14 days of annual leave [1]. The CEO drives a purple helicopter [1].", chunks)
    assert score == 0.5
    assert unsupported == ["The CEO drives a purple helicopter [1]."]
