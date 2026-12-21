from rag.ingestion.chunking import FixedChunker, MarkdownChunker, RecursiveChunker
from rag.ingestion.loaders import clean_text, compute_doc_id
from rag.models import Chunk
from rag.retrieval.hybrid import reciprocal_rank_fusion


def _c(cid):
    return Chunk(id=cid, doc_id="d", text=cid, source="s", page=None, chunk_index=0)


def test_rrf_prefers_items_in_both_lists():
    a, b, c = _c("a"), _c("b"), _c("c")
    vector = [(b, 0.9), (a, 0.8)]
    bm25 = [(c, 20.0), (a, 15.0)]
    fused = reciprocal_rank_fusion([vector, bm25])
    assert fused[0][0].id == "a"                       # #2 in both beats #1 in one
    assert abs(fused[0][1] - 2 / 62) < 1e-9


def test_chunker_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = RecursiveChunker(size=200, overlap=40).split(text)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share text (overlap)
    assert all(chunks[i][-15:].split()[-1] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_recursive_keeps_sentences_whole():
    text = "Alpha beta gamma. " * 30 + "\n\n" + "Delta epsilon zeta. " * 30
    for c in RecursiveChunker(size=150, overlap=0).split(text):
        assert c.endswith(".")


def test_fixed_chunker_cuts_blindly():
    chunks = FixedChunker(size=10, overlap=0).split("abcdefghijklmnopqrst")
    assert chunks == ["abcdefghij", "klmnopqrst"]


def test_markdown_sections_build_heading_path():
    md = "# HR\nintro\n## Leave\n### Annual\n14 days\n## Travel\nbook early"
    assert MarkdownChunker().sections(md) == [
        ("HR", "intro"), ("HR > Leave > Annual", "14 days"), ("HR > Travel", "book early")]


def test_embedding_text_has_section_header():
    c = Chunk(id="1", doc_id="d", text="You get 14 days.", source="s", page=1, chunk_index=0,
              section="Leave > Annual")
    assert c.embedding_text == "Leave > Annual\nYou get 14 days."


def test_clean_text_and_doc_id():
    assert clean_text("employ-\nee   of  the\n\n\n\nmonth") == "employee of the\n\nmonth"
    assert compute_doc_id(b"x") == compute_doc_id(b"x") != compute_doc_id(b"y")
