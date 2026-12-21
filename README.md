# Enterprise RAG

Production-style Retrieval-Augmented Generation over your own documents (PDF / Markdown / TXT), with hybrid search, reranking, citations, refusal logic, hallucination checks, evaluation, streaming UI, Docker and CI.

```
React (Vite) ──SSE──► FastAPI
                        ├─ INGEST: load → clean → chunk (markdown-aware) → embed (bge-small) → Qdrant + BM25
                        └─ QUERY:  embed → vector + BM25 → RRF fusion → cross-encoder rerank
                                   → relevance gate → LLM with [n] citations → groundedness check
```

## Features

| Area | What it does |
|---|---|
| Ingestion | Content-hash `doc_id` (idempotent uploads), page-level PDF loading (page citations), text cleaning |
| Chunking | `fixed`, `recursive`, `markdown` (heading path like `HR Policy > Leave > Annual`), contextual chunk headers |
| Retrieval | Qdrant vectors + BM25 keywords, fused with Reciprocal Rank Fusion, `doc_ids` filtering |
| Reranking | `BAAI/bge-reranker-base` cross-encoder over the top 20 candidates |
| Guardrails | Relevance gate (no LLM call when nothing relevant), citation-required prompt, prompt-injection rule, lexical groundedness check, invalid-citation detection |
| LLM | Any OpenAI-compatible API (Ollama, OpenAI, Groq…), streaming, retries with exponential backoff |
| API | FastAPI: upload / list / delete documents, `/query`, `/query/stream` (SSE) |
| UI | React + Tailwind: upload, per-document filter, streaming chat, citation cards, groundedness badge, latency |
| Eval | Golden set (36 Qs incl. unanswerable), Hit@5 / MRR grid over chunker × size × mode, refusal accuracy, optional RAGAS |
| Ops | Offline test doubles (hash embedder, fake LLM), pytest, ruff, Dockerfiles, docker compose, GitHub Actions |

## Quick start (local)

Prerequisites: Python 3.11+, Node 20+, and an LLM, e.g. [Ollama](https://ollama.com) (`ollama pull llama3`).

```bash
# backend
cd backend
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[ml,dev]"
cp ../.env.example .env           # set RAG_LLM_MODEL etc.
uvicorn rag.api.main:app --reload --port 8000     # Swagger UI: http://localhost:8000/docs

# frontend (new terminal)
cd frontend
npm install
npm run dev                       # http://localhost:5173
```

Upload the files in `backend/sample_docs/` and ask e.g. *"Can I fly business class on an 8 hour flight?"*.

## Docker

```bash
cp .env.example .env
docker compose up --build         # UI: http://localhost:3000   API: http://localhost:8000
```
The backend reaches Ollama on the host through `host.docker.internal`. Point `RAG_LLM_BASE_URL` at OpenAI/Groq in `.env` to use a hosted model instead.

## Configuration

All settings are environment variables with the `RAG_` prefix (see [config.py](backend/src/rag/config.py)):

| Variable | Default | Notes |
|---|---|---|
| `RAG_LLM_BASE_URL` / `RAG_LLM_API_KEY` / `RAG_LLM_MODEL` | Ollama, `llama3.1:8b` | any OpenAI-compatible endpoint |
| `RAG_CHUNKER` / `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `markdown` / 800 / 120 | |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25`, `hybrid` |
| `RAG_RERANKER` | `cross-encoder` | `none` = no model, keeps fused order |
| `RAG_MIN_RELEVANCE_SCORE` | 0.15 | below → refuse without calling the LLM |
| `RAG_GROUNDEDNESS_THRESHOLD` | 0.6 | below → answer flagged in the UI |
| `RAG_QDRANT_URL` | unset | unset = embedded Qdrant in `./data/qdrant` |
| `RAG_EMBEDDING_PROVIDER` / `RAG_LLM_PROVIDER` | real | `hash` / `fake` for offline tests |

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/documents` | multipart `file`; 413 if > 20 MB, 415 if unsupported/no text |
| GET | `/documents` | `[{doc_id, source, chunks}]` |
| DELETE | `/documents/{doc_id}` | removes from Qdrant and BM25 |
| POST | `/query` | `{question, doc_ids?}` → answer, citations, groundedness, latency, usage |
| POST | `/query/stream` | SSE events: `sources` → `token`* → `done` (or `error`) |

## Evaluation

```bash
cd backend
python eval/retrieval_eval.py              # grid: 3 chunkers × 4 sizes × 4 modes → Hit@5, MRR
python eval/retrieval_eval.py --offline    # no model downloads (hash embedder)
python eval/generation_eval.py             # end-to-end with your LLM: refusal accuracy, citations, groundedness
python eval/generation_eval.py --ragas     # + RAGAS (pip install -e ".[eval]", needs a judge LLM)
```

Retrieval results (fill in from `eval/results_retrieval.json` after running):

| Config | Hit@5 | MRR |
|---|---|---|
| fixed-512, vector | | |
| markdown-800, hybrid | | |
| markdown-800, hybrid+rerank | | |

## Tests

```bash
cd backend
pytest -v          # fully offline: hash embedder, lexical reranker, fake LLM, in-memory Qdrant
ruff check .
```

## Design notes

- **Contextual chunk headers**: the section path is prepended before embedding, so "14 days" knows it is about *annual* leave.
- **BGE query prefix**: BGE was trained with an instruction on the query side; leaving it out hurts retrieval.
- **RRF over score mixing**: cosine (0–1) and BM25 (0–25+) are not comparable; ranks are.
- **Two-stage retrieval**: fast bi-encoder + BM25 for recall, slow cross-encoder for precision on the top 20.
- **BM25 persisted as JSON**, not pickle: unpickling an untrusted file can execute code.
- **Dependency injection**: every component is passed into `RAGPipeline`, so CI runs without GPU, network, or model downloads.
- **Lexical groundedness vs LLM-as-judge**: the lexical check is free and deterministic; a judge LLM is more accurate but doubles LLM cost and latency.

## Future work

OCR for scanned PDFs · semantic cache · query rewriting / HyDE for follow-ups · conversation memory · 👍/👎 feedback feeding the golden set · auth + multi-tenant filters · rate limiting (`slowapi`) · async ingestion queue · Langfuse tracing.
