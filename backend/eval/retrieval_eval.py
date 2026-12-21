"""Retrieval grid experiment: chunker x chunk size x retrieval mode -> Hit@k and MRR.

    python eval/retrieval_eval.py                    # full grid (real embedder + reranker)
    python eval/retrieval_eval.py --offline          # hash embedder, no model downloads
    python eval/retrieval_eval.py --chunkers markdown --sizes 800
"""
import argparse
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from rag.config import Settings
from rag.embeddings import Embedder, HashEmbedder
from rag.pipeline import build_pipeline
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.reranker import LexicalReranker, Reranker

HERE = Path(__file__).parent
MODES = {  # name -> (retrieval_mode, use cross-encoder)
    "vector": ("vector", False),
    "bm25": ("bm25", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
}


def load_golden(path=HERE / "golden.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_relevant(chunk, item):
    return chunk.source == item["source"] and item["evidence"].lower() in chunk.text.lower()


def evaluate_retrieval(pipeline, dataset, k=5):
    answerable = [d for d in dataset if d["evidence"]]
    hits, rr = 0, 0.0
    for item in answerable:
        results = pipeline.retrieve(item["question"], {})[:k]
        for rank, (chunk, _) in enumerate(results, start=1):
            if is_relevant(chunk, item):
                hits += 1
                rr += 1 / rank
                break
    n = len(answerable)
    return {"hit_rate@k": round(hits / n, 3), "MRR": round(rr / n, 3)}


def ingest_all(pipeline, folder):
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in {".pdf", ".md", ".txt"}:
            pipeline.ingest(path.read_bytes(), path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(HERE.parent / "sample_docs"))
    ap.add_argument("--chunkers", nargs="+", default=["fixed", "recursive", "markdown"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 800, 1200])
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--offline", action="store_true", help="hash embedder + no cross-encoder")
    ap.add_argument("--out", default=str(HERE / "results_retrieval.json"))
    args = ap.parse_args()

    golden = load_golden()
    base = Settings(_env_file=None, llm_provider="fake", reranker="none", top_k_final=args.k)
    embedder = HashEmbedder() if args.offline else Embedder(base.embedding_model, base.query_prefix)
    cross = None if args.offline else Reranker(base.reranker_model)   # load models once for the whole grid

    rows = []
    print(f"{'chunker':<10} {'size':>5} {'mode':<14} {'Hit@' + str(args.k):>6} {'MRR':>6}")
    for chunker in args.chunkers:
        for size in args.sizes:
            for mode in args.modes:
                retrieval_mode, rerank = MODES[mode]
                if rerank and cross is None:
                    continue
                s = base.model_copy(update={"chunker": chunker, "chunk_size": size,
                                            "chunk_overlap": size * 15 // 100, "retrieval_mode": retrieval_mode})
                p = build_pipeline(s, qdrant_client=QdrantClient(":memory:"), embedder=embedder,
                                   bm25=BM25Index(None), reranker=cross if rerank else LexicalReranker())
                ingest_all(p, args.docs)
                m = evaluate_retrieval(p, golden, args.k)
                rows.append({"chunker": chunker, "size": size, "mode": mode, **m})
                print(f"{chunker:<10} {size:>5} {mode:<14} {m['hit_rate@k']:>6.3f} {m['MRR']:>6.3f}", flush=True)

    Path(args.out).write_text(json.dumps(rows, indent=2))
    best = max(rows, key=lambda r: (r["MRR"], r["hit_rate@k"]))
    print(f"\nBest: {best}\nSaved {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
