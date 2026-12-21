"""End-to-end generation eval with the configured LLM (.env / RAG_* settings).

Reports refusal accuracy on unanswerable questions, citation rate, groundedness and latency.
With --ragas it also runs RAGAS (faithfulness, answer relevancy, context precision/recall); RAGAS needs
its own judge LLM (OPENAI_API_KEY by default) and its API changes between versions - check its docs.

    python eval/generation_eval.py
    python eval/generation_eval.py --ragas
"""
import argparse
import json
import statistics
from pathlib import Path

from qdrant_client import QdrantClient
from retrieval_eval import ingest_all, load_golden

from rag.config import Settings
from rag.pipeline import build_pipeline
from rag.retrieval.bm25 import BM25Index

HERE = Path(__file__).parent


def run_ragas(rows):
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    data = [{"user_input": r["question"], "response": r["answer"],
             "retrieved_contexts": r["contexts"] or [""], "reference": r["reference"]} for r in rows]
    return evaluate(EvaluationDataset.from_list(data),
                    metrics=[faithfulness, answer_relevancy, context_precision, context_recall])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(HERE.parent / "sample_docs"))
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results_generation.json"))
    args = ap.parse_args()

    s = Settings()
    p = build_pipeline(s, qdrant_client=QdrantClient(":memory:"), bm25=BM25Index(None))
    ingest_all(p, args.docs)

    rows = []
    for item in load_golden():
        out = p.query(item["question"])
        unanswerable = item["evidence"] is None
        rows.append({
            "question": item["question"], "type": item["type"], "answer": out["answer"],
            "reference": item["reference_answer"], "refused": out["refused"],
            "correct_refusal": out["refused"] == unanswerable,
            "cited": bool(out["citations"]), "groundedness": out["groundedness"]["score"],
            "flagged": out["flagged"], "latency_ms": sum(out["latency"].values()),
            "contexts": out.get("retrieved_contexts", []),
        })
        mark = "REFUSED" if out["refused"] else f"g={out['groundedness']['score']:.2f}"
        print(f"[{item['type']:<12}] {mark:<8} {item['question'][:60]:<60} -> {out['answer'][:80]!r}")

    answered = [r for r in rows if not r["refused"]]
    summary = {
        "n": len(rows),
        "refusal_accuracy": round(statistics.mean(r["correct_refusal"] for r in rows), 3),
        "citation_rate": round(statistics.mean(r["cited"] for r in answered), 3) if answered else None,
        "mean_groundedness": round(statistics.mean(r["groundedness"] for r in answered), 3) if answered else None,
        "flagged": sum(r["flagged"] for r in rows),
        "p50_latency_ms": round(statistics.median(r["latency_ms"] for r in rows)),
    }
    if args.ragas:
        summary["ragas"] = str(run_ragas(rows))
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
