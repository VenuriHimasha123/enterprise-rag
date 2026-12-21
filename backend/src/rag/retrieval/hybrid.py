def reciprocal_rank_fusion(result_lists, k=60):
    """Fuse ranked lists by rank, not score: vector (0-1) and BM25 (0-25+) scores are not comparable.

    RRF(chunk) = sum over lists of 1 / (k + rank)
    """
    scores, chunks = {}, {}
    for results in result_lists:
        for rank, (chunk, _) in enumerate(results, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0) + 1 / (k + rank)
            chunks[chunk.id] = chunk
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [(chunks[cid], scores[cid]) for cid in ranked]
