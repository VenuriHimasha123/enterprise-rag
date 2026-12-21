import re

from rag.text_utils import split_sentences, tokenize

CITATION = re.compile(r"\[(\d+)\]")


def extract_citations(answer, chunks):
    nums = {int(n) for n in CITATION.findall(answer)}
    valid = [n for n in sorted(nums) if 1 <= n <= len(chunks)]
    invalid = sorted(n for n in nums if n not in valid)   # e.g. the LLM invented a [7]
    return valid, invalid


def lexical_groundedness(answer, chunks, min_overlap=0.6):
    """Post-generation check: is each answer sentence supported by (its cited) context?

    Cheap and deterministic. An LLM-as-judge is more accurate but adds a second LLM call (cost/latency).
    Returns (score in 0-1, unsupported sentences).
    """
    sentences = split_sentences(answer)
    all_ctx = set(tokenize(" ".join(c.text for c in chunks)))
    checked, unsupported = 0, []
    for s in sentences:
        s_tokens = set(tokenize(CITATION.sub("", s)))
        if not s_tokens:
            continue
        checked += 1
        cited = [int(n) for n in CITATION.findall(s)]
        ctx = set(tokenize(" ".join(chunks[n - 1].text for n in cited if 1 <= n <= len(chunks)))) or all_ctx
        overlap = len(s_tokens & ctx) / len(s_tokens)
        if overlap < min_overlap:
            unsupported.append(s)
    score = 1 - len(unsupported) / max(checked, 1)
    return score, unsupported
