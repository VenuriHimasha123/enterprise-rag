import re

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have i in is it its of on or that the this to was were "
    "will with what which who how do does did can".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
# a sentence plus any citations that trail its final punctuation: "... days. [1][2]"
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+(?:\s*\[\d+\])*)?")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords. Keeps IDs like 'pol-2024-07' intact."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if len(s.strip()) > 1]
