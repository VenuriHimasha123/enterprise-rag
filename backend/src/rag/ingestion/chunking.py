import re

from rag.models import Chunk, Document

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


class FixedChunker:
    """Baseline: cut every `size` characters. Simple, but splits sentences mid-way."""

    def __init__(self, size=800, overlap=120):
        self.size, self.overlap = size, overlap

    def split(self, text):
        step = max(self.size - self.overlap, 1)
        return [text[i:i + self.size].strip() for i in range(0, len(text), step)
                if text[i:i + self.size].strip()]


class RecursiveChunker:
    """Split on paragraph -> line -> sentence -> word, then merge pieces up to `size` with overlap."""

    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(self, size=800, overlap=120):
        self.size, self.overlap = size, overlap

    def _split(self, text, separators):
        if len(text) <= self.size:
            return [text]
        sep = next((s for s in separators if s in text), None)
        if sep is None:
            return [text[i:i + self.size] for i in range(0, len(text), self.size)]
        parts = text.split(sep)
        pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
        rest = separators[separators.index(sep) + 1:]
        out = []
        for p in pieces:
            if len(p) > self.size:
                out.extend(self._split(p, rest))   # split further
            elif p.strip():
                out.append(p)
        return out

    def _merge(self, pieces):
        chunks, current, length = [], [], 0
        for p in pieces:
            if current and length + len(p) > self.size:
                chunks.append("".join(current).strip())
                # overlap: carry the tail of this chunk into the next one
                while current and (length > self.overlap or length + len(p) > self.size):
                    length -= len(current.pop(0))
            current.append(p)
            length += len(p)
        if current:
            chunks.append("".join(current).strip())
        return [c for c in chunks if c]

    def split(self, text):
        return self._merge(self._split(text, self.SEPARATORS))


class MarkdownChunker(RecursiveChunker):
    """Split on headings first (keeping an "H1 > H2 > H3" section path), then recursively inside sections."""

    def sections(self, text):
        stack: list[tuple[int, str]] = []
        out, last, path = [], 0, None
        for m in HEADING.finditer(text):
            body = text[last:m.start()].strip()
            if body:
                out.append((path, body))
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
            path = " > ".join(title for _, title in stack)
            last = m.end()
        body = text[last:].strip()
        if body:
            out.append((path, body))
        return out


def make_splitter(kind: str, size: int, overlap: int):
    kinds = {"fixed": FixedChunker, "recursive": RecursiveChunker, "markdown": MarkdownChunker}
    if kind not in kinds:
        raise ValueError(f"Unknown chunker '{kind}'. Choose from {list(kinds)}")
    return kinds[kind](size, overlap)


class DocumentChunker:
    def __init__(self, kind="markdown", size=800, overlap=120):
        self.splitter = make_splitter(kind, size, overlap)

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks = []
        for page in doc.pages:
            # headings only mean something in Markdown; PDFs/TXT get recursive splitting without a section
            if isinstance(self.splitter, MarkdownChunker) and doc.is_markdown:
                parts = [(sec, piece) for sec, body in self.splitter.sections(page.text)
                         for piece in self.splitter.split(body)]
            else:
                parts = [(None, piece) for piece in self.splitter.split(page.text)]
            for section, text in parts:
                i = len(chunks)
                chunks.append(Chunk(id=f"{doc.doc_id}:{i}", doc_id=doc.doc_id, text=text,
                                    source=doc.source, page=page.page, chunk_index=i, section=section))
        return chunks
