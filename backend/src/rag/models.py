from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    source: str                  # filename
    page: int | None             # for citations
    chunk_index: int
    section: str | None = None   # "Leave Policy > Annual Leave"

    @property
    def embedding_text(self) -> str:
        # contextual chunk header: prepend the section path so the chunk carries its context
        return f"{self.section}\n{self.text}" if self.section else self.text


@dataclass
class Page:
    text: str
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    source: str
    pages: list[Page] = field(default_factory=list)
    is_markdown: bool = False
