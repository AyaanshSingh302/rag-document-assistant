"""LangChain-based document chunker preserving page numbers, offsets, and section headings."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    import tiktoken
except Exception:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]

_HEADING_NUMBERED_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)[A-Z][^\n]{2,90}$")
_HEADING_UPPER_RE = re.compile(r"^[A-Z][A-Z0-9\s,&:/()-]{3,80}$")
_WORD_RE = re.compile(r"\w+|[^\w\s]")


class TokenCounter:
    """Counts tokens using tiktoken when available, falling back to a deterministic estimator."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoder = None
        if tiktoken is not None:
            try:
                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception:
                # Offline or uncached environment; avoid repeated network attempts.
                self._encoder = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        tokens = _WORD_RE.findall(text)
        return max(1, int(round(len(tokens) * 1.15)))


@dataclass(slots=True)
class ExtractedPage:
    """Normalized text extracted from a single PDF page."""

    page_number: int
    text: str


def extract_section_heading(text: str, fallback: str | None = None) -> str | None:
    """Heuristically extract the most prominent heading near the top of a block."""
    for raw_line in text.splitlines()[:8]:
        line = raw_line.strip()
        if not line or len(line) > 95:
            continue
        if _HEADING_NUMBERED_RE.match(line):
            return line
        if _HEADING_UPPER_RE.match(line) and not line.endswith("."):
            return line.title()
        # Short title-like line without terminal sentence punctuation
        words = line.split()
        if 2 <= len(words) <= 9 and not line.endswith((".", "?", "!", ";", ",")):
            capitalized = sum(1 for w in words if w[:1].isupper())
            if capitalized >= max(2, len(words) - 2):
                return line
    return fallback


class PDFChunker:
    """Splits extracted PDF pages into LangChain Documents with exact provenance metadata."""

    def __init__(
        self,
        *,
        chunk_size: int = 900,
        chunk_overlap: int = 180,
        min_chunk_chars: int = 40,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._min_chunk_chars = min_chunk_chars
        self._tokens = token_counter or TokenCounter()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            keep_separator=True,
            strip_whitespace=True,
        )

    def chunk_pages(
        self,
        pages: list[ExtractedPage],
        *,
        document_id: str,
        filename: str,
        sha256: str,
        namespace: str = "default",
        tags: dict[str, str] | None = None,
    ) -> list[Document]:
        """Split normalized PDF pages into provenance-enriched LangChain Documents."""
        documents: list[Document] = []
        chunk_index = 0
        last_heading: str | None = None
        safe_tags = dict(tags or {})

        for page in pages:
            page_text = page.text.strip()
            if not page_text:
                continue

            page_heading = extract_section_heading(page_text, fallback=last_heading)
            if page_heading:
                last_heading = page_heading

            raw_chunks = self._splitter.split_text(page_text)
            if not raw_chunks:
                continue

            search_cursor = 0
            for raw_chunk in raw_chunks:
                chunk_text = raw_chunk.strip()
                if not chunk_text:
                    continue
                if len(chunk_text) < self._min_chunk_chars and len(raw_chunks) > 1:
                    continue

                char_start = page_text.find(chunk_text, search_cursor)
                if char_start == -1:
                    char_start = page_text.find(chunk_text)
                if char_start == -1:
                    char_start = max(0, search_cursor)
                char_end = min(len(page_text), char_start + len(chunk_text))
                # Advance cursor conservatively to account for overlap
                search_cursor = max(search_cursor, char_start + max(1, len(chunk_text) - self._chunk_overlap))

                chunk_heading = extract_section_heading(chunk_text, fallback=last_heading)
                if chunk_heading:
                    last_heading = chunk_heading

                documents.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            "document_id": document_id,
                            "filename": filename,
                            "sha256": sha256,
                            "page_number": page.page_number,
                            "chunk_index": chunk_index,
                            "char_start": char_start,
                            "char_end": char_end,
                            "section_title": chunk_heading,
                            "token_count": self._tokens.count(chunk_text),
                            "namespace": namespace,
                            "tags": safe_tags,
                        },
                    )
                )
                chunk_index += 1

        return documents
