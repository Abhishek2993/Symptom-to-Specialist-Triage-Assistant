"""Chunks: the unit of retrieval and citation.

A chunk is a short, self-contained passage (one section, or a window of paragraphs) that
carries everything needed to cite it: source, title, section, URL, licence and attribution,
and the conditions it may be used to explain.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Source = Literal["medlineplus", "pmc"]

TARGET_WORDS = 180  # paragraphs are grouped up to about this many words
MAX_WORDS = 320  # a single longer paragraph is split at sentence boundaries


@dataclass(frozen=True)
class Chunk:
    id: str
    source: Source
    tier: int
    document_id: str  # MedlinePlus topic id or PMCID
    title: str
    section: str
    url: str
    licence: str
    attribution: str
    conditions: tuple[str, ...]
    text: str
    relevance: str = "core"  # PMC relevance; MedlinePlus fit ("specific" / "mentions")

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def for_retrieval(self) -> str:
        """Text that is indexed: the title and section give a short passage its context."""
        return f"{self.title}. {self.section}. {self.text}"


def chunk_id(document_id: str, section: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{section}|{index}|{text}".encode()).hexdigest()
    return f"{document_id}:{index}:{digest[:10]}"


def _split_long(paragraph: str) -> list[str]:
    words = paragraph.split()
    if len(words) <= MAX_WORDS:
        return [paragraph]
    sentences = [s.strip() for s in paragraph.replace("? ", "?\n").replace(". ", ".\n").split("\n")]
    out: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence]).split()) > TARGET_WORDS:
            out.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        out.append(" ".join(current))
    return out


def window(paragraphs: Sequence[str]) -> list[str]:
    """Group consecutive paragraphs into passages of roughly ``TARGET_WORDS`` words."""
    pieces = [p for paragraph in paragraphs for p in _split_long(paragraph.strip()) if p]
    out: list[str] = []
    current: list[str] = []
    count = 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > TARGET_WORDS:
            out.append("\n".join(current))
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        out.append("\n".join(current))
    return out


def write_chunks(chunks: Iterable[Chunk], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[Chunk]:
    out: list[Chunk] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            raw["conditions"] = tuple(raw["conditions"])
            out.append(Chunk(**raw))
    return out


def iter_unique(chunks: Iterable[Chunk]) -> Iterator[Chunk]:
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.id not in seen:
            seen.add(chunk.id)
            yield chunk
