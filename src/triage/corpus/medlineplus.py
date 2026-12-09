"""MedlinePlus Health Topics (tier 1): parse the NLM XML snapshot into chunks.

Only the health-topic *summaries* are used: they are written by NLM and are public domain.
Linked pages (A.D.A.M. encyclopedia, drug monographs and external sites) are never fetched.
"""

from __future__ import annotations

import html
import re
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element

from defusedxml import ElementTree

from triage.corpus.chunks import Chunk, chunk_id, window
from triage.corpus.manifest import CorpusManifest

ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine."
LICENCE = "public-domain"


def snapshot_url(date: str) -> str:
    return f"https://medlineplus.gov/xml/mplus_topics_compressed_{date}.zip"


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    url: str
    sections: tuple[tuple[str, tuple[str, ...]], ...]  # (heading, paragraphs)


_TAG = re.compile(r"<[^>]+>")
_BLOCK = re.compile(r"<(h3|p|li)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", fragment))).strip()


def parse_summary(summary_html: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Split a summary at its ``<h3>`` headings; list items become their own lines."""
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for match in _BLOCK.finditer(summary_html):
        tag, body = match.group(1).lower(), _text(match.group(2))
        if not body:
            continue
        if tag == "h3":
            sections.append((body, []))
        else:
            sections[-1][1].append(f"- {body}" if tag == "li" else body)
    return tuple((h, tuple(p)) for h, p in sections if p)


def read_topics(snapshot: Path, wanted: set[str]) -> dict[str, Topic]:
    """Topics with the given ids from the zipped XML snapshot (English only)."""
    with zipfile.ZipFile(snapshot) as archive:
        (member,) = [n for n in archive.namelist() if n.endswith(".xml")]
        root: Element = ElementTree.fromstring(archive.read(member))
    out: dict[str, Topic] = {}
    for topic in root.iter("health-topic"):
        topic_id = topic.get("id", "")
        if topic.get("language") != "English" or topic_id not in wanted:
            continue
        out[topic_id] = Topic(
            id=topic_id,
            title=topic.get("title", ""),
            url=topic.get("url", ""),
            sections=parse_summary(topic.findtext("full-summary") or ""),
        )
    return out


def topic_chunks(topic: Topic, conditions: Sequence[str], fit: str) -> Iterator[Chunk]:
    index = 0
    for heading, paragraphs in topic.sections:
        for text in window(paragraphs):
            yield Chunk(
                id=chunk_id(f"MPLUS{topic.id}", heading, index, text),
                source="medlineplus",
                tier=1,
                document_id=f"MPLUS{topic.id}",
                title=topic.title,
                section=heading,
                url=topic.url,
                licence=LICENCE,
                attribution=ATTRIBUTION,
                conditions=tuple(conditions),
                text=text,
                relevance=fit,
            )
            index += 1


def build_chunks(manifest: CorpusManifest, snapshot: Path) -> tuple[list[Chunk], dict[str, str]]:
    """Chunks for every manifest topic, and a report entry per topic."""
    topics_for: Mapping[str, list[str]] = manifest.medlineplus_topics()
    fit = {t.id: t.fit for c in manifest.conditions for t in c.medlineplus if t.fit == "specific"}
    topics = read_topics(snapshot, set(topics_for))
    chunks: list[Chunk] = []
    report: dict[str, str] = {}
    for topic_id, conditions in sorted(topics_for.items()):
        topic = topics.get(topic_id)
        if topic is None:
            report[topic_id] = "missing from snapshot"
            continue
        made = list(topic_chunks(topic, conditions, fit.get(topic_id, "mentions")))
        chunks.extend(made)
        report[topic_id] = f"ok: {len(made)} chunks"
    return chunks, report
