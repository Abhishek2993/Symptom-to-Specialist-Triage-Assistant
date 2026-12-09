"""PMC open-access reviews (tier 2): download the full text, verify the licence, chunk.

Full texts come from Europe PMC's REST service as JATS XML. Each article's licence is read
from its own ``<permissions>`` block and must (a) allow adaptation and (b) agree with the
manifest. Articles that fail either check are dropped and reported, never silently kept.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from defusedxml import ElementTree

from triage.corpus.chunks import Chunk, chunk_id, window
from triage.corpus.licences import LicenceCheck, agrees, licence_from_jats
from triage.corpus.manifest import PMCArticle

FULL_TEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

# Back matter and administrative sections carry no clinical content.
_SKIP_SECTION = re.compile(
    r"acknowledg|author.? contribution|conflict|competing interest|funding|ethic|consent|"
    r"institutional review|data availability|supplementary|abbreviation|disclosure|"
    r"declaration|references",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedArticle:
    pmcid: str
    licence: LicenceCheck
    authors_short: str
    sections: tuple[tuple[str, tuple[str, ...]], ...]


def _clean(element: Element) -> str:
    # Drop citations, tables and figures from running text.
    parts: list[str] = []

    def walk(node: Element) -> None:
        if node.tag in ("xref", "table-wrap", "fig", "table", "disp-formula", "ext-link"):
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail:
            parts.append(node.tail)

    if element.text:
        parts.append(element.text)
    for child in element:
        walk(child)
    text = re.sub(r"\s+", " ", "".join(parts))
    return re.sub(r"\s*[\[(]\s*[,;\u2013-]?\s*[\])]", "", text).strip()  # empty citation brackets


def _authors_short(root: Element) -> str:
    surnames = [
        name.findtext("surname") or ""
        for contrib in root.iter("contrib")
        if contrib.get("contrib-type") == "author"
        for name in contrib.iter("name")
    ]
    surnames = [s for s in surnames if s]
    if not surnames:
        return "Anonymous"
    return surnames[0] if len(surnames) == 1 else f"{surnames[0]} et al"


def _sections(root: Element) -> list[tuple[str, tuple[str, ...]]]:
    out: list[tuple[str, tuple[str, ...]]] = []
    abstract = root.find(".//article-meta/abstract")
    if abstract is not None:
        paragraphs = tuple(_clean(p) for p in abstract.iter("p"))
        if any(paragraphs):
            out.append(("Abstract", tuple(p for p in paragraphs if p)))
    body = root.find("body")
    if body is None:
        return out

    def visit(sec: Element, prefix: str) -> None:
        title = _clean(sec.find("title")) if sec.find("title") is not None else ""  # type: ignore[arg-type]
        heading = f"{prefix} / {title}" if prefix and title else (title or prefix or "Body")
        if _SKIP_SECTION.search(title):
            return
        paragraphs = tuple(p for p in (_clean(el) for el in sec.findall("p")) if p)
        if paragraphs:
            out.append((heading, paragraphs))
        for child in sec.findall("sec"):
            visit(child, heading)

    loose = tuple(p for p in (_clean(el) for el in body.findall("p")) if p)
    if loose:
        out.append(("Body", loose))
    for sec in body.findall("sec"):
        visit(sec, "")
    return out


def parse_article(pmcid: str, xml_bytes: bytes) -> ParsedArticle:
    root: Element = ElementTree.fromstring(xml_bytes)
    return ParsedArticle(
        pmcid=pmcid,
        licence=licence_from_jats(root),
        authors_short=_authors_short(root),
        sections=tuple(_sections(root)),
    )


def verify(article: PMCArticle, parsed: ParsedArticle) -> str | None:
    """None if the article may be used; otherwise the reason it is dropped."""
    found = parsed.licence.licence
    if found is None:
        return parsed.licence.evidence
    if not parsed.licence.allows_adaptation:
        return f"licence {found} does not allow adaptation"
    if not agrees(article.licence, found):
        return f"licence in full text ({found}) differs from manifest ({article.licence})"
    if not parsed.sections:
        return "no text sections in full text"
    return None


def attribution(article: PMCArticle, parsed: ParsedArticle) -> str:
    licence = parsed.licence.licence or article.licence
    return (
        f"{parsed.authors_short}. {article.title} {article.journal} {article.year}. "
        f"doi:{article.doi}. Licence: {licence}."
    )


def article_chunks(
    article: PMCArticle, parsed: ParsedArticle, conditions: Sequence[str]
) -> Iterator[Chunk]:
    licence = parsed.licence.licence or article.licence
    index = 0
    for heading, paragraphs in parsed.sections:
        for text in window(paragraphs):
            yield Chunk(
                id=chunk_id(article.pmcid, heading, index, text),
                source="pmc",
                tier=2,
                document_id=article.pmcid,
                title=article.title,
                section=heading,
                url=f"https://pmc.ncbi.nlm.nih.gov/articles/{article.pmcid}/",
                licence=licence,
                attribution=attribution(article, parsed),
                conditions=tuple(conditions),
                text=text,
                relevance=article.relevance,
            )
            index += 1
