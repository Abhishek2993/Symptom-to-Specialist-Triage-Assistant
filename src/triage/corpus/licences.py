"""Read the licence of a PMC article from its own full text (JATS XML).

The manifest records the licence found when the article was selected. The build re-reads it
from the downloaded file, because metadata can be wrong and licences can change. The rule is
strict: the licence must be a Creative Commons licence that allows adaptation, and it must
agree with the manifest. Otherwise the article is dropped.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

_CC_URL = re.compile(
    r"creativecommons\.org/licenses/(by(?:-nc)?(?:-sa|-nd)?)/(\d\.\d)", re.IGNORECASE
)
_CC_TEXT = re.compile(
    r"\bCC[\s-]?(BY(?:[\s-]NC)?(?:[\s-](?:SA|ND))?)\b(?:\s*(\d\.\d))?", re.IGNORECASE
)
# Licences written out in words, e.g. "the Creative Commons Attribution License".
_CC_WORDS = re.compile(
    r"Creative\s+Commons\s+Attribution"
    r"(?P<nc>[\s-]+Non-?Commercial)?"
    r"(?P<sa>[\s-]+Share-?Alike)?"
    r"(?P<nd>[\s-]+No-?Deriv\w*)?"
    r"(?:[\s-]+(?:License|Licence))?"
    r"(?:\s*\(?CC[\s-]BY[\w\s-]*\)?)?"
    r"(?:[\s,]+(?:version\s+)?(?P<version>\d\.\d))?",
    re.IGNORECASE,
)
_PUBLIC_DOMAIN = re.compile(r"\b(?<!not )(?:is|are) in the public domain\b", re.IGNORECASE)
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


PUBLIC_DOMAIN = "public-domain"


@dataclass(frozen=True)
class LicenceCheck:
    licence: str | None  # normalised, e.g. "CC-BY-4.0"; None if not found
    evidence: str  # where it was found, for the build report
    allows_adaptation: bool


def normalise(kind: str, version: str | None) -> str:
    kind = re.sub(r"[\s-]+", "-", kind.upper())
    return f"CC-{kind}-{version}" if version else f"CC-{kind}"


def licence_from_jats(root: ET.Element) -> LicenceCheck:
    """Find the article's licence in ``<permissions>``: the licence URL first, then the text."""
    for licence in root.iter("license"):
        candidates = [licence.get(_XLINK_HREF) or "", licence.get("license-type") or ""]
        candidates += [el.get(_XLINK_HREF) or "" for el in licence.iter()]
        candidates += [el.text or "" for el in licence.iter() if el.tag.endswith("license_ref")]
        for text in candidates:
            match = _CC_URL.search(text)
            if match:
                found = normalise(match.group(1), match.group(2))
                return LicenceCheck(found, f"licence URL {match.group(0)}", "-ND" not in found)
        text = " ".join(" ".join(licence.itertext()).split())
        match = _CC_TEXT.search(text)
        if match:
            found = normalise(match.group(1), match.group(2))
            return LicenceCheck(found, f"licence text {match.group(0)!r}", "-ND" not in found)
        words = _CC_WORDS.search(text)
        if words:
            kind = "BY" + "".join(
                f"-{tag.upper()}" for tag in ("nc", "sa", "nd") if words.group(tag)
            )
            found = normalise(kind, words.group("version"))
            return LicenceCheck(found, f"licence text {words.group(0)!r}", "-ND" not in found)
        if _PUBLIC_DOMAIN.search(text):
            return LicenceCheck(PUBLIC_DOMAIN, "licence text states public domain", True)
    return LicenceCheck(
        None, "no Creative Commons or public-domain licence in <permissions>", False
    )


def agrees(manifest_licence: str, found: str) -> bool:
    """Same licence family; the version may be missing on either side."""

    def family(name: str) -> str:
        return re.sub(r"-\d\.\d$", "", name)

    if family(manifest_licence) != family(found):
        return False
    versions = {re.search(r"\d\.\d$", n) for n in (manifest_licence, found)}
    known = {v.group(0) for v in versions if v}
    return len(known) <= 1
