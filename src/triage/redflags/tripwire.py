"""Free-text keyword trip-wire for red flags.

The trip-wire scans the user's free-text description for words that *might* describe a red
flag. A hit only causes the matching finding to be asked first, as an explicit confirmation
question (:class:`triage.redflags.screening.ConfirmStep`). It can never set a finding, and a
miss changes nothing: every red flag is still covered by the checklist (ADR 0001).

Patterns are word-prefix based so that they stay readable for clinical review:

* ``phrase: [heart, attack]`` - consecutive words starting with these prefixes;
* ``near: [[chest], [pain, tight, pressur]]`` - one word from each group, all within
  ``window`` words of each other, in any order.

Deliberate limitations (documented, tested):

* No negation handling: "no chest pain" still asks about chest pain. Asking is cheap; missing
  is not.
* English only, no spelling correction.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.paths import RULES_DIR
from triage.redflags.vocabulary import Vocabulary

DEFAULT_TRIPWIRE_PATH: Path = RULES_DIR / "tripwire.v1.yaml"
MAX_TEXT_CHARS = 5000

_TERM = r"^[a-z0-9]+$"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_APOSTROPHES = str.maketrans("", "", "'\u2019\u2018`")


class TripwireError(ValueError):
    """The trip-wire file is inconsistent."""


class _RawPattern(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    phrase: list[str] | None = Field(default=None, min_length=1)
    near: list[list[str]] | None = Field(default=None, min_length=2)
    window: int | None = Field(default=None, ge=1, le=10)  # overrides the file-wide window

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.phrase is None) == (self.near is None):
            raise ValueError("a pattern needs exactly one of 'phrase' or 'near'")
        if self.window is not None and self.near is None:
            raise ValueError("'window' only applies to 'near' patterns")
        terms = self.phrase or [t for group in self.near or [] for t in group]
        if any(not group for group in self.near or []):
            raise ValueError("'near' groups must not be empty")
        bad = [t for t in terms if not re.fullmatch(_TERM, t)]
        if bad:
            raise ValueError(f"terms must be lowercase letters/digits: {bad}")
        return self


class _RawTripwire(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    window: int = Field(ge=1, le=10)
    patterns: dict[str, list[_RawPattern]]


@dataclass(frozen=True, slots=True)
class TripwireHit:
    finding: str
    matched: str  # the words that matched, for the confirmation prompt and for tests


def tokenize(text: str) -> list[str]:
    normalised = unicodedata.normalize("NFKC", text[:MAX_TEXT_CHARS]).lower()
    return _TOKEN_RE.findall(normalised.translate(_APOSTROPHES))


def _starts(token: str, prefixes: tuple[str, ...]) -> bool:
    return token.startswith(prefixes)


@dataclass(frozen=True)
class _Phrase:
    terms: tuple[str, ...]

    def match(self, tokens: list[str], _window: int) -> str | None:
        n = len(self.terms)
        for i in range(len(tokens) - n + 1):
            if all(tokens[i + j].startswith(self.terms[j]) for j in range(n)):
                return " ".join(tokens[i : i + n])
        return None


@dataclass(frozen=True)
class _Near:
    groups: tuple[tuple[str, ...], ...]
    window: int | None = None

    def match(self, tokens: list[str], default_window: int) -> str | None:
        window = self.window or default_window
        positions = [[i for i, t in enumerate(tokens) if _starts(t, g)] for g in self.groups]
        if any(not p for p in positions):
            return None
        for start in sorted({p for group in positions for p in group}):
            chosen = []
            for group in positions:
                hit = next((p for p in group if start <= p <= start + window), None)
                if hit is None:
                    break
                chosen.append(hit)
            else:
                return " ".join(tokens[p] for p in sorted(set(chosen)))
        return None


@dataclass(frozen=True)
class Tripwire:
    version: str
    window: int
    patterns: tuple[tuple[str, tuple[_Phrase | _Near, ...]], ...]

    def scan(self, text: str) -> tuple[TripwireHit, ...]:
        """Findings the text may mention, at most one hit per finding, in vocabulary order."""
        tokens = tokenize(text)
        hits: list[TripwireHit] = []
        for finding, patterns in self.patterns:
            for pattern in patterns:
                matched = pattern.match(tokens, self.window)
                if matched is not None:
                    hits.append(TripwireHit(finding, matched))
                    break
        return tuple(hits)


def compile_tripwire(raw: object, vocabulary: Vocabulary) -> Tripwire:
    parsed = _RawTripwire.model_validate(raw)
    unknown = sorted(f for f in parsed.patterns if f not in vocabulary)
    if unknown:
        raise TripwireError(f"patterns for unknown findings: {unknown}")
    order = {f.id: i for i, f in enumerate(vocabulary.findings)}
    compiled: list[tuple[str, tuple[_Phrase | _Near, ...]]] = []
    for finding in sorted(parsed.patterns, key=order.__getitem__):
        items: list[_Phrase | _Near] = []
        for p in parsed.patterns[finding]:
            if p.phrase is not None:
                items.append(_Phrase(tuple(p.phrase)))
            else:
                assert p.near is not None  # noqa: S101 - guaranteed by the validator
                items.append(_Near(tuple(tuple(g) for g in p.near), p.window))
        if not items:
            raise TripwireError(f"{finding}: no patterns")
        compiled.append((finding, tuple(items)))
    return Tripwire(version=parsed.version, window=parsed.window, patterns=tuple(compiled))


def load_tripwire(vocabulary: Vocabulary, path: Path = DEFAULT_TRIPWIRE_PATH) -> Tripwire:
    with path.open(encoding="utf-8") as handle:
        return compile_tripwire(yaml.safe_load(handle), vocabulary)
