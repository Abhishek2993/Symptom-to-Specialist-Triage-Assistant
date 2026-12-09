"""The corpus manifest (``knowledge/corpus_manifest.yaml``): which sources may explain what.

The manifest is the single place where a source is admitted to the corpus. Everything the
build downloads comes from it, and every licence in it must be on the allow-list. A licence
that does not permit adaptation (ND) or is not stated can never enter, whatever the article.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.paths import KNOWLEDGE_DIR

DEFAULT_MANIFEST_PATH: Path = KNOWLEDGE_DIR / "corpus_manifest.yaml"

# Licences that allow storing chunks of the text and showing them with attribution.
# Non-commercial (NC) is acceptable for this non-commercial research prototype; it is flagged
# in every chunk so a commercial use would have to drop those sources.
ALLOWED_PMC_LICENCES = frozenset(
    {
        "CC-BY",
        "CC-BY-2.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA",
        "CC-BY-SA-4.0",
        "CC-BY-NC",
        "CC-BY-NC-3.0",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA",
        "CC-BY-NC-SA-3.0",
        "CC-BY-NC-SA-4.0",
        "public-domain",  # e.g. US-government journals such as Emerging Infectious Diseases
    }
)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MedlinePlusTopic(_Strict):
    id: str
    title: str
    url: str
    fit: Literal["specific", "mentions"]


class PMCArticle(_Strict):
    pmcid: str = Field(pattern=r"^PMC\d+$")
    pmid: str = Field(pattern=r"^\d+$")
    doi: str
    title: str
    journal: str
    year: int
    licence: str
    relevance: Literal["core", "partial"]

    @model_validator(mode="after")
    def _licence_allowed(self) -> Self:
        if self.licence not in ALLOWED_PMC_LICENCES:
            raise ValueError(f"{self.pmcid}: licence {self.licence!r} is not allowed")
        return self

    @property
    def non_commercial(self) -> bool:
        return "-NC" in self.licence


class ConditionSources(_Strict):
    name: str
    medlineplus: tuple[MedlinePlusTopic, ...] = ()
    pmc: tuple[PMCArticle, ...] = ()

    @property
    def has_sources(self) -> bool:
        return bool(self.medlineplus or self.pmc)


class CorpusManifest(_Strict):
    version: str
    review_status: Literal["draft", "reviewed"]
    medlineplus_snapshot: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    sources: dict[str, dict[str, object]]
    conditions: tuple[ConditionSources, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [c.name for c in self.conditions]
        if len(names) != len(set(names)):
            raise ValueError("duplicate condition in corpus manifest")
        for condition in self.conditions:
            ids = [a.pmcid for a in condition.pmc]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{condition.name}: duplicate PMC article")
        return self

    def by_name(self) -> dict[str, ConditionSources]:
        return {c.name: c for c in self.conditions}

    def medlineplus_topics(self) -> dict[str, list[str]]:
        """Topic id -> conditions it may explain (a topic can serve several conditions)."""
        out: dict[str, list[str]] = {}
        for condition in self.conditions:
            for topic in condition.medlineplus:
                out.setdefault(topic.id, []).append(condition.name)
        return out

    def pmc_articles(self) -> dict[str, tuple[PMCArticle, list[str]]]:
        """PMCID -> (article, conditions it may explain)."""
        out: dict[str, tuple[PMCArticle, list[str]]] = {}
        for condition in self.conditions:
            for article in condition.pmc:
                out.setdefault(article.pmcid, (article, []))[1].append(condition.name)
        return out


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> CorpusManifest:
    with path.open(encoding="utf-8") as handle:
        return CorpusManifest.model_validate(yaml.safe_load(handle))
