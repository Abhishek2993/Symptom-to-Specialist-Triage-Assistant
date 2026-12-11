"""Explain candidate conditions from retrieved passages, or say that we cannot.

For each candidate the classifier proposes:

1. **Support** (Phase 4): if the condition has no sources, or its sources do not rank among the
   top ``max_rank`` conditions for the patient's symptoms, no LLM call is made and the fixed
   "insufficient information" text is shown.
2. **Generation:** the LLM writes up to 3 sentences in a JSON schema, citing S1..S3.
3. **Guards** (``guards.py``): sentences without a valid citation, or that diagnose, discuss
   treatment, reassure or give care advice, are removed.
4. **Faithfulness** (``nli.py``): sentences the cited passages do not entail are removed.
5. If no sentence survives, the candidate gets the "insufficient information" text.
6. **Escalation:** a warning quote is accepted only if ``guards.verify_warning`` confirms it
   from the passage itself. The caller decides what an accepted warning does to urgency.

This function never raises for LLM problems: an unreachable or misbehaving model gives
``status="llm_failed"`` and the same fixed text. The urgency and specialist never wait on it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from triage.corpus.chunks import Chunk
from triage.explain import guards
from triage.explain.nli import NLIScorer
from triage.explain.nli import support as nli_support
from triage.explain.prompts import explain_request, source_label
from triage.llm.base import LLMClient, LLMError
from triage.retrieval.retriever import Method, Retriever

INSUFFICIENT = (
    "Insufficient information to explain this possibility. Please see a general physician."
)

Status = Literal["explained", "insufficient", "no_source", "llm_failed"]


class _Sentence(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str
    sources: list[str] = []


class _Draft(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sentences: list[_Sentence] = []
    matched_symptoms: list[str] = []
    warning_quote: str = ""
    warning_source: str = ""


@dataclass(frozen=True)
class Citation:
    label: str
    chunk_id: str
    title: str
    section: str
    url: str
    licence: str
    attribution: str


@dataclass(frozen=True)
class SentenceCheck:
    text: str  # as written, labels removed
    sources: tuple[str, ...]
    kept: bool
    reason: str | None  # why it was removed
    entailment: float | None = None
    contradiction: float | None = None


@dataclass(frozen=True)
class Warning:
    quote: str
    citation: Citation


@dataclass
class Explanation:
    condition: str
    status: Status
    support_rank: int | None
    citations: tuple[Citation, ...] = ()
    sentences: tuple[SentenceCheck, ...] = ()  # every sentence the LLM wrote, kept or not
    matched_symptoms: tuple[str, ...] = ()
    warning: Warning | None = None
    warning_rejected: str | None = None  # why a proposed warning was not accepted
    llm_seconds: float | None = None
    llm_tokens: tuple[int | None, int | None] = (None, None)
    attempts: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def kept(self) -> tuple[SentenceCheck, ...]:
        return tuple(s for s in self.sentences if s.kept)

    def display_text(self) -> str:
        if self.status != "explained":
            return INSUFFICIENT
        return " ".join(f"{s.text} [{', '.join(s.sources)}]" for s in self.kept)


@dataclass(frozen=True)
class ExplainerSettings:
    method: Method = "hybrid"
    max_rank: int = 10
    passages: int = 3
    entailment_threshold: float = 0.5
    retries: int = 1
    max_tokens: int = 450
    seed: int = 0


def heading(chunk: Chunk) -> str:
    """Document title and section, as they lead the passage in the source."""
    title = chunk.title.rstrip(". ")
    section = chunk.section.split(" / ")[-1].rstrip(". ")
    return f"{title}. {section}."


def _citation(label: str, chunk: Chunk) -> Citation:
    return Citation(
        label, chunk.id, chunk.title, chunk.section, chunk.url, chunk.licence, chunk.attribution
    )


class Explainer:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        nli: NLIScorer | None,
        settings: ExplainerSettings = ExplainerSettings(),
        aliases: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.nli = nli
        self.settings = settings
        self.aliases = dict(aliases or {})

    def explain(
        self, condition: str, symptoms: Sequence[str], risk_factors: Sequence[str] = ()
    ) -> Explanation:
        s = self.settings
        query = "; ".join(symptoms) if symptoms else condition
        found = self.retriever.support(
            query, condition, max_rank=s.max_rank, method=s.method, k=s.passages
        )
        if found.status == "no_source":
            return Explanation(condition, "no_source", None)
        if found.status == "weak":
            return Explanation(condition, "insufficient", found.rank, notes=["weak_support"])

        chunks = [hit.chunk for hit in found.hits]
        citations = tuple(_citation(source_label(i), c) for i, c in enumerate(chunks))
        by_label = {c.label: (c, chunk) for c, chunk in zip(citations, chunks, strict=True)}
        aliases = self.aliases.get(condition, ())
        request = explain_request(
            condition, aliases, symptoms, risk_factors, chunks, seed=s.seed, max_tokens=s.max_tokens
        )
        out = Explanation(condition, "llm_failed", found.rank, citations)

        draft: _Draft | None = None
        for attempt in range(1 + s.retries):
            out.attempts = attempt + 1
            try:
                response = self.llm.generate(request)
            except LLMError as error:
                out.notes.append(f"llm_error: {error}")
                continue
            out.llm_seconds = (out.llm_seconds or 0.0) + response.seconds
            out.llm_tokens = (response.prompt_tokens, response.completion_tokens)
            try:
                draft = _Draft.model_validate(json.loads(response.text))
                break
            except (json.JSONDecodeError, ValidationError):
                out.notes.append("invalid_json")
        if draft is None:
            return out

        names = [condition, *aliases]
        checks: list[SentenceCheck] = []
        for sentence in draft.sentences:
            text = guards.strip_labels(sentence.text)
            sources = tuple(dict.fromkeys(sentence.sources))
            verdict = guards.check_sentence(text, sources, list(by_label), names)
            if verdict.reason in guards.CITATION_FAILURES:  # nothing to check it against
                checks.append(SentenceCheck(text, sources, False, verdict.reason))
                continue
            entail = contra = None
            entailed = True
            if self.nli is not None:  # scored even if a content guard removes it (raw metric)
                cited = [by_label[x][1] for x in sources]
                result = nli_support(
                    self.nli, text, [c.text for c in cited], [heading(c) for c in cited]
                )
                entail, contra = result.entailment, result.contradiction
                entailed = result.supported(s.entailment_threshold)
            reason = verdict.reason if not verdict.keep else (None if entailed else "not_entailed")
            checks.append(SentenceCheck(text, sources, reason is None, reason, entail, contra))
        out.sentences = tuple(checks)
        allowed_symptoms = set(symptoms)
        out.matched_symptoms = tuple(
            m
            for m in dict.fromkeys(draft.matched_symptoms)
            if m in allowed_symptoms and guards.symptom_in_passages(m, [c.text for c in chunks])
        )
        out.status = "explained" if out.kept else "insufficient"
        if not out.kept:
            out.notes.append("all_sentences_removed")

        quote, label = draft.warning_quote.strip(), draft.warning_source.strip()
        if quote:
            if label not in by_label:
                out.warning_rejected = "unknown_source"
            else:
                citation, chunk = by_label[label]
                verdict = guards.verify_warning(quote, chunk.text, symptoms)
                if verdict.keep:
                    out.warning = Warning(quote, citation)
                else:
                    out.warning_rejected = verdict.reason
        return out
