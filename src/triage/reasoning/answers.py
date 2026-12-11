"""What the patient has told the system, in words.

Built only from DDXPlus's controlled vocabulary (question text and value meanings), never from
free text the user typed. That is what reaches the LLM, which keeps user-written text, and so
prompt injection through it, out of every prompt (ADR 0008).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from triage.data.ddxplus import DataType, DDXPlusRelease, EvidenceDef, Patient

_LEAD = re.compile(
    r"^(do|does|did|are|is|have|has|were|was|can|could)\s+(you|your)\s+(have\s+)?",
    re.IGNORECASE,
)


def phrase(question: str) -> str:
    """'Do you have a cough?' -> 'a cough' (keeps the content words)."""
    text = _LEAD.sub("", question.strip()).rstrip("?").strip()
    return text[:1].lower() + text[1:] if text else question


@dataclass(frozen=True)
class Answer:
    evidence: str
    question: str
    antecedent: bool
    positive: bool
    value: str  # "yes", "no", a scale value, or the chosen options in words

    def as_line(self) -> str:
        return f"{self.question} {self.value}"

    def as_phrase(self) -> str:
        """Positive answers as a short phrase: 'a cough', 'pain location: forehead, temple'."""
        if self.value == "yes":
            return phrase(self.question)
        return f"{phrase(self.question)}: {self.value}"


def known_answers(patient: Patient, release: DDXPlusRelease, names: Iterable[str]) -> list[Answer]:
    """The patient's answers to the questions in ``names`` (asked, or the chief complaint)."""
    values: dict[str, list[object]] = {}
    for evidence in patient.evidences:
        values.setdefault(evidence.name, []).append(evidence.value)
    out: list[Answer] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        definition = release.evidences[name]
        given = values.get(name)
        if definition.data_type == DataType.BINARY:
            positive = given is not None
            value = "yes" if positive else "no"
        else:
            chosen = [v for v in (given or []) if v is not None and v != definition.default_value]
            positive = bool(chosen)
            if not chosen:
                value = (
                    "no"
                    if definition.data_type == DataType.MULTI_CHOICE
                    else _meaning(definition.default_value, definition)
                )
            elif all(isinstance(v, int | float) for v in chosen):
                value = ", ".join(f"{v} out of 10" for v in chosen)
            else:
                value = ", ".join(_meaning(v, definition) for v in chosen)
        out.append(Answer(name, definition.question_en, definition.is_antecedent, positive, value))
    return out


def _meaning(value: object, definition: EvidenceDef) -> str:
    return definition.meaning_en(value) if isinstance(value, str) else str(value)


def complaint_chain(release: DDXPlusRelease, initial_evidence: str) -> list[str]:
    """The chief complaint and the questions above it (all known before questioning starts)."""
    chain = [initial_evidence]
    while (parent := release.parent_of(chain[-1])) != chain[-1]:
        chain.append(parent)
    return list(reversed(chain))


def symptom_phrases(answers: Sequence[Answer]) -> list[str]:
    """Reported symptoms (not risk factors), used as the retrieval query."""
    return [a.as_phrase() for a in answers if a.positive and not a.antecedent]


def risk_factor_phrases(answers: Sequence[Answer]) -> list[str]:
    return [a.as_phrase() for a in answers if a.positive and a.antecedent]
