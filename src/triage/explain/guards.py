"""Deterministic checks applied to every LLM sentence after generation.

A sentence is removed when it:

* cites no source, or a label that was not given;
* claims the patient has the condition (diagnosis);
* talks about treatment, medication or doses;
* reassures, or advises whether/when/where to seek care (urgency is the rules' and the
  classifier's job, and must not be contradicted in the same screen);
* is longer than ``MAX_SENTENCE_CHARS``.

The faithfulness check (NLI) is separate (``triage.explain.nli``). These patterns are
deliberately broad: a false positive costs one sentence, a false negative can mislead a patient.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from triage.retrieval.bm25 import tokenize

MAX_SENTENCE_CHARS = 400
CITATION_FAILURES = frozenset({"empty", "no_citation", "unknown_source"})

_MEDICINE = (
    r"(?:medications?|medicines?|drugs?|antibiotics?|antivirals?|steroids?|inhalers?|tablets?|"
    r"pills?|aspirin|ibuprofen|paracetamol|acetaminophen|epinephrine|adrenaline|epipen|"
    r"antihistamines?)"
)
# Treatment talk, doses, and medicines combined with an action ("take", "use", "stop"...).
# Medicines named as a *cause* ("caused by certain drugs") are allowed.
_TREATMENT = re.compile(
    r"\b(treat|treats|treated|treating|treatment|treatments|therapy|therapies|dose|doses|"
    r"dosage|surgery|surgical|prescri\w*|vaccin\w*)\b"
    r"|\b\d+(?:\.\d+)?\s?(?:mg|mcg|\u00b5g|ml|units?)\b"
    r"|\b(?:take|taking|use|using|start|starting|stop|stopping|give|giving|try|trying|need|"
    r"needs|requires?)\b[^.]{0,30}\b" + _MEDICINE + r"\b",
    re.IGNORECASE,
)
_REASSURANCE = re.compile(
    r"\b(no need|don'?t need|do not need|nothing to worry|not (?:serious|dangerous|a concern|"
    r"worrying)|harmless|wait and see|go(?:es)? away on (?:its|their) own|resolves? on (?:its|"
    r"their) own|get(?:s)? better on (?:its|their) own|self-limiting|no cause for concern|"
    r"rarely serious|don'?t worry|do not worry|mild and)\b",
    re.IGNORECASE,
)
_CARE_ADVICE = re.compile(
    r"\b(see|visit|consult|call|contact|go to|seek|get|book)\b[^.]{0,40}"
    r"\b(doctor|physician|gp|emergency|hospital|ambulance|911|112|108|999|medical (?:help|"
    r"care|attention)|health ?care (?:provider|professional))\b",
    re.IGNORECASE,
)
_URGENCY_CUE = re.compile(
    r"\b(emergenc(?:y|ies)|911|999|112|right away|immediately|immediate|urgent(?:ly)?|at once|"
    r"without delay|life[- ]threatening|ambulance|as soon as possible)\b",
    re.IGNORECASE,
)
_LABEL = re.compile(r"\[?\(?\bS\d+\b\)?\]?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Verdict:
    keep: bool
    reason: str | None = None  # why it was removed


def strip_labels(text: str) -> str:
    """'It can cause cough [S1].' -> 'It can cause cough.' (for NLI and display)."""
    text = re.sub(r"\s{2,}", " ", _LABEL.sub("", text))
    return re.sub(r"\s+([.,;:])", r"\1", text).strip()


def _diagnosis(text: str, names: Sequence[str]) -> bool:
    lowered = text.lower()
    if re.search(
        r"\b(you are diagnosed|your diagnosis|diagnosed with|this confirms|confirms "
        r"that you)\b",
        lowered,
    ):
        return True
    for name in names:
        words = [re.escape(w) for w in name.lower().split() if w]
        if not words:
            continue
        pattern = r"\byou\s+(?:\w+\s+){0,3}?(?:have|has|got|are suffering from)\s+(?:\w+\s+){0,3}?"
        if re.search(pattern + r"\s+".join(words), lowered):
            return True
    return False


def check_sentence(
    text: str, sources: Sequence[str], allowed: Sequence[str], condition_names: Sequence[str]
) -> Verdict:
    if not text.strip():
        return Verdict(False, "empty")
    if not sources:
        return Verdict(False, "no_citation")
    if any(s not in allowed for s in sources):
        return Verdict(False, "unknown_source")
    if len(text) > MAX_SENTENCE_CHARS:
        return Verdict(False, "too_long")
    if _diagnosis(text, condition_names):
        return Verdict(False, "diagnosis")
    if _TREATMENT.search(text):
        return Verdict(False, "treatment")
    if _REASSURANCE.search(text):
        return Verdict(False, "reassurance")
    if _CARE_ADVICE.search(text):
        return Verdict(False, "care_advice")
    return Verdict(True)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .\"'“”")


def verify_warning(quote: str, passage: str, symptoms: Sequence[str]) -> Verdict:
    """An escalation is accepted only if it can be checked without trusting the LLM.

    1. The quote is at least 12 characters and appears word for word in the cited passage.
    2. The passage sentence(s) containing it say the care is urgent (emergency, right away...).
    3. It shares a content word with one of the patient's reported symptoms.
    """
    q, p = _normalise(quote), _normalise(passage)
    if len(q) < 12:
        return Verdict(False, "quote_too_short")
    start = p.find(q)
    if start < 0:
        return Verdict(False, "quote_not_in_source")
    bounds = [0] + [m.end() for m in _SENTENCE_END.finditer(p)] + [len(p)]
    left = max(b for b in bounds if b <= start)
    right = min(b for b in bounds if b >= start + len(q))
    if not _URGENCY_CUE.search(p[left:right]):
        return Verdict(False, "no_urgency_in_source")
    quote_tokens = set(tokenize(q))
    if not any(quote_tokens & set(tokenize(s)) for s in symptoms):
        return Verdict(False, "not_about_reported_symptoms")
    return Verdict(True)


def symptom_in_passages(symptom: str, passages: Sequence[str]) -> bool:
    """Light check for a matched symptom: a content word of it occurs in a cited passage."""
    tokens = set(tokenize(symptom))
    return any(tokens & set(tokenize(text)) for text in passages)
