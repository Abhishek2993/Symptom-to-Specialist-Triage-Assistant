"""Prompts and output schemas. Versioned: a change of wording is a new version.

The LLM sees only (a) the condition name, (b) the patient's answers in DDXPlus's controlled
vocabulary and (c) vetted corpus passages. It never sees text the user typed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from triage.corpus.chunks import Chunk
from triage.llm.base import ChatMessage, LLMRequest

EXPLAIN_PROMPT_VERSION = "explain-v2"

EXPLAIN_SYSTEM = """\
You help a patient understand why a triage tool lists a condition as one possible \
explanation of their symptoms. You are not a doctor and you never diagnose.

Write 2 or 3 short sentences in plain English about the condition: what it is and which \
symptoms it can cause.

Rules:
- Every fact must be stated in the source you cite. No outside knowledge. Stay close to the \
source's wording.
- Every sentence cites the source label(s) it comes from, such as "S1". Cite only sources \
that state that sentence's facts.
- Do not mention any symptom unless the cited source names that symptom. The patient's \
reported symptoms are given only so you can fill in "matched_symptoms": never copy them into \
your sentences.
- Refer to the condition by the name the sources use.
- Write about the condition, not about the patient. Good: "Pulmonary embolism can cause \
sudden shortness of breath." Bad: "You have pulmonary embolism."
- No treatment, medication or dosage advice. No reassurance. Do not say whether, when or \
where to get care.
- In "matched_symptoms", list only those of the patient's reported symptoms that the sources \
link to this condition. Leave it empty if none.
- "warning_quote": only if a source explicitly says that one of the patient's reported \
symptoms needs urgent or emergency care, copy that sentence word for word and put its label \
in "warning_source". Otherwise leave both as empty strings.
Answer with JSON only."""


def source_label(index: int) -> str:
    return f"S{index + 1}"


def explain_schema(n_sources: int, symptoms: Sequence[str]) -> dict[str, Any]:
    labels = [source_label(i) for i in range(n_sources)]
    symptom_items: dict[str, Any] = {"type": "string"}
    if symptoms:
        symptom_items["enum"] = list(dict.fromkeys(symptoms))
    return {
        "type": "object",
        "properties": {
            "sentences": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "sources": {"type": "array", "items": {"type": "string", "enum": labels}},
                    },
                    "required": ["text", "sources"],
                },
            },
            "matched_symptoms": {"type": "array", "items": symptom_items},
            "warning_quote": {"type": "string"},
            "warning_source": {"type": "string", "enum": ["", *labels]},
        },
        "required": ["sentences", "matched_symptoms", "warning_quote", "warning_source"],
    }


def explain_request(
    condition: str,
    aliases: Sequence[str],
    symptoms: Sequence[str],
    risk_factors: Sequence[str],
    passages: Sequence[Chunk],
    *,
    seed: int = 0,
    max_tokens: int = 450,
) -> LLMRequest:
    others = [a for a in aliases if a.lower() != condition.lower()]
    # Name it the way the sources do; keep the triage tool's label for reference.
    name = f"{others[0]} (triage label: {condition})" if others else condition
    lines = [f"Condition: {name}", "", "Patient's reported symptoms:"]
    lines += [f"- {s}" for s in symptoms] or ["- (none reported)"]
    if risk_factors:
        lines += ["", "Patient's reported history and risk factors:"]
        lines += [f"- {r}" for r in risk_factors]
    lines += ["", "Sources:"]
    for i, chunk in enumerate(passages):
        lines.append(f"[{source_label(i)}] ({chunk.title}: {chunk.section}) {chunk.text}")
    return LLMRequest(
        messages=(
            ChatMessage("system", EXPLAIN_SYSTEM),
            ChatMessage("user", "\n".join(lines)),
        ),
        json_schema=explain_schema(len(passages), symptoms),
        max_tokens=max_tokens,
        temperature=0.0,
        seed=seed,
    )
