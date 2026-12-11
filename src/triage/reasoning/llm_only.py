"""Ablation arm: the LLM alone picks the differential and the urgency.

Not part of the product. It quantifies what ADR 0003 gives up by keeping the LLM away from
urgency and the differential. Same information as the classifier: age, sex and the answers
from the questionnaire, in DDXPlus's own wording.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from triage.domain import Urgency
from triage.llm.base import ChatMessage, LLMRequest
from triage.reasoning.answers import Answer

LLM_ONLY_PROMPT_VERSION = "llm-only-v1"

_SYSTEM = """\
You are taking part in a research evaluation of symptom triage on synthetic patients.
Given a patient's answers, choose the 3 most likely conditions from the list below, most \
likely first, and the urgency:
- EMERGENCY: go to an emergency department now
- URGENT: see a doctor within 24 hours
- ROUTINE: book a normal appointment

Conditions:
{conditions}

Answer with JSON only."""


def llm_only_schema(conditions: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "conditions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "string", "enum": list(conditions)},
            },
            "urgency": {"type": "string", "enum": ["EMERGENCY", "URGENT", "ROUTINE"]},
        },
        "required": ["conditions", "urgency"],
    }


def llm_only_request(
    age: int,
    sex: str,
    answers: Sequence[Answer],
    conditions: Sequence[str],
    *,
    seed: int = 0,
    max_tokens: int = 120,
) -> LLMRequest:
    system = _SYSTEM.format(conditions="\n".join(f"- {c}" for c in conditions))
    lines = [f"Age: {age}", f"Sex: {'female' if sex == 'F' else 'male'}", "", "Answers:"]
    lines += [f"- {a.as_line()}" for a in answers]
    return LLMRequest(
        messages=(ChatMessage("system", system), ChatMessage("user", "\n".join(lines))),
        json_schema=llm_only_schema(conditions),
        max_tokens=max_tokens,
        temperature=0.0,
        seed=seed,
    )


class _Output(BaseModel):
    model_config = ConfigDict(extra="ignore")
    conditions: list[str]
    urgency: str


@dataclass(frozen=True)
class LLMOnlyResult:
    conditions: tuple[str, ...]
    urgency: Urgency | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def parse_llm_only(text: str, conditions: Sequence[str]) -> LLMOnlyResult:
    try:
        output = _Output.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError):
        return LLMOnlyResult((), None, "invalid_json")
    known = set(conditions)
    chosen = tuple(dict.fromkeys(c for c in output.conditions if c in known))
    if not chosen:
        return LLMOnlyResult((), None, "no_valid_condition")
    try:
        urgency = Urgency[output.urgency]
    except KeyError:
        return LLMOnlyResult(chosen, None, "invalid_urgency")
    return LLMOnlyResult(chosen, urgency)
