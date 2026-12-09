# ADR 0001: Rule-based red flags, evaluated before any model

- Status: accepted (Phase 0)

## Context

The most harmful failure of a triage tool is under-triage of a time-critical condition.
Learned models and LLMs have failure modes that are hard to enumerate and test exhaustively.

## Decision

A deterministic rules engine runs first on every request and again after every answer. Rules
live in a versioned YAML file; each rule has an id, an urgency level, a logical condition over a
canonical symptom vocabulary, a source citation and a rationale. If a rule fires at
EMERGENCY level, the system answers immediately and no model or LLM is called.

The rules engine never depends on free-text understanding. Red-flag items are asked as fixed
screening questions. A conservative keyword match on free text can only *trigger a confirmation
question*, never clear a red flag.

## Consequences

- Every rule can be unit-tested case by case and reviewed by a clinician without reading code.
- Broad rules (e.g. chest pain + breathlessness) will over-triage some benign presentations.
  This is accepted and measured (over-triage rate).
- The rules engine has no knowledge of probabilities; risk-weighted escalation from the model is
  handled separately (ADR 0003).
