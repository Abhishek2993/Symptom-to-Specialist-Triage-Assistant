# ADR 0008: The LLM explains and may escalate; it never decides

- Status: accepted (Phase 5)
- Date: 2026-12-11
- Builds on: ADR 0001 (rules first), ADR 0002 (no persistence), ADR 0003 (deterministic
  specialist, urgency only escalates), ADR 0007 (grounding support)

## Context

The brief asks for an LLM layer that explains candidate conditions from retrieved sources and
is combined with the classical model rather than replacing it. An LLM is the least predictable
component in the system: it can invent facts, mis-cite, sound like a diagnosis, reassure when
it should not, and be steered by text placed in its prompt.

## Decision

1. **Roles.** The classifier proposes the differential; rules and the classifier set urgency;
   the reviewed condition map sets the specialist. The LLM writes explanations for candidates
   that pass the Phase 4 support rule, and nothing else.
2. **Escalation only, verified.** The LLM may point to a warning sign. It raises urgency by
   one level, and only if a rule confirms that the quoted text occurs word for word in the
   cited passage, that the passage says the care is urgent, and that the quote is about a
   symptom the patient reported. Urgency = max(rules, classifier, verified escalation).
3. **What the LLM sees.** The condition name, the patient's answers in DDXPlus's controlled
   vocabulary, and vetted corpus passages. Never text the user typed. This removes the
   obvious prompt-injection route and keeps free text (which may contain names or other
   identifiers) away from any provider.
4. **Output contract.** JSON schema enforced by the provider: up to 3 sentences, each citing
   the labels S1..Sn of the passages it was given; "matched symptoms" restricted by the schema
   to the patient's own answers; an optional warning quote.
5. **Checks after generation**, deterministic and then statistical:
   - remove sentences with no or an unknown citation, a diagnosis ("you have ..."),
     treatment or medication advice, reassurance, or advice on whether/when to seek care;
   - remove sentences the cited passages do not entail (NLI, `nli-deberta-v3-small`);
   - if no sentence survives, show the fixed "insufficient information - see a general
     physician" text.
6. **Failure is quiet and safe.** An unreachable or misbehaving LLM gives the fixed text. The
   urgency and specialist never wait for it. A red-flag EMERGENCY skips the LLM entirely.
7. **Providers.** Ollama on localhost is the default; any OpenAI-compatible endpoint can be
   configured. "Local" means a loopback address; anything else is disclosed as leaving the
   machine. API keys come from environment variables and never appear in logs or errors.
8. **Reproducibility.** Temperature 0, fixed seed, the model pinned by Ollama digest and the
   weights by SHA-256; evaluation calls cached by digest and request. The cache is for
   evaluation runs (synthetic patients) only and is never used for app traffic.
9. **Candidates shown.** Only conditions the classifier gives at least 5% probability (at
   most 4). The brief asked for 2-4; showing a condition the model considers very unlikely as
   a "possible explanation" would mislead, so a confident model may show one.

## Alternatives considered

- **LLM re-ranks the differential** ("escalate-only reranker" in the plan). Dropped: re-ordering
  changes the specialist, which ADR 0003 keeps deterministic, and the LLM-only arm already
  measures how well the LLM ranks conditions on its own.
- **LLM-as-judge for faithfulness.** Rejected for the runtime check: the same small model
  judging itself is not independent. An NLI cross-encoder is small, fast on a CPU, pinned,
  and has known error modes. A blind human annotation checks the NLI check.
- **Letting sentences describe the patient** ("your chest pain suggests ..."). Rejected after
  the first development run: the model then states the patient's symptoms as facts about the
  condition, which no source supports. Sentences describe the condition; the link to the
  patient is the schema-restricted "matched symptoms" list.

## Consequences

- LLM errors can cost over-triage (a verified escalation) or a missing explanation; they
  cannot lower urgency or change the specialist except through escalation to EMERGENCY.
- The guards are broad: some correct sentences are removed. That is the intended trade-off.
- NLI is strict about paraphrase and synthesis, so the automatic faithfulness number is
  conservative. The human annotation is needed before claiming more.
- With a small CPU model, an explanation takes about 25 s. The UI must show urgency and
  specialist first and fill in explanations when they arrive (Phase 7).
