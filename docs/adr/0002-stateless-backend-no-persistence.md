# ADR 0002: Stateless backend, no persistence of health data

- Status: accepted (Phase 0)

## Context

User answers are health data (GDPR Art. 9). Any server-side session store, database or log
containing answers creates a retention and breach surface that must then be justified,
secured and documented.

## Decision

The backend keeps no state between requests. The client sends the complete answer set with
each request; the server computes the next question or the final result and keeps nothing.
Health endpoints accept POST bodies only; access logging is disabled for them; error handling
logs exception types without request content. A local LLM (Ollama) is the default provider.

## Consequences

- The privacy claim can be checked by reading one request path, and tested (a test asserts
  that no answer text appears in captured logs).
- Requests are slightly larger and the next question is recomputed each time. Negligible at
  this scale.
- Usage analytics are impossible by design. That is accepted.
