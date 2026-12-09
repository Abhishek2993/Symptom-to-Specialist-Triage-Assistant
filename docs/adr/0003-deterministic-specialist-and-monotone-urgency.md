# ADR 0003: Deterministic specialist mapping; urgency can only be escalated

- Status: accepted (Phase 0)

## Context

The scope is a closed set of 49 conditions. Choosing a specialist for a known condition is a
lookup, not a reasoning problem. Several components may have an opinion on urgency: rules, the
classifier's differential, and the LLM.

## Decision

1. The specialist comes from `knowledge/conditions.yaml`, a reviewed table. When the
   differential is spread across conditions with different specialists, the choice is made by a
   documented deterministic policy (Phase 2). In doubt, a general physician.
2. Final urgency = `max(rule urgency, risk-weighted differential urgency, LLM escalation)`.
   `Urgency` is an ordered enum, so `max` is the policy. No component can lower urgency set by
   another.

## Consequences

- Specialist choice is fully testable and reviewable.
- The LLM's role is limited to explanation and possible escalation. Its errors can cost
  over-triage, never under-triage.
- The "LLM only" evaluation arm is still run as an ablation, to quantify what this restriction
  gives up.
