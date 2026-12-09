# Red-flag rules

**Status: draft v1.0.0, not clinically reviewed.** Do not use for real triage.

This folder holds the clinical content of the deterministic red-flag layer
([ADR 0001](../docs/adr/0001-rule-based-red-flags-before-any-model.md),
[ADR 0004](../docs/adr/0004-monotone-rules-and-provably-safe-gating.md)). It is meant to be
reviewed by a clinician without reading any Python.

| File | What it is |
|---|---|
| `findings.v1.yaml` | Every question the screening can ask: 20 checklist items (shown together) and 11 follow-ups (asked one by one, only when their `ask_if` gate is open). |
| `red_flags.v1.yaml` | 24 rules (17 EMERGENCY, 7 URGENT), each with sources, rationale and the message shown to the user. Also the source registry with a verification status per source. |
| `tripwire.v1.yaml` | Word patterns that move a checklist question to the front when the free text seems to mention it. Never sets an answer. |
| `CHANGELOG.md` | Every change to the three files, with the reason. |

## How a screening runs

1. Questions flagged by the free-text trip-wire are asked first, as explicit confirmations.
2. The checklist: "Is any of this happening right now?" Each item is ticked or not.
3. Follow-ups, in file order, only if the gate is open and the answer could still change a rule.
4. It stops at the first EMERGENCY rule that fires, or when no question can change any rule.

An answer of "not sure" to a follow-up is treated as possibly present: the rule counts as
fired (`possible`) and its urgency applies.

## Guarantees checked automatically (on every load and in CI)

- Every rule cites at least one source; every source is used; every question is used.
- Conditions use only `all`, `any`, findings and `at_least` thresholds, with **no negation**.
  So a fired rule can never stop firing when more answers arrive.
- **Gating can never hide a red flag.** For every rule, every combination of the answers it
  depends on is checked. The rule load fails if any combination exists where the rule would
  fire with full knowledge but not through the gated questionnaire.
- Property tests on 1,500 random patients per property: the screening's urgency always equals
  the urgency from knowing everything; "not sure" never lowers urgency compared to "no"; a new
  "yes" never lowers urgency.

## Reviewer checklist (for the clinician review)

- [ ] Is each rule's level right (EMERGENCY vs URGENT)? Especially **RF-CARD-003**: chest
      pain alone is URGENT here, which deviates from NHS 999 guidance (see its rationale).
- [ ] Are the lay translations of clinical criteria acceptable (sepsis RF-INF-002,
      anaphylaxis RF-ALLERGY-002)?
- [ ] Is anything missing that a self-triage tool for adults must catch?
- [ ] Is the checklist wording clear to a lay person, and is the list too long?
- [ ] Sources marked `unverified` in `red_flags.v1.yaml` need checking.
