# ADR 0004: Monotone rule language, three-valued logic, provably safe question gating

- Status: accepted (Phase 1)

## Context

The red-flag screening has to be short (people in distress do not answer 30 questions), so
follow-up questions are gated: "Does the pain spread to your arm?" is asked only after
"chest pain". Gating saves questions, but a badly designed gate can make a rule impossible to
fire. Such bugs are silent, because nothing errors; an emergency is simply never flagged.
Answers can also be missing (not asked yet) or uncertain ("not sure").

## Decision

1. **Three-valued (Kleene) logic.** Each finding is TRUE, FALSE or UNKNOWN. A rule fires only
   when its condition is definitely TRUE.
2. **No negation in rule conditions.** The language is `all`, `any`, "finding present" and
   "scale at least N". Every condition is therefore monotone, which gives:
   - a fired rule never un-fires when more answers arrive or an answer becomes more severe;
   - Kleene evaluation is exact: UNKNOWN means the open questions could still decide either way.
     This tells the screening precisely which questions are still worth asking.
3. **Gates may only refer to earlier questions**, so the questionnaire order is a valid
   evaluation order.
4. **Gate soundness is checked when the rules load.** For each rule, all combinations of the
   findings it depends on (including its gates' findings, transitively) are enumerated. Any
   combination where the rule fires with full knowledge but not through the gated
   questionnaire is a load error. The enumeration is exact and small (rules use ≤ 16 findings).
5. **"Not sure" counts as possibly present** in the final assessment.

## Consequences

- Rules like "chest pain but NOT musculoskeletal" cannot be expressed. Exclusions must instead
  be handled by lowering *nothing*: later layers can only add urgency. This is intended.
- The soundness check caught a real bug while the first rule file was being written (see
  `rules/CHANGELOG.md`, RF-RESP-001).
- Property tests check the guarantees end to end on random patient states. The checks run in
  CI on every change to the rules.
