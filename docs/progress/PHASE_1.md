# Phase 1: red-flag engine (done)

## What was built

| Module | What it does |
|---|---|
| `triage.redflags.logic` | Monotone condition language (`all`, `any`, finding, `at_least`; no negation) evaluated in three-valued Kleene logic. |
| `triage.redflags.vocabulary` | Loads `rules/findings.v1.yaml`: 20 checklist items + 11 gated follow-ups; validates every answer. |
| `triage.redflags.rules` | Loads `rules/red_flags.v1.yaml`: 24 rules, 20 sources. Fails on unknown/unused sources, dead questions, type errors, or unsafe gating. Records a SHA-256 of the rule files for traceability. |
| `triage.redflags.soundness` | Exhaustive check that question gating can never hide a red flag ([ADR 0004](../adr/0004-monotone-rules-and-provably-safe-gating.md)). |
| `triage.redflags.engine` | Pure `assess(ruleset, answers)` → fired / possible / unresolved rules, urgency, actions. |
| `triage.redflags.screening` | Stateless flow: confirmations → checklist → follow-ups; stops at the first EMERGENCY rule. |
| `triage.redflags.tripwire` | Free-text word patterns (`rules/tripwire.v1.yaml`) that only move a question to the front. |
| `triage.population` | Adults-only, not-pregnant gate (hazard H10). "Not sure" about pregnancy → excluded. |
| `triage.locale` | Emergency / crisis / out-of-hours numbers for India and Germany, each with a checked source. |

## Clinical content (draft, not reviewed)

- **17 EMERGENCY rules:** heart attack signs (2); severe breathing difficulty; breathlessness
  with coughing blood; stroke (FAST and BE-FAST); thunderclap headache; seizure; new confusion;
  meningitis; sepsis; airway swelling; anaphylaxis; heavy bleeding; vomiting blood; sudden
  severe abdominal pain; suicidal thoughts (crisis-line action).
- **7 URGENT rules:** chest pain alone; coughing blood; breathlessness; fainting; black stools;
  one swollen leg; pain ≥ 7/10.
- **Documented deviation:** chest pain alone is URGENT, not EMERGENCY (RF-CARD-003). NHS 999
  guidance is stricter. This trade-off against over-triage is flagged for clinician review.
- **Sources:** 20 in total. 9 were confirmed or checked through secondary sources by web
  search: NICE CG95, NG128, NG225, NG240, NG253, RCUK anaphylaxis 2021, Aroor 2017 (BE-FAST),
  ESI v4, and NHS 999 guidance. 11 are marked `unverified`, because nhs.uk and NICE pages could
  not be fetched from the build environment. Four EMERGENCY rules rely only on unverified
  sources (RF-NEURO-003, RF-RESP-002, RF-BLEED-002, RF-ABD-001). A test pins that list, so it
  can only shrink.
- **Phone numbers:** India 112 / 108 / Tele-MANAS 14416; Germany 112 / 116117 /
  TelefonSeelsorge. All were checked by web search on 2026-11-03.

## Verification

- **Tests:** 296 pass, with 96% line + branch coverage overall and 95–100% per red-flag module.
- **Case-by-case suite:** 57 hand-written cases (`tests/redflags/cases.yaml`). A test enforces
  at least one positive and one negative case per rule. The pain threshold has boundary cases
  at 6/7/10.
- **Property tests (Hypothesis):**
  - Kleene evaluation is exact for monotone conditions.
  - Decided conditions never change when more answers arrive.
  - A more severe answer never un-fires a rule.
  - **End to end on the real rules, 1,500 random people per property:**
    - the gated, short-circuiting screening always reaches the same urgency as knowing
      every answer;
    - "not sure" never gives lower urgency than "no";
    - a new "yes" never lowers urgency.
- **Gate soundness at load time.** On its first run it caught a real bug: RF-RESP-001 could
  never fire on "too breathless to finish a sentence" alone (see `rules/CHANGELOG.md`).
- **Trip-wire:** 62 must-catch lay phrasings across all 20 checklist items, all caught. 5
  everyday sentences ("I cut myself while cooking", "I take my medicine") must not trigger a
  self-harm question, and none do. Negation is deliberately not handled ("no chest pain"
  still asks).

## Screening effort

Measured on 5,000 simulated people per setting:

| Setting | Steps (mean) | Steps (max) |
|---|---:|---:|
| Nothing positive | 3.0 | 3 |
| Each item "yes" with p = 0.05 | 2.2 | 10 |
| Each item "yes" with p = 0.15 | 1.2 | 10 |

The checklist counts as one step. Positive answers often end the screening early, which is
why the mean drops as p rises. The hard upper bound is 12 steps (checklist + 11 follow-ups).

## Problems found and fixed along the way

- YAML 1.1 reads the bare words `no` and `off` as booleans. The trip-wire loader rejected the
  file instead of silently mis-matching. The words are now quoted, with a warning in the file.
- The phrase "better off if I was dead" spans 5 words and was missed. Patterns now support a
  per-pattern window.
- Four lint findings in Phase 0 code were fixed (`Any` annotations, long lines).

## Limitations

- Not clinically reviewed. The `review_status: draft` flag is asserted by a test and must only
  change after a documented review.
- The checklist has 20 items: complete, but long on a phone. To be tested in the UI phase.
- The trip-wire is English-only, with no spelling correction and no Hinglish.
- Red flags use their own vocabulary. Mapping DDXPlus evidences to these findings (needed to
  re-run rules after each questionnaire answer, and for the "± red-flag layer" ablation)
  is planned for Phase 2/3, once the real `release_evidences.json` is available.

## Next: Phase 2, baseline model + evaluation harness

Requires the real DDXPlus data on your machine (`make data-lock && make data-report`).
