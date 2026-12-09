# Phase 3: adaptive questionnaire + interactive evaluation (done, with real results)

DDXPlus is now downloaded and verified in the build environment (figshare was allowed in the
environment's network settings). This phase produced the project's first real numbers, for
Phase 2 and Phase 3. Reports: [`eval/reports/phase2/`](../../eval/reports/phase2/report.md),
[`eval/reports/phase3/`](../../eval/reports/phase3/report.md),
[`eval/reports/data/`](../../eval/reports/data/ddxplus_stats.md).

## What was built

| Module | What it does |
|---|---|
| `questionnaire/engine.py` | Greedy expected-information-gain question selection over the naive Bayes posterior (exact for yes/no and single-choice, Monte Carlo for multi-choice). Respects DDXPlus question structure. Stop rules: budget, minimum gain, confidence. Fixed-order and random baselines. [ADR 0006](../adr/0006-adaptive-questionnaire-by-information-gain.md). |
| `redflags/ddxplus_map.py` + `knowledge/ddxplus_redflag_map.yaml` | DDXPlus answers → red-flag findings (23 mapped, 8 explicitly unmapped with reasons), written with English value names and resolved against the release at load. `merge()` combines screening and questionnaire answers with escalation only. |
| `questionnaire/complaints.py` + `knowledge/chief_complaints.yaml` | The 93 supported chief complaints (generated from the adult training split) and a complaint-level out-of-scope gate. |
| `evaluation/interactive.py` | Simulated test patients: red-flag screening answered from their record → questionnaire → models and urgency after every question. Three policies; three red-flag ablation arms. `make eval-interactive`. |

Also found and fixed on the real data: five antecedent questions point to parent questions that
are missing from the release. That would have crashed the Phase 2 feature encoder. They are now
top-level questions, pinned in a test (data card).

## Results (3,000 random test adults, LightGBM, 95% bootstrap CIs)

Top-1 accuracy as questions are asked (age, sex and chief complaint known at 0):

| Policy | 0 | 4 | 8 | 12 |
|---|---|---|---|---|
| **Information gain** | 36.1% | **93.2%** [92.3, 94.1] | 98.0% | **99.0%** [98.6, 99.3] |
| Fixed order | 36.1% | 89.3% | 92.9% | 94.2% [93.4, 95.0] |
| Random | 36.1% | 43.0% | 48.7% | 54.2% [52.4, 56.1] |

Triage after 12 questions (information gain):

| Arm | Under-triage | Emergency sensitivity | Over-triage |
|---|---|---|---|
| Red flags only | 6.9% [6.0, 7.9] | 84.9% | 41.6% |
| Model only | 0.3% [0.1, 0.5] | 99.5% | **0.9%** [0.6, 1.3] |
| Model + red flags | **0.0%** | **100.0%** (596/596) | **41.9%** [40.2, 43.6] |

Phase 2 (random masking, all 109,938 test adults): top-1 99.7% fully observed, 85.5% at 25%
of questions, 63.4% at 10%. LightGBM is **not** better than naive Bayes on accuracy.

## Finding 1: the red-flag rules, as drafted, over-triage badly on DDXPlus

The rules eliminate the model's residual 0.3% under-triage, at the price of raising
over-triage from 0.9% to 41.9%:

- 333 of 1,796 ROUTINE patients would be sent to the emergency department.
- Breathlessness alone (RF-RESP-004 → URGENT) fires on 40% of patients.
- Chest pain plus any associated feature (RF-CARD-001 → EMERGENCY) fires on 22%. It catches
  pneumonia, panic attacks and GERD along with the heart attacks.

**Mitigating context:** on DDXPlus the model is close to an oracle, because the data is
synthetic and patients answer perfectly. On real patients the model will be weaker and the
rules' safety net will matter more. Even so, 42% over-triage would overload emergency
departments and teach users to ignore the tool. That is a hazard in its own right (H6).

**What was not done:** the rules were *not* changed after seeing these test results. Narrowing
them based on test-set numbers would be tuning on the test set (EVALUATION.md §1). Any revision
must be justified clinically, made in a new rule version, and assessed on the **validation**
split. This is a decision for the clinician review.

## Finding 2: the headline depends on the reference standard

Against DDXPlus severity instead of `reference_urgency`, under-triage is about 29% (Phase 2
report §3). My reference rates 16 conditions lower than DDXPlus severity does and 1 higher. Some
differences are intended: suspected cancers, TB and GERD are severe but not 24-hour problems.
Others are debatable: laryngospasm (DDXPlus's most severe level), PSVT, stable angina and
scombroid poisoning. The reference was committed in Phase 2 (`ba200e8`), before any real data
existed, so it was not fitted to these results. It is still a single author's judgement, and
clinician review of it is now the most important open item.

## Other observations

- With only the chief complaint known (step 0), model-only over-triage is 38%. The policy
  correctly hedges when it knows little, and over-triage falls quickly as questions are answered.
- Model-only under-triage briefly rises after the first question (4.2% → 5.6%) before falling.
  One answer can shift probability away from an emergency condition before the next answers
  correct it. This is an argument for a minimum number of questions before the app shows any
  ROUTINE result.
- Screening effort on DDXPlus patients: 3.2 steps on average, at most 10.

## Reproducibility note

The reports record `commit ba200e8, dirty: true`. Training and evaluation ran on that commit
plus uncommitted changes: the orphan-question fix and the Phase 3 code. All of these are part of
the Phase 3 commit. Re-running `make train && make eval && make eval-interactive` at that commit
should reproduce the numbers (fixed seeds, LightGBM `deterministic: true`). This has not been
re-verified with a second full run (≈ 45 min).

## Verification

- 371 tests pass (27 new for Phase 3), 97% coverage, `mypy --strict` clean.
- The information-gain code matches brute-force enumeration: exact for yes/no and
  single-choice questions; within 0.03 nats of the full 2^4 enumeration for multi-choice.
- Simulated answers always match the patient record, and no question is asked twice
  (property test).
- The end-to-end test asserts that adding red flags never increases under-triage and never
  decreases over-triage, at every step.

## Limitations

- Simulated patients are an upper bound: truthful, consistent, and generated by the same system
  the models learned (H18).
- 8 red-flag findings have no DDXPlus equivalent and are answered "no" for every simulated
  patient. The rules that depend on them (stroke balance signs, suicidal thoughts, heavy
  bleeding, meningitis rash) are not exercised by this evaluation at all.
- The out-of-scope gate works at complaint level only.

## Next: Phase 4, RAG corpus and retrieval

Recommended before or alongside it: clinician review of `reference_urgency` and of the breadth
of RF-RESP-004, RF-CARD-001 and RF-CARD-003.
