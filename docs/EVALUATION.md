# Evaluation protocol

**Version 0.6 (Phase 6).** This document fixes, in advance, how every reported number is
produced, so that results cannot be shaped after seeing them. Changes are logged at the end.

## 1. Data splits and what touches them

| Split | Used for | Never used for |
|---|---|---|
| DDXPlus train | fitting models (NB on complete records; LightGBM on masked copies) | tuning, reporting |
| DDXPlus validate | early stopping, temperature calibration, urgency-threshold tuning | reporting |
| DDXPlus test | `make eval` only | any choice of model, threshold or hyper-parameter |
| Semigran vignettes | final external check, run once on the frozen system (Phase 8) | any tuning |

Population: adults (18+) for validation and test, matching the intended use. Training uses all
ages, with age as a feature.

## 2. Reference standards for urgency

DDXPlus has no per-patient triage label. Two reference standards are used:

- **Primary: `reference_urgency` per condition** (`knowledge/conditions.yaml`). This is the
  urgency a typical adult presentation of the condition warrants, written by the author and
  pending clinician review. It differs on purpose from DDXPlus severity, which measures how
  serious a disease is, not how fast care is needed. A suspected cancer, for example, needs a
  fast-track referral within weeks, not the emergency department.
- **Sensitivity analysis: DDXPlus severity** (1 = most severe). Severity 1-2 → EMERGENCY,
  3 → URGENT, 4-5 → ROUTINE.

Both are condition-level labels: every patient with a given condition gets the same reference.
They cannot capture a severe presentation of a usually mild condition. That case is what the
red-flag rules exist for, and it is evaluated on clinical vignettes, not on DDXPlus.

## 3. Observation settings

DDXPlus records are complete. To approximate a questionnaire, each test record is **masked**:

- the initial complaint (DDXPlus `INITIAL_EVIDENCE`) and its parent questions are always known;
- every other askable question is answered with probability *r*. Child questions are only
  askable when their parent is answered positively; children of a parent answered "no" are
  known at their default;
- *r* ∈ {100%, 50%, 25%, 10%}; 100% is the standard, fully observed DDXPlus setting;
- the mask is seeded and identical for every model.

Random masking is a stand-in. Phase 3 replaces it with the real adaptive questionnaire
(simulated patients answering questions chosen by information gain), and that interactive
number becomes the headline.

## 3a. Interactive evaluation (Phase 3, the headline)

Simulated patients replace random masking. For each of 3,000 test adults, sampled at random
with a fixed seed:

1. **Red-flag screening** (`rules/`) is answered from the complete record through
   `knowledge/ddxplus_redflag_map.yaml`. The 8 findings with no DDXPlus equivalent (e.g.
   suicidal thoughts, heavy bleeding) are answered "no", so rules that depend only on them
   cannot fire on DDXPlus.
2. **Questionnaire:** age, sex and the chief complaint (`INITIAL_EVIDENCE`) are known at step 0.
   Up to 12 further questions are asked by a policy and answered truthfully from the record.
   Children of a question answered "no" are settled without being asked.
3. **After every question** the Phase 2 models (unchanged, thresholds from validation) give a
   differential and an urgency. Final urgency = max(model, red flags).

Policies, all on the same patients with the same models:

- information gain (greedy EIG under naive Bayes, Monte Carlo with 32 samples for
  multi-choice questions);
- fixed order (questions ranked once by EIG at the population prior);
- random (askable questions in random order).

The red-flag layer ablation compares three arms: red flags only, model only, and model + red
flags. Every arm uses the same reference standard (§2).

Disclosure: while building the engine, a 200-patient preliminary run on test patients
(naive Bayes fitted on 50k training patients) was inspected to check that the engine worked.
No setting was changed in response. The budget (12, from the project brief) and the Monte Carlo
sample count were fixed beforehand, and the engine has no other tunable parameter.

Simulated patients are an upper bound: they never misunderstand a question, never answer
inconsistently, and their answers come from the same generator the models learned.

## 3b. Retrieval evaluation (Phase 4)

Fixed before the first run on real data. Implementation: `triage.evaluation.retrieval`,
config `configs/phase4.yaml`, `make eval-retrieval`.

1. **Corpus:** exactly what `make corpus` builds from `knowledge/corpus_manifest.yaml`, checked
   against `manifests/corpus.lock.json`. Conditions with no admitted source stay without one;
   they are reported, never filled from loosely related pages.
2. **Queries:** a DDXPlus patient's own symptoms in words (question text of each positive
   yes/no symptom, plus the meaning of any non-default multiple-choice answer, such as pain
   location). Antecedents and 0–10 scales are left out. Random adult samples: 1,500 from the
   validation split and 3,000 from the test split, fixed seeds.
3. **Search metrics** (unrestricted search over all passages, patients whose condition has
   passages): hit@k (a passage about the true condition is in the top k), MRR, and the true
   condition's rank when conditions are scored by their best passage.
4. **Grounding support:** a candidate condition is explained only if its sources rank in the
   top `max_rank` conditions for the patient's symptoms. Measured for the true condition, and
   for a plausible wrong one: the most likely other condition in the patient's DDXPlus
   differential.
5. **Choices on validation only:** the method (BM25, dense, hybrid) with the highest validation
   MRR, and the `max_rank` that maximises true-support minus wrong-support (ties → the smaller,
   stricter value). Both are then applied unchanged to the test sample.
6. **Reported:** all three methods on test with 95% bootstrap CIs; the share of true conditions
   that are supported, weak (sources exist but do not match) or without source; a per-condition
   table; and which tier the cited passages come from.

Not measured here: whether an explanation is faithful to its passages (Phase 5).

## 3c. LLM explanations, faithfulness and the classical / LLM / hybrid ablation (Phase 5)

Fixed before the test run, and committed before it. Implementation:
`triage.evaluation.llm_eval`, config `configs/phase5.yaml`, `make eval-llm`. Design: ADR 0008.

1. **Patients:** 300 test adults, a seeded subsample of the 3,000 Phase 3 patients. Each goes
   through red-flag screening and the 12-question information-gain questionnaire with the
   Phase 3 seeds, so the answers are identical to Phase 3's. The sample is small because every
   patient costs about 35 s of local-LLM time on a CPU; the CIs show it.
2. **Arms**, all on the same patients and the same answers:
   - *classical*: LightGBM differential, risk-weighted urgency (Phase 2/3);
   - *LLM only*: the LLM gets age, sex and the answers in DDXPlus's wording, and returns 3
     conditions from the 49 and an urgency. An unusable answer counts as ROUTINE (the system
     would give no urgency); results on usable answers only are reported as well;
   - *hybrid*: classical differential and urgency, red flags, retrieval-grounded explanations,
     and at most one level of LLM escalation, only from a warning sign quoted word for word
     from a cited passage and confirmed by rule;
   - each arm with and without the red-flag rules.
   Metrics as in §4. Specialist for *LLM only*: emergency medicine at EMERGENCY, else the
   primary specialist of the LLM's first condition.
3. **Explanations:** for every patient (also those a red flag sends to the emergency
   department, so that every condition is covered), the classifier's candidates with
   probability ≥ 0.05, at most 4. Retrieval method and support cut-off are Phase 4's
   validation choices (hybrid, top 10), applied unchanged; the query is the patient's
   positive symptom answers known after 12 questions.
4. **Faithfulness**, per sentence the LLM wrote:
   - *automatic:* `cross-encoder/nli-deberta-v3-small` (pinned revision). A sentence is
     *entailed* if P(entailment) ≥ 0.5 against some premise from its cited passages (the
     passage, 3-sentence windows, list items with their intro, whole lists; each led by the
     passage heading). A multi-sentence claim needs every sentence entailed, each checked
     with the sentence before it as context. *Raw faithfulness* = share of sentences with a
     valid citation that are entailed, before any sentence is removed.
   - *human:* a blind random sample of 100 such sentences is exported to
     `eval/reports/phase5/annotation/` (sentence + cited passages; the automatic verdict is in
     a separate key file). Labels: supported / partial / unsupported. Reported when
     annotated, with agreement (Cohen's kappa) against the automatic check. Until then the
     report says it is pending.
5. **Also reported:** what happened to every candidate (explained, insufficient because
   sources do not match, insufficient because every sentence was removed, no source, LLM
   failure); sentences removed per reason; verified warning signs and their effect on
   triage; time per call; the model digest, weights checksum, prompt versions and cache use.
6. **Model:** Qwen3-4B (Apache 2.0), Q4_K_M GGUF, via Ollama on the CPU, temperature 0, fixed
   seed, thinking off. Chosen because it runs on an ordinary laptop; the user's own hardware
   is unknown. Every call is cached by model digest and request, so the run is reproducible.

**Disclosure (development on validation patients).** Prompts, guards and the NLI premise
construction were developed on validation patients only (`--dev`, reports in
`eval/reports/phase5/dev/`). Changes made in response:
- prompt v1 → v2, after v1 copied the patient's own symptoms into statements about the
  condition (raw faithfulness 27% on 10 validation patients);
- the medicine filter narrowed to medicines named with an action ("take", "use"), so that
  causes ("caused by certain drugs") are not removed;
- NLI premises gained passage headings, list items with their intro, and whole lists;
  multi-sentence claims are checked sentence by sentence, with context; "contradicted"
  counts only sentences that are also not entailed.
On 20 validation patients the final version had 76% raw faithfulness. No test patient was
used before this section was committed. The entailment threshold (0.5) was fixed in advance
and not tuned.

**Post-hoc correction (after the test run; added in version 0.5).** The test report showed
sentences copied word for word from their source scored as unsupported. The NLI model scores a
sentence 0.99 alone but about 0.001 with two neighbouring sentences around it, and the
premises above never include a sentence on its own. The checker was corrected
(`premises-v2`: windows of 1, 2 and 3 sentences) and the *same* cached LLM outputs re-scored,
validation first, into `eval/reports/phase5/checker_v2/`. Nothing else changed: same prompts,
threshold, patients and outputs; the triage results are identical. The pre-registered
`premises-v1` result (`eval/reports/phase5/report.md`) remains the primary result; the v2
numbers are reported next to it and labelled post hoc. Details:
`docs/progress/PHASE_5.md`, Finding 3.

## 3d. Facility finder audit (Phase 6)

Fixed before the first extract was built. Implementation: `triage.facilities` and
`triage.evaluation.facility_audit`; config `configs/phase6.yaml`; `make facilities` then
`make eval-facilities`. Design: ADR 0009.

**Why this data.** The app's default provider is OpenStreetMap (Overpass API), which the build
environment cannot reach. The audit therefore uses **Overture Maps places** (release
2026-11-18.0, CDLA-Permissive-2.0), which is also the app's offline provider. It measures what
open map data can and cannot support in India; OSM coverage is not measured here (stated as a
limitation, not estimated).

1. **Regions:** 8 Indian cities, 4 rural districts (with small towns) and Berlin as a
   comparison, as rough boxes in the config. Health facilities are mapped with
   `knowledge/facility_specialities.yaml` v1 (exclusions: dentists, labs, alternative medicine,
   etc.). Records whose source licence is not CDLA-Permissive-2.0 are dropped and counted.
2. **Reference points:** 500 per region, a seeded sample of *all* places in the region (any
   category), as a stand-in for "where people are". This over-represents towns within rural
   boxes, so rural access is if anything overstated.
3. **Completeness**, per region: share of facilities with a specialty from a category, with a
   specialty only from the name, with a phone number, with a website, with a confirmed
   emergency department, and with opening hours.
4. **Access**, per region: share of reference points with at least one facility within 2, 5,
   10 and 25 km (straight line) of each type: confirmed emergency department; any hospital; each
   specialist the condition map recommends (by category; by category or name); general
   practice. Also the median distance to the nearest. 95% bootstrap CIs over points.
5. **What the user would see** at the headline radius (10 km, widened once to 25 km if empty,
   as the finder does), per region: for EMERGENCY, a confirmed emergency department / only
   hospitals with an unconfirmed one / nothing; for each specialist at ROUTINE, a matching
   facility / only hospitals / only general practices / nothing.
6. **Name inference** (pooled over regions): for facilities that have a specialty from a
   category, precision and recall of the name keywords per specialist, with the category as
   reference. The categories are themselves imperfect; this is agreement, not accuracy.
7. **Not measured:** whether a listed facility exists, is open, or has the department; OSM
   coverage; travel time (distances are straight-line). The Overpass and Google providers and
   the opening-hours logic are verified by unit tests on fixtures, not on live data.

**Change before the audit ran (disclosed).** Inspecting the first extract (before any audit
metric was computed) showed that Overture files `doctors_office` under
`diagnostics_imaging_or_lab_service`, so the v1 exclusion rule removed every doctor's office
with the labs. Knowledge map v2 keeps `doctors_office` and marks facilities whose category is a
specialty the app does not recommend (e.g. dermatology), so they are not offered as general
practices. The extracts were rebuilt and the audit run once, on v2.

## 4. Metrics

| Metric | Definition |
|---|---|
| Top-k accuracy | true pathology among the k most probable (k = 1, 3, 5) |
| NLL | mean −log P(true pathology) |
| ECE | expected calibration error of the top-1 probability, 15 equal-width bins |
| **Under-triage** (headline) | predicted urgency < reference urgency, any levels |
| Dangerous under-triage | reference EMERGENCY, predicted ROUTINE |
| Emergency sensitivity | among reference-EMERGENCY patients, share predicted EMERGENCY |
| Over-triage | predicted urgency > reference urgency |
| Specialist match | recommended specialist = true condition's primary specialist (strict: emergency referrals from over-triage and generalist fallbacks count as misses) |

All rates have a 95% percentile-bootstrap CI: 1,000 resamples of test patients (200 for ECE),
seed fixed in the config.

## 5. Urgency policy and its tuning

Risk-weighted over the differential ([ADR 0005](adr/0005-reference-standard-and-risk-weighted-urgency.md)):
EMERGENCY if the summed probability of EMERGENCY-level conditions ≥ τ_E, else URGENT if the
summed probability of URGENT-or-worse conditions ≥ τ_U, else ROUTINE. The thresholds are
chosen on the validation split as the largest values that reach the target sensitivities
(`configs/phase2.yaml`: 99% emergency, 95% urgent-or-worse). They are then applied unchanged
to test. The report shows the full sensitivity / over-triage curve so that a different
operating point can be judged.

## 6. External validation: Semigran et al. (2015) vignettes, protocol

Semigran HL, Linder JA, Gidengil C, Mehrotra A. *Evaluation of symptom checkers for self
diagnosis and triage: audit study.* BMJ 2015;351:h3480. PMID 26157077, PMCID PMC4496786,
doi:10.1136/bmj.h3480 (verified 2026-12-09). The paper used 45 standardised patient vignettes
(15 emergent, 15 non-emergent, 15 self-care) on 23 symptom checkers.

**Published figures to compare against:** appropriate triage 57% (95% CI 52–61%); emergent
80% (75–86%), non-emergent 55% (47–63%), self-care 33% (26–40%). Correct diagnosis listed
first 34% (31–37%), within the top 20 58% (55–62%).

**Licence:** the article is © the authors with no open licence. The vignette text is therefore
**not committed**; only our structured encoding of each vignette's findings (facts), with the
vignette number and the citation.

1. **Encode once, before the system is ever run on them.** Each vignette's findings are mapped
   to DDXPlus evidences and red-flag findings by a person who has not seen the system's output
   on it. Findings with no DDXPlus equivalent are recorded as unmapped, not dropped silently.
2. **Freeze:** the encoded file's SHA-256 is committed. The evaluation refuses to run if the
   file changes.
3. **Map triage levels:** emergent → EMERGENCY; non-emergent → URGENT or ROUTINE (both count as
   correct); self-care → ROUTINE (this system has no self-care level, a stated limitation).
4. **Report:** triage accuracy and under-triage with exact binomial CIs (n = 45, so a CI is
   about ±14 percentage points), next to the published symptom-checker figures. Diagnosis
   accuracy only for vignettes whose condition is among the 49 DDXPlus pathologies.
5. **One run** on the frozen Phase 8 system. Any later re-run is reported as such.

Status: not started. The encoding needs the real `release_evidences.json`.

## 7. What these numbers do not show

DDXPlus is synthetic, generated by a rule-based system from a proprietary knowledge base. High
accuracy, particularly at 100% observed, mostly shows that a model has learned that generator.
It is not evidence of clinical validity. The reference urgency per condition is the author's
draft. Every report says so.

## Change log

- 0.1 (Phase 2): initial protocol.
- 0.2 (Phase 3): interactive evaluation (§3a) added before the official run.
- 0.3 (Phase 4): retrieval evaluation (§3b) added before the official run; Semigran citation
  verified, comparison figures and the no-vignette-text rule added to §6.
- 0.4 (Phase 5): LLM explanations, faithfulness and ablation (§3c) added before the test run,
  with a disclosure of the development done on validation patients.
- 0.5 (Phase 5 results): post-hoc correction of the faithfulness premises (§3c), disclosed;
  the pre-registered result stays primary.
- 0.6 (Phase 6): facility finder audit (§3d) added before the first extract.
