# Project plan

Living document. Each phase ends with working code, tests and a note in `docs/progress/`.

## Scope decisions (taken at Phase 0)

| Decision | Choice | Why |
|---|---|---|
| Population | Adults 18+, not pregnant | Paediatric and obstetric triage follow different rules (e.g. NICE traffic-light system for fever in under-5s). Excluded explicitly rather than handled badly. |
| Conditions | The 49 DDXPlus pathologies | Bounded, labelled, open (CC-BY). Architecture keyed on a condition map so more can be added. |
| Language | English | Questionnaire text comes from DDXPlus `question_en`. |
| Locale | India by default (112 / 108), configurable (Germany: 112 / 116117) | Emergency numbers and crisis lines are locale data, not code. |
| Chief complaint | Searchable pick-list of DDXPlus initial complaints + optional free text matched to it and confirmed by the user | Keeps the safety path independent of free-text understanding. |
| LLM | Local via Ollama by default; cloud optional with a visible disclosure | Privacy (health data = GDPR Art. 9 special category). |
| Frontend | FastAPI backend + lightweight server-rendered web frontend (mobile-first) | A real web app with full control over disclaimer placement and mobile layout; final choice recorded as an ADR in Phase 7. |
| Specialist | Deterministic lookup (`knowledge/conditions.yaml`) | Reviewable; an LLM adds risk without benefit for a closed set. |
| Terminology | DDXPlus evidence vocabulary + static ICD-10 codes; ICD-11 / HPO deferred | ICD-11 API calls would send symptom text off-machine in local mode. |

## Known weaknesses in the original idea, and the response

1. **Free text before rules makes the red flags depend on an LLM.** → Fixed red-flag screening
   questions first; a conservative keyword trip-wire on free text that triggers a deterministic
   confirmation question; rules re-run after every answer.
2. **DDXPlus does not cover several common presentations** (no dermatology, stroke, appendicitis,
   UTI, mental health). → Out-of-scope detection is a first-class output and is evaluated.
3. **DDXPlus severity is per pathology, not per patient.** → "Severity accuracy" is not
   reported as triage accuracy. Urgency is a documented policy: risk-weighted over the whole
   differential, thresholds tuned to an under-triage target.
4. **DDXPlus is synthetic; accuracy will be near-ceiling.** → Reported, but the README says what
   it does and does not show. External check: Semigran et al. (BMJ 2015) vignettes, with CIs.
5. **Full-record training vs. partially-answered questionnaires.** → Tri-state encoding
   (yes / no / not asked) with random masking; headline accuracy is measured interactively
   with simulated patients, as a function of the number of questions.
6. **ESI is emergency-department triage, not self-triage.** → Rules cite NICE CKS red flags,
   BE-FAST, WHO danger signs, Resuscitation Council UK anaphylaxis criteria; ESI only narrowly.
7. **Third-party calls leak health data** (ICD-11 API; Overpass queries naming a specialty near
   precise coordinates). → ICD-11 deferred; Overpass queries are generic with coarsened
   location and specialty filtering done locally; disclosed in DATA_FLOW.md.
8. **"Openly accessible" ≠ "openly licensed".** → Each corpus source's licence is verified and
   recorded before ingestion; the processed corpus is never committed.
9. **EU MDR class.** → Rule 11 analysis in INTENDED_USE.md argues IIa vs IIb explicitly.
10. **Vignette contamination.** → Vignettes are encoded once, early, and frozen (hash) before
    any tuning.

## Phases

| # | Build | Exit criteria |
|---|---|---|
| 0 ✅ | Repo, CI, typed DDXPlus loader, verified downloader with lock file, stats report, condition map, first drafts of INTENDED_USE / RISK_ANALYSIS / DATA_FLOW | `make check` green; `make data` + `make data-report` reproduce the data report |
| 1 ✅ | Canonical symptom vocabulary; versioned red-flag YAML with citations; pure rules engine; screening checklist; keyword trip-wire; crisis-line action | Every rule has positive / negative / boundary cases; property test: adding findings never lowers urgency |
| 2 ✅ | Tri-state encoding + masking; naive Bayes and LightGBM; calibration; urgency policy; metrics with bootstrap CIs; Semigran vignettes encoded and frozen | `make eval` → report v0: top-1/3/5, ECE, urgency confusion, under/over-triage |
| 3 ✅ | Expected-information-gain question selection; DDXPlus question dependencies; stopping rule; simulated patients | Accuracy & under-triage vs. #questions, against random and fixed-order baselines |
| 4 ✅ | Licence verification → CORPUS_SOURCES.md; MedlinePlus Health Topics + licence-checked PMC reviews (StatPearls excluded: ND licence); condition-tagged chunks; in-memory index (no vector DB, ADR 0007); BM25 vs BGE-small vs hybrid; rank-based grounding-support rule | Hit@k / MRR and true- vs wrong-condition support on DDXPlus symptom queries, per condition (EVALUATION.md §3b) |
| 5 ✅ | LLM provider interface (Ollama default, OpenAI-compatible optional); cited explanations with citation and content guards and an NLI faithfulness check; escalate-only by one level via verified warning signs (the planned LLM *reranker* was dropped: Phase 4 showed retrieval cannot tell right from wrong candidates, ADR 0008); pinned model digests, temperature 0, cached outputs | Ablations (classical / LLM / hybrid; ± rules); faithfulness via NLI (EVALUATION.md §3c) + blind annotation sheet of 100 sentences (pending) |
| 6 ✅ | Provider interface: Overpass (default, multi-endpoint fallback), offline Overture extracts, optional Google Places; ~1 km coarse generic queries; opening_hours via opening-hours-py (open / closed / unknown, holiday caveat); specialty from tags or conservative name keywords (YAML); finder with time budget that never raises; emergency numbers first (ADR 0009) | Fixture tests for every provider and the ranking rules; property test that coarsening loses no facility; audit of open-data coverage in 8 Indian cities, 4 rural districts and Berlin (EVALUATION.md §3d) |
| 7 | Web UI; fixed disclaimer; cloud-mode banner; printable summary; no telemetry | Mobile check; privacy checklist |
| 8 | Vignette run on the frozen system; plots; final docs | One command regenerates every number in the README |

## Open items needing outside input

- Clinician review of `knowledge/conditions.yaml` and `rules/` (strongly recommended before
  any result is called "safe").
- Hardware for local LLM. Phase 5 used Qwen3-4B (4-bit) on a CPU so anyone can reproduce it;
  a larger model may write better explanations. The evaluation reruns unchanged with another
  model name in `configs/phase5.yaml`.
- Blind annotation of the 100 sentences in `eval/reports/phase5/annotation/` (by the author;
  better also by a clinician), to measure how far the automatic faithfulness check can be trusted.
- Corpus gaps (measured in Phase 4): 7 conditions are never supported: myocarditis and PSVT
  (no source), acute pulmonary edema, laryngospasm, bronchiectasis, Ebola, and Chagas (only a
  guideline on *chronic* cardiomyopathy, while DDXPlus patients have acute symptoms). More CC BY
  or public-domain sources (e.g. WHO, CDC) could close them; they are re-checked by `make corpus`.
- ~~Verify India crisis-line numbers~~ Done in Phase 1 (112, 108, Tele-MANAS 14416).
- Live check of the Overpass provider and of OpenStreetMap coverage in India (the build
  environment could not reach OpenStreetMap; Phase 6 measured Overture data instead).
- Check the 11 `unverified` rule sources in `rules/red_flags.v1.yaml` (nhs.uk / NICE were not
  reachable from the build environment).
- ~~Map DDXPlus evidences to red-flag findings~~ Done in Phase 3 (draft, needs review).
- **Decide on red-flag breadth:** as drafted, the rules raise over-triage from 0.9% to 41.9% on
  DDXPlus (Phase 3). Revise only on clinical grounds and assess on the validation split.
- Clinician review of `reference_urgency` in `knowledge/conditions.yaml` (the reference
  standard for under-triage).
