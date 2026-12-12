# Symptom-to-Specialist Triage Assistant

> **Research prototype. Not a medical device. Not a diagnosis.**
> In an emergency in India call **112** (or **108** for an ambulance).

A web app that takes a main complaint and a short adaptive questionnaire and returns:

1. an **urgency level**: EMERGENCY / URGENT (within 24 h) / ROUTINE;
2. the **specialist type** to see;
3. **possible explanations** (2–4 conditions) grounded in cited open-licence sources;
4. a **one-page summary** for the doctor;
5. **nearby facilities** of that type that are open now (nearest 24/7 emergency department first
   for EMERGENCY).

The goal is to shorten the path to the right doctor. The system does not diagnose or treat.

> **Note on history:** Phases 0–3 were rebuilt after the original workspace was lost before
> it was pushed. Their commits are marked *reconstructed*; all results were re-run and match the
> originals exactly. See
> [docs/RECONSTRUCTION.md](docs/RECONSTRUCTION.md).

## Design principles

- **Red flags are deterministic rules, evaluated before any model.** If a rule fires, the
  answer is EMERGENCY and no LLM is involved ([ADR 0001](docs/adr/0001-rule-based-red-flags-before-any-model.md)).
  Rules are monotone and the loader *proves* that question gating cannot hide one
  ([ADR 0004](docs/adr/0004-monotone-rules-and-provably-safe-gating.md)).
- **Urgency can only be escalated, never lowered,** by later layers. The specialist comes from
  a reviewed lookup table, not from an LLM ([ADR 0003](docs/adr/0003-deterministic-specialist-and-monotone-urgency.md)).
- **No persistence of health data.** The backend is stateless: no database, no answer logging.
  A fully local mode uses Ollama ([ADR 0002](docs/adr/0002-stateless-backend-no-persistence.md)).
- **Evaluated from day one.** The headline safety metric is the **under-triage rate**,
  measured against an explicit, reviewable reference urgency per condition. Urgency is
  risk-weighted over the whole differential, not taken from the top diagnosis
  ([ADR 0005](docs/adr/0005-reference-standard-and-risk-weighted-urgency.md)).

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | Setup, data pipeline, condition map, safety-doc drafts | ✅ done ([notes](docs/progress/PHASE_0.md)) |
| 1 | Red-flag rules engine + tests | ✅ done ([notes](docs/progress/PHASE_1.md), [rules](rules/README.md)) |
| 2 | DDXPlus baseline model + evaluation harness | ✅ done ([notes](docs/progress/PHASE_2.md), [report](eval/reports/phase2/report.md)) |
| 3 | Adaptive questionnaire + interactive evaluation | ✅ done ([notes](docs/progress/PHASE_3.md), [report](eval/reports/phase3/report.md)) |
| 4 | Open-licence RAG corpus + retrieval evaluation | ✅ done ([notes](docs/progress/PHASE_4.md), [report](eval/reports/phase4/report.md)) |
| 5 | LLM explanations + hybrid + faithfulness evaluation | ✅ done ([notes](docs/progress/PHASE_5.md), [report](eval/reports/phase5/report.md)) |
| 6 | Facility finder (OpenStreetMap, offline extracts) | ✅ done ([notes](docs/progress/PHASE_6.md), [report](eval/reports/phase6/report.md)) |
| 7 | Web UI | next |
| 8 | Full evaluation, vignette comparison, final docs | planned |

The full plan, the scope decisions behind it, and its known weaknesses: [docs/PLAN.md](docs/PLAN.md).

## Scope (MVP)

- The 49 pathologies of **DDXPlus**, adults (18+), not pregnant, English only.
- Everything outside that scope is detected and answered with an explicit
  "outside what this tool can assess" result, never a ROUTINE default.
- See [docs/INTENDED_USE.md](docs/INTENDED_USE.md).

## Quick start

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install into .venv
make check        # lint + mypy --strict + tests
```

Download the dataset (DDXPlus English, CC-BY 4.0, ~1.3 M synthetic patients):

```bash
make data-lock    # first time only: download, verify figshare MD5s, write the lock file
make data         # every later time: download and verify against the committed lock
make data-report  # integrity check + statistics -> eval/reports/data/ddxplus_stats.md
uv run pytest -m real_data   # checks the condition map against the real release
```

Train and evaluate the baselines (naive Bayes, LightGBM):

```bash
make train        # configs/phase2.yaml -> data/models/phase2/
make eval         # -> eval/reports/phase2/report.md (+ metrics.json, figures)
make eval-interactive  # simulated patients + adaptive questionnaire -> eval/reports/phase3/
make smoke        # pipeline check on SYNTHETIC data; its report is stamped "NOT results"
```

Build the open-licence corpus and evaluate retrieval (needs MedlinePlus, Europe PMC and, the first
time, Hugging Face for the embedding model):

```bash
make corpus          # download, verify every licence against the article itself, chunk; check the lock
make eval-retrieval  # -> eval/reports/phase4/report.md
```

LLM explanations and the classical / LLM / hybrid ablation need a local Ollama server with the
pinned model ([setup](docs/progress/PHASE_5.md#reproducing)); nothing is sent off the machine:

```bash
make eval-llm        # -> eval/reports/phase5/report.md (about 3 hours on a 4-core CPU)
```

Facility search: build offline extracts from Overture Maps open data and audit what they
support (the live default, OpenStreetMap via Overpass, needs no setup):

```bash
make facilities       # ~220 MB of Overture row groups for 13 regions -> data/facilities/
make eval-facilities  # -> eval/reports/phase6/report.md
```

## Results (DDXPlus, simulated patients)

Protocol fixed in advance: [docs/EVALUATION.md](docs/EVALUATION.md). 3,000 random test adults
answer the red-flag screening and an adaptive questionnaire from their records (95% bootstrap CIs).

| After 12 questions | Top-1 accuracy | Under-triage | Emergency sensitivity | Over-triage |
|---|---|---|---|---|
| Information gain, model + red flags | 99.0% [98.6, 99.3] | 0.0% | 100% (596/596) | **41.9%** [40.2, 43.6] |
| Information gain, model only | 99.0% | 0.3% [0.1, 0.5] | 99.5% | 0.9% [0.6, 1.3] |
| Fixed-order questionnaire, model + red flags | 94.2% | 0.3% | 99.8% | 43.0% |
| Random questions, model + red flags | 54.2% | 0.8% | 99.3% | 51.3% |

Information gain reaches 93.2% top-1 after only **4** questions (fixed order 89.3%, random 43.0%).

**Read these with the caveats** ([Phase 3 notes](docs/progress/PHASE_3.md)):

1. DDXPlus is synthetic and simulated patients answer perfectly: these are upper bounds.
2. The red-flag rules, as drafted, push over-triage from 0.9% to 41.9% here. They have **not**
   been narrowed after seeing test results; that is a clinical decision, to be assessed on the
   validation split.
3. Under-triage is measured against the author's draft reference urgency. Against DDXPlus's own
   severity labels it is about 29%, because the two references disagree on 17 of 49 conditions.
   Clinician review of the reference standard is the most important open item.

### Retrieval (Phase 4)

The corpus has 2,249 passages from MedlinePlus (public domain) and 43 PMC reviews whose CC BY /
public-domain licence was checked against each article's own XML. StatPearls is excluded
because its licence forbids derivatives. On 3,000 test patients, hybrid BM25 + dense search
puts a passage about the true condition in the top 3 for 55.3% [53.5, 57.1].

The grounding gate lets the true condition be explained for **80.5%** of patients. It also lets a
plausible *wrong* condition through 48% of the time. So it checks that sources match the
symptoms; the ranking of candidates still comes from the classifier. 7 of 49 conditions are
never supported, because of corpus gaps (no source, or sources that don't fit the symptoms); for
these the app says "insufficient information - see a general physician".
[Phase 4 notes](docs/progress/PHASE_4.md).

### LLM explanations and ablation (Phase 5)

300 test patients; local Qwen3-4B (4-bit, CPU) via Ollama. The LLM only explains; the classifier,
rules and condition map decide.

| Arm | Top-1 | Under-triage | Emergency sensitivity | Over-triage |
|---|---|---|---|---|
| Hybrid (classical + red flags + LLM) | 98.7% | 0.0% | 100% | 46.0% |
| LLM only | 15.0% [11.3, 19.0] | 9.7% [6.3, 13.0] | 67.2% | 45.7% |
| LLM only + red flags | 15.0% | 2.7% | 93.8% | 61.0% |

- On its own, the small LLM is a poor triage system. In the hybrid it changed nothing: it
  proposed no warning sign, so it never escalated.
- **Faithfulness:** 61.4% of the sentences it wrote are entailed by the passage they cite
  (pre-registered checker). It is 70.6% with a checker defect fixed after the run, which is
  disclosed and labelled post hoc. Unsupported sentences are removed. A candidate left with
  none gets "insufficient information".
- 53.5% of true conditions get a cited explanation.
- A blind human annotation of 100 sentences is pending.
[Phase 5 notes](docs/progress/PHASE_5.md).

### Facility finder (Phase 6)

The app's own finder was run at 500 points in each of 8 Indian cities, 4 rural districts and
Berlin, on Overture Maps open data. OpenStreetMap, the live default, could not be reached
from the build environment.

| | Indian cities | Rural districts | Berlin |
|---|---|---|---|
| Facilities with opening hours | 0% | 0% | 0% |
| Confirmed emergency department within 10 km | 0-99% | 0% | 93% |
| Any hospital within 10 km | 100% | 87-100% | 100% |
| Matching specialist shown first (ROUTINE) | 90-100% | 5-32% | 97% |

Open data rarely says whether a hospital has an emergency department, and never gives its
opening hours here. So at EMERGENCY the app shows the emergency numbers first, lists only
*confirmed* emergency departments as such, and labels the rest "emergency department not
confirmed". Hours are shown as "not listed" rather than guessed. Providers only ever see a
~1 km grid point, never the exact position or what the user needs.
[Phase 6 notes](docs/progress/PHASE_6.md).

## Repository layout

```
knowledge/        versioned, reviewable knowledge (condition map, locale phone numbers)
configs/          pipeline configs (seeds, sizes, safety targets)
rules/            versioned red-flag rules, questions and trip-wire, with sources (draft)
manifests/        dataset lock files (checksums), committed
src/triage/       the Python package (domain, data, knowledge, ... one module per layer)
tests/            unit tests; synthetic fixtures only
eval/             evaluation harness and generated reports
docs/             intended use, risk analysis, data flow, ADRs, progress notes
```

## Data and licences

- DDXPlus: CC-BY 4.0, synthetic patients ([data card](docs/data/DDXPLUS_DATA_CARD.md)).
- RAG corpus sources and their licences: [CORPUS_SOURCES.md](CORPUS_SOURCES.md).
- Code: MIT ([LICENSE](LICENSE)).

## Limitations (summary; full list in docs/PLAN.md)

DDXPlus patients are synthetic, so DDXPlus accuracy measures agreement with the generator,
not clinical validity. The external check is a small set of published clinical vignettes.
The specialist map and red-flag rules have not yet been reviewed by a clinician, and 11 of
the 20 rule sources still need to be checked against the original guidance.
Facility listings come from open map data, which in India rarely has opening hours or
emergency-department tags and is thin outside cities; the live OpenStreetMap provider has only
been tested against synthetic responses.
