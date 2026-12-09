# Phase 2: baseline models and evaluation harness (done)

> **Update (Phase 3, 2026-11-17):** the real results now exist:
> [`eval/reports/phase2/report.md`](../../eval/reports/phase2/report.md). Top-1 accuracy is 99.7%
> fully observed, 85.5% at 25% of questions and 63.4% at 10%, as predicted below. LightGBM did
> not beat naive Bayes. The text below is the original Phase 2 note.

## Status in one paragraph

The training and evaluation pipeline is complete and tested end to end, but **no results on
DDXPlus exist yet**. The dataset host (figshare) is blocked from the build environment, so the
pipeline was verified on a *synthetic* dataset in DDXPlus format. That shows the code works; it
says nothing about performance. The real numbers come from running three commands on a machine
with the data (below). Nothing in this repository reports a DDXPlus result until then.

## What was built

| Module | What it does |
|---|---|
| `features/encoding.py` | Tri-state feature space (yes / no / not asked = NaN) from the evidence definitions. Masking respects DDXPlus question structure: children are only askable after a positive parent; a "no" parent implies default children. |
| `models/naive_bayes.py` | Categorical NB. Handles "not asked" exactly by marginalisation; is the generative model Phase 3 needs for information gain. |
| `models/gbm.py` | LightGBM multiclass, trained on complete + masked copies so that NaN means "not asked". |
| `models/calibration.py` | Temperature scaling, fitted on validation (golden-section search on NLL). |
| `urgency/policy.py` | Risk-weighted urgency over the differential; thresholds tuned on validation to sensitivity targets; DDXPlus-severity reference for sensitivity analysis. |
| `specialist.py` | Deterministic: emergency → emergency medicine; unsure → general physician; else the leading condition's specialist. |
| `evaluation/metrics.py` | Top-k, NLL, ECE, reliability curve, urgency confusion, under/over-triage, emergency sensitivity, bootstrap CIs. |
| `pipeline/train.py`, `evaluation/run.py`, `evaluation/report.py` | `make train` / `make eval` → `eval/reports/phase2/report.md`, `metrics.json`, 3 figures, full provenance (git commit, config hash, data-lock hash, package versions). |
| `data/synthetic.py` | Synthetic DDXPlus-format generator for tests and `make smoke`; every output is marked, and reports from it carry a "NOT results" banner. |
| `knowledge/conditions.yaml` v0.2 | Adds `reference_urgency` per condition (11 EMERGENCY, 13 URGENT, 25 ROUTINE) with reasons. Draft, needs clinician review. |

Docs: [EVALUATION.md](../EVALUATION.md) (protocol, written before any real result),
[ADR 0005](../adr/0005-reference-standard-and-risk-weighted-urgency.md).

## Verification

- 344 tests pass (48 new for Phase 2), 96% line + branch coverage, `mypy --strict` clean.
- **Naive Bayes** is checked against a hand calculation; an all-unknown row returns the prior.
- **Temperature scaling** recovers a known over-confidence factor (T = 2 within 8%).
- **Threshold tuning:** a property test over 200 random datasets shows the tuned thresholds
  always meet both sensitivity targets on the data they were tuned on.
- **End-to-end test:** synthetic data → train → evaluate → report, with a check that the
  synthetic banner is present. Evaluation refuses to run if the feature layout differs from
  the one the models were trained on.
- **Rendered figures were inspected.** The first versions had colliding labels and were fixed
  (small multiples; τ moved into the legend). Colours pass the palette validator (colour-blind
  separation ΔE 24.7).

## To produce the real results (your machine)

```bash
make data-lock     # once: download DDXPlus, write the lock file
make data-report   # integrity check + dataset statistics
uv run pytest -m real_data
make train         # ~1 min parsing + LightGBM training (likely 10-30 min on a laptop)
make eval          # writes eval/reports/phase2/
git add manifests/ eval/reports/ && git commit -m "Phase 2 results on DDXPlus"
```

Memory: the defaults use 250k training patients × 3 copies ≈ 1.2 GB of features. Lower
`train.max_patients` in `configs/phase2.yaml` on a small machine, and commit the config change
with the results.

Measured in the build environment on synthetic data: parsing 100k patients takes 3.9 s;
encoding and masking take under 0.5 s. LightGBM time on the real 49-class problem could not be
measured here.

## What to expect, stated before seeing results

- At 100% observed, both models will likely be near-ceiling (published DDXPlus baselines are
  very high). That says little.
- Accuracy should fall steeply as fewer questions are answered. That curve, and its interactive
  version in Phase 3, is the meaningful one.
- At a 99% emergency-sensitivity target, over-triage will be substantial. That is the intended
  trade-off.

## Not done, and why

- **Real results:** data access, as described above.
- **Red-flag layer on DDXPlus:** needs `release_evidences.json` to map DDXPlus questions to
  red-flag findings; first task of Phase 3.
- **Semigran vignettes:** the protocol is written (EVALUATION.md §6). Encoding also needs the real
  evidence vocabulary.
- **Out-of-scope detection:** DDXPlus has no out-of-scope patients to evaluate it on; it is planned
  with the questionnaire (Phase 3) and evaluated on vignettes.

## Next: Phase 3, adaptive questionnaire

Information-gain question selection on the naive Bayes model; simulated patients answering
from DDXPlus test records; accuracy and under-triage vs. number of questions, compared with
random and fixed-order baselines; red-flag mapping and re-evaluation after each answer.
