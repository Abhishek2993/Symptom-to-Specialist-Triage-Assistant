# ADR 0005: Explicit reference urgency per condition; risk-weighted urgency over the differential

- Status: accepted (Phase 2)

## Context

The headline metric is under-triage, which needs a "true" urgency per patient. DDXPlus has none.
It has a per-pathology `severity`, which measures how serious a disease is: pancreatic cancer
and myocardial infarction can both be "severe", yet only one belongs in the emergency department
tonight.

A system that takes urgency from its top-1 diagnosis also fails in a predictable way: a patient
with a 70% chance of bronchitis and a 15% chance of pulmonary embolism would be sent home with
"book an appointment".

## Decision

1. Each condition in `knowledge/conditions.yaml` gets a `reference_urgency` (EMERGENCY /
   URGENT / ROUTINE), with a written reason where it is not obvious. This is the primary
   reference standard. DDXPlus severity, mapped 1-2 / 3 / 4-5, is a second one for sensitivity
   analysis, and the agreement between the two is reported.
2. Predicted urgency is **risk-weighted**: EMERGENCY if P(any EMERGENCY-level condition) ≥ τ_E,
   URGENT if P(any URGENT-or-worse condition) ≥ τ_U.
3. The thresholds are tuned on validation data to meet stated sensitivity targets, and the cost
   (over-triage) is reported. The operating point is a safety decision written in the config,
   not a by-product of training.
4. Probabilities are calibrated (temperature scaling) before thresholding, because a threshold
   on uncalibrated probabilities means nothing.

## Consequences

- The reference standard is author-defined and therefore a source of bias. It is versioned,
  justified per condition, flagged for clinician review, and checked against an independent
  label (DDXPlus severity).
- Over-triage will be substantial at a 99% emergency-sensitivity target. That is the intended
  trade-off and it is reported, not hidden.
- Condition-level references cannot see severe presentations of mild conditions; the red-flag
  layer and the vignette evaluation cover that gap.
