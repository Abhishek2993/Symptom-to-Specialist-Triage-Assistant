# Intended use

**Version 0.1 (draft, Phase 0).** Updated at the end of every phase.

## Status of this software

This is a personal research prototype built to study triage-support design and evaluation.
It is **not placed on the market, not CE-marked, and not a medical device**. The statement
below describes the intended purpose the design is built around, so that design choices can
be traced to it, as they would be for a regulated product.

## Intended purpose

To help an adult who has a new health complaint decide **how urgently** to seek care and
**which type of doctor** to see, and to give them a structured summary to show that doctor.

It does **not** diagnose, rule out disease, recommend treatment or medication, or replace
an assessment by a health professional.

## Intended users and environment

- Adults (18+) describing their own symptoms, on a phone or computer, in English.
- Not for use by or about children, during pregnancy, or for a third party who cannot answer
  for themselves.
- Not for use while an emergency is unfolding: the first screen directs users to call 112 / 108.

## Inputs and outputs

| Input | Output |
|---|---|
| Age, sex, main complaint, answers to ≤ ~12 questions, optional approximate location | Urgency level; specialist type; 2–4 possible explanations with citations, or "insufficient information"; a doctor summary; nearby facilities |

## Scope limits (communicated to the user)

- Only the 49 conditions in the DDXPlus dataset are modelled. Complaints outside them get an
  explicit "outside what this tool can assess" answer with advice to see a general physician
  and the emergency numbers. They never get a ROUTINE default.
- Explanations are possibilities, never a diagnosis; the UI says so on every result page.
- Nearby facilities are a convenience, taken from open map data. The app does not confirm
  that a facility is open, has the department, or has an emergency department. Unless the data
  says so explicitly, it says it does not know. The emergency numbers always come first.

## Regulatory reflection (EU MDR 2017/745)

Software that provides information used to take decisions with diagnostic or therapeutic
purposes is a medical device, and under **Annex VIII Rule 11** is classified:

- **Class IIa** by default;
- **Class IIb** if the decisions "may cause a serious deterioration of a person's state of
  health or a surgical intervention";
- **Class III** if they may cause death or an irreversible deterioration.

A symptom-triage tool is commonly described as Class IIa. For this system that is
**debatable**: an under-triaged myocardial infarction or pulmonary embolism (both within the
DDXPlus scope) could cause serious deterioration, which points towards **IIb**
(see MDCG 2019-11 for the guidance on qualification and classification). A product of this
kind would also be a high-risk AI system under the EU AI Act (Art. 6(1)), since it would need
a notified-body conformity assessment.

Design choices that respond to this:

| Concern | Design response |
|---|---|
| Under-triage of life-threatening conditions | Deterministic red-flag rules before any model; urgency can only be escalated; under-triage is the headline metric |
| Unpredictable model behaviour | LLM excluded from urgency lowering and specialist choice; pinned model versions; temperature 0 |
| Over-reliance by users | Non-dismissable "not a diagnosis" messaging; emergency numbers on every screen |
| Health-data protection (GDPR Art. 9) | Stateless backend, no persistence, local-LLM mode, explicit disclosure in cloud mode |
| Traceability | Versioned rule and knowledge files with source citations; ADRs; reproducible evaluation |
