# ADR 0006: Adaptive questionnaire by expected information gain over naive Bayes

- Status: accepted (Phase 3)

## Context

The questionnaire must reach a useful differential in about 10-12 questions. DDXPlus has 223
questions with a parent-child structure (e.g. pain location is asked only after "do you have
pain?") and three answer types: yes/no, one of several values, several of many values (165 body
locations). Published DDXPlus systems use reinforcement learning, which is costly to train,
hard to inspect, and hard to justify in a safety argument.

## Decision

1. **Greedy expected information gain (EIG)** about the condition, under the naive Bayes model
   from Phase 2. EIG is exact for yes/no and single-choice questions. For multi-choice questions
   it is estimated by Monte Carlo (32 samples), because enumerating 2^165 answers is impossible.
2. **Selection and prediction are separated.** NB chooses the questions, being a generative
   model of answers. The calibrated LightGBM model (or NB) gives the differential used for
   urgency.
3. **State is the encoded feature row** (NaN = not asked), the same representation the models
   and the red-flag map use, so the API can stay stateless (ADR 0002).
4. **Red flags are re-derived after every answer** via `knowledge/ddxplus_redflag_map.yaml`,
   merged with the screening answers so that urgency can only increase
   (`triage.redflags.ddxplus_map.merge`).
5. **Out-of-scope gate at complaint level:** only the 93 DDXPlus chief complaints are accepted
   (`knowledge/chief_complaints.yaml`).
6. **Evaluated against two baselines** (fixed order, random) on identical simulated patients.

## Consequences

- Every question choice can be explained: "this question was expected to reduce uncertainty
  the most, given your answers".
- Greedy EIG undervalues gateway questions whose value lies in their follow-ups, and it
  optimises diagnostic information, not triage safety directly. A risk-weighted variant (EIG
  on the urgency variable) is a possible extension.
- Naive Bayes is a cheap, transparent selector, but its independence assumption makes its
  information estimates optimistic. The interactive evaluation measures whether that matters.
- The complaint-level gate does not catch out-of-scope presentations hidden inside a supported
  complaint (e.g. knee pain under "pain somewhere"). That needs a second check, to be evaluated
  on vignettes.
