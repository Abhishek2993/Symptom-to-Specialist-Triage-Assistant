# Interactive evaluation: phase2

Simulated patients from the DDXPlus test split go through the whole flow: red-flag screening, then an adaptive questionnaire answered truthfully from their record, then the Phase 2 models and urgency policy after every question. Protocol: `docs/EVALUATION.md` §3a. 95% bootstrap CIs in brackets.

- Patients: **3,000** adults sampled at random from 109,938 test adults. Reference urgency: 596 EMERGENCY, 608 URGENT, 1,796 ROUTINE.
- Budget: 12 questions after the chief complaint (age, sex and the complaint are known at step 0).

## 1. Headline: after 12 questions, with red flags

| Policy | Model | Top-1 | Top-3 | Under-triage | Emergency sensitivity | Over-triage |
|---|---|---|---|---|---|---|
| Information gain | Naive Bayes | 98.9% [98.5, 99.2] | 99.6% [99.3, 99.8] | **0.0% [0.0, 0.0]** | 100.0% [100.0, 100.0] | 42.0% [40.3, 43.7] |
| Information gain | LightGBM | 99.0% [98.6, 99.3] | 99.7% [99.5, 99.9] | **0.0% [0.0, 0.0]** | 100.0% [100.0, 100.0] | 41.9% [40.2, 43.6] |
| Fixed order | Naive Bayes | 94.7% [93.9, 95.5] | 98.9% [98.5, 99.2] | **0.2% [0.1, 0.4]** | 99.8% [99.5, 100.0] | 42.5% [40.8, 44.2] |
| Fixed order | LightGBM | 94.2% [93.4, 95.0] | 99.3% [99.0, 99.6] | **0.3% [0.2, 0.5]** | 99.8% [99.5, 100.0] | 43.0% [41.3, 44.7] |
| Random | Naive Bayes | 54.2% [52.4, 56.1] | 75.3% [73.7, 76.8] | **1.1% [0.8, 1.5]** | 99.3% [98.7, 99.8] | 49.8% [48.1, 51.6] |
| Random | LightGBM | 54.2% [52.4, 56.1] | 75.8% [74.3, 77.4] | **0.8% [0.5, 1.2]** | 99.3% [98.7, 99.8] | 51.3% [49.5, 53.0] |

![Accuracy vs questions](accuracy_vs_questions.png)

## 2. Accuracy by number of questions (LightGBM)

| Policy | Top-1 @ 0 | Top-1 @ 4 | Top-1 @ 8 | Top-1 @ 12 |
|---|---|---|---|---|
| Information gain | 36.1% [34.5, 38.0] | 93.2% [92.3, 94.1] | 98.0% [97.5, 98.5] | 99.0% [98.6, 99.3] |
| Fixed order | 36.1% [34.5, 38.0] | 89.3% [88.1, 90.4] | 92.9% [92.0, 93.8] | 94.2% [93.4, 95.0] |
| Random | 36.1% [34.5, 38.0] | 43.0% [41.2, 44.8] | 48.7% [46.9, 50.6] | 54.2% [52.4, 56.1] |

## 3. What the red-flag layer adds (Information gain, LightGBM, 12 questions)

| Arm | Under-triage | Dangerous under-triage | Emergency sensitivity | Over-triage |
|---|---|---|---|---|
| Red flags only | 6.9% [6.0, 7.9] | 0.7% [0.4, 1.0] | 84.9% [82.0, 87.6] | 41.6% [39.9, 43.3] |
| Model only | 0.3% [0.1, 0.5] | 0.0% [0.0, 0.1] | 99.5% [98.8, 100.0] | 0.9% [0.6, 1.3] |
| Model + red flags | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 41.9% [40.2, 43.6] |

![Triage vs questions](triage_vs_questions.png)

Model + red flags, urgency confusion matrix:

| reference \ predicted | ROUTINE | URGENT | EMERGENCY |
|---|---:|---:|---:|
| ROUTINE | 776 | 687 | 333 |
| URGENT | 0 | 371 | 237 |
| EMERGENCY | 0 | 0 | 596 |

Red flags derived from DDXPlus records: 23 of 31 findings have a DDXPlus equivalent (`knowledge/ddxplus_redflag_map.yaml`). Share of patients flagged: 35.5% EMERGENCY, 33.8% URGENT. Screening effort: 3.2 steps on average (max 10).

| Rule | Patients fired |
|---|---:|
| RF-RESP-004 | 1,190 |
| RF-CARD-003 | 821 |
| RF-CARD-001 | 673 |
| RF-PAIN-001 | 401 |
| RF-RESP-003 | 290 |
| RF-VASC-001 | 165 |
| RF-RESP-002 | 128 |
| RF-ALLERGY-002 | 126 |
| RF-GI-001 | 123 |
| RF-NEURO-006 | 102 |
| RF-BLEED-002 | 72 |
| RF-NEURO-001 | 60 |
| RF-NEURO-004 | 40 |
| RF-ABD-001 | 38 |
| RF-NEURO-002 | 31 |
| RF-NEURO-003 | 23 |
| RF-NEURO-005 | 4 |

## 4. Emergency sensitivity by condition (model + red flags)

| Condition (reference EMERGENCY) | Patients | Flagged EMERGENCY |
|---|---:|---:|
| Acute pulmonary edema | 71 | 100.0% |
| Anaphylaxis | 84 | 100.0% |
| Boerhaave | 54 | 100.0% |
| Ebola | 5 | 100.0% |
| Epiglottitis | 40 | 100.0% |
| Guillain-Barré syndrome | 55 | 100.0% |
| Myocarditis | 30 | 100.0% |
| Possible NSTEMI / STEMI | 73 | 100.0% |
| Pulmonary embolism | 67 | 100.0% |
| Spontaneous pneumothorax | 28 | 100.0% |
| Unstable angina | 89 | 100.0% |

## 5. Example question sequences (information gain)

- **Panic attack**, complaint: *Do you feel like you are (or were) choking or suffocating?*
  1. Do you have pain somewhere, related to your reason for consulting?
  2. Characterize your pain:
  3. How precisely is the pain located?
  4. Do you feel pain somewhere?
  5. Have you recently had a viral infection?
  6. Do you have symptoms that are increased with physical exertion but alleviated with rest?
  7. How fast did the pain appear?
  8. Do you have pain that is increased when you breathe in deeply?
  9. Do you have swelling in one or more areas of your body?
  10. Do you smoke cigarettes?
  11. Do you feel anxious?
  12. Are your symptoms worse when lying down and alleviated while sitting up?
- **Pneumonia**, complaint: *Have you been coughing up blood?*
  1. Do you have pain somewhere, related to your reason for consulting?
  2. Do you feel pain somewhere?
  3. Does the pain radiate to another location?
  4. Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for?
  5. Where is the affected region located?
  6. Do you take corticosteroids?
  7. How intense is the pain?
  8. Have you ever had pneumonia?
  9. Do your lesions peel off?
  10. Have you had significantly increased sweating?
  11. Are you currently being treated or have you recently been treated with an oral antibiotic for an ear infection?
  12. How precisely is the pain located?
- **Acute laryngitis**, complaint: *Do you have a fever (either felt or measured with a thermometer)?*
  1. Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for?
  2. Do you have a sore throat?
  3. Have you been in contact with a person with similar symptoms in the past 2 weeks?
  4. Have you noticed that the tone of your voice has become deeper, softer or hoarse?
  5. Have you noticed a high pitched sound when breathing in?
  6. Have you noticed that you produce more saliva than usual?
  7. Do you have difficulty swallowing, or have a feeling of discomfort/blockage when swallowing?
  8. Are you experiencing shortness of breath or difficulty breathing in a significant way?
  9. Do you have diabetes?
  10. Do you regularly take stimulant drugs?
  11. Are your vaccinations up to date?
  12. Do you drink alcohol excessively or do you have an addiction to alcohol?

## 6. Stopping

| Policy | Mean questions | Stop reasons |
|---|---:|---|
| Information gain | 12.0 | budget: 3,000 |
| Fixed order | 12.0 | budget: 3,000 |
| Random | 12.0 | budget: 3,000 |

## 7. How to read these numbers

- Simulated patients answer every question truthfully and consistently with a synthetic generator. Real people answer vaguely, inconsistently and sometimes wrongly. These numbers are an upper bound on questionnaire performance, not an estimate of it.
- Red flags with no DDXPlus equivalent are answered "no" for every simulated patient, so rules depending only on them never fire here.
- The reference urgency per condition is the author's draft, pending clinician review.

## Provenance

```json
{
  "training": {
    "git": {
      "commit": "b4b2e44c0b4de14544c68e1563701dbf4c59d12c",
      "dirty": true
    },
    "config_sha256": "3fdec230712155ce8600898c154146261d93d93916abbe1001958b8ebc55ec48",
    "data_lock_sha256": "8bf70d01760a68318a78c5d7570bbbcd0bba92ab64c143368c2d73ebfb20c989",
    "synthetic_data": false,
    "python": "3.13.18",
    "packages": {
      "numpy": "2.5.5",
      "lightgbm": "4.7.0",
      "pydantic": "2.14.4",
      "matplotlib": "3.11.2"
    }
  },
  "evaluation": {
    "git": {
      "commit": "b4b2e44c0b4de14544c68e1563701dbf4c59d12c",
      "dirty": false
    },
    "config_sha256": "3fdec230712155ce8600898c154146261d93d93916abbe1001958b8ebc55ec48",
    "data_lock_sha256": "8bf70d01760a68318a78c5d7570bbbcd0bba92ab64c143368c2d73ebfb20c989",
    "synthetic_data": false,
    "python": "3.13.18",
    "packages": {
      "numpy": "2.5.5",
      "lightgbm": "4.7.0",
      "pydantic": "2.14.4",
      "matplotlib": "3.11.2"
    }
  }
}
```
