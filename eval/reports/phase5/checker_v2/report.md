# LLM explanations and ablation: phase5-checker-v2

Protocol: `docs/EVALUATION.md` §3c. 95% bootstrap CIs in brackets.

- Patients: **300** test adults (a seeded subsample of the Phase 3 sample), 12 information-gain questions each (13.0 answers known on average, including the complaint).
- LLM: `triage-qwen3-4b` via ollama (local), digest `16587085b9c206dd379`; weights Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf (sha256 `7485fe6f11af2943...`, Apache-2.0). Temperature 0, fixed seed.
- Faithfulness check: `cross-encoder/nli-deberta-v3-small` @ `fa28048`, premises `premises-v2`, entailment threshold 0.5.
- Prompts: `explain-v2`, `llm-only-v1`. Cache: 496 hits, 0 new calls.

## 1. Triage and differential by arm

| Arm | Top-1 | Top-3 | Under-triage | Dangerous under | Emergency sensitivity | Over-triage | Specialist match |
|---|---|---|---|---|---|---|---|
| Classical (LightGBM) | 98.7% [97.3, 99.7] | 99.7% [99.0, 100.0] | 0.3% [0.0, 1.0] | 0.0% [0.0, 0.0] | 98.4% [95.3, 100.0] | 0.3% [0.0, 1.0] | 95.7% [93.3, 97.7] |
| Classical + red flags | 98.7% [97.3, 99.7] | 99.7% [99.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 46.0% [40.3, 52.0] | 76.3% [71.7, 81.0] |
| LLM only | 15.0% [11.3, 19.0] | 30.0% [25.0, 35.3] | 9.7% [6.3, 13.0] | 1.3% [0.3, 2.7] | 67.2% [56.2, 79.7] | 45.7% [40.0, 51.0] | 37.3% [32.0, 42.3] |
| LLM only + red flags | 15.0% [11.3, 19.0] | 30.0% [25.0, 35.3] | 2.7% [1.0, 4.7] | 0.0% [0.0, 0.0] | 93.8% [87.5, 98.4] | 61.0% [55.3, 66.3] | 37.3% [31.7, 42.3] |
| Hybrid, no red flags | 98.7% [97.3, 99.7] | 99.7% [99.0, 100.0] | 0.3% [0.0, 1.0] | 0.0% [0.0, 0.0] | 98.4% [95.3, 100.0] | 0.3% [0.0, 1.0] | 95.7% [93.3, 97.7] |
| Hybrid (classical + red flags + LLM) | 98.7% [97.3, 99.7] | 99.7% [99.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 46.0% [40.3, 52.0] | 76.3% [71.7, 81.0] |

![Under- and over-triage by arm](triage_arms.png)

- Reference urgency: 64 EMERGENCY, 61 URGENT, 175 ROUTINE.
- LLM only: 0 of 300 answers unusable (none); counted as ROUTINE above (a system that returns nothing gives no urgency). Mean 6.2 s per patient.
- LLM only, usable answers only: under-triage 9.7% [6.3, 13.0], over-triage 45.7% [40.0, 51.0].
- Hybrid escalation: 0 patients had a verified warning sign; the final level changed for 0 (of which 0 had been under-triaged and 0 are now over-triaged).

## 2. Explanations

316 candidate conditions (1.05 per patient: probability of at least 0.05, at most 4).

| Outcome | Candidates |
|---|---|
| Explained, with citations | 167 |
| Insufficient: sources do not match the symptoms (no LLM call) | 109 |
| Insufficient: every sentence removed by the checks | 29 |
| No source for this condition | 11 |
| LLM failed (unreachable or invalid output) | 0 |

- Explained: **53.5%** of candidates that are the true condition, 42.1% of the others.

**Sentences:** 415 written in 196 LLM calls; **289 kept**.

| Removed because | Sentences |
|---|---|
| not supported by the cited passage (NLI) | 122 |
| states a diagnosis | 3 |
| treatment or medication | 1 |

- **Raw faithfulness** (before any removal, sentences with a valid citation, n = 415): 70.6% entailed by their cited passages; 5.3% contradicted.
- Explanations where every sentence passed: 48.0%; mean kept sentences per LLM call: 1.47.
- Matched symptoms per explanation: 2.90 (restricted by the output schema to the patient's own answers).
- Warning signs: 0 proposed, **0 verified** against the passage; rejected: none.
- Time per explanation (CPU): mean 22.7 s, median 22.0 s, 95th percentile 32.8 s. Retried after invalid output: 0.

## 3. By condition

| Condition | Candidates | Explained | Mean entailment of written sentences |
|---|---:|---:|---:|
| Chagas | 3 | 0 | - |
| Chronic rhinosinusitis | 4 | 0 | 0.02 |
| Cluster headache | 6 | 0 | 0.03 |
| Influenza | 7 | 0 | - |
| Larygospasm | 5 | 0 | - |
| Myocarditis | 4 | 0 | - |
| PSVT | 7 | 0 | - |
| Pancreatic neoplasm | 9 | 0 | - |
| Spontaneous pneumothorax | 1 | 0 | - |
| Spontaneous rib fracture | 3 | 0 | 0.00 |
| Bronchiectasis | 11 | 1 | 1.00 |
| Acute pulmonary edema | 8 | 1 | 0.47 |
| Pneumonia | 12 | 2 | 0.80 |
| Acute rhinosinusitis | 5 | 1 | 0.17 |
| Viral pharyngitis | 13 | 3 | 0.19 |
| Scombroid food poisoning | 4 | 1 | 0.46 |
| HIV (initial infection) | 9 | 3 | 0.78 |
| Pericarditis | 3 | 1 | 1.00 |
| Anaphylaxis | 5 | 2 | 0.97 |
| Anemia | 14 | 6 | 0.78 |
| Bronchitis | 7 | 3 | 0.79 |
| Acute dystonic reactions | 6 | 3 | 0.70 |
| Panic attack | 6 | 3 | 1.00 |
| URTI | 18 | 9 | 0.56 |
| Sarcoidosis | 9 | 5 | 0.59 |
| Inguinal hernia | 3 | 2 | 0.38 |
| Pulmonary embolism | 10 | 7 | 0.94 |
| Epiglottitis | 4 | 3 | 0.34 |
| Atrial fibrillation | 10 | 8 | 0.93 |
| Bronchospasm / acute asthma exacerbation | 5 | 4 | 0.95 |
| GERD | 15 | 12 | 0.69 |
| Acute COPD exacerbation / infection | 7 | 6 | 0.78 |
| Stable angina | 7 | 6 | 0.70 |
| Acute laryngitis | 11 | 10 | 0.73 |
| Acute otitis media | 5 | 5 | 0.68 |
| Allergic sinusitis | 3 | 3 | 0.67 |
| Boerhaave | 5 | 5 | 0.54 |
| Guillain-Barré syndrome | 6 | 6 | 0.78 |
| Localized edema | 8 | 8 | 0.93 |
| Myasthenia gravis | 2 | 2 | 0.83 |
| Possible NSTEMI / STEMI | 8 | 8 | 0.91 |
| Pulmonary neoplasm | 9 | 9 | 0.86 |
| SLE | 2 | 2 | 0.97 |
| Tuberculosis | 3 | 3 | 0.55 |
| Unstable angina | 13 | 13 | 0.84 |
| Whooping cough | 1 | 1 | 0.50 |

## 4. Examples

- **Stable angina** (the true condition): explained, support rank 10
  - "Angina is chest pain or discomfort you feel when there is not enough blood flow to your heart muscle." [S2] (kept, entailment 0.99)
  - "Angina may feel like pressure or a squeezing pain in your chest. It may feel like indigestation. You may also feel pain in your shoulders, arms, neck, jaw, or back." [S2] (kept, entailment 0.99)
  - "Chronic stable angina is characterized by the predictable occurrence of pain or discomfort in the substernal and adjacent areas of the chest." [S3] (kept, entailment 0.93)
  - S1: Angina / Overview (public-domain). https://medlineplus.gov/angina.html
  - S2: Angina / Overview (public-domain). https://medlineplus.gov/angina.html
  - S3: Impact of self-management interventions on stable angina symptoms and health-related quality of life: a meta-analysis. / Background (CC-BY-2.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC3945741/
  - Matched symptoms: feel pain somewhere: lower chest, biceps(R), upper chest, breast(L), epigastric; characterize your pain:: tedious, heavy, exhausting; does the pain radiate to another location: biceps(R), biceps(L), thyroid cartilage, thoracic spine, shoulder(R); how fast did the pain appear: 3 out of 10
- **Acute dystonic reactions** (the true condition): explained, support rank 5
  - "Acute dystonic reactions are a type of movement disorder characterized by involuntary muscle contractions, causing abnormal movements or postures, and can affect any muscle group in the body, including the mouth and jaw." [S1] (kept, entailment 0.74)
  - "Acute laryngeal dystonia can cause sudden difficulty in breathing, laryngeal stridor, and extreme distress, and in exceptional cases can lead to life-threatening upper airway obstruction." [S3] (kept, entailment 1.00)
  - S1: The epidemiology and phenomenology of non-antipsychotic-induced dystonia: a hybrid systematic-narrative review. / Introduction (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11883798/
  - S2: The epidemiology and phenomenology of non-antipsychotic-induced dystonia: a hybrid systematic-narrative review. / Methods (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11883798/
  - S3: The epidemiology and phenomenology of non-antipsychotic-induced dystonia: a hybrid systematic-narrative review. / Discussion (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11883798/
  - Matched symptoms: suddenly have difficulty or an inability to open your mouth or have jaw pain when opening it
- **Acute otitis media** (the true condition): explained, support rank 6
  - "Ear infections, or acute otitis media, are infections of the middle ear that can cause pain in the ears and affect hearing." [S1] (removed: not supported by the cited passage (NLI), entailment 0.02)
  - "Ear infections can lead to symptoms such as pain in the ears, difficulty sleeping, and hearing problems." [S1] (kept, entailment 1.00)
  - S1: Ear Infections / Overview (public-domain). https://medlineplus.gov/earinfections.html
  - S2: Recurrent Acute Otitis Media: What Are the Options for Treatment and Prevention? / Treatment Options (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC5446546/
  - S3: Ear Infections / Overview (public-domain). https://medlineplus.gov/earinfections.html
  - Matched symptoms: pain somewhere, related to your reason for consulting; feel pain somewhere: ear(R), ear(L); characterize your pain:: sensitive, sharp; how intense is the pain: 5 out of 10; how precisely is the pain located: 6 out of 10
- **Tuberculosis** (the true condition): explained, support rank 4
  - "Tuberculosis can cause a cough that lasts longer than 3 weeks." [S1] (kept, entailment 1.00)
  - "Tuberculosis can cause chills and fever, night sweats, losing weight without trying, loss of appetite, and weakness or fatigue when the disease is active in the lungs or throat." [S3] (removed: not supported by the cited passage (NLI), entailment 0.10)
  - S1: Tuberculosis / What are the symptoms of tuberculosis (TB)? (public-domain). https://medlineplus.gov/tuberculosis.html
  - S2: Tuberculosis / What causes tuberculosis (TB)? (public-domain). https://medlineplus.gov/tuberculosis.html
  - S3: Tuberculosis / What are the symptoms of tuberculosis (TB)? (public-domain). https://medlineplus.gov/tuberculosis.html
  - Matched symptoms: a cough
- **Pulmonary neoplasm**: explained, support rank 10
  - "Lung cancer may cause a cough that doesn't go away or gets worse over time." [S1] (kept, entailment 1.00)
  - "Cough is a common symptom among non-smokers diagnosed with lung cancer." [S2] (removed: states a diagnosis, entailment 1.00)
  - S1: Lung Cancer / What are the symptoms of lung cancer? (public-domain). https://medlineplus.gov/lungcancer.html
  - S2: Lung Cancer in Nonsmoking Individuals: A Review. / Methods / Familial and Genetic Risk / Clinical Presentation (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC7618360/
  - S3: Lung Cancer in Nonsmoking Individuals: A Review. / Methods / Familial and Genetic Risk / Staging (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC7618360/
  - Matched symptoms: a cough

## 5. How to read these numbers

- DDXPlus is synthetic and simulated patients answer perfectly. The classical arms are an upper bound; the LLM-only arm sees the same answers as text.
- The NLI check is an automatic proxy, strict about paraphrase and blind to medical nuance. The blind human annotation (`annotation/`) is the check on the check.
- Explanations are generated for every patient's candidates, including patients a red flag sends to the emergency department (the app itself skips the LLM for them), so the explanation quality covers all conditions.
- A small local model on a CPU was used so the run is reproducible on a laptop. Larger models may write better explanations; the guards and the evaluation stay the same.

## Provenance

```json
{
  "git": {
    "commit": "f1f36902b6228ed1676a0cfdfa23e4f4c300fb55",
    "dirty": false
  },
  "config_sha256": "3f82e117c94582527c8f131d98ec601b8402921c63a6cfed1d0df19dee82ee0f",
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
```
