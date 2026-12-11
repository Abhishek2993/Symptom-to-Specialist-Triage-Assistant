# LLM explanations and ablation: phase5

> [!NOTE]
> **Development run on 20 validate patients.** Used to develop prompts and guards; not a result.

Protocol: `docs/EVALUATION.md` §3c. 95% bootstrap CIs in brackets.

- Patients: **20** validate adults (a seeded subsample of the Phase 3 sample), 12 information-gain questions each (13.0 answers known on average, including the complaint).
- LLM: `triage-qwen3-4b` via ollama (local), digest `16587085b9c206dd379`; weights Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf (sha256 `7485fe6f11af2943...`, Apache-2.0). Temperature 0, fixed seed.
- Faithfulness check: `cross-encoder/nli-deberta-v3-small` @ `fa28048`, entailment threshold 0.5.
- Prompts: `explain-v2`, `llm-only-v1`. Cache: 31 hits, 0 new calls.

## 1. Triage and differential by arm

| Arm | Top-1 | Top-3 | Under-triage | Dangerous under | Emergency sensitivity | Over-triage | Specialist match |
|---|---|---|---|---|---|---|---|
| Classical (LightGBM) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] |
| Classical + red flags | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 45.0% [25.0, 65.0] | 70.0% [50.0, 90.0] |
| LLM only | 20.0% [5.0, 40.0] | 35.0% [15.0, 55.0] | 10.0% [0.0, 25.0] | 0.0% [0.0, 0.0] | 80.0% [40.0, 100.0] | 55.0% [35.0, 75.0] | 45.0% [25.0, 65.0] |
| LLM only + red flags | 20.0% [5.0, 40.0] | 35.0% [15.0, 55.0] | 5.0% [0.0, 15.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 60.0% [40.0, 80.0] | 45.0% [25.0, 65.0] |
| Hybrid, no red flags | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] |
| Hybrid (classical + red flags + LLM) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 45.0% [25.0, 65.0] | 70.0% [50.0, 90.0] |

![Under- and over-triage by arm](triage_arms.png)

- Reference urgency: 5 EMERGENCY, 6 URGENT, 9 ROUTINE.
- LLM only: 0 of 20 answers unusable (none); counted as ROUTINE above (a system that returns nothing gives no urgency). Mean 6.5 s per patient.
- LLM only, usable answers only: under-triage 10.0% [0.0, 25.0], over-triage 55.0% [35.0, 75.0].
- Hybrid escalation: 0 patients had a verified warning sign; the final level changed for 0 (of which 0 had been under-triaged and 0 are now over-triaged).

## 2. Explanations

20 candidate conditions (1.00 per patient: probability of at least 0.05, at most 4).

| Outcome | Candidates |
|---|---|
| Explained, with citations | 9 |
| Insufficient: sources do not match the symptoms (no LLM call) | 9 |
| Insufficient: every sentence removed by the checks | 2 |
| No source for this condition | 0 |
| LLM failed (unreachable or invalid output) | 0 |

- Explained: **45.0%** of candidates that are the true condition, - of the others.

**Sentences:** 25 written in 11 LLM calls; **19 kept**.

| Removed because | Sentences |
|---|---|
| not supported by the cited passage (NLI) | 6 |

- **Raw faithfulness** (before any removal, sentences with a valid citation, n = 25): 76.0% entailed by their cited passages; 4.0% contradicted.
- Explanations where every sentence passed: 54.5%; mean kept sentences per LLM call: 1.73.
- Matched symptoms per explanation: 3.64 (restricted by the output schema to the patient's own answers).
- Warning signs: 0 proposed, **0 verified** against the passage; rejected: none.
- Time per explanation (CPU): mean 26.5 s, median 22.3 s, 95th percentile 43.1 s. Retried after invalid output: 0.

## 3. By condition

| Condition | Candidates | Explained | Mean entailment of written sentences |
|---|---:|---:|---:|
| Acute dystonic reactions | 2 | 0 | 0.03 |
| Acute pulmonary edema | 1 | 0 | - |
| Bronchitis | 1 | 0 | - |
| Cluster headache | 1 | 0 | 0.00 |
| Pericarditis | 3 | 0 | - |
| Viral pharyngitis | 2 | 0 | - |
| Anemia | 3 | 2 | 0.32 |
| Acute laryngitis | 1 | 1 | 1.00 |
| Acute rhinosinusitis | 1 | 1 | 0.95 |
| Myasthenia gravis | 1 | 1 | 0.98 |
| Possible NSTEMI / STEMI | 2 | 2 | 0.83 |
| Pulmonary embolism | 1 | 1 | 0.99 |
| Unstable angina | 1 | 1 | 0.89 |

## 4. Examples

- **Possible NSTEMI / STEMI** (the true condition): explained, support rank 1
  - "Heart attack can cause chest discomfort, which is often in the center or left side of the chest and may feel like pressure, squeezing, fullness, or pain." [S1, S3] (kept, entailment 1.00)
  - "Heart attack can cause shortness of breath, which may occur before or during chest discomfort and can happen when resting or doing physical activity." [S1, S2, S3] (kept, entailment 1.00)
  - "Heart attack can cause discomfort in the upper body, including pain or discomfort in one or both arms, the back, shoulders, neck, jaw, or upper part of the stomach." [S1, S2, S3] (kept, entailment 1.00)
  - S1: Heart Attack / What are the symptoms of a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - S2: Heart Attack / What are the symptoms of a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - S3: Heart Attack / What is a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - Matched symptoms: pain somewhere, related to your reason for consulting; feel pain somewhere: lower chest, side of the chest(R), upper chest, breast(R), epigastric; characterize your pain:: tedious, sharp, sickening, scary; experiencing shortness of breath or difficulty breathing in a significant way
- **Unstable angina** (the true condition): explained, support rank 3
  - "Unstable angina is a type of angina that does not follow a pattern and can happen without physical exertion. It is a sign that you could have a heart attack soon." [S1] (kept, entailment 1.00)
  - "Unstable angina is a type of angina that is the most dangerous. It is a condition where the heart muscle does not get enough blood flow, which can cause chest pain or discomfort." [S1] (kept, entailment 0.72)
  - "Unstable angina can cause chest pain or discomfort that is felt in the chest, shoulders, arms, neck, jaw, or back." [S1] (kept, entailment 0.96)
  - S1: Angina / Overview (public-domain). https://medlineplus.gov/angina.html
  - S2: SBC guidelines on unstable angina and non-ST-elevation myocardial infarction: executive summary. / Part I – Risk stratification and management within 12 hours of hospital arrival / Clinical history, physical examination and risk scores / Criteria for hospital discharge of low-risk patients in the first 12 hours of stratification (CC-BY). https://pmc.ncbi.nlm.nih.gov/articles/PMC4592169/
  - S3: SBC guidelines on unstable angina and non-ST-elevation myocardial infarction: executive summary. / Part II – Management of intermediate- and high-risk patients / Analgesia and sedation (CC-BY). https://pmc.ncbi.nlm.nih.gov/articles/PMC4592169/
  - Matched symptoms: symptoms that are increased with physical exertion but alleviated with rest; how intense is the pain: 5 out of 10; how precisely is the pain located: 4 out of 10; feel pain somewhere: lower chest, side of the chest(R), upper chest, breast(R), breast(L); does the pain radiate to another location: biceps(L), thoracic spine, under the jaw, trachea, shoulder(L); characterize your pain:: tedious, heavy, exhausting; how fast did the pain appear: 5 out of 10
- **Pulmonary embolism** (the true condition): explained, support rank 4
  - "Pulmonary embolism can cause coughing up blood." [S1] (kept, entailment 0.99)
  - "Pulmonary embolism can cause chest pain or discomfort that worsens with coughing or deep breathing." [S1, S2] (kept, entailment 1.00)
  - "Pulmonary embolism can cause swelling in the legs and ankles." [S2] (kept, entailment 0.99)
  - S1: Pulmonary Embolism / What are the symptoms of a pulmonary embolism (PE)? (public-domain). https://medlineplus.gov/pulmonaryembolism.html
  - S2: Decoding Pulmonary Embolism: Pathophysiology, Diagnosis, and Treatment. / 7. From PE to Cardiovascular Dysfunction / 7.4. Right Heart Failure (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11428250/
  - S3: Decoding Pulmonary Embolism: Pathophysiology, Diagnosis, and Treatment. / 7. From PE to Cardiovascular Dysfunction / 7.1. Post-Thrombotic Syndrome (PTS) (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11428250/
  - Matched symptoms: been coughing up blood; swelling in one or more areas of your body; feel pain somewhere: side of the chest(L), scapula(R), scapula(L), breast(R), posterior chest wall(L); does the pain radiate to another location: side of the chest(L), scapula(R), scapula(L), breast(R), posterior chest wall(R)
- **Cluster headache** (the true condition): insufficient, support rank 1
  - "Cluster headache is a type of headache that can cause severe, intense pain in specific areas of the face, such as the cheek, eye, or temple." [S2] (removed: not supported by the cited passage (NLI), entailment 0.00)
  - S1: Headache / Overview (public-domain). https://medlineplus.gov/headache.html
  - S2: Headache / Overview (public-domain). https://medlineplus.gov/headache.html
  - Matched symptoms: pain somewhere, related to your reason for consulting; feel pain somewhere: cheek(R), eye(L), temple(R); characterize your pain:: haunting, a knife stroke; how fast did the pain appear: 10 out of 10; how intense is the pain: 10 out of 10
- **Acute dystonic reactions** (the true condition): insufficient, support rank 2
  - "Acute dystonic reactions are movement disorders characterized by involuntary sustained or intermittent muscle contractions, causing abnormal movements, postures, or both." [S1, S2] (removed: not supported by the cited passage (NLI), entailment 0.06)
  - "Acute dystonic reactions can cause abnormal postures or movements, such as the inability to control the direction of your eyes." [S1, S2] (removed: not supported by the cited passage (NLI), entailment 0.00)
  - S1: Neurobiological mechanisms associated with antipsychotic drug-induced dystonia. / Introduction (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC7770213/
  - S2: The epidemiology and phenomenology of non-antipsychotic-induced dystonia: a hybrid systematic-narrative review. / Introduction (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC11883798/
  - S3: Neurobiological mechanisms associated with antipsychotic drug-induced dystonia. / The human extrapyramidal system (CC-BY-4.0). https://pmc.ncbi.nlm.nih.gov/articles/PMC7770213/
  - Matched symptoms: unable to control the direction of your eyes
- **Possible NSTEMI / STEMI** (the true condition): explained, support rank 1
  - "Heart attack can cause chest discomfort, which is often in the center or left side of the chest and may feel like pressure, squeezing, fullness, or pain." [S1, S2] (kept, entailment 1.00)
  - "Heart attack can cause shortness of breath, which may occur before or during chest discomfort and can happen when resting or doing physical activity." [S1, S2] (kept, entailment 1.00)
  - "Heart attack can cause discomfort in the upper body, including pain or discomfort in one or both arms, the back, shoulders, neck, jaw, or upper part of the stomach." [S2] (removed: not supported by the cited passage (NLI), entailment 0.00)
  - S1: Heart Attack / What are the symptoms of a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - S2: Heart Attack / What are the symptoms of a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - S3: Heart Attack / What is a heart attack? (public-domain). https://medlineplus.gov/heartattack.html
  - Matched symptoms: pain somewhere, related to your reason for consulting; feel pain somewhere: lower chest, side of the chest(R), upper chest, breast(R), epigastric; characterize your pain:: tedious, heavy, sharp, sickening, scary; experiencing shortness of breath or difficulty breathing in a significant way

## 5. How to read these numbers

- DDXPlus is synthetic and simulated patients answer perfectly. The classical arms are an upper bound; the LLM-only arm sees the same answers as text.
- The NLI check is an automatic proxy, strict about paraphrase and blind to medical nuance. The blind human annotation (`annotation/`) is the check on the check.
- Explanations are generated for every patient's candidates, including patients a red flag sends to the emergency department (the app itself skips the LLM for them), so the explanation quality covers all conditions.
- A small local model on a CPU was used so the run is reproducible on a laptop. Larger models may write better explanations; the guards and the evaluation stay the same.

## Provenance

```json
{
  "git": {
    "commit": "bd52bc3f4f67ba34a67c7c6406483d1d461630f8",
    "dirty": true
  },
  "config_sha256": "fb65bf1ceff808b1a03369b36a6886b12cfa59452cc5b4c4f0b093003c9a4d1a",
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
