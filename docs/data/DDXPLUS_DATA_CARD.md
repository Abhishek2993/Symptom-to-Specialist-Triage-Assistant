# Data card: DDXPlus (English release)

| | |
|---|---|
| Citation | Fansi Tchango A., Goel R., Wen Z., Martel J., Ghosn J. *DDXPlus: A New Dataset For Automatic Medical Diagnosis.* NeurIPS 2022 Datasets and Benchmarks. arXiv:2205.09148 |
| Source | figshare article 22687585 ("DDXPlus Dataset (English)"); original French release 20043374 |
| Licence | CC-BY 4.0 |
| Integrity | `manifests/ddxplus_en.lock.json` (size, MD5, SHA-256), created on first download |
| Size | ~1.3 M patients split into train / validate / test; 49 pathologies; 223 evidences (110 symptoms, 113 antecedents) |

## How it was generated

Patients are **synthetic**, sampled from a proprietary medical knowledge base and a commercial
rule-based diagnosis system. The ground-truth differential diagnosis for each patient was
produced by that same rule-based system.

## Implications for this project

- **High accuracy is expected and is not evidence of clinical validity.** A model that scores
  well has learned the generator. External validity is assessed separately on clinical
  vignettes.
- **Severity (1 = most severe … 5) is a property of the pathology, not the patient.** It cannot
  serve as a per-patient triage label. Urgency is a documented policy built on top of it.
- **Every patient's evidence is fully recorded**; evidences not listed are implicitly absent.
  A questionnaire only observes a few answers, so the model must distinguish "no" from
  "not asked" (Phase 2/3).
- **Coverage is respiratory/ENT/cardiac-heavy**, with some rare conditions (Ebola, Chagas). There
  are no dermatological, urological, stroke or abdominal-surgical pathologies (except inguinal
  hernia), and panic attack is the only mental-health one. Out-of-scope handling is therefore mandatory.
- Some pathologies (croup, bronchiolitis) are predominantly paediatric; the adults-only scope
  removes most of their patients. The data report shows the adult share per pathology.

## Verified facts about the downloaded release (2026-11-17)

Produced by `make data-report` → [`eval/reports/data/ddxplus_stats.md`](../../eval/reports/data/ddxplus_stats.md).
All five files match figshare's MD5s; SHA-256s are pinned in `manifests/ddxplus_en.lock.json`.

| | |
|---|---|
| Patients | 1,292,579 (train 1,025,602 · validate 132,448 · test 134,529) |
| Invalid records | **0** (every evidence, value, initial evidence and differential checked) |
| Evidences / conditions | 223 / 49; all 49 names match `knowledge/conditions.yaml` |
| Evidence tokens per patient | mean ≈ 20 (multi-choice answers count once per selected value) |
| Adults (18+) | 81.7% of patients |
| Paediatric-only conditions | Croup and Bronchiolitis: **0%** adults, so outside the MVP scope entirely |
| Feature columns after encoding | 896 (676 of them from the 5 multi-choice questions: body locations and pain character) |
| Chief complaints (adult train) | 93 distinct; "pain somewhere" 18.6%, shortness of breath 8.6%, cough 7.4% |

**Upstream quirk:** five antecedent questions (E_37 metastatic cancer, E_69 diabetes, E_87
family asthma, E_118 previous pneumonia, E_123 COPD) name a parent question (`code_question`)
that is not in the release. They are treated as top-level questions
(`DDXPlusRelease.parent_of`), and the list is pinned in a test so that any change is noticed.

**ICD-10 codes** in the release are inconsistently cased (`j06.9`, `I21`); they are kept as
published and are only used for display.
