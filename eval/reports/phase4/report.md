# Retrieval evaluation: phase4

Queries are DDXPlus test patients' own symptoms in words; the corpus is the open-licence corpus built from `knowledge/corpus_manifest.yaml`. Protocol: `docs/EVALUATION.md` §3b. 95% bootstrap CIs in brackets.

- Corpus: **2,249 passages** (medlineplus: 193, pmc: 2,056); MedlinePlus snapshot 2026-12-09; 47 of 49 conditions have passages. No source: Myocarditis, PSVT.
- Articles dropped at build time (licence or content check): 0.
- Embedding model: `BAAI/bge-small-en-v1.5` (local, CPU).
- Test queries: 3,000 adults (2,928 whose condition has passages); validation: 1,500.
- **Chosen on validation:** method = Hybrid (RRF) (highest MRR), support cut-off = top 10 conditions (largest true minus wrong support).

## 1. Search: does a passage about the true condition come first?

Unrestricted search over all passages, for patients whose condition has passages.

| Method | Hit@1 | Hit@3 | Hit@10 | MRR | Condition ranked 1st | Condition in top 3 |
|---|---|---|---|---|---|---|
| BM25 | 27.1% [25.4, 28.8] | 42.3% [40.4, 44.3] | 67.2% [65.5, 69.0] | 0.394 | 24.8% [23.2, 26.5] | 40.6% [38.8, 42.5] |
| Dense (BGE-small) | 23.4% [21.9, 25.0] | 40.7% [38.9, 42.5] | 74.8% [73.2, 76.4] | 0.378 | 19.4% [17.9, 20.9] | 37.6% [35.8, 39.3] |
| Hybrid (RRF) | 25.4% [23.8, 27.1] | 55.3% [53.5, 57.1] | 80.8% [79.5, 82.2] | 0.438 | 21.8% [20.3, 23.3] | 48.7% [47.0, 50.6] |

## 2. Grounding support

A candidate is explained only if its sources rank in the top 10 conditions for the patient's symptoms. True condition vs. the most likely *other* condition in the patient's DDXPlus differential:

| Method | True condition supported | Plausible wrong condition supported |
|---|---|---|
| BM25 | 68.8% [67.2, 70.5] | 47.4% [45.7, 49.2] |
| Dense (BGE-small) | 77.7% [76.2, 79.3] | 43.3% [41.5, 45.0] |
| Hybrid (RRF) | 80.5% [79.1, 82.0] | 48.2% [46.4, 49.8] |

![Support vs. rank cut-off](support_vs_rank.png)

For the true condition (Hybrid (RRF)): 80.5% supported, 17.1% weak (sources exist but do not clearly match the symptoms), 2.4% no source at all. Weak and no-source candidates get "insufficient information - see a general physician" instead of an explanation.

Top-3 passages within the true condition come from MedlinePlus 62% and PMC reviews 38% of the time.

## 3. By condition (chosen method and cut-off)

| Condition | MedlinePlus topics | PMC reviews | Passages | Test patients | True supported | Median rank | Wrong supported |
|---|---|---:|---:|---:|---:|---:|---:|
| Acute pulmonary edema | - | 1 | 47 | 67 | 0% | 19 | 0% |
| Bronchiectasis | Bronchial Disorders (mentions) | 0 | 1 | 63 | 0% | 16 | 0% |
| Chagas | Chagas Disease (specific) | 2 | 624 | 30 | 0% | 27 | 0% |
| Ebola | Ebola (specific) | 1 | 36 | 1 | 0% | 15 | 0% |
| Larygospasm | - | 1 | 4 | 17 | 0% | 20 | 0% |
| Myocarditis | - | 0 | 0 | 29 | 0% | - | 0% |
| PSVT | - | 0 | 0 | 43 | 0% | - | 0% |
| Scombroid food poisoning | - | 3 | 70 | 51 | 45% | 11 | 23% |
| Pancreatic neoplasm | Pancreatic Cancer (specific) | 2 | 114 | 82 | 50% | 10 | 10% |
| Influenza | Flu (specific) | 1 | 20 | 69 | 54% | 10 | 74% |
| Pneumonia | Pneumonia (specific) | 0 | 10 | 79 | 63% | 8 | 49% |
| Epiglottitis | - | 1 | 28 | 44 | 66% | 9 | 0% |
| Spontaneous pneumothorax | Collapsed Lung (specific) | 2 | 40 | 30 | 67% | 8 | 75% |
| Spontaneous rib fracture | - | 1 | 26 | 26 | 69% | 5 | 0% |
| Sarcoidosis | Sarcoidosis (specific) | 2 | 159 | 77 | 70% | 3 | 67% |
| SLE | Lupus (specific) | 2 | 76 | 34 | 76% | 6 | 15% |
| Viral pharyngitis | Sore Throat (specific) | 0 | 1 | 203 | 80% | 5 | 12% |
| Tuberculosis | Tuberculosis (specific) | 0 | 9 | 30 | 80% | 6 | 79% |
| Acute dystonic reactions | - | 2 | 65 | 80 | 81% | 6 | 57% |
| Bronchitis | Acute Bronchitis (specific); Chronic Bronchitis (specific) | 0 | 11 | 75 | 83% | 4 | 33% |
| HIV (initial infection) | HIV (specific) | 0 | 8 | 87 | 83% | 3 | 17% |
| Pericarditis | Pericardial Disorders (specific) | 1 | 14 | 84 | 85% | 5 | 36% |
| Acute laryngitis | Throat Disorders (mentions) | 0 | 1 | 72 | 86% | 2 | 58% |
| URTI | Common Cold (specific) | 0 | 6 | 172 | 92% | 5 | 86% |
| Anaphylaxis | Anaphylaxis (specific) | 0 | 1 | 77 | 96% | 1 | 30% |
| Anemia | Anemia (specific) | 2 | 95 | 138 | 96% | 4 | 20% |
| Pulmonary embolism | Pulmonary Embolism (specific) | 2 | 70 | 65 | 97% | 2 | 88% |
| Panic attack | Panic Disorder (specific) | 2 | 84 | 78 | 97% | 2 | 42% |
| Stable angina | Angina (specific) | 2 | 67 | 50 | 98% | 2 | 88% |
| Unstable angina | Angina (specific) | 2 | 67 | 71 | 99% | 3 | 94% |
| Acute COPD exacerbation / infection | COPD (specific) | 1 | 38 | 61 | 100% | 1 | 88% |
| Acute otitis media | Ear Infections (specific) | 2 | 59 | 74 | 100% | 4 | 0% |
| Acute rhinosinusitis | Sinusitis (specific) | 0 | 2 | 33 | 100% | 1 | 92% |
| Allergic sinusitis | Hay Fever (specific); Sinusitis (specific) | 0 | 3 | 49 | 100% | 2 | 20% |
| Atrial fibrillation | Atrial Fibrillation (specific) | 1 | 40 | 58 | 100% | 2 | 26% |
| Boerhaave | - | 2 | 97 | 43 | 100% | 2 | 88% |
| Bronchospasm / acute asthma exacerbation | Asthma (specific) | 0 | 7 | 45 | 100% | 2 | 57% |
| Chronic rhinosinusitis | Sinusitis (specific) | 0 | 2 | 59 | 100% | 3 | 85% |
| Cluster headache | Headache (mentions) | 0 | 2 | 76 | 100% | 4 | 93% |
| GERD | GERD (specific); Heartburn (specific) | 0 | 7 | 88 | 100% | 1 | 39% |
| Guillain-Barré syndrome | Guillain-Barre Syndrome (specific) | 1 | 45 | 49 | 100% | 2 | 54% |
| Inguinal hernia | Hernia (specific) | 0 | 1 | 59 | 100% | 2 | 0% |
| Localized edema | Edema (specific) | 0 | 1 | 76 | 100% | 1 | 42% |
| Myasthenia gravis | Myasthenia Gravis (specific) | 0 | 8 | 48 | 100% | 1 | 87% |
| Possible NSTEMI / STEMI | Heart Attack (specific) | 2 | 73 | 80 | 100% | 1 | 66% |
| Pulmonary neoplasm | Lung Cancer (specific) | 2 | 99 | 63 | 100% | 2 | 76% |
| Whooping cough | Whooping Cough (specific) | 2 | 72 | 15 | 100% | 1 | 33% |
| Bronchiolitis | Respiratory Syncytial Virus Infections (mentions); Bronchial Disorders (mentions) | 0 | 10 | 0 | - | - | 33% |
| Croup | Croup (specific) | 0 | 1 | 0 | - | - | 33% |

## 4. Examples (first test patients)

- **Atrial fibrillation**: supported (rank 1). Symptoms: *experiencing shortness of breath or difficulty breathing in a significant way; feel your heart is beating fast (racing), irregularly (missing a beat) or do you feel palpitations; feel your heart is beating very irregular...*
  - [medlineplus] Atrial Fibrillation / What are the symptoms of atrial fibrillation (AFib)?: "Some people who have AFib don't have any symptoms and don't know they have it. If you do have symptoms, you may only notice them once in a while. Or you may have symptoms that are more frequent. And in some cases, the symptoms might ..."
    Source: MedlinePlus, National Library of Medicine.
  - [medlineplus] Atrial Fibrillation / What is atrial fibrillation (AFib)?: "Atrial fibrillation, also known as AFib or AF, is one of the most common types of arrhythmias . Arrhythmias are problems with the rate or rhythm of your heartbeat. They can cause your heart to beat too slowly, too fast, or in an irregular way. ..."
    Source: MedlinePlus, National Library of Medicine.
- **Acute otitis media**: supported (rank 5). Symptoms: *pain somewhere, related to your reason for consulting; more irritable or has your mood been very unstable recently; nasal congestion or a clear runny nose; a cough; characterize your pain:: sensitive, sharp; feel pain so...*
  - [medlineplus] Ear Infections / Overview: "Ear infections are the most common reason parents bring their child to a doctor. Three out of four children will have at least one ear infection by their third birthday. Adults can also get ear infections, but they are less common. The infection usually affects ..."
    Source: MedlinePlus, National Library of Medicine.
  - [medlineplus] Ear Infections / Overview: "Children who get infections often may need surgery to place small tubes inside their ears. The tubes relieve pressure in the ears so that the child can hear again. NIH: National Institute on Deafness and Other Communication Disorders ..."
    Source: MedlinePlus, National Library of Medicine.
- **Allergic sinusitis**: supported (rank 2). Symptoms: *nose or the back of your throat itchy; severe itching in one or both eyes; nasal congestion or a clear runny nose; a cough*
  - [medlineplus] Sinusitis / Overview: "Symptoms of sinusitis can include fever, weakness, fatigue, cough, and congestion. There may also be mucus drainage in the back of the throat, called postnasal drip. Your health care professional diagnoses sinusitis based on your symptoms and an examination of your nose and face. You ..."
    Source: MedlinePlus, National Library of Medicine.
  - [medlineplus] Hay Fever / Overview: "Each spring, summer, and fall, trees, weeds, and grasses release tiny pollen grains into the air. Some of the pollen ends up in your nose and throat. This can trigger a type of allergy called hay fever. Symptoms can include: - Sneezing, often with a ..."
    Source: MedlinePlus, National Library of Medicine.
- **PSVT**: no_source (rank None). Symptoms: *pain somewhere, related to your reason for consulting; feel slightly dizzy or lightheaded; feel lightheaded and dizzy or do you feel like you are about to faint; feel your heart is beating fast (racing), irregularly (mis...*

## 5. How to read these numbers

- DDXPlus symptoms are generated from a knowledge base, not written by patients. Real free-text descriptions are vaguer; these numbers are optimistic for search.
- Support is measured against the corpus as licensed today. Conditions with no or only broad sources are under-supported by design: the system abstains rather than explain from a page about something else.
- This evaluates retrieval only. Whether a generated explanation is faithful to its passages is measured in Phase 5.

## Provenance

```json
{
  "git": {
    "commit": "f6fb9b4a89a3a48a1cfb32bbd89316606f48b1ad",
    "dirty": false
  },
  "config_sha256": "d02859011d298ff304e54ffa35c72723e319b8727fb127ce0611d5e4761e195a",
  "data_lock_sha256": "6ba86d73cf9f355b8e4b9c61bbce8b280b22cb079a19caa8cb95f6350ad89b7b",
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
