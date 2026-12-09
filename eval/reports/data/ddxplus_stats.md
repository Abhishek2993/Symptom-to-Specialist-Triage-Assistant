# DDXPlus (English) - integrity check and descriptive statistics

- Evidences defined: **223**
- Conditions defined: **49**
- Definition cross-reference issues: **0**

## Splits

| Split | Patients | Invalid rows | Pathology in its own differential | Evidences / patient | Differential size |
|---|---:|---:|---:|---|---|
| train | 1,025,602 | 0 | 100.0% | mean 19.69, median 20, min 2, max 47 | mean 9.18, median 8, min 1, max 34 |
| validate | 132,448 | 0 | 100.0% | mean 20.14, median 20, min 2, max 45 | mean 9.18, median 8, min 1, max 34 |
| test | 134,529 | 0 | 100.0% | mean 20.05, median 20, min 2, max 44 | mean 9.18, median 8, min 1, max 34 |

## Age bands (all splits)

| Band | Patients | Share |
|---|---:|---:|
| <1 | 21,170 | 1.6% |
| 1-4 | 45,571 | 3.5% |
| 5-17 | 170,063 | 13.2% |
| 18-39 | 425,435 | 32.9% |
| 40-64 | 438,440 | 33.9% |
| 65+ | 191,900 | 14.8% |

## Sex (all splits)

| Sex | Patients | Share |
|---|---:|---:|
| F | 665,273 | 51.5% |
| M | 627,306 | 48.5% |

## Severity of ground-truth pathology (1 = most severe)

| Severity | Patients | Share |
|---:|---:|---:|
| 1 | 99,860 | 7.7% |
| 2 | 262,456 | 20.3% |
| 3 | 389,404 | 30.1% |
| 4 | 401,406 | 31.1% |
| 5 | 139,453 | 10.8% |

## Pathologies (all splits)

| Pathology | ICD-10 | Severity | Patients | Share | Adult (18+) share of this pathology |
|---|---|---:|---:|---:|---:|
| URTI | j06.9 | 5 | 81,767 | 6.3% | 77.5% |
| Viral pharyngitis | J02.9 | 4 | 78,222 | 6.1% | 81.6% |
| Anemia | D64.9 | 4 | 64,410 | 5.0% | 77.8% |
| HIV (initial infection) | B20 | 3 | 36,784 | 2.8% | 77.4% |
| Anaphylaxis | T78.0 | 1 | 35,271 | 2.7% | 77.3% |
| Localized edema | R60.0 | 4 | 35,253 | 2.7% | 77.2% |
| Pulmonary embolism | i26 | 2 | 34,872 | 2.7% | 77.7% |
| Influenza | j11.1 | 3 | 33,956 | 2.6% | 73.7% |
| Bronchitis | j40 | 4 | 33,537 | 2.6% | 77.4% |
| GERD | K21 | 3 | 32,948 | 2.5% | 78.1% |
| Acute otitis media | H66.90 | 4 | 32,907 | 2.5% | 77.6% |
| Pneumonia | j17, j18 | 3 | 32,787 | 2.5% | 76.7% |
| Acute dystonic reactions | G24.02 | 2 | 32,565 | 2.5% | 77.5% |
| Panic attack | f41 | 5 | 31,643 | 2.4% | 86.7% |
| Acute laryngitis | J04.0 | 4 | 30,753 | 2.4% | 78.2% |
| Allergic sinusitis | J30 | 4 | 30,750 | 2.4% | 77.7% |
| Pericarditis | I30 | 4 | 28,912 | 2.2% | 89.2% |
| Guillain-Barré syndrome | G61.0 | 2 | 28,025 | 2.2% | 77.5% |
| Sarcoidosis | d86 | 4 | 27,215 | 2.1% | 77.4% |
| Possible NSTEMI / STEMI | I21 | 1 | 27,114 | 2.1% | 100.0% |
| Unstable angina | I20.0 | 2 | 26,872 | 2.1% | 100.0% |
| Atrial fibrillation | I48.91 | 3 | 26,476 | 2.0% | 78.0% |
| Cluster headache | g44.009 | 3 | 26,470 | 2.0% | 86.8% |
| Chronic rhinosinusitis | j32 | 5 | 26,043 | 2.0% | 83.9% |
| Inguinal hernia | K40 | 3 | 25,618 | 2.0% | 78.8% |
| Bronchospasm / acute asthma exacerbation | J45 | 3 | 24,306 | 1.9% | 76.8% |
| Acute pulmonary edema | J81.0 | 1 | 24,116 | 1.9% | 100.0% |
| Pancreatic neoplasm | c25 | 3 | 24,013 | 1.9% | 100.0% |
| PSVT | I47.1 | 2 | 23,600 | 1.8% | 82.5% |
| Bronchiectasis | J47 | 3 | 23,568 | 1.8% | 89.1% |
| Scombroid food poisoning | T61.1 | 2 | 23,271 | 1.8% | 77.5% |
| Myasthenia gravis | G70.0 | 3 | 22,940 | 1.8% | 78.1% |
| Acute COPD exacerbation / infection | j44.1 | 3 | 21,890 | 1.7% | 100.0% |
| Epiglottitis | J05.1 | 2 | 21,821 | 1.7% | 66.5% |
| Stable angina | I20.9 | 2 | 21,721 | 1.7% | 100.0% |
| Tuberculosis | a15 | 3 | 20,332 | 1.6% | 77.5% |
| Boerhaave | K22.3 | 2 | 19,238 | 1.5% | 89.0% |
| Pulmonary neoplasm | c34 | 3 | 18,266 | 1.4% | 100.0% |
| Acute rhinosinusitis | j01 | 4 | 17,273 | 1.3% | 82.4% |
| SLE | M32 | 4 | 15,010 | 1.2% | 76.9% |
| Myocarditis | I51.4 | 2 | 14,098 | 1.1% | 78.3% |
| Spontaneous pneumothorax | J93 | 2 | 12,910 | 1.0% | 83.8% |
| Larygospasm | J38.5 | 1 | 12,451 | 1.0% | 79.7% |
| Chagas | B57 | 3 | 11,453 | 0.9% | 80.8% |
| Spontaneous rib fracture | S22.9 | 3 | 7,272 | 0.6% | 89.6% |
| Whooping cough | A37 | 4 | 7,164 | 0.6% | 78.1% |
| Croup | J05.0 | 2 | 3,463 | 0.3% | 0.0% |
| Ebola | a98.4 | 1 | 908 | 0.1% | 76.4% |
| Bronchiolitis | j21 | 3 | 325 | 0.0% | 0.0% |
