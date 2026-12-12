# Facility finder audit: phase6

Protocol: `docs/EVALUATION.md` §3d. Data: Overture Maps places release `2026-11-18.0` (CDLA-Permissive-2.0), © Overture Maps Foundation (places: CDLA-Permissive-2.0). Facility knowledge map v2. 500 reference points per region (a seeded sample of all places in the region); straight-line distances; 95% bootstrap CIs in brackets.

**OpenStreetMap is not measured here** (the build environment cannot reach it). Overture has no opening hours, so every "open now" in this audit is *unknown*.

## 1. Facilities and record completeness

| Region | Setting | Places | Facilities | Hospitals | Specialty (category) | Specialty (name only) | Phone | Website | Confirmed ED | Hours | Confidence < 0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Delhi | urban | 311,639 | 11,057 | 4,075 | 18% | 7% | 88% | 61% | 0.0% | 0% | 22% |
| Mumbai | urban | 198,785 | 6,520 | 2,761 | 19% | 6% | 85% | 54% | 0.1% | 0% | 23% |
| Bengaluru | urban | 208,883 | 6,127 | 2,578 | 17% | 9% | 88% | 62% | 0.1% | 0% | 20% |
| Chennai | urban | 110,352 | 4,147 | 1,690 | 24% | 7% | 88% | 61% | 0.0% | 0% | 20% |
| Kolkata | urban | 123,313 | 3,744 | 1,257 | 19% | 7% | 85% | 52% | 0.1% | 0% | 31% |
| Lucknow | urban | 50,753 | 2,364 | 1,145 | 15% | 9% | 84% | 42% | 0.0% | 0% | 22% |
| Patna | urban | 30,941 | 1,766 | 952 | 12% | 10% | 86% | 44% | 0.1% | 0% | 19% |
| Guwahati | urban | 20,273 | 590 | 186 | 20% | 7% | 88% | 48% | 0.0% | 0% | 24% |
| Madhubani district, Bihar | rural | 3,104 | 96 | 63 | 2% | 4% | 66% | 17% | 0.0% | 0% | 23% |
| Barmer district, Rajasthan | rural | 1,613 | 54 | 40 | 9% | 6% | 69% | 24% | 0.0% | 0% | 24% |
| Kalahandi district, Odisha | rural | 891 | 19 | 14 | 5% | 0% | 63% | 16% | 0.0% | 0% | 16% |
| Bahraich district, Uttar Pradesh | rural | 2,002 | 119 | 80 | 4% | 6% | 70% | 10% | 0.0% | 0% | 19% |
| Berlin (comparison) | comparison | 267,229 | 13,949 | 567 | 21% | 0% | 92% | 54% | 0.1% | 0% | 3% |

Records dropped because a source licence was not CDLA-Permissive-2.0 (pre-registered rule): 839 in total (the others were Apache-2.0).

## 2. Access within 10 km

![Emergency department vs any hospital](emergency_access.png)

| Region | Confirmed ED | Any hospital | General practice | Median km to nearest hospital | Median km to nearest confirmed ED |
|---|---|---|---|---:|---:|
| Delhi | 57% [53, 61] | 100% [100, 100] | 100% [100, 100] | 0.2 | 9.0 |
| Mumbai | 88% [85, 90] | 100% [100, 100] | 100% [100, 100] | 0.1 | 4.6 |
| Bengaluru | 78% [74, 81] | 100% [100, 100] | 100% [100, 100] | 0.2 | 6.1 |
| Chennai | 80% [76, 83] | 100% [100, 100] | 100% [100, 100] | 0.2 | 6.5 |
| Kolkata | 98% [96, 99] | 100% [100, 100] | 100% [100, 100] | 0.2 | 3.9 |
| Lucknow | 81% [77, 84] | 100% [100, 100] | 100% [100, 100] | 0.1 | 6.7 |
| Patna | 99% [99, 100] | 100% [100, 100] | 100% [100, 100] | 0.1 | 6.2 |
| Guwahati | 0% [0, 0] | 100% [100, 100] | 100% [100, 100] | 0.3 | none |
| Madhubani district, Bihar | 0% [0, 0] | 100% [100, 100] | 89% [86, 91] | 1.0 | none |
| Barmer district, Rajasthan | 0% [0, 0] | 90% [87, 92] | 82% [79, 85] | 0.4 | none |
| Kalahandi district, Odisha | 0% [0, 0] | 87% [84, 90] | 70% [65, 74] | 0.7 | none |
| Bahraich district, Uttar Pradesh | 0% [0, 0] | 93% [91, 95] | 87% [84, 90] | 0.2 | none |
| Berlin (comparison) | 93% [91, 95] | 100% [99, 100] | 100% [100, 100] | 0.4 | 3.9 |

![Specialist access heat map](specialist_access.png)

Specialist within 10 km, **by category only** (by category or name in brackets):

| Region | Cardiologist | ENT | Gastroenterologist | General physician | General surgeon | Infectious disease | Neurologist | Paediatrician | Psychiatrist | Pulmonologist | Rheumatologist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Delhi | 99 (99) | 99 (99) | 98 (99) | 99 (100) | 100 (100) | 67 (86) | 98 (99) | 99 (99) | 96 (97) | 98 (98) | 96 (97) |
| Mumbai | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 59 (59) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 99 (99) |
| Bengaluru | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 69 (69) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 92 (94) |
| Chennai | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 96 (96) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) |
| Kolkata | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 81 (81) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 99 (100) |
| Lucknow | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 0 (0) | 100 (100) | 100 (100) | 100 (100) | 98 (100) | 99 (99) |
| Patna | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 0 (0) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) |
| Guwahati | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 100 (100) | 0 (0) | 100 (100) | 100 (100) | 97 (100) | 94 (94) | 99 (100) |
| Madhubani district, Bihar | 46 (51) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (9) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| Barmer district, Rajasthan | 0 (0) | 80 (83) | 0 (0) | 79 (79) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 79 (79) | 0 (0) | 0 (0) |
| Kalahandi district, Odisha | 0 (0) | 0 (0) | 0 (0) | 58 (58) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| Bahraich district, Uttar Pradesh | 70 (70) | 0 (67) | 0 (0) | 69 (69) | 0 (0) | 0 (0) | 0 (68) | 68 (68) | 0 (0) | 0 (0) | 0 (0) |
| Berlin (comparison) | 98 (98) | 99 (99) | 97 (97) | 100 (100) | 100 (100) | 88 (88) | 100 (100) | 100 (100) | 100 (100) | 99 (99) | 89 (90) |

## 3. What the user would see first

The app's finder, run at every reference point (10 km, widened once to 25 km if empty). Share of points by the first group shown.

**EMERGENCY** (the emergency numbers are always shown above this):

| Region | confirmed emergency department | hospital, emergency department not confirmed | nothing within 25 km | Widened to 25 km |
|---|---:|---:|---:|---:|
| Delhi | 57% | 43% | 0% | 0% |
| Mumbai | 88% | 12% | 0% | 0% |
| Bengaluru | 78% | 22% | 0% | 0% |
| Chennai | 80% | 20% | 0% | 0% |
| Kolkata | 98% | 2% | 0% | 0% |
| Lucknow | 81% | 19% | 0% | 0% |
| Patna | 99% | 1% | 0% | 0% |
| Guwahati | 0% | 100% | 0% | 0% |
| Madhubani district, Bihar | 0% | 100% | 0% | 0% |
| Barmer district, Rajasthan | 0% | 96% | 4% | 6% |
| Kalahandi district, Odisha | 0% | 95% | 5% | 8% |
| Bahraich district, Uttar Pradesh | 0% | 100% | 0% | 7% |
| Berlin (comparison) | 94% | 6% | 0% | 0% |

**ROUTINE**, averaged over the recommended specialists (per specialist in `metrics.json`):

| Region | Matching specialist | Hospital only | General practice only | Nothing within 25 km |
|---|---:|---:|---:|---:|
| Delhi | 98% | 2% | 0% | 0% |
| Mumbai | 96% | 4% | 0% | 0% |
| Bengaluru | 97% | 3% | 0% | 0% |
| Chennai | 100% | 0% | 0% | 0% |
| Kolkata | 98% | 2% | 0% | 0% |
| Lucknow | 91% | 9% | 0% | 0% |
| Patna | 91% | 9% | 0% | 0% |
| Guwahati | 90% | 10% | 0% | 0% |
| Madhubani district, Bihar | 5% | 95% | 0% | 0% |
| Barmer district, Rajasthan | 23% | 73% | 0% | 4% |
| Kalahandi district, Odisha | 6% | 89% | 0% | 5% |
| Bahraich district, Uttar Pradesh | 32% | 64% | 4% | 0% |
| Berlin (comparison) | 97% | 3% | 0% | 0% |

## 4. Specialty from the name vs Overture's category (all regions pooled)

On 9,691 facilities that have a specialty category. Agreement, not accuracy: the categories are themselves imperfect.

Micro-averaged: precision 81%, recall 16%.

| Specialist | With category | Name suggests | Precision | Recall |
|---|---:|---:|---:|---:|
| Cardiologist | 616 | 297 | 82% | 40% |
| ENT | 637 | 296 | 91% | 42% |
| Gastroenterologist | 408 | 162 | 78% | 31% |
| General physician | 2268 | 63 | 54% | 1% |
| General surgeon | 2118 | 29 | 86% | 1% |
| Infectious disease | 30 | 9 | 56% | 17% |
| Neurologist | 606 | 173 | 77% | 22% |
| Paediatrician | 1124 | 467 | 78% | 32% |
| Psychiatrist | 531 | 82 | 88% | 14% |
| Pulmonologist | 205 | 67 | 91% | 30% |
| Rheumatologist | 102 | 48 | 77% | 36% |

## 5. How to read these numbers

- Overture lists places that exist in its sources; it does not confirm that a facility is open, staffed, or has a department. Categories come from the businesses' own listings.
- "Confirmed emergency department" means Overture categorises the place as one. Most Indian hospitals with emergency departments are not categorised that way, so the *hospital* column is the realistic upper bound and the *confirmed* column the lower.
- Reference points are places of any kind, so they follow where businesses are. In the rural boxes they cluster in towns, which overstates rural access.
- Distances are straight-line, not travel time.

## Provenance

```json
{
  "git": {
    "commit": "4c02a6917e2c3cf3310580ce2f628f35257ecc2b",
    "dirty": false
  },
  "extracts": {
    "delhi": {
      "facilities": 11057,
      "places": 311639,
      "rejected_licence": 153,
      "sha256": {
        "delhi.jsonl": "e7eb4d67a73b76729d8cf12c3622f4e31bf0ae2ce5a693e5ab2207df12dd5c17",
        "delhi.points.json": "c1a83d72f64f1eba50b9731ed9f8fcbc8b8b3a711c4ada4f15f9400825301edb"
      }
    },
    "mumbai": {
      "facilities": 6520,
      "places": 198785,
      "rejected_licence": 87,
      "sha256": {
        "mumbai.jsonl": "513d051035b7365c517b4346dfd5a0c7c7721162d4936607b940e40816122acf",
        "mumbai.points.json": "ae5c74284373a2df7f00def81645565dad70335b74cff3c03372358bfcb79dd6"
      }
    },
    "bengaluru": {
      "facilities": 6127,
      "places": 208883,
      "rejected_licence": 51,
      "sha256": {
        "bengaluru.jsonl": "319e4221c29f799b38c82eb1ec52546ea69108dff966149e06ea22c534ba4cae",
        "bengaluru.points.json": "302ae4a387705774eed1d64a862cda1aef142fde517d43bfce5ee563094eabfc"
      }
    },
    "chennai": {
      "facilities": 4147,
      "places": 110352,
      "rejected_licence": 32,
      "sha256": {
        "chennai.jsonl": "d6468c9031e2b5f3414a75a293b29e3c55e207132e3b1ded456696861a1abf46",
        "chennai.points.json": "4e513520f3e9460fd18e5405b3d3f1a42a7b1777e8b8f27c37bc5169c6489549"
      }
    },
    "kolkata": {
      "facilities": 3744,
      "places": 123313,
      "rejected_licence": 32,
      "sha256": {
        "kolkata.jsonl": "f78b732eaed506568cd832889c5398ac964988e0443f2a979aba8320e3be7ad6",
        "kolkata.points.json": "ba880787c8f87a41af13edb796bd6319ee626b23b8925d4c670a755f6b91feac"
      }
    },
    "lucknow": {
      "facilities": 2364,
      "places": 50753,
      "rejected_licence": 15,
      "sha256": {
        "lucknow.jsonl": "9e80a1a5a949d85c43575fe32447d9598d371ea66d640c9941aa5176e0a494d6",
        "lucknow.points.json": "cc79b43c3a848e3ca03e5e2f886833689e96e876f4ca8ee3509f88f0c77a8dca"
      }
    },
    "patna": {
      "facilities": 1766,
      "places": 30941,
      "rejected_licence": 21,
      "sha256": {
        "patna.jsonl": "a48f8866b9537a7739f9d2a8c1536af782ce429b6b5cd007e8cc2be80451cd74",
        "patna.points.json": "f51ae1ab563b77884b307a7443926e05f3e7a6d9c16265f09de76b5247018d6c"
      }
    },
    "guwahati": {
      "facilities": 590,
      "places": 20273,
      "rejected_licence": 7,
      "sha256": {
        "guwahati.jsonl": "54ee7b4e542a0d4d9d2df473d3ea95d5f697b4205973fb7a4c12eea3e5406306",
        "guwahati.points.json": "799f427506515732f8208789a28a3d8214a03280d9d47e573b7fc8413f3917a9"
      }
    },
    "madhubani": {
      "facilities": 96,
      "places": 3104,
      "rejected_licence": 2,
      "sha256": {
        "madhubani.jsonl": "b9981b8da9d6844b59b575988d8d59813f635c33d47a4857af1f0bf9dc332536",
        "madhubani.points.json": "39172cc04abbf5edb688e380d9172867c0c02a3d80df8ec1cab96742c962c1ea"
      }
    },
    "barmer": {
      "facilities": 54,
      "places": 1613,
      "rejected_licence": 0,
      "sha256": {
        "barmer.jsonl": "868b13ee6673755f0e53ea42b3e0369434718a9f64a6a25dd4b261efcb5ef261",
        "barmer.points.json": "62f0be92fd3e45bf626046c1eddfe34b1597742140a1a346e92ba41003fcb695"
      }
    },
    "kalahandi": {
      "facilities": 19,
      "places": 891,
      "rejected_licence": 0,
      "sha256": {
        "kalahandi.jsonl": "d06cf9ecddab1947d400850f63c7c89e39ac27b5afc226f2fa4ab4145592c54a",
        "kalahandi.points.json": "c84685f957b6fc45d7095610e1b55f363216ef6bfd8d041396f3a0bc923f40ee"
      }
    },
    "bahraich": {
      "facilities": 119,
      "places": 2002,
      "rejected_licence": 1,
      "sha256": {
        "bahraich.jsonl": "005b2cbeb703ad2f0fce2adccefe2764663d29c7c7556e0fe3b19e891750292f",
        "bahraich.points.json": "cfc5b4d468f3cb0ec51d0a4361ca0243653e43cdd68c1580d2685c72cd005e20"
      }
    },
    "berlin": {
      "facilities": 13949,
      "places": 267229,
      "rejected_licence": 438,
      "sha256": {
        "berlin.jsonl": "392a27aff0bac8ce72b995cdccbb7e308b6867628081323e05b3c320feb28dc2",
        "berlin.points.json": "a74818a85bab796552655884699a184cfc419dd61cafe585882d893d435afd1a"
      }
    }
  }
}
```
