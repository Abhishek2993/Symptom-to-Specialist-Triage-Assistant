# PubMed licence review for the corpus (input to Phase 4)

Date: 2026-12-09. Produced with a PubMed / PubMed Central search tool before Phase 4 started.
It is the basis of tier 2 of `knowledge/corpus_manifest.yaml`; section 4 lists the changes it
called for, all of which were applied in Phase 4 (see `docs/progress/PHASE_4.md`).

Working files, in [`pubmed_review/`](pubmed_review/):

| File | What it is |
|---|---|
| `candidates.json` | 437 candidate review articles (PMIDs) for the 47 adult conditions, from PubMed searches restricted to reviews in the PMC open-access subset |
| `licences.json` | Licence verdict for 193 of them (the first 4 per condition, plus a few extra), from the connector's copyright tool |
| `metadata.json` | Title, journal, year, language for the 66 licence-accepted articles |
| `corpus_manifest_draft.json` | Per condition: usable articles (licence + relevance), dropped articles with reasons, and candidates whose licence could not be determined |

## 1. Citation verification

**Semigran et al. 2015 (external validation, EVALUATION.md §6): confirmed.**
Semigran HL, Linder JA, Gidengil C, Mehrotra A. *Evaluation of symptom checkers for self
diagnosis and triage: audit study.* BMJ 2015;351:h3480. PMID 26157077, PMCID PMC4496786,
[doi:10.1136/bmj.h3480](https://doi.org/10.1136/bmj.h3480).

Published figures to compare against, according to the PubMed abstract:

- 45 vignettes (15 emergent, 15 non-emergent, 15 self-care), 23 symptom checkers;
- correct diagnosis first: 34% (95% CI 31-37%); within the top 20: 58% (55-62%);
- appropriate triage: 57% (52-61%); by urgency: emergent 80% (75-86%), non-emergent 55%
  (47-63%), self-care 33% (26-40%).

**Licence:** copyright © the authors; the connector reports no open licence. **Change:** do not
commit the vignette text. Commit only our structured encoding of each vignette's findings
(facts) with a citation and the vignette number. Add this to EVALUATION.md §6.

**NICE guidelines and StatPearls** are deposited in NCBI Bookshelf. The connector finds their
PMIDs but returns no metadata or licence for Bookshelf records, and NCBI E-utilities is blocked
from this environment. The 11 `unverified` rule sources therefore remain unverified. No change.

## 2. Corpus licences: "freely readable" is not "openly licensed" (now measured)

Of 193 review articles that PubMed lists as free full text in the PMC open-access subset:

| Verdict | Articles | Meaning |
|---|---:|---|
| CC BY (any version) | 54 | Reuse, adaptation, redistribution with attribution |
| CC BY-NC / BY-NC-SA | 12 | Non-commercial reuse only (acceptable for this personal project; flagged) |
| CC BY-NC-ND / BY-ND | 7 | No adaptations: rejected (chunking and summarising are adaptations) |
| All rights reserved / publisher copyright / free-to-read only | 44 | Rejected |
| Licence not stated in metadata | 76 | Undetermined; often "© The Author(s)" from BMC/Frontiers/Wiley open access, probably CC BY but unproven |

So **only 34% of "open-access" reviews (66/193) carry a licence that permits this use.** This
supports the Phase 0 statement in CORPUS_SOURCES.md with data.

## 3. Relevance: licence-clean is not the same as useful

Title-level review of the 66 licence-accepted articles (the author's judgement; abstracts
spot-checked):

- **core** (patient-relevant overview, guideline or diagnosis review): 21
- **partial** (relevant, but narrow, mechanistic or management-only): 22
- **drop**: 23. Examples: paediatric or pregnancy focus (out of scope), wrong condition
  (swimming-induced pulmonary oedema, fetal SVT), economics, vaccine development, herbal
  medicine, an article in Korean.

Coverage of the 47 adult conditions:

| Coverage | Conditions |
|---|---:|
| At least one core review | 16 |
| Partial only | 11 |
| Nothing usable | 20, among them pneumonia, GERD, anaphylaxis, tuberculosis, URTI, PSVT, myocarditis, myasthenia gravis, cluster headache |

## 4. Changes to make in the repository

1. **CORPUS_SOURCES.md:** restructure the corpus into three tiers.
   - **Tier 1, plain-language explanations: MedlinePlus Health Topics (NLM).** US government
     work; verify the reuse terms at the start of Phase 4. Exclude the licensed A.D.A.M. encyclopedia.
   - **Tier 2, clinical evidence with citations: CC BY / CC BY-NC reviews from PMC**, from
     `corpus_manifest_draft.json`. The licence is re-checked against the PMC OA service at
     build time, and any article whose licence is missing or differs is dropped automatically.
   - **Tier 3, StatPearls (CC BY-NC-ND 4.0):** retrieval and verbatim quotation with
     attribution only, never paraphrased into stored text. It is not committed; it is
     downloaded by script.
   - Record the measured licence statistics from §2.
2. **New file `knowledge/corpus_manifest.yaml`** generated from the draft manifest: one entry per
   article with PMID, PMCID, DOI, licence, relevance and condition. A test asserts that no
   article with an ND, reserved or unknown licence is included.
3. **Phase 4 build script:** download only manifest entries from the PMC OA service, re-verify
   each licence in the downloaded file, and record the licence in every chunk's metadata, so
   every explanation can show its source and licence.
4. **Abstention rule (brief: "insufficient information — see a general physician"):** for
   the 20 conditions without usable Tier 2 evidence, explanations rely on Tier 1. If Tier 1 also
   has nothing, the system abstains. Retrieval evaluation reports coverage per condition, so
   the gap is visible rather than hidden.
5. **EVALUATION.md §6:** add the verified Semigran citation (PMID, PMCID, DOI), the published
   comparison figures from §1, and the rule that vignette text is not committed.
6. **RISK_ANALYSIS.md, new hazard:** *explanation cites a source whose licence does not allow the
   use*. Controls: manifest licence filter, build-time re-verification, licence in chunk
   metadata, test.

## 5. Limits of this review

- Relevance was judged from titles (and abstracts for borderline cases) by one person, not by
  a clinician.
- Only the first 4 search results per condition were licence-checked. More CC BY reviews almost
  certainly exist for the 20 uncovered conditions; the build step can check further candidates
  in `candidates.json` and the 76 "unknown" ones automatically via the PMC OA service.
- Licence data comes from PubMed/PMC metadata as reported by the connector. The build step must
  re-verify it.
