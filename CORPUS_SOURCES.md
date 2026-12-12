# Corpus sources and licences

Every source used for retrieval-augmented explanations is listed here with its licence,
**verified from the source's own terms before ingestion**. "Freely readable online" is not the
same as "openly licensed". Sources whose terms do not allow this use are excluded. The processed
corpus is never committed to this repository. It is rebuilt by `make corpus` from
[`knowledge/corpus_manifest.yaml`](knowledge/corpus_manifest.yaml), and the SHA-256 and licence
of every source file are committed in [`manifests/corpus.lock.json`](manifests/corpus.lock.json).

## In the corpus (Phase 4)

| Tier | Source | Used for | Licence, as verified | How it is enforced |
|---|---|---|---|---|
| 1 | **MedlinePlus Health Topics** (US National Library of Medicine), XML snapshot 2026-12-09 | Plain-language explanations | **Public domain** (US federal government work). Terms checked 2026-12-09 at [medlineplus.gov/about/using/usingcontent](https://medlineplus.gov/about/using/usingcontent/): "Summaries on health topic pages" are not copyrighted. Requested credit: "Source: MedlinePlus, National Library of Medicine." | Only the NLM-written topic *summaries* from the official XML are used; linked pages are never fetched. The credit line is stored in every passage. |
| 2 | **Review articles from the PubMed Central open-access subset**, full text via Europe PMC | Clinical detail, with citations | **CC BY** (any version) or **CC BY-NC(-SA)**, per article. Of 193 "open-access" reviews checked, only 66 (34%) had such a licence ([review](docs/data/PUBMED_LICENCE_REVIEW.md)). | Allow-list at manifest load; licence re-read from each downloaded full text and compared with the manifest (mismatch, ND or no licence → dropped); licence and attribution (authors, title, journal, year, DOI) stored in every passage. NC articles are flagged: a commercial use would have to drop them. |

## Not in the corpus

| Source | Why not |
|---|---|
| MedlinePlus A.D.A.M. Medical Encyclopedia, drug and herb monographs | Copyrighted, licensed to MedlinePlus only (stated on the same terms page). |
| StatPearls (NCBI Bookshelf) | CC BY-NC-ND 4.0. "No derivatives" rules out chunking and summarising. Could only be linked or quoted verbatim, so it is left out of the index. |
| PMC reviews with ND, "all rights reserved", publisher-only or unstated licences | Not openly licensed for adaptation (107 of the 193 checked). |
| NICE CKS / NICE guidelines | Cited as sources for red-flag rules only. Reuse outside the UK needs a licence; not ingested. |
| WHO guidelines and fact sheets | Typically CC BY-NC-SA 3.0 IGO, which would be acceptable, but not needed for the current coverage. Candidate for later. |
| "Clinical Methods" (Walker, Hall & Hurst, NCBI Bookshelf) | Hosted with publisher permission; not openly licensed. |

## Datasets

Documented separately: [docs/data/DDXPLUS_DATA_CARD.md](docs/data/DDXPLUS_DATA_CARD.md)
(DDXPlus, CC BY 4.0).

## Facility data (Phase 6)

Not part of the explanation corpus; listed here so that every external data source and its
licence is in one place.

| Source | Use | Licence | Attribution shown |
|---|---|---|---|
| OpenStreetMap via the Overpass API | Default live facility search | ODbL 1.0 | "© OpenStreetMap contributors" |
| Overture Maps places, release 2026-11-18.0 | Offline extracts and the Phase 6 audit | CDLA-Permissive-2.0 (records with any other source licence are dropped: 839 in the audit regions, all Apache-2.0) | "© Overture Maps Foundation" |
| Google Places API (New) | Optional provider, off by default | Google Maps Platform Terms (no storage of results) | "Data from Google" |

Extracts are built locally and not committed; `data/facilities/overture/<release>/manifest.json`
records the SHA-256 of every output file.
