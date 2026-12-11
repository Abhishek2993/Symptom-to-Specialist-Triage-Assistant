# Phase 4: open-licence corpus + retrieval evaluation (done, with real results)

Report: [`eval/reports/phase4/`](../../eval/reports/phase4/report.md) (report, `metrics.json`,
figure). Protocol fixed before the run: [EVALUATION.md §3b](../EVALUATION.md). Design decision:
[ADR 0007](../adr/0007-retrieval-corpus-and-grounding-support.md).

## What was built

| Module | What it does |
|---|---|
| `knowledge/corpus_manifest.yaml` | For each of the 49 conditions, the sources allowed to explain it: MedlinePlus health topics (marked *specific* or *mentions*) and licence-checked PMC reviews (PMCID, DOI, licence, why it is relevant). Curated with the PubMed connector; full audit trail in [`docs/data/PUBMED_LICENCE_REVIEW.md`](../data/PUBMED_LICENCE_REVIEW.md). |
| `corpus/manifest.py` | Typed loader. Rejects any PMC article whose declared licence is not CC BY, CC BY-SA, CC BY-NC(-SA) or public domain. |
| `corpus/licences.py` | Reads the licence from each downloaded article's own JATS XML (licence URL, CC text, licence written out in words, or US public-domain statement). The article is dropped if it does not agree with the manifest. |
| `corpus/medlineplus.py`, `corpus/pmc.py` | Parse the MedlinePlus XML snapshot (A.D.A.M. content excluded) and PMC full text from Europe PMC. Skip references, acknowledgements, tables and figure captions. Split into ~180-word passages that each carry source, licence and attribution. |
| `corpus/build.py` | `make corpus`: download, check licences, chunk → `data/corpus/chunks.jsonl` + build report. `make corpus-lock` writes `manifests/corpus.lock.json` (SHA-256 of every raw file). |
| `retrieval/bm25.py`, `embedding.py`, `retriever.py` | BM25, dense (BGE-small-en-v1.5 via ONNX on CPU, cached embeddings) and hybrid (reciprocal-rank fusion), in memory with no vector database. `Retriever.support()` decides whether a candidate condition may be explained. |
| `evaluation/retrieval.py`, `retrieval_report.py` | `make eval-retrieval`: the protocol below; report and figure. |

**StatPearls is not in the corpus.** Its licence (CC BY-NC-ND) forbids derivatives, and an
LLM summary is a derivative. See CORPUS_SOURCES.md.

## Corpus

- **2,249 passages:** 193 from 54 MedlinePlus topics (public domain), 2,056 from 43 PMC reviews.
- **47 of 49 conditions** have at least one source. Myocarditis and PSVT have none, so they can
  never be explained and always get "insufficient information - see a general physician".
- **Licences:** all 43 articles passed the check against their own XML; 0 were dropped. The first
  build dropped 5:
  - 4 state CC BY in words instead of a licence link. The parser was fixed to recognise this.
  - PMC12407112 is a US-government work in the public domain, although PubMed's metadata says
    CC BY 4.0. The manifest was corrected to match the article itself.
  This is why the licence is checked against the article and not the metadata.
- Only 34% of the "open access" reviews screened (66 of 193) carry a licence that allows reuse.

## Protocol (fixed in EVALUATION.md before the run)

- **Queries:** a test patient's DDXPlus symptoms, written out as words (antecedents and scales
  left out).
- **Patients:** 1,500 validation adults (method and cut-off chosen here) and 3,000 test adults
  (reported).
- **Support rule:** a candidate condition is *supported* if its best passage ranks it among the
  top *k* conditions for the patient's symptoms. Otherwise it is *weak*, or *no source* if it has
  no passages.
- **Comparison:** the true condition is compared with a plausible wrong one, the most likely
  other condition in that patient's DDXPlus differential.
- **Choosing *k*:** the value that maximises (true supported − wrong supported) on validation.

## Results (3,000 test adults, 95% bootstrap CIs)

| Method | Hit@3 | Hit@10 | MRR | True condition supported | Wrong condition supported |
|---|---|---|---|---|---|
| BM25 | 42.3% | 67.2% | 0.394 | 68.8% | 47.4% |
| Dense (BGE-small) | 40.7% | 74.8% | 0.378 | 77.7% | 43.3% |
| **Hybrid (chosen)** | **55.3%** [53.5, 57.1] | **80.8%** | **0.438** | **80.5%** [79.1, 82.0] | 48.2% [46.4, 49.8] |

Hit@k: a passage about the true condition is among the first k passages returned.

- **Hybrid was chosen on validation** (highest MRR) and also wins on test.
- **Outcomes for the true condition:** 80.5% supported, 17.1% weak, 2.4% no source.
- **Where the top passages come from:** MedlinePlus supplies 62% of the top-3 passages for the
  true condition, although it is only 9% of the corpus. Plain-language pages match symptom
  wording best.

## Finding 1: the support gate checks grounding; it does not tell right from wrong

The gate passes the true condition 80.5% of the time and a plausible wrong condition 48% of the
time. Patients' symptoms overlap between related conditions, so passages about angina also match
an NSTEMI patient's chest pain.

**What this means for the design:**
- The differential (which conditions, in what order) comes from the classifier (Phases 2–3).
- Retrieval only decides whether a candidate the classifier proposed *has sources that match the
  symptoms*, and supplies the passages to cite.
- It must not be used to re-rank or veto the classifier's candidates.

**Choice of *k* = 10:** on validation, the score (true − wrong supported) is nearly flat from
*k* = 5 to *k* = 10 (0.323, 0.327, 0.329). The rule picks the largest, which is the edge of the
grid. I did not widen the grid after seeing the test numbers, because that would be tuning on
the test set. A tighter *k* = 5 would abstain more often (true condition supported 68% on
validation instead of 81%) for little gain in specificity. Phase 5's faithfulness evaluation is
the better place to revisit this.

## Finding 2: corpus gaps, not retrieval errors, cause most abstentions

Seven conditions get 0% support:
- **No source:** Myocarditis and PSVT.
- **Only one narrow review whose wording does not match patient symptoms:** acute pulmonary
  edema, laryngospasm (a case report on a complication).
- **Broad or mismatched pages:** bronchiectasis (only a broad "Bronchial Disorders" page), Ebola
  (1 test patient).
- **Chagas:** 601 of its 624 passages come from one 79,000-word guideline on *chronic* Chagas
  cardiomyopathy, while DDXPlus patients have *acute* Chagas symptoms. The gate correctly refuses
  to explain from it.

In every case the system abstains instead of explaining from the wrong page, which is the
intended behaviour (H20). The fix is better sources, not a looser rule. A CC BY or
public-domain source on acute Chagas, myocarditis and PSVT is the most useful single addition.

## Verification

- 406 tests pass (37 new for Phase 4), `mypy --strict` and `ruff` clean.
- Licence detection is tested on JATS fixtures:
  - licence link
  - CC text
  - licence written out in words
  - public domain, and "not in the public domain" (must not count as public domain)
  - a mismatch with the manifest
- BM25 is checked against hand-computed scores. RRF fusion and the support rule are tested with
  a fake embedder, so the tests need no model download.
- The corpus lock records the SHA-256 of all 44 raw files. `make corpus` re-verifies them.

## Reproducibility

The report records commit `f6fb9b4`, **clean** (`dirty: false`). Re-running needs network access
to MedlinePlus, Europe PMC and Hugging Face (for the embedding model the first time):

```bash
make corpus && make eval-retrieval
```

The MedlinePlus XML is a dated snapshot (2026-12-09) and is pinned in the corpus lock. Any later
snapshot will produce a lock mismatch and must be re-locked on purpose.

## Limitations

- DDXPlus symptom phrases are tidy and generated from a knowledge base. Real users' free text is
  vaguer, so search numbers will be lower on real input.
- The support gate is tuned to symptoms, not to the safety of the explanation. Faithfulness (does
  each sentence follow from the cited passage?) is Phase 5's job.
- Relevance labels in the manifest are the author's, from titles and abstracts. No clinician has
  reviewed them.
- Only English sources.

## Next: Phase 5, LLM explanations + hybrid reasoning

The LLM writes 2–4 explanations only for candidates that pass the support gate, citing passage
IDs. Unsupported candidates get the fixed "insufficient information" text. Faithfulness will be
checked automatically (citation present, claim found in the cited passage) and on a manually
annotated sample.

**Open item that decides the local model size:** what hardware will run the local LLM?
