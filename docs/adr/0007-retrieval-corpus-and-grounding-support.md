# ADR 0007: Retrieval corpus, index and grounding-support rule

- Status: accepted (Phase 4)
- Date: 2026-12-09

## Context

Each candidate condition must be explained with cited, openly licensed passages, and the system
must say "insufficient information — see a general physician" when it cannot. The brief
suggested a biomedical embedding model (MedCPT or BGE) and a vector database (Chroma or Qdrant).

The licence review (docs/data/PUBMED_LICENCE_REVIEW.md) showed that only about a third of
"open-access" reviews carry a licence that allows quoting and adapting, and that many
conditions have no usable review at all.

## Decision

1. **Two tiers of sources, admitted only through a manifest** (`knowledge/corpus_manifest.yaml`).
   - Tier 1: MedlinePlus health-topic summaries (public domain).
   - Tier 2: CC BY / CC BY-NC reviews from PMC.

   A topic is listed for a condition only if it is about that condition or names it. Licences
   are enforced three times:
   - an allow-list at manifest load;
   - a re-read from each downloaded full text, which must agree with the manifest;
   - the licence and attribution stored in every passage.

   StatPearls (CC BY-NC-ND) is not ingested. "No derivatives" rules out chunking and
   summarising.
2. **Index: NumPy in memory, no vector database.** The corpus is about 2–3 thousand passages.
   Exact cosine search over a 384-dimension matrix takes milliseconds. A database would add a
   service, a storage file and possible telemetry, with no benefit at this size. It would also
   complicate the "nothing is stored" privacy claim. The `Retriever` interface keeps a swap to
   Qdrant possible if the corpus grows by orders of magnitude.
3. **Embeddings: BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU).**
   - Local, small (about 130 MB), and needs no PyTorch.
   - MedCPT would need PyTorch and was not compared. The `Embedder` protocol allows adding it
     later (it is on the scope-cut list in PLAN.md).
   - BM25 is kept as a transparent lexical baseline, and a hybrid (reciprocal rank fusion) is
     evaluated against both.
4. **Grounding support is rank-based, not a similarity threshold.** A candidate is explained only
   if its sources rank in the top `max_rank` conditions for the patient's symptoms. Raw cosine
   similarities are not comparable across queries; a rank among conditions is.
   - The method and `max_rank` are chosen on the validation split
     (docs/EVALUATION.md §3b).
   - Abstention has two causes, reported separately: *no source* and *weak* (the sources do not
     match the symptoms).

## Consequences

- Coverage is honest but incomplete. Two conditions (myocarditis, PSVT) have no admitted source,
  and several only have broad pages. The system abstains for them instead of explaining them
  from a nearby page.
- Tier 1 dominates the passages (plain language, but general). Tier 2 adds clinical detail for
  about half the conditions.
- The corpus depends on a dated MedlinePlus snapshot and live Europe PMC downloads. The lock file
  detects drift, but MedlinePlus only keeps recent snapshots online, so an exact rebuild later
  may need a new snapshot and a new lock (recorded as a deliberate change).
