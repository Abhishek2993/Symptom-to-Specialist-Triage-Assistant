# Data flow

**Version 0.3 (draft, Phase 5).** Describes the target design. Each component's section is
confirmed against the implementation when that component is built.

Under GDPR, data concerning health is a special category (Art. 9). The system is designed so
that in **local mode no health data leaves the machine**, and in **cloud mode** the user is
told exactly what leaves and where it goes before it does.

## Principles

1. **Stateless backend.** The browser holds the answers. Each request carries the full answer
   set; the server computes the next step and forgets it. No database, no sessions on disk.
2. **No answers in logs.** Access logs are off for health endpoints; only POST bodies carry
   answers (never URLs); error handlers log exception types, not request bodies.
3. **Location is used once per request and never stored.** It is coarsened (~1 km) before any
   external query.

## What goes where

| Data | Local mode | Cloud mode |
|---|---|---|
| Age, sex, answers | Browser ↔ local backend (memory only) | Same, **plus** the relevant parts sent to the cloud LLM provider for explanation text |
| Retrieved corpus passages | Local vector store | Sent to the cloud LLM together with the answers |
| Approximate location | To the OpenStreetMap Overpass API as a *generic* query (all hospitals/clinics/doctors in a box); specialty filtering is local | Same |
| Map tiles | Tile server sees the tile area | Same |
| Doctor summary | Generated in memory; downloaded by the browser | Same |
| Telemetry | Disabled (web framework, vector store) | Disabled |

Note: even in local mode, the facility search reveals an approximate area to the Overpass
server. It is opt-in and is disclosed on screen.

## Implemented so far (Phase 1)

- Red-flag screening (`triage.redflags`) is pure Python: no network calls, no file writes, no
  logging of answers. State is the dict of answers passed in by the caller.
- The free-text trip-wire reads the complaint text in memory (truncated to 5,000
  characters) and returns only finding ids plus the matched words. Nothing is stored.

## Implemented so far (Phase 4: retrieval)

- Retrieval runs entirely on the machine: BM25 and the embedding model (BAAI/bge-small-en-v1.5,
  ONNX runtime on CPU) need no network at query time. The patient's symptoms used as the query
  stay in memory.
- The embedding model is downloaded once from Hugging Face at setup; no user data is involved.
- The passage index is a NumPy matrix in memory, not a vector-database service, so there is no
  database process, file or telemetry that could hold queries (ADR 0007).

## Implemented so far (Phase 5: LLM explanations)

What is sent to the LLM, per candidate condition (`triage.explain.prompts`):

| Sent | Not sent |
|---|---|
| The condition's name | Anything the user typed (free-text complaint) |
| The patient's answers, as DDXPlus question wording ("a cough", "pain location: forehead") | Name, contact details, location, device or session identifiers |
| Age and sex (LLM-only ablation arm only, not in the product path) | Previous sessions (there are none) |
| Up to 3 corpus passages with their titles | |

- **Local mode (default):** the provider is Ollama at `http://127.0.0.1:11434`. A provider counts
  as local only if its address is a loopback address (`ProviderInfo.local`); an Ollama server
  on another machine on the network is treated like a cloud provider and must be disclosed.
- **Cloud mode:** any OpenAI-compatible endpoint (`provider: openai_compatible`). The same
  content as above leaves the machine and reaches that provider, under its terms. The API key
  is read from an environment variable at call time and never logged.
- **No logging of prompts or answers:** the LLM and explanation modules write no logs; error
  messages carry HTTP status or exception type only (tested: an error page that echoes the
  request does not leak into the exception).
- **The evaluation cache** (`data/cache/llm/`, not committed) stores requests' hashes and the
  responses for synthetic DDXPlus patients, to make evaluation reproducible. The app must never
  wrap its client in this cache.
- **The NLI checker** (`nli-deberta-v3-small`) runs locally with ONNX Runtime; downloaded once
  from Hugging Face, no user data involved.

## Dataset and corpus (offline, development time only)

- DDXPlus is downloaded once from figshare and checked against `manifests/ddxplus_en.lock.json`.
  It contains synthetic patients only.
- Corpus sources are downloaded by script (`make corpus`): MedlinePlus health-topic summaries
  (public domain) and open-licence PMC reviews from Europe PMC. Only the manifest's sources are
  fetched; the requests carry no user data. The processed corpus is not committed; the SHA-256
  of every source file is (`manifests/corpus.lock.json`).
