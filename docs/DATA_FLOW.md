# Data flow

**Version 0.2 (draft, Phase 1).** Describes the target design. Each component's section is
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

## Dataset and corpus (offline, development time only)

- DDXPlus is downloaded once from figshare and checked against `manifests/ddxplus_en.lock.json`.
  It contains synthetic patients only.
- Corpus sources are downloaded by script; the processed corpus is not committed.
