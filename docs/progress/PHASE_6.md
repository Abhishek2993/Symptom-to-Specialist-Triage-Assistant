# Phase 6: facility finder (done, with a real-data audit)

Report: [`eval/reports/phase6/report.md`](../../eval/reports/phase6/report.md) (report,
`metrics.json`, two figures). Protocol, committed before the first extract:
[EVALUATION.md §3d](../EVALUATION.md). Design: [ADR 0009](../adr/0009-facility-search-providers-and-privacy.md).

## What was built

| Module | What it does |
|---|---|
| `facilities/model.py` | Provider-independent `Facility`: kind, location, specialities (with source: *tag* or *name*), emergency department (yes / no / unknown), opening hours, contact, source, attribution. |
| `facilities/geo.py` | Distances, and the **coarsened search area**: a grid point rounded to 0.01° (~1 km) with the radius widened to cover the cell. A property test checks that no facility within the requested radius is lost. |
| `facilities/hours.py` | Open / closed / unknown from OSM `opening_hours`, via opening-hours-py (MIT/Apache-2.0), in the facility's own time zone. Unparseable, missing or "unknown" all mean unknown. Holiday caveat where the parser has no calendar (India). |
| `facilities/specialities.py` + `knowledge/facility_specialities.yaml` | Specialty from OSM `healthcare:speciality` or Overture categories; failing that, conservative whole-word name keywords, with exceptions ("Sacred Heart"). Excludes dentists, labs, pharmacies and alternative medicine. Flags unmapped specialties (dermatology, gynaecology) so they are never offered as general practices. |
| `facilities/providers/overpass.py` | **Default.** Generic query (all hospitals, clinics, doctors) to public Overpass servers, three instances with fallback on timeouts, rate limits, server errors and Overpass's "runtime error" replies. |
| `facilities/providers/local.py` | **Offline.** Searches an extract file; nothing leaves the machine. |
| `facilities/providers/google_places.py` | **Optional**, off by default: Places API (New), key read from the environment, `openNow` used for hours. |
| `facilities/overture.py` | `make facilities`: builds regional extracts from Overture Maps places on S3, reading only the row groups that overlap each region (about 220 MB for 13 regions instead of the 12 GB global file). Licence checked per record. |
| `facilities/finder.py` | Ranking and the time budget (8 s, all providers). **Never raises.** EMERGENCY: emergency numbers first, then confirmed emergency departments, then hospitals labelled "emergency department not confirmed". Otherwise: specialist, then hospitals ("call ahead"), then general practices; for URGENT, open now before unknown before opening within 24 h. |
| `evaluation/facility_audit.py`, `facility_report.py` | `make eval-facilities`: the audit below. |

## Why the audit uses Overture, not OpenStreetMap

OpenStreetMap is the default provider, but every OSM host (Overpass and its mirrors, Nominatim,
Geofabrik) is blocked from the build environment. Rather than stop, I used the open dataset I
*could* reach: Overture Maps places on Amazon S3 (CDLA-Permissive-2.0), which also became the
offline provider. The Overpass and Google providers are verified only by unit tests on
synthetic responses in their documented formats (`tests/fixtures/facilities/`). A live
check of Overpass, and of OSM coverage in India, is an open item.

## Results (13 regions, 500 reference points each, 10 km)

![Emergency department vs any hospital](../../eval/reports/phase6/emergency_access.png)

| | Indian cities (8) | Rural districts (4) | Berlin |
|---|---|---|---|
| Facilities in the extract | 590 (Guwahati) to 11,057 (Delhi) | 19 to 119 | 13,949 |
| With opening hours | **0%** | **0%** | 0% |
| Explicitly an emergency department | 0.0-0.1% | 0% | 0.1% |
| Any hospital within 10 km | 100% | 87-100% | 100% |
| Confirmed emergency department within 10 km | 0% (Guwahati) to 99% (Patna) | **0%** | 93% |
| ROUTINE: a matching specialist is the first thing shown | 90-100% | **5-32%** | 97% |

- **Opening hours are the biggest gap.** Overture has none, so "open now" is always "unknown"
  in offline mode. The app says "hours not listed - call before going" rather than guessing.
  OSM may do better; that is unmeasured.
- **Emergency departments are almost never tagged as such.** Only a handful of facilities per
  city are categorised as one. In Guwahati and all four rural districts there are none, so at
  EMERGENCY the user sees only "hospitals, emergency department not confirmed", always below
  the emergency numbers (112 / 108). This is why the design never treats a hospital as an
  emergency department without explicit data.
- **Cities are well covered and rural districts are not.** In the four rural districts, a
  matching specialist comes first for only 5-32% of points; otherwise the app can offer only a
  hospital. 4-5% of points in Barmer and Kalahandi have nothing within 25 km. The rural boxes
  hold only 891-3,104 places of any kind, so the data itself is thin. Reference points follow
  where places are, so even these numbers overstate rural access.
- **Name keywords agree with categories when they fire** (precision 81%) but rarely fire (recall
  16%). That is the intended trade-off: a wrong "name suggests cardiologist" is worse than none.
  General physician (54%) is the weakest. Words like "polyclinic" are ambiguous in India.
- **Indian "hospitals" are not Berlin's hospitals.** Delhi has 4,075 places categorised as
  hospitals; Berlin has 567. Many Indian entries are small nursing homes. The data cannot tell
  them apart, which is another reason the app says "call ahead".

Licence check: 839 records (1-3% per region) were dropped because one of their sources is
Apache-2.0 rather than CDLA-Permissive-2.0, as the pre-registered rule says. Apache-2.0 is also
permissive, so a future version could accept it.

## Disclosed change before the audit ran

Inspecting the first extract, before computing any audit metric, showed that Overture files
`doctors_office` under `diagnostics_imaging_or_lab_service`. The v1 exclusion rule therefore
removed every doctor's office with the labs (Berlin: 9,314 facilities instead of 13,949).
Knowledge map v2 keeps doctors' offices and flags unmapped specialties. The extracts were
rebuilt and the audit run once, on v2 (EVALUATION.md §3d). Regression tests pin both fixes.

## Limitations

- The live default provider (Overpass) was never exercised against the real service.
- Straight-line distance, not travel time; no traffic, roads or rivers.
- Map data does not confirm that a place exists today, is staffed, or has the department.
- Overture's categories come from business listings and are themselves noisy, so the name
  keyword "precision" is agreement, not accuracy.
- India's public holidays are unknown to the opening-hours parser; affected facilities carry a
  caveat instead.

## Verification

- `make check`: ruff, `mypy --strict` and 524 tests pass (61 new for Phase 6).
- The Phase 6 tests cover:
  - every provider with fake transports, including fallback order and errors that never
    contain coordinates;
  - opening-hours cases: time zones, overnight hours, unparseable strings, "unknown" rules
    and the holiday caveat;
  - the ranking rules for each urgency level;
  - the time budget, provider bugs, and widening the search once;
  - a property test that coarsening loses no facility;
  - an end-to-end audit on a tiny synthetic extract.
- The audit ran at a clean commit (`4c02a69`); the report records it. The extract files were
  built earlier with the same knowledge map (v2). The report pins them by SHA-256, so a
  rebuilt extract that differs is detectable. Re-running the audit gave identical numbers.

## Reproducing

```bash
make facilities        # downloads ~220 MB of Overture row groups from S3, builds extracts
```
```bash
make eval-facilities   # ~7 minutes on 4 CPU cores -> eval/reports/phase6/
```

## Next: Phase 7, web UI

FastAPI backend plus a mobile-first frontend. It shows the fixed disclaimer and the emergency
numbers first, renders the triage result before the facility list, shows a cloud-mode banner,
offers a printable doctor summary, and has no telemetry.
