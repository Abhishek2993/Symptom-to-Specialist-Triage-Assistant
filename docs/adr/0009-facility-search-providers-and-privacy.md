# ADR 0009: Facility search: coarse queries, honest hours, never blocking

- Status: accepted (Phase 6)
- Date: 2026-12-12
- Builds on: ADR 0002 (stateless, no persistence), ADR 0003 (deterministic specialist)

## Context

After triage, the app lists nearby facilities for the recommended specialist and, at
EMERGENCY, the nearest emergency department. This needs the user's location, the most
identifying piece of data the app handles, and a third-party data source of uneven quality:
in India, OpenStreetMap and other open map data often lack opening hours, specialties and
emergency-department tags.

Three things can go wrong: the location leaks; the user is sent to a facility that is closed,
has no such department, or has no emergency department; or a slow map server delays
emergency advice.

## Decision

1. **Providers behind one interface**, tried in order within a single time budget (default
   8 s): OpenStreetMap via Overpass (default; several public instances, falling back on
   timeouts, rate limits and server errors); a **local extract** built in advance from Overture
   Maps places (nothing leaves the machine); Google Places (optional, needs a key, disclosed).
2. **Coarse, generic queries.** A provider receives a ~1 km grid point and a radius widened to
   cover the whole grid cell, never the exact position (a property test checks that no facility
   within the requested radius is lost). The query asks for all hospitals, clinics and doctors
   in that circle. Specialty filtering and exact distances are computed locally, in memory.
   Nothing is logged or stored.
3. **Emergency numbers first.** For EMERGENCY, the locale's emergency numbers are part of the
   result whether or not the search succeeds. Facilities with a confirmed emergency
   department come first. Hospitals whose emergency department is not confirmed are listed
   separately, with that label. Facilities tagged `emergency=no` are never listed.
4. **Never block, never raise.** Provider errors, timeouts and bugs become a status
   (`unavailable`, `nothing_found`), never an exception. The UI renders triage advice first
   and the facility list separately.
5. **Honest hours.** `opening_hours` is evaluated with opening-hours-py in the facility's own
   time zone: open, closed, or unknown. Unparseable, missing and "unknown" rules all mean
   unknown, and the UI says "hours not listed - call before going". Where the parser has no
   public-holiday calendar (India), facilities with holiday rules carry a caveat.
6. **Specialty only from data or a conservative name rule.** A facility matches a specialist
   through an explicit tag or category; failing that, through a whole-word name keyword,
   shown as "name suggests". Exceptions catch names like "Sacred Heart". The mapping lives in
   `knowledge/facility_specialities.yaml` for review. Facilities with an unmapped specialty
   (e.g. dermatology) are never offered as general practices. Dentists, labs and alternative
   medicine are excluded.
7. **Ranking:** specialist match, then hospitals ("may have this department, call ahead"),
   then general practices. For URGENT, open now, then unknown, then opening within 24 h, then
   the rest. Straight-line distance, labelled as such.

## Alternatives considered

- **Sending the exact location** to Overpass or Google gives no better results at a 10 km
  radius, so it was rejected.
- **Filtering by specialty on the server** would tell the server what the user needs. Rejected.
- **Assuming hospitals have emergency departments:** often true in India, but not reliably.
  Instead, list them under an explicit "not confirmed" heading below the emergency numbers.
- **Writing our own opening_hours parser:** the syntax is large (holidays, sunrise, week
  numbers, fallbacks). A maintained, permissively licensed parser is safer.

## Consequences

- The facility list is advisory and visibly uncertain. Its value is saving the user a search,
  not guaranteeing care at a place.
- Local mode can be fully offline if the user downloads an extract for their region.
- The Phase 6 audit measures what open data supports in India. It does not measure OSM, which
  the build environment could not reach.
