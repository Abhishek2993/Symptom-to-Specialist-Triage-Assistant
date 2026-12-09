# Phase 0: setup and data (done)

## What was built

- **Project tooling:** `uv`-managed package (`src/` layout), `ruff` (lint + format, incl.
  bandit rules), `mypy --strict` with the pydantic plugin, `pytest` with coverage, a `Makefile`,
  and GitHub Actions CI on Python 3.11 and 3.12.
- **`triage.data.ddxplus`:** a typed loader for the DDXPlus release.
  - Evidence and condition definitions are validated pydantic models.
  - Patients stream lazily from the upstream `.zip` files without extracting them to disk.
  - Evidence tokens are parsed as binary, categorical (code or integer scale) or multi-choice.
  - List columns are parsed with `ast.literal_eval`, so untrusted data is never executed.
  - Validation covers the definitions' cross-references and each patient's consistency
    (unknown codes, illegal values, repeated categorical answers, initial evidence, the
    differential summing to 1).
- **`triage.data.download`:** downloads from the figshare API and verifies each file twice,
  against the MD5s figshare publishes and against a committed lock file (size, MD5, SHA-256).
  Downloads are atomic (`.part` file, then rename) and skip files that already match.
- **`triage.data.report`:** an integrity check plus descriptive statistics written as a
  Markdown report: splits, age bands, sex, severity, and per-pathology counts with the adult
  share. The adult share is what justifies the adults-only scope.
- **`knowledge/conditions.yaml`:** maps all 49 pathologies to a primary specialist and
  alternatives, and flags the paediatric-predominant ones. It is a **draft** that needs clinician
  review, and its pathology names must still be checked against the real release.
- **`triage.domain`:** an ordered `Urgency` enum (so `max` means "most urgent") and a
  `Specialist` enum.
- **Docs:** PLAN, INTENDED_USE (with the EU MDR Rule 11 IIa-vs-IIb argument), RISK_ANALYSIS
  (12 hazards), DATA_FLOW, three ADRs, the DDXPlus data card, and CORPUS_SOURCES with licence
  caveats.

## Tests

56 tests pass and 2 are skipped; line + branch coverage is 94%. The tests use a **synthetic**
fixture in DDXPlus format (`tests/fixtures/ddxplus_mini/`), so CI never needs the real dataset.

The two skipped tests carry the `real_data` marker. They check the condition map and the
definition counts against the real release and run once it is on disk:

```bash
uv run pytest -m real_data
```

## Not done in this phase, and why

- **The real dataset was not downloaded.** The development sandbox's network policy blocks
  figshare. To finish Phase 0 on your machine:

  ```bash
  make data-lock
  make data-report
  uv run pytest -m real_data
  git add manifests/ddxplus_en.lock.json eval/reports/data/
  git commit -m "Add DDXPlus lock file and data report"
  ```

- If `pytest -m real_data` reports name mismatches, fix the names in
  `knowledge/conditions.yaml` to match `release_conditions.json`. "Larygospasm" in particular
  was written from memory of the release's spelling.

## Next: Phase 1, the red-flag engine

- A canonical symptom vocabulary: the DDXPlus evidence codes plus red-flag-only items
  (BE-FAST signs, severe bleeding, self-harm thoughts).
- `rules/red_flags.v1.yaml` with a schema of id, level, logic (all/any/not), source, rationale
  and action.
- A pure-function engine and the fixed screening checklist.
- A keyword trip-wire that triggers a confirmation question.
- A crisis-line action for self-harm.
- Tests: positive, negative and boundary cases for every rule, plus a property test that adding
  findings never lowers urgency.
