# Reconstruction note (Phases 0–3)

**What happened.** Phases 0–3 were first developed in an ephemeral cloud workspace with no
remote repository attached. The workspace was replaced before the history was pushed, and the
local copy (a git bundle) could not be recovered. The code, rules, tests and documentation were
then rebuilt from the full working log of that development, and every evaluation was re-run.

**What this means for the history.** The four commits for Phases 0–3 in this repository are
*reconstructed*: one commit per phase, created on the reconstruction date, not on the dates the
work was originally done. Commit messages say so. Files are grouped into the phase that introduced them, in
their final (end of Phase 3) form, so only the last reconstructed commit is guaranteed to pass
`make check`; the intermediate commits show which files each phase added. Evaluation reports
are committed separately, after the code, so that their provenance records a clean commit.

## How the rebuild was checked

| Check | Result |
|---|---|
| Rules files (`rules/*.yaml`) | Restored verbatim from the log. |
| Documentation (`docs/`, `README.md`, `CORPUS_SOURCES.md`, `rules/*.md`) | Restored verbatim by replaying every recorded write and edit, in order. Results tables were then updated to the re-run numbers (below). |
| Source code and tests | Rewritten from the log; lint, `mypy --strict` and the test suite pass. Test count differs slightly from the original (365 + real-data tests vs. 371), because a few tests were merged. |
| DDXPlus data | Re-downloaded; SHA-256 of all five files identical to the original lock file. |
| Models and reports | Retrained and re-evaluated from scratch with the same configs and seeds (see below). |

## Differences in the re-run results

LightGBM training is deterministic for a fixed seed, data and library version, but the original
run used uncommitted code (its provenance records `"dirty": true`), and library versions may have
moved. The re-run is therefore checked against the original numbers rather than assumed equal.
The comparison is in the table below; any difference larger than the confidence interval is
explained there.

<!-- RESULTS-COMPARISON -->

Provenance of the re-run: each report's `metrics.json` records the code commit, config hash,
data lock hash and library versions. Training ran before the reconstructed commits existed, so
the training provenance records the commit as `unknown`; the evaluation provenance records the
reconstructed commit.
