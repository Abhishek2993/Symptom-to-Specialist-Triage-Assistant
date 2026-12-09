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
| Source code and tests | Rewritten from the log; lint, `mypy --strict` and the test suite pass (369 tests at the end of Phase 3 vs. 371 originally; a few tests were merged). |
| DDXPlus data | Re-downloaded; SHA-256 of all five files identical to the original lock file. |
| Models and reports | Retrained and re-evaluated from scratch with the same configs and seeds (see below). |

## Differences in the re-run results

LightGBM training is deterministic for a fixed seed, data and library version, but the original
run used uncommitted code, and library versions may have moved. The re-run was therefore
checked against the original numbers rather than assumed equal:

| Result (LightGBM unless noted) | Original | Re-run |
|---|---|---|
| Phase 2, top-1, 100% / 25% / 10% of questions answered (109,938 test adults) | 99.7% / 85.5% / 63.4% | 99.7% / 85.5% / 63.4% |
| Phase 3, information gain, top-1 after 4 / 12 questions | 93.2% / 99.0% | 93.2% / 99.0% |
| Phase 3, fixed order / random, top-1 after 12 questions | 94.2% / 54.2% | 94.2% / 54.2% |
| Phase 3, red flags only: under-triage / emergency sensitivity / over-triage | 6.9% / 84.9% / 41.6% | 6.9% / 84.9% / 41.6% |
| Phase 3, model only: under-triage / over-triage | 0.3% / 0.9% | 0.3% / 0.9% |
| Phase 3, model + red flags: under-triage / emergency sensitivity / over-triage | 0.0% / 100% (596/596) / 41.9% | 0.0% / 100% (596/596) / 41.9% |

Every headline number is reproduced exactly. The re-run reports replace the original ones in
`eval/reports/phase2/` and `eval/reports/phase3/`.

Provenance of the re-run: each report's `metrics.json` records the code commit, config hash,
data lock hash and library versions. Both evaluations ran from a clean checkout of commit
`b4b2e44` (`"dirty": false`). The training provenance records the same commit but
`"dirty": true`: the models were trained from that commit's code while uncommitted Phase 4 work
(new dependencies, two new path constants) was in the working tree. None of it touches the
training code.
