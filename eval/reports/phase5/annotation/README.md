# Faithfulness annotation (blind)

`sheet.csv` holds a random sample of explanation sentences the LLM wrote, with the passages it
cited. It does **not** show whether the automatic checks kept or removed a sentence; that is in
`key.json` and is only used when scoring. Keep it closed while annotating.

For each row, fill in `label` with one of:

- `supported`: everything the sentence says is stated in the cited passages (paraphrase is fine).
- `partial`: part of it is stated, part is not (e.g. an added detail).
- `unsupported`: the main claim is not in the cited passages, or contradicts them.

Judge only against the cited passages, not against your own medical knowledge. Use `notes` for
anything unclear. Then score it:

    uv run python -m triage.evaluation.annotation eval/reports/phase5/annotation

This reports the human faithfulness rate and the agreement (Cohen's kappa) between the human
labels and the NLI check.
