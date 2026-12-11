# Phase 5: LLM explanations, hybrid reasoning, faithfulness evaluation (done, with real results)

Reports:
- [`eval/reports/phase5/report.md`](../../eval/reports/phase5/report.md): the pre-registered
  test run (300 test patients, faithfulness checker `premises-v1`).
- [`eval/reports/phase5/checker_v2/report.md`](../../eval/reports/phase5/checker_v2/report.md):
  the same LLM outputs re-scored with the corrected checker (`premises-v2`). **Post hoc**; see
  Finding 3.
- `eval/reports/phase5/dev/` and `checker_v2/dev/`: development runs on 20 *validation* patients.

Protocol, committed before the test run: [EVALUATION.md §3c](../EVALUATION.md). Design:
[ADR 0008](../adr/0008-llm-explains-never-decides.md), "the LLM explains, never decides".

## What was built

| Module | What it does |
|---|---|
| `llm/` | Provider interface (`LLMClient`), Ollama client (default, loopback only), OpenAI-compatible client (cloud, key read from the environment at call time), factory, evaluation-only cache keyed by model digest + request. Errors carry the HTTP status, never request content. |
| `reasoning/hybrid.py` | Combines the parts. Differential = classifier; urgency = red flags + risk-weighted classifier urgency; specialist = condition map. The LLM only explains candidates (p ≥ 0.05, at most 4) and may raise urgency by **one** level, only through a verified warning sign. A red-flag EMERGENCY skips the LLM entirely. |
| `reasoning/llm_only.py` | The "LLM only" ablation arm: the LLM picks 3 of the 49 conditions and an urgency from the same answers (enum-constrained JSON). |
| `explain/prompts.py` | Prompt `explain-v2` and the JSON schema. The LLM sees DDXPlus's controlled wording and vetted passages only, never free text typed by a user. `matched_symptoms` is restricted by the schema to the patient's own answers. |
| `explain/guards.py` | Rule-based sentence filters: citation present and valid, no diagnosis ("you have"), no treatment advice, no reassurance, no care advice (the app gives that, not the LLM), ≤ 400 characters. Warning-sign verification: the quote must occur word for word in the cited passage, in a sentence with an urgency cue, about a symptom the patient reported. |
| `explain/nli.py` | Faithfulness check: `cross-encoder/nli-deberta-v3-small` (Apache 2.0, pinned revision, ONNX on the CPU). A sentence is kept only if some premise from its cited passages entails it with P ≥ 0.5. |
| `explain/explainer.py` | The pipeline per candidate: grounding support (Phase 4) → LLM → guards → NLI → warning verification. Outcomes: *explained*, *insufficient* (with the reason), *no source*, *LLM failed*. Anything short of *explained* is shown as "insufficient information - see a general physician". |
| `evaluation/llm_eval.py`, `llm_report.py`, `annotation.py` | `make eval-llm`: all arms on the same patients, explanation statistics, a blind annotation sheet and its scorer. |

## Results (300 test patients, 95% bootstrap CIs)

### Triage: the LLM changes nothing in the hybrid, and is poor on its own

| Arm | Top-1 | Under-triage | Emergency sensitivity | Over-triage | Specialist match |
|---|---|---|---|---|---|
| Classical + red flags | 98.7% | 0.0% | 100% | 46.0% [40.3, 52.0] | 76.3% |
| **Hybrid** (classical + red flags + LLM) | 98.7% | 0.0% | 100% | 46.0% | 76.3% |
| LLM only | 15.0% [11.3, 19.0] | 9.7% [6.3, 13.0] | 67.2% | 45.7% | 37.3% |
| LLM only + red flags | 15.0% | 2.7% [1.0, 4.7] | 93.8% | 61.0% | 37.3% |

- **Hybrid = classical + red flags, exactly.** The LLM proposed no warning sign for any patient,
  so the escalation path never fired. That is the intended failure mode (doing nothing), but it
  also means the escalation path is **untested on real outputs**. Its behaviour is covered only by
  unit and property tests (it can never lower urgency and can raise it at most one level).
- **LLM only** (Qwen3-4B, 4-bit, CPU) names the right condition first for 15% of patients, against
  98.7% for LightGBM on the same answers. It under-triages 9.7%, and 1.3% of patients are
  dangerously under-triaged (EMERGENCY called ROUTINE). The red-flag rules cut its under-triage to 2.7% but
  raise over-triage to 61%. All 300 answers were valid JSON. This is the strongest argument in
  the project for the architecture: a small LLM must not make the triage decision.
- Over-triage of 46% comes from the red-flag rules, as in Phase 3; Phase 5 did not change it.

### Explanations

| | Checker v1 (pre-registered) | Checker v2 (post hoc) |
|---|---|---|
| Candidates explained, with citations | 154 of 316 | 167 of 316 |
| True condition explained | 49.2% | 53.5% |
| Raw faithfulness (sentences entailed by their cited passage) | 61.4% | **70.6%** |
| Contradicted and not entailed | 3.9% | 5.3% |
| Sentences kept / written | 252 / 415 | 289 / 415 |
| Abstained: sources don't match the symptoms (no LLM call) | 109 | 109 |
| Abstained: every sentence removed | 42 | 29 |
| No source for the condition | 11 | 11 |

- Guards removed 3 sentences stating a diagnosis and 1 giving treatment. None were removed for
  reassurance or care advice.
- 22.7 s per explanation on average on a 4-core CPU (95th percentile 32.8 s).
- Contradiction rose slightly with v2 because each sentence now meets more, shorter premises.
  It counts only sentences that are *also* not entailed, and those are removed either way.

## Finding 1: the LLM explains, but cannot be trusted to decide

LLM-only accuracy (15% top-1) is far below the classifier. The hybrid design keeps every decision
(differential, urgency, specialist) out of the LLM, so its quality affects explanations only.
This was a design choice from Phase 0 (ADR 0003, 0008); Phase 5 measures why.

## Finding 2: the remaining unsupported sentences are real errors

After the checker fix, no rejected sentence is a near-verbatim copy of its source. In a random
sample of the 122 rejected sentences, almost all are one of two kinds:
- **the patient's own answers written in as facts about the condition** ("lung cancer pain may be
  described as a knife stroke", pain "located in the thyroid cartilage"). This is the failure
  prompt v2 was meant to stop; the 4B model still does it;
- **general-knowledge claims** the cited passage does not make.

The check removes them, at the cost of more "insufficient information" answers. A larger model
would probably write fewer of them; the checks would stay the same.

## Finding 3: the faithfulness checker itself had a defect (fixed, disclosed)

The test report showed sentences copied word for word from MedlinePlus scored as unsupported
(entailment 0.003). The cause is the NLI model, not the code. `nli-deberta-v3-small` scores a
sentence 0.99 against itself but 0.001 once two neighbouring sentences surround it.
`premises-v1` compared each sentence only with 3-sentence windows and whole passages, so it
never saw a sentence alone. 18 of the 159 rejected sentences (11%) were near-verbatim copies of
the cited passage.

What I did:
1. Committed the pre-registered result unchanged (`217a6bc`). It stays the primary result.
2. Fixed the checker (`premises-v2`, `eb27b7e`): windows of 1, 2 and 3 sentences. A unit test
   pins that every passage sentence is a premise on its own.
3. Re-scored the *same* cached LLM outputs: first validation (76% → 80%), then test
   (61.4% → 70.6%). No new LLM call, no prompt or threshold change; the triage tables are
   byte-identical.

The corrected checker is what the app uses. The 70.6% is a post-hoc number and is labelled as
such everywhere it appears.

## Human annotation (pending: please do this)

The automatic check is a proxy. `eval/reports/phase5/annotation/` holds 100 sentences drawn at
random, blind (the checker's verdict is in a separate `key.json`):

1. Open `sheet.csv`. For each row, read the sentence and its cited passages.
2. Fill `label` with `supported` (the passages say this), `partial` (part of it), or
   `unsupported`. Use `notes` freely. Don't open `key.json` first.
3. Score against both checkers:
   ```bash
   uv run python -m triage.evaluation.annotation eval/reports/phase5/annotation
   ```
   ```bash
   uv run python -m triage.evaluation.annotation eval/reports/phase5/annotation --key eval/reports/phase5/checker_v2/annotation/key.json
   ```
Commit the labelled sheet. Agreement (Cohen's kappa) between you and the checker is the number
that says how far to trust the 70.6%. A second annotator, ideally a clinician, would make it
much stronger.

## Limitations

- **Small model, CPU only.** Qwen3-4B at 4-bit was chosen so anyone can reproduce the run on a
  laptop. Explanation quality and LLM-only accuracy would likely improve with a larger model;
  the guards, checks and evaluation would not change.
- **300 patients.** The CIs are wide (e.g. over-triage ±6 points).
- **Escalation unexercised.** 0 warning signs were proposed, so the path is verified only by tests.
- **NLI is strict and literal.** It rejects some acceptable paraphrases and knows no medicine.
  The human annotation measures how much.
- **Weak support is common.** 109 of 316 candidates had sources that did not match the 12 known
  answers well enough, so no explanation was attempted (Phase 4's gate, applied unchanged).
- **Synthetic patients** answer perfectly; the classical arm is an upper bound.

## Verification

- `make check`: ruff, `mypy --strict` and the full test suite pass. New tests cover:
  - the providers, with fake transports;
  - each guard, with parametrised cases;
  - the explainer, with a scripted LLM: every outcome, retries, all sentences removed, warnings;
  - a hypothesis property test that the hybrid never lowers urgency, raises it by at most one
    level, and does not change the specialist below EMERGENCY;
  - a test that the explainer never logs health data.
- One test runs the real NLI model when it is cached (skipped otherwise).
- The cache key includes the model digest, so a different model never reuses old answers.

## Reproducing

The test run needs `make data`, `make train`, `make corpus` and a local Ollama server.

```bash
curl -L -o Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
```
```bash
sha256sum Qwen3-4B-Q4_K_M.gguf   # 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5
```
```bash
printf 'FROM ./Qwen3-4B-Q4_K_M.gguf\n' > Modelfile && ollama create triage-qwen3-4b -f Modelfile
```
```bash
make eval-llm   # pre-registered config; about 3 hours on a 4-core CPU without the cache
```
```bash
uv run python -m triage.evaluation.llm_eval --config configs/phase5_checker_v2.yaml
```

The pre-registered report was produced at commit `6f1eecb` (clean). After `eb27b7e`,
`make eval-llm` uses the corrected checker, so reproducing the v1 numbers exactly needs a checkout of
`6f1eecb`. The LLM cache (`data/cache/llm/`) is not in the repository; without it, Ollama
regenerates the same outputs at temperature 0 and a fixed seed, but bit-identical output across
Ollama versions and CPUs is not guaranteed.

## Next: Phase 6, facility finder

OpenStreetMap Overpass provider, `opening_hours` parsing, "hours unknown" shown honestly, and the
rule that an EMERGENCY result is never delayed by the facility search.
