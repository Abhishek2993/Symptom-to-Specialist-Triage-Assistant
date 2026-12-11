"""Markdown report + figure for the Phase 5 evaluation (explanations and ablation)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from triage.evaluation.report import INK, INK_2, SURFACE, SYNTHETIC_BANNER, _pct, _style

ARM_LABEL = {
    "classical": "Classical (LightGBM)",
    "classical_rules": "Classical + red flags",
    "llm_only": "LLM only",
    "llm_only_rules": "LLM only + red flags",
    "hybrid_no_rules": "Hybrid, no red flags",
    "hybrid": "Hybrid (classical + red flags + LLM)",
}
REASON_LABEL = {
    "not_entailed": "not supported by the cited passage (NLI)",
    "no_citation": "no citation",
    "unknown_source": "cites a source it was not given",
    "empty": "empty",
    "too_long": "too long",
    "diagnosis": "states a diagnosis",
    "treatment": "treatment or medication",
    "reassurance": "reassurance",
    "care_advice": "advice on seeking care",
}
BLUE = "#2a78d6"


def plot_arms(payload: Mapping[str, Any], path: Path) -> None:
    arms = [a for a in ARM_LABEL if a in payload["arms"]][::-1]
    labels = [ARM_LABEL[a] for a in arms]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, key, title in (
        (axes[0], "under", "Under-triage (%)"),
        (axes[1], "over", "Over-triage (%)"),
    ):
        values = [100 * payload["arms"][a][key]["value"] for a in arms]
        lows = [100 * payload["arms"][a][key]["low"] for a in arms]
        highs = [100 * payload["arms"][a][key]["high"] for a in arms]
        y = range(len(arms))
        ax.barh(y, values, height=0.56, color=BLUE, edgecolor=SURFACE, linewidth=2)
        ax.errorbar(
            values,
            y,
            xerr=[
                [v - lo for v, lo in zip(values, lows, strict=True)],
                [hi - v for v, hi in zip(values, highs, strict=True)],
            ],
            fmt="none",
            ecolor=INK_2,
            elinewidth=1,
            capsize=2,
        )
        for yi, (v, hi) in enumerate(zip(values, highs, strict=True)):
            ax.annotate(
                f"{v:.1f}",
                (hi, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=8,
            )
        _style(ax, title, "", "")
        ax.set_yticks(list(y), labels)
        ax.set_xlim(0, max(5.0, max(highs) * 1.25))
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        f"Triage by arm, {payload['n_patients']} {payload['split']} patients (95% CI)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _p(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _per_condition(records: Sequence[Mapping[str, Any]]) -> list[tuple[str, int, int, str]]:
    rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        rows[r["condition"]].append(r)
    out = []
    for name, items in rows.items():
        scores = [
            s["entailment"] for r in items for s in r["sentences"] if s["entailment"] is not None
        ]
        explained = sum(r["status"] == "explained" for r in items)
        mean = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        out.append((name, len(items), explained, mean))
    return sorted(out, key=lambda row: (row[2] / row[1], row[0]))


def _example(record: Mapping[str, Any]) -> list[str]:
    cites = {c["label"]: c for c in record["citations"]}
    lines = [
        f"- **{record['condition']}**"
        + (" (the true condition)" if record["is_true_condition"] else "")
        + f": {record['status']}, support rank {record['support_rank']}"
    ]
    for s in record["sentences"]:
        mark = "kept" if s["kept"] else f"removed: {REASON_LABEL.get(s['reason'], s['reason'])}"
        score = "" if s["entailment"] is None else f", entailment {s['entailment']:.2f}"
        lines.append(f'  - "{s["text"]}" [{", ".join(s["sources"])}] ({mark}{score})')
    for label, c in cites.items():
        lines.append(f"  - {label}: {c['title']} / {c['section']} ({c['licence']}). {c['url']}")
    if record["matched_symptoms"]:
        lines.append(f"  - Matched symptoms: {'; '.join(record['matched_symptoms'])}")
    if record["warning"]:
        lines.append(f'  - Verified warning sign: "{record["warning"]["quote"]}"')
    elif record["warning_rejected"]:
        lines.append(f"  - Proposed warning rejected: {record['warning_rejected']}")
    return lines


def render(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    ex = payload["explanations"]
    llm = payload["llm"]
    synthetic = payload["evaluation_provenance"].get("synthetic_data", False)
    out: list[str] = [f"# LLM explanations and ablation: {payload['name']}", ""]
    if synthetic:
        out += [SYNTHETIC_BANNER, ""]
    if payload["split"] != "test":
        out += [
            "> [!NOTE]",
            f"> **Development run on {payload['n_patients']} {payload['split']} patients.** Used "
            "to develop prompts and guards; not a result.",
            "",
        ]
    out += [
        "Protocol: `docs/EVALUATION.md` §3c. 95% bootstrap CIs in brackets.",
        "",
        f"- Patients: **{payload['n_patients']}** {payload['split']} adults (a seeded subsample of "
        f"the Phase 3 sample), {payload['max_questions']} information-gain questions each "
        f"({payload['mean_answers_known']:.1f} answers known on average, including the "
        "complaint).",
        f"- LLM: `{llm['model']}` via {llm['provider']} "
        f"({'local' if llm['local'] else 'NOT local'}), "
        f"digest `{(llm['model_digest'] or '')[:19]}`; "
        f"weights {payload['model_source'].get('gguf', '?')} "
        f"(sha256 `{payload['model_source'].get('sha256', '?')[:16]}...`, "
        f"{payload['model_source'].get('licence', '?')}). Temperature 0, fixed seed.",
        f"- Faithfulness check: `{payload['nli']['repo']}` @ `{payload['nli']['revision'][:7]}`, "
        f"premises `{payload['nli'].get('premises', 'premises-v1')}`, "
        f"entailment threshold {payload['settings']['entailment_threshold']}.",
        f"- Prompts: `{payload['prompts']['explain']}`, `{payload['prompts']['llm_only']}`. "
        f"Cache: {payload['cache']['hits']} hits, {payload['cache']['new_calls']} new calls.",
        "",
        "## 1. Triage and differential by arm",
        "",
        "| Arm | Top-1 | Top-3 | Under-triage | Dangerous under | Emergency sensitivity "
        "| Over-triage | Specialist match |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, label in ARM_LABEL.items():
        a = payload["arms"].get(arm)
        if a is None:
            continue
        out.append(
            f"| {label} | {_pct(a['top1'])} | {_pct(a['top3'])} | {_pct(a['under'])} | "
            f"{_pct(a['dangerous_under'])} | {_pct(a['emergency_sensitivity'])} | "
            f"{_pct(a['over'])} | {_pct(a['specialist_match'])} |"
        )
    errors = payload["llm_only_errors"]
    n_err = sum(errors.values())
    out += [
        "",
        "![Under- and over-triage by arm](triage_arms.png)",
        "",
        f"- Reference urgency: {payload['reference_counts'][2]} EMERGENCY, "
        f"{payload['reference_counts'][1]} URGENT, {payload['reference_counts'][0]} ROUTINE.",
        f"- LLM only: {n_err} of {payload['n_patients']} answers unusable "
        f"({', '.join(f'{k}: {v}' for k, v in errors.items()) or 'none'}); counted as ROUTINE "
        "above (a system that returns nothing gives no urgency). Mean "
        f"{payload['llm_only_seconds'].get('mean', 0):.1f} s per patient.",
    ]
    answered = payload["arms"]["llm_only"].get("answered_only")
    if answered:
        out.append(
            f"- LLM only, usable answers only: under-triage {_pct(answered['under'])}, "
            f"over-triage {_pct(answered['over'])}."
        )
    esc = payload["escalation"]
    out += [
        f"- Hybrid escalation: {esc['patients_escalated']} patients had a verified warning sign; "
        f"the final level changed for {esc['level_changed_vs_classical_rules']} "
        f"(of which {esc['changed_and_was_under_triaged']} had been under-triaged and "
        f"{esc['changed_and_now_over_triaged']} are now over-triaged).",
        "",
        "## 2. Explanations",
        "",
        f"{ex['candidates']} candidate conditions ({ex['candidates_per_patient']:.2f} per patient: "
        f"probability of at least {payload['settings']['min_probability']}, at most "
        f"{payload['settings']['max_candidates']}).",
        "",
        "| Outcome | Candidates |",
        "|---|---|",
    ]
    status = ex["status"]
    why = ex["insufficient_reasons"]
    for key, label in (
        ("explained", "Explained, with citations"),
        (
            "insufficient:weak_support",
            "Insufficient: sources do not match the symptoms (no LLM call)",
        ),
        (
            "insufficient:all_sentences_removed",
            "Insufficient: every sentence removed by the checks",
        ),
        ("no_source", "No source for this condition"),
        ("llm_failed", "LLM failed (unreachable or invalid output)"),
    ):
        count = why.get(key.split(":")[1], 0) if ":" in key else status.get(key, 0)
        out.append(f"| {label} | {count} |")
    out += [
        "",
        f"- Explained: **{_p(ex['explained_true_condition'])}** of candidates that are the true "
        f"condition, {_p(ex['explained_other_candidates'])} of the others.",
        "",
        f"**Sentences:** {ex['sentences_written']} written in {ex['llm_calls']} LLM calls; "
        f"**{ex['sentences_kept']} kept**.",
        "",
        "| Removed because | Sentences |",
        "|---|---|",
    ]
    for reason, count in sorted(ex["removed_by_reason"].items(), key=lambda kv: -kv[1]):
        out.append(f"| {REASON_LABEL.get(reason, reason)} | {count} |")
    out += [
        "",
        f"- **Raw faithfulness** (before any removal, sentences with a valid citation, n = "
        f"{ex['n_checked']}): {_p(ex['raw_entailed'])} entailed by their cited passages; "
        f"{_p(ex['raw_contradicted'])} contradicted.",
        f"- Explanations where every sentence passed: {_p(ex['explanations_fully_kept'])}; "
        f"mean kept sentences per LLM call: {ex['kept_sentences_mean'] or 0:.2f}.",
        f"- Matched symptoms per explanation: {ex['matched_symptoms_mean'] or 0:.2f} "
        "(restricted by the output schema to the patient's own answers).",
        f"- Warning signs: {ex['warnings_proposed']} proposed, **{ex['warnings_accepted']} "
        f"verified** against the passage; rejected: "
        f"{', '.join(f'{k} {v}' for k, v in ex['warning_rejections'].items()) or 'none'}.",
        f"- Time per explanation (CPU): mean {ex['llm_seconds'].get('mean', 0):.1f} s, median "
        f"{ex['llm_seconds'].get('median', 0):.1f} s, 95th percentile "
        f"{ex['llm_seconds'].get('p95', 0):.1f} s. Retried after invalid output: "
        f"{ex['attempts_over_one']}.",
        "",
        "## 3. By condition",
        "",
        "| Condition | Candidates | Explained | Mean entailment of written sentences |",
        "|---|---:|---:|---:|",
    ]
    for name, total, explained, mean in _per_condition(records):
        out.append(f"| {name} | {total} | {explained} | {mean} |")
    out += ["", "## 4. Examples", ""]
    explained_examples = [r for r in records if r["status"] == "explained"][:3]
    removed_examples = [r for r in records if any(not s["kept"] for s in r["sentences"])][:3]
    for record in explained_examples + [r for r in removed_examples if r not in explained_examples]:
        out += _example(record)
    out += [
        "",
        "## 5. How to read these numbers",
        "",
        "- DDXPlus is synthetic and simulated patients answer perfectly. The classical arms are an "
        "upper bound; the LLM-only arm sees the same answers as text.",
        "- The NLI check is an automatic proxy, strict about paraphrase and blind to medical "
        "nuance. The blind human annotation (`annotation/`) is the check on the check.",
        "- Explanations are generated for every patient's candidates, including patients a red "
        "flag sends to the emergency department (the app itself skips the LLM for them), so "
        "the explanation quality covers all conditions.",
        "- A small local model on a CPU was used so the run is reproducible on a laptop. Larger "
        "models may write better explanations; the guards and the evaluation stay the same.",
        "",
        "## Provenance",
        "",
        "```json",
        json.dumps(payload["evaluation_provenance"], indent=2),
        "```",
        "",
    ]
    return "\n".join(out)


def write_llm_report(
    payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]], out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    plot_arms(payload, out_dir / "triage_arms.png")
    (out_dir / "report.md").write_text(render(payload, records), encoding="utf-8")
