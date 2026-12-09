"""Markdown report + figures for the interactive (questionnaire) evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from triage.evaluation.report import (
    INK,
    INK_2,
    MUTED,
    SURFACE,
    SYNTHETIC_BANNER,
    _confusion_table,
    _pct,
    _style,
)

# Validated palette (CVD ΔE ≥ 9.2); aqua is < 3:1 on the surface, so every plotted value also
# appears in a table, and each policy has its own marker shape.
POLICY_STYLE = {
    "information_gain": ("#2a78d6", "o", "Information gain"),
    "fixed_order": ("#eb6834", "s", "Fixed order"),
    "random": ("#1baf7a", "^", "Random"),
}
PRIMARY_MODEL = "lightgbm"


def _policy(name: str) -> tuple[str, str, str]:
    return POLICY_STYLE.get(name, (INK, "o", name))


def plot_accuracy(payload: Mapping[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    steps = list(range(payload["max_questions"] + 1))
    for ax, key in zip(axes, ("top1", "top3"), strict=True):
        for name, by_model in payload["curves"].items():
            color, marker, label = _policy(name)
            ys = [100 * v for v in by_model[PRIMARY_MODEL][key]]
            ax.plot(
                steps, ys, "-", color=color, linewidth=2, marker=marker, markersize=5, label=label
            )
        _style(
            ax,
            key.replace("top", "Top-") + " accuracy",
            "Questions asked",
            "Accuracy (%)" if key == "top1" else "",
        )
        ax.set_ylim(0, 102)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.suptitle(
        "Differential accuracy as the questionnaire proceeds (LightGBM)",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_triage(payload: Mapping[str, Any], path: Path) -> None:
    policy = (
        "information_gain"
        if "information_gain" in payload["curves"]
        else next(iter(payload["curves"]))
    )
    curve = payload["curves"][policy][PRIMARY_MODEL]
    steps = list(range(payload["max_questions"] + 1))
    flags_only = payload["red_flags"]["flags_only"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=150, sharey=False)
    fig.patch.set_facecolor(SURFACE)
    panels = (("under", "Under-triage"), ("over", "Over-triage"))
    for ax, (key, title) in zip(axes, panels, strict=True):
        ax.plot(
            steps,
            [100 * v for v in curve[f"{key}_model"]],
            "-",
            color="#2a78d6",
            linewidth=2,
            marker="o",
            markersize=5,
            label="Model only",
        )
        ax.plot(
            steps,
            [100 * v for v in curve[f"{key}_combined"]],
            "-",
            color="#eb6834",
            linewidth=2,
            marker="s",
            markersize=5,
            label="Model + red flags",
        )
        ax.axhline(
            100 * flags_only[key]["value"],
            color=MUTED,
            linewidth=1.5,
            linestyle=":",
            label="Red flags only",
        )
        _style(ax, title, "Questions asked", "Share of patients (%)" if key == "under" else "")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.suptitle(
        f"Triage errors as the questionnaire proceeds ({_policy(policy)[2]}, LightGBM)",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def render(payload: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    k_max = payload["max_questions"]
    out: list[str] = []
    if payload["evaluation_provenance"]["synthetic_data"]:
        out.append(SYNTHETIC_BANNER)
    n_ref = payload["reference_counts"]
    out += [
        f"# Interactive evaluation: {payload['name']}",
        "",
        "Simulated patients from the DDXPlus test split go through the whole flow: red-flag "
        "screening, then an adaptive questionnaire answered truthfully from their record, then "
        "the Phase 2 models and urgency policy after every question. Protocol: "
        "`docs/EVALUATION.md` §3a. 95% bootstrap CIs in brackets.",
        "",
        f"- Patients: **{payload['n_patients']:,}** adults sampled at random from "
        f"{payload['n_test_adults']:,} test adults. Reference urgency: {n_ref[2]:,} EMERGENCY, "
        f"{n_ref[1]:,} URGENT, {n_ref[0]:,} ROUTINE.",
        f"- Budget: {k_max} questions after the chief complaint (age, sex and the complaint are "
        "known at step 0).",
        "",
        f"## 1. Headline: after {k_max} questions, with red flags",
        "",
        "| Policy | Model | Top-1 | Top-3 | Under-triage | Emergency sensitivity | Over-triage |",
        "|---|---|---|---|---|---|---|",
    ]
    for policy, result in payload["results"].items():
        for model, block in result["models"].items():
            s = block["at_steps"][str(k_max)]
            t = s["with_red_flags"]
            out.append(
                f"| {_policy(policy)[2]} | {labels.get(model, model)} | {_pct(s['top1'])} | "
                f"{_pct(s['top3'])} | "
                f"**{_pct(t['under'])}** | {_pct(t['emergency_sensitivity'])} | {_pct(t['over'])} |"
            )
    out += [
        "",
        "![Accuracy vs questions](accuracy_vs_questions.png)",
        "",
        "## 2. Accuracy by number of questions (LightGBM)",
        "",
    ]
    steps = payload["report_steps"]
    out += [
        "| Policy | " + " | ".join(f"Top-1 @ {k}" for k in steps) + " |",
        "|---|" + "---|" * len(steps),
    ]
    for policy, result in payload["results"].items():
        block = result["models"][PRIMARY_MODEL]["at_steps"]
        out.append(
            f"| {_policy(policy)[2]} | "
            + " | ".join(_pct(block[str(k)]["top1"]) for k in steps)
            + " |"
        )
    ig = (
        "information_gain"
        if "information_gain" in payload["results"]
        else next(iter(payload["results"]))
    )
    block = payload["results"][ig]["models"][PRIMARY_MODEL]["at_steps"][str(k_max)]
    flags = payload["red_flags"]
    out += [
        "",
        f"## 3. What the red-flag layer adds ({_policy(ig)[2]}, LightGBM, {k_max} questions)",
        "",
        "| Arm | Under-triage | Dangerous under-triage | Emergency sensitivity | Over-triage |",
        "|---|---|---|---|---|",
    ]
    for arm, t in (
        ("Red flags only", flags["flags_only"]),
        ("Model only", block["model_only"]),
        ("Model + red flags", block["with_red_flags"]),
    ):
        out.append(
            f"| {arm} | {_pct(t['under'])} | {_pct(t['dangerous_under'])} | "
            f"{_pct(t['emergency_sensitivity'])} | {_pct(t['over'])} |"
        )
    out += [
        "",
        "![Triage vs questions](triage_vs_questions.png)",
        "",
        "Model + red flags, urgency confusion matrix:",
        "",
    ]
    out += _confusion_table(block["with_red_flags"]["confusion"])
    out += [
        "",
        f"Red flags derived from DDXPlus records: {len(flags['mapped_findings'])} of "
        f"{len(flags['mapped_findings']) + len(flags['unmapped_findings'])} findings have a "
        "DDXPlus "
        f"equivalent (`knowledge/ddxplus_redflag_map.yaml`). Share of patients flagged: "
        f"{100 * flags['share_flagged']['EMERGENCY']:.1f}% EMERGENCY, "
        f"{100 * flags['share_flagged']['URGENT']:.1f}% URGENT. Screening effort: "
        f"{flags['screening_steps_mean']:.1f} steps on average "
        f"(max {flags['screening_steps_max']}).",
        "",
        "| Rule | Patients fired |",
        "|---|---:|",
    ]
    out += [f"| {rule} | {count:,} |" for rule, count in flags["rule_counts"].items()]
    by_condition = payload["results"][ig]["models"][PRIMARY_MODEL]["emergency_by_condition"]
    out += [
        "",
        "## 4. Emergency sensitivity by condition (model + red flags)",
        "",
        "| Condition (reference EMERGENCY) | Patients | Flagged EMERGENCY |",
        "|---|---:|---:|",
    ]
    for condition, v in sorted(by_condition.items(), key=lambda kv: kv[1]["emergency_sensitivity"]):
        out.append(f"| {condition} | {v['n']:,} | {100 * v['emergency_sensitivity']:.1f}% |")
    out += ["", "## 5. Example question sequences (information gain)", ""]
    for example in payload["examples"].get(ig, []):
        out.append(f"- **{example['pathology']}**, complaint: *{example['complaint']}*")
        out += [f"  {i + 1}. {q}" for i, q in enumerate(example["asked"])]
    out += [
        "",
        "## 6. Stopping",
        "",
        "| Policy | Mean questions | Stop reasons |",
        "|---|---:|---|",
    ]
    for policy, result in payload["results"].items():
        reasons = ", ".join(f"{k}: {v:,}" for k, v in result["stop_reasons"].items())
        out.append(f"| {_policy(policy)[2]} | {result['mean_questions']:.1f} | {reasons} |")
    out += [
        "",
        "## 7. How to read these numbers",
        "",
        "- Simulated patients answer every question truthfully and consistently with a synthetic "
        "generator. Real people answer vaguely, inconsistently and sometimes wrongly. These "
        "numbers "
        "are an upper bound on questionnaire performance, not an estimate of it.",
        '- Red flags with no DDXPlus equivalent are answered "no" for every simulated patient, so '
        "rules depending only on them never fire here.",
        "- The reference urgency per condition is the author's draft, pending clinician review.",
        "",
        "## Provenance",
        "",
        "```json",
        json.dumps(
            {
                "training": payload["training_provenance"],
                "evaluation": payload["evaluation_provenance"],
            },
            indent=2,
        ),
        "```",
        "",
    ]
    return "\n".join(out)


def write_interactive_report(
    payload: Mapping[str, Any], out: Path, *, labels: Mapping[str, str]
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_accuracy(payload, out / "accuracy_vs_questions.png")
    plot_triage(payload, out / "triage_vs_questions.png")
    (out / "report.md").write_text(render(payload, labels))
