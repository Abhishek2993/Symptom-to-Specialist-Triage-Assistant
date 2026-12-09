"""Markdown report + PNG figures from an evaluation payload (``metrics.json``)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from triage.evaluation.metrics import Estimate

# Reference palette (validated: CVD ΔE 24.7, contrast ≥ 3:1 on the light surface).
SERIES = {"naive_bayes": "#eb6834", "lightgbm": "#2a78d6"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
LEVELS = ("ROUTINE", "URGENT", "EMERGENCY")

SYNTHETIC_BANNER = """> [!WARNING]
> **SYNTHETIC DATA. These numbers are NOT results.** This report was produced from the
> synthetic DDXPlus-format test fixture (`triage.data.synthetic`) to check that the pipeline
> runs end to end. It says nothing about the performance of any model on DDXPlus or on
> patients. Do not quote, plot or commit it.
"""


def _est(d: Mapping[str, Any]) -> Estimate:
    return Estimate(float(d["value"]), float(d["low"]), float(d["high"]), int(d["n"]))


def _pct(d: Mapping[str, Any]) -> str:
    return _est(d).format(percent=True)


def _num(d: Mapping[str, Any]) -> str:
    return _est(d).format(percent=False)


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _figure() -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def plot_accuracy(payload: Mapping[str, Any], labels: Mapping[str, str], path: Path) -> None:
    """Small multiples (top-1 | top-3) so that converging lines never share label space."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    rates = sorted(payload["observation_rates"])
    for ax, k in zip(axes, ("top1", "top3"), strict=True):
        for name, by_rate in payload["results"].items():
            ys = [100 * by_rate[f"{r:g}"][k]["value"] for r in rates]
            ax.plot(
                [100 * r for r in rates],
                ys,
                "-",
                color=SERIES.get(name, INK),
                linewidth=2,
                marker="o",
                markersize=5,
                label=labels.get(name, name),
            )
        _style(
            ax,
            k.replace("top", "Top-") + " accuracy",
            "Questions answered (%)",
            "Accuracy (%)" if k == "top1" else "",
        )
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 102)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.suptitle(
        "Differential accuracy vs share of questions answered",
        x=0.02,
        ha="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_reliability(payload: Mapping[str, Any], labels: Mapping[str, str], path: Path) -> None:
    fig, ax = _figure()
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle=":")
    for name, curve in payload["reliability"].items():
        ax.plot(
            curve["confidence"],
            curve["accuracy"],
            "-",
            color=SERIES.get(name, INK),
            linewidth=2,
            marker="o",
            markersize=5,
            label=labels.get(name, name),
        )
    _style(
        ax,
        f"Calibration at {100 * payload['curve_rate']:g}% of questions answered",
        "Predicted top-1 probability",
        "Observed top-1 accuracy",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_tradeoff(payload: Mapping[str, Any], labels: Mapping[str, str], path: Path) -> None:
    fig, ax = _figure()
    for name, curve in payload["tradeoff_curves"].items():
        color = SERIES.get(name, INK)
        over = [100 * v for v in curve["over_triage"]]
        sens = [100 * v for v in curve["emergency_sensitivity"]]
        chosen = curve["chosen_threshold"][0]
        ax.plot(
            over,
            sens,
            "-",
            color=color,
            linewidth=2,
            label=f"{labels.get(name, name)} (● chosen τ = {chosen:.3g})",
        )
        i = min(range(len(curve["threshold"])), key=lambda j: abs(curve["threshold"][j] - chosen))
        ax.plot(
            [over[i]],
            [sens[i]],
            "o",
            color=color,
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
    _style(
        ax,
        f"Safety trade-off at {100 * payload['curve_rate']:g}% of questions answered",
        "Over-triage, all patients (%)",
        "Emergency sensitivity (%)",
    )
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _confusion_table(matrix: list[list[int]]) -> list[str]:
    lines = ["| reference \\ predicted | " + " | ".join(LEVELS) + " |", "|---|---:|---:|---:|"]
    for level, row in zip(LEVELS, matrix, strict=True):
        lines.append(f"| {level} | " + " | ".join(f"{v:,}" for v in row) + " |")
    return lines


def render_markdown(payload: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    synthetic = payload["evaluation_provenance"]["synthetic_data"]
    rates = payload["observation_rates"]
    out: list[str] = []
    if synthetic:
        out += [SYNTHETIC_BANNER]
    out += [
        f"# Evaluation report: {payload['name']}",
        "",
        "Generated by `make eval`. Every number has a 95% percentile-bootstrap confidence "
        "interval in brackets. Definitions and protocol: `docs/EVALUATION.md`.",
        "",
        f"- Test patients: **{payload['n_test']:,}** (population: {payload['population']}); "
        f"{payload['n_classes']} pathologies.",
        "- Observation rate = share of questions answered (masked at random, initial complaint "
        "always known; 100% = the standard, fully observed DDXPlus setting).",
        "",
        "## 1. Differential diagnosis",
        "",
        "| Model | Answered | Top-1 | Top-3 | Top-5 | NLL | ECE |",
        "|---|---:|---|---|---|---|---|",
    ]
    for name, by_rate in payload["results"].items():
        for r in rates:
            b = by_rate[f"{r:g}"]
            out.append(
                f"| {labels.get(name, name)} | {100 * r:g}% | {_pct(b['top1'])} | "
                f"{_pct(b['top3'])} | "
                f"{_pct(b['top5'])} | {_num(b['nll'])} | {_num(b['ece'])} |"
            )
    out += [
        "",
        "![Accuracy vs observation rate](accuracy_vs_observation.png)",
        "",
        "## 2. Triage safety (reference standard: `knowledge/conditions.yaml`)",
        "",
        "Under-triage = predicted urgency below the reference. Dangerous = reference EMERGENCY "
        "predicted ROUTINE. This is the model-only arm with randomly masked records; the "
        "questionnaire and the red-flag layer are evaluated in the interactive report "
        "(`eval/reports/phase3/`).",
        "",
        "| Model | Answered | Under-triage | Dangerous under-triage | Emergency sensitivity |"
        " Over-triage | Exact |",
        "|---|---:|---|---|---|---|---|",
    ]
    for name, by_rate in payload["results"].items():
        for r in rates:
            t = by_rate[f"{r:g}"]["reference_urgency"]
            out.append(
                f"| {labels.get(name, name)} | {100 * r:g}% | **{_pct(t['under_triage'])}** | "
                f"{_pct(t['dangerous_under_triage'])} | {_pct(t['emergency_sensitivity'])} | "
                f"{_pct(t['over_triage'])} | {_pct(t['exact'])} |"
            )
    rate_key = f"{payload['curve_rate']:g}"
    for name, by_rate in payload["results"].items():
        out += [
            "",
            f"**{labels.get(name, name)}, {100 * payload['curve_rate']:g}% answered: "
            "urgency confusion matrix**",
            "",
        ]
        out += _confusion_table(by_rate[rate_key]["reference_urgency"]["confusion"])
    out += [
        "",
        "![Safety trade-off](triage_tradeoff.png)",
        "",
        "The curve is descriptive (computed on test). The marked thresholds were tuned on the "
        "validation split only.",
        "",
        "## 3. Sensitivity analysis: DDXPlus severity as the reference standard",
        "",
        "Severity 1-2 → EMERGENCY, 3 → URGENT, 4-5 → ROUTINE. Agreement between the two "
        "reference "
        "standards, in number of pathologies (rows: condition map, columns: severity mapping):",
        "",
    ]
    out += _confusion_table(payload["reference_agreement"])
    out += [
        "",
        "| Model | Answered | Under-triage | Over-triage | Emergency sensitivity |",
        "|---|---:|---|---|---|",
    ]
    for name, by_rate in payload["results"].items():
        for r in rates:
            t = by_rate[f"{r:g}"]["ddxplus_severity"]
            out.append(
                f"| {labels.get(name, name)} | {100 * r:g}% | {_pct(t['under_triage'])} | "
                f"{_pct(t['over_triage'])} | {_pct(t['emergency_sensitivity'])} |"
            )
    out += [
        "",
        "## 4. Specialist match",
        "",
        "Recommended specialist equals the true condition's primary specialist. Strict: "
        "emergency referrals caused by over-triage and general-physician fallbacks count as "
        "misses.",
        "",
        "| Model | Answered | Specialist match |",
        "|---|---:|---|",
    ]
    for name, by_rate in payload["results"].items():
        for r in rates:
            out.append(
                f"| {labels.get(name, name)} | {100 * r:g}% | "
                f"{_pct(by_rate[f'{r:g}']['specialist_match'])} |"
            )
    out += [
        "",
        "## 5. Calibration",
        "",
        "![Reliability diagram](reliability.png)",
        "",
        "| Model | Temperature | τ emergency | τ urgent |",
        "|---|---:|---:|---:|",
    ]
    for name, info in payload["models"].items():
        th = info["thresholds"]
        out.append(
            f"| {labels.get(name, name)} | {info['temperature']:.3f} | "
            f"{th['emergency']:.4g} | {th['urgent']:.4g} |"
        )
    out += [
        "",
        "## 6. Not in this report yet",
        "",
        "- Red-flag layer and adaptive questionnaire: see the interactive report "
        "(`eval/reports/phase3/`).",
        "- LLM and hybrid arms, faithfulness (Phase 5).",
        "- Semigran et al. (2015) vignettes (external validity; protocol in docs/EVALUATION.md).",
        "",
        "## 7. How to read these numbers",
        "",
        "DDXPlus patients are synthetic, generated by a rule-based system. High accuracy at 100% "
        "answered mostly shows that the model learned that generator. It is not evidence of "
        "clinical validity. The reference urgency per condition is the author's draft, pending "
        "clinician review.",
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


def write_report(payload: Mapping[str, Any], out: Path, *, labels: Mapping[str, str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_accuracy(payload, labels, out / "accuracy_vs_observation.png")
    plot_reliability(payload, labels, out / "reliability.png")
    plot_tradeoff(payload, labels, out / "triage_tradeoff.png")
    (out / "report.md").write_text(render_markdown(payload, labels))
