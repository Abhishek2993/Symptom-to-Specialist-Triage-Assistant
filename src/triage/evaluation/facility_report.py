"""Report and figures for the Phase 6 facility audit."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from triage.evaluation.facility_audit import radius_key
from triage.evaluation.report import INK, INK_2, SURFACE, _style

BLUE = "#257de0"
ORANGE = "#f47230"
# Sequential blue ramp, light -> dark (one hue for magnitude).
RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

SPECIALIST_LABEL = {
    "cardiologist": "Cardiologist",
    "ent": "ENT",
    "gastroenterologist": "Gastroenterologist",
    "general_physician": "General physician",
    "general_surgeon": "General surgeon",
    "infectious_disease": "Infectious disease",
    "neurologist": "Neurologist",
    "pediatrician": "Paediatrician",
    "psychiatrist": "Psychiatrist",
    "pulmonologist": "Pulmonologist",
    "rheumatologist": "Rheumatologist",
}
FIRST_GROUP_LABEL = {
    "emergency_department": "confirmed emergency department",
    "hospital_ed_unconfirmed": "hospital, emergency department not confirmed",
    "specialist": "matching specialist",
    "hospital": "hospital only",
    "general": "general practice only",
    "nothing": "nothing within 25 km",
}


def _r(radius: str) -> str:
    return f"{float(radius):g}"


def _p(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}%"


def _km(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "none"
    return f"{value:.1f}"


def plot_emergency_access(payload: Mapping[str, Any], path: Path) -> None:
    """Per region: points with a confirmed ED vs any hospital within the headline radius."""
    radius = radius_key(payload["settings"]["headline_radius_km"])
    names = list(payload["regions"])[::-1]
    labels = [payload["regions"][n]["label"] for n in names]
    series = [
        ("Any hospital", "hospital", BLUE),
        ("Confirmed emergency department", "emergency_department", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    y = np.arange(len(names))
    height = 0.36
    for offset, (label, key, colour) in zip((height / 2, -height / 2), series, strict=True):
        est = [payload["regions"][n]["access"][key]["within"][radius] for n in names]
        values = [100 * e["value"] for e in est]
        ax.barh(
            y + offset,
            values,
            height=height,
            color=colour,
            label=label,
            edgecolor=SURFACE,
            linewidth=2,
        )
        ax.errorbar(
            values,
            y + offset,
            xerr=[
                [v - 100 * e["low"] for v, e in zip(values, est, strict=True)],
                [100 * e["high"] - v for v, e in zip(values, est, strict=True)],
            ],
            fmt="none",
            ecolor=INK_2,
            elinewidth=0.8,
            capsize=1.5,
        )
        for yi, v, e in zip(y + offset, values, est, strict=True):
            ax.annotate(
                f"{v:.0f}",
                (max(v, 100 * e["high"]), yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
                color=INK,
            )
    title = f"Reference points with a facility within {_r(radius)} km (%)"
    _style(ax, title, "", "")
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=26)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncols=2,
        fontsize=8,
        frameon=False,
        handlelength=1.2,
    )
    fig.text(
        0.01,
        0.01,
        f"Overture Maps places {payload['release']}; straight-line distance; 95% bootstrap CIs.",
        fontsize=7,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_specialist_heatmap(payload: Mapping[str, Any], path: Path) -> None:
    radius = radius_key(payload["settings"]["headline_radius_km"])
    names = list(payload["regions"])
    specialists = payload["specialists"]
    grid = np.array(
        [
            [
                payload["regions"][n]["access"][f"{s}:any"]["within"][radius]["value"]
                for s in specialists
            ]
            for n in names
        ]
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    ax.imshow(100 * grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(names)):
        for j in range(len(specialists)):
            v = 100 * grid[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v >= 55 else INK,
            )
    ax.set_xticks(
        range(len(specialists)),
        [SPECIALIST_LABEL.get(s, s) for s in specialists],
        rotation=35,
        ha="right",
        fontsize=8,
        color=INK_2,
    )
    ax.set_yticks(
        range(len(names)), [payload["regions"][n]["label"] for n in names], fontsize=8, color=INK_2
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(
        f"Reference points with a matching facility within {_r(radius)} km (%, category or name)",
        loc="left",
        fontsize=10,
        color=INK,
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _est(access: Mapping[str, Any], key: str, radius: str) -> str:
    e = access[key]["within"][radius]
    return f"{100 * e['value']:.0f}% [{100 * e['low']:.0f}, {100 * e['high']:.0f}]"


def render(payload: Mapping[str, Any]) -> str:
    radius = radius_key(payload["settings"]["headline_radius_km"])
    regions = payload["regions"]
    lines = [
        f"# Facility finder audit: {payload['name']}",
        "",
        "Protocol: `docs/EVALUATION.md` §3d. Data: Overture Maps places release "
        f"`{payload['release']}` ({payload['licence']}), {payload['attribution']}. "
        f"Facility knowledge map v{payload['knowledge_version']}. "
        f"{payload['settings']['points_per_region']} reference points per region (a seeded sample "
        "of all places in the region); straight-line distances; 95% bootstrap CIs in brackets.",
        "",
        "**OpenStreetMap is not measured here** (the build environment cannot reach it). Overture "
        'has no opening hours, so every "open now" in this audit is *unknown*.',
        "",
        "## 1. Facilities and record completeness",
        "",
        "| Region | Setting | Places | Facilities | Hospitals | Specialty (category) "
        "| Specialty (name only) | Phone | Website | Confirmed ED | Hours | Confidence < 0.5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regions.values():
        c = r["completeness"]
        lines.append(
            f"| {r['label']} | {r['setting']} | {r['places_in_region']:,} | {c['facilities']:,} | "
            f"{c['kinds'].get('hospital', 0):,} | {_p(c['speciality_from_category'])} | "
            f"{_p(c['speciality_from_name_only'])} | {_p(c['phone'])} | {_p(c['website'])} | "
            f"{_p(c['emergency_confirmed'], 1)} | {_p(c['opening_hours'])} | "
            f"{_p(c['confidence_below_0_5'])} |"
        )
    dropped = sum(v["rejected_licence"] for v in payload["extract_manifest"].values())
    lines += [
        "",
        f"Records dropped because a source licence was not CDLA-Permissive-2.0 (pre-registered "
        f"rule): {dropped:,} in total (the others were Apache-2.0).",
        "",
        f"## 2. Access within {_r(radius)} km",
        "",
        "![Emergency department vs any hospital](emergency_access.png)",
        "",
        "| Region | Confirmed ED | Any hospital | General practice "
        "| Median km to nearest hospital | Median km to nearest confirmed ED |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in regions.values():
        acc = r["access"]
        lines.append(
            f"| {r['label']} | {_est(acc, 'emergency_department', radius)} | "
            f"{_est(acc, 'hospital', radius)} | {_est(acc, 'general_practice', radius)} | "
            f"{_km(acc['hospital']['median_nearest_km'])} | "
            f"{_km(acc['emergency_department']['median_nearest_km'])} |"
        )
    lines += [
        "",
        "![Specialist access heat map](specialist_access.png)",
        "",
        f"Specialist within {_r(radius)} km, **by category only** "
        "(by category or name in brackets):",
        "",
        "| Region | "
        + " | ".join(SPECIALIST_LABEL.get(s, s) for s in payload["specialists"])
        + " |",
        "|---|" + "---:|" * len(payload["specialists"]),
    ]
    for r in regions.values():
        cells = []
        for s in payload["specialists"]:
            tag = r["access"][f"{s}:tag"]["within"][radius]["value"]
            any_ = r["access"][f"{s}:any"]["within"][radius]["value"]
            cells.append(f"{100 * tag:.0f} ({100 * any_:.0f})")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 3. What the user would see first",
        "",
        f"The app's finder, run at every reference point ({_r(radius)} km, "
        "widened once to 25 km if "
        "empty). Share of points by the first group shown.",
        "",
        "**EMERGENCY** (the emergency numbers are always shown above this):",
        "",
        "| Region | "
        + " | ".join(
            FIRST_GROUP_LABEL[k]
            for k in ("emergency_department", "hospital_ed_unconfirmed", "nothing")
        )
        + " | Widened to 25 km |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in regions.values():
        v = r["user_view"]["emergency"]
        lines.append(
            f"| {r['label']} | "
            + " | ".join(
                _p(v["first_group"][k])
                for k in ("emergency_department", "hospital_ed_unconfirmed", "nothing")
            )
            + f" | {_p(v['widened_to_fallback'])} |"
        )
    lines += [
        "",
        "**ROUTINE**, averaged over the recommended specialists "
        "(per specialist in `metrics.json`):",
        "",
        "| Region | Matching specialist | Hospital only | General practice only "
        "| Nothing within 25 km |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in regions.values():
        views = [r["user_view"][s]["first_group"] for s in payload["specialists"]]
        mean = {
            k: float(np.mean([v[k] for v in views]))
            for k in ("specialist", "hospital", "general", "nothing")
        }
        lines.append(
            f"| {r['label']} | {_p(mean['specialist'])} | {_p(mean['hospital'])} | "
            f"{_p(mean['general'])} | {_p(mean['nothing'])} |"
        )
    agreement = payload["name_agreement"]
    lines += [
        "",
        "## 4. Specialty from the name vs Overture's category (all regions pooled)",
        "",
        f"On {agreement['facilities_with_category_specialty']:,} facilities that have a specialty "
        "category. Agreement, not accuracy: the categories are themselves imperfect.",
        "",
        f"Micro-averaged: precision {_p(agreement['micro_precision'])}, recall "
        f"{_p(agreement['micro_recall'])}.",
        "",
        "| Specialist | With category | Name suggests | Precision | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, row in agreement["per_specialist"].items():
        lines.append(
            f"| {SPECIALIST_LABEL.get(s, s)} | {row['tagged']} | {row['name_says']} | "
            f"{_p(row['precision'])} | {_p(row['recall'])} |"
        )
    lines += [
        "",
        "## 5. How to read these numbers",
        "",
        "- Overture lists places that exist in its sources; it does not confirm that a facility "
        "is open, staffed, or has a department. Categories come from the businesses' own listings.",
        '- "Confirmed emergency department" means Overture categorises the place as one. Most '
        "Indian hospitals with emergency departments are not categorised that way, so the "
        "*hospital* column is the realistic upper bound and the *confirmed* column the lower.",
        "- Reference points are places of any kind, so they follow where businesses are. In the "
        "rural boxes they cluster in towns, which overstates rural access.",
        "- Distances are straight-line, not travel time.",
        "",
        "## Provenance",
        "",
        "```json",
        json.dumps(
            {"git": payload["provenance"]["git"], "extracts": payload["extract_manifest"]}, indent=2
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_report(payload: Mapping[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    plot_emergency_access(payload, out_dir / "emergency_access.png")
    plot_specialist_heatmap(payload, out_dir / "specialist_access.png")
    (out_dir / "report.md").write_text(render(payload), encoding="utf-8")
