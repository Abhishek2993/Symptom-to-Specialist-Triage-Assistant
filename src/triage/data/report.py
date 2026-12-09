"""Integrity check and descriptive statistics for a DDXPlus release.

Produces a Markdown report used by ``docs/data/DDXPLUS_DATA_CARD.md``. The adult share is
reported per pathology because the MVP scope is adults (18+); this report is the evidence
for how much of each pathology that scope decision removes.

Usage::

    python -m triage.data.report --data-dir data/raw/ddxplus \\
        --out eval/reports/data/ddxplus_stats.md
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from triage.data.ddxplus import SPLITS, DDXPlusRelease, Patient

ADULT_AGE = 18
_MAX_LISTED_ISSUES = 20


@dataclass
class SplitStats:
    split: str
    n_patients: int = 0
    n_invalid: int = 0
    pathology: Counter[str] = field(default_factory=Counter)
    pathology_adult: Counter[str] = field(default_factory=Counter)
    sex: Counter[str] = field(default_factory=Counter)
    age_band: Counter[str] = field(default_factory=Counter)
    initial_evidence: Counter[str] = field(default_factory=Counter)
    severity: Counter[int] = field(default_factory=Counter)
    evidences_per_patient: list[int] = field(default_factory=list)
    differential_size: list[int] = field(default_factory=list)
    pathology_in_differential: int = 0
    sample_issues: list[str] = field(default_factory=list)


def age_band(age: int) -> str:
    if age < 1:
        return "<1"
    if age < 5:
        return "1-4"
    if age < 18:
        return "5-17"
    if age < 40:
        return "18-39"
    if age < 65:
        return "40-64"
    return "65+"


def compute_split_stats(
    split: str, patients: Iterable[Patient], release: DDXPlusRelease
) -> SplitStats:
    stats = SplitStats(split=split)
    for index, patient in enumerate(patients):
        stats.n_patients += 1
        issues = release.validate_patient(patient)
        if issues:
            stats.n_invalid += 1
            if len(stats.sample_issues) < _MAX_LISTED_ISSUES:
                stats.sample_issues.append(f"row {index}: {'; '.join(issues)}")
        stats.pathology[patient.pathology] += 1
        if patient.age >= ADULT_AGE:
            stats.pathology_adult[patient.pathology] += 1
        stats.sex[patient.sex] += 1
        stats.age_band[age_band(patient.age)] += 1
        stats.initial_evidence[patient.initial_evidence] += 1
        condition = release.conditions.get(patient.pathology)
        if condition is not None:
            stats.severity[condition.severity] += 1
        stats.evidences_per_patient.append(len(patient.evidences))
        stats.differential_size.append(len(patient.differential))
        if any(name == patient.pathology for name, _ in patient.differential):
            stats.pathology_in_differential += 1
    return stats


def _pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def _describe(values: list[int]) -> str:
    if not values:
        return "n/a"
    return (
        f"mean {statistics.fmean(values):.2f}, median {statistics.median(values):g}, "
        f"min {min(values)}, max {max(values)}"
    )


def render_markdown(release: DDXPlusRelease, all_stats: Sequence[SplitStats]) -> str:
    lines: list[str] = ["# DDXPlus (English) - integrity check and descriptive statistics", ""]
    definition_issues = release.validate_definitions()
    lines += [
        f"- Evidences defined: **{len(release.evidences)}**",
        f"- Conditions defined: **{len(release.conditions)}**",
        f"- Definition cross-reference issues: **{len(definition_issues)}**",
        "",
        "## Splits",
        "",
        "| Split | Patients | Invalid rows | Pathology in its own differential |"
        " Evidences / patient | Differential size |",
        "|---|---:|---:|---:|---|---|",
    ]
    for s in all_stats:
        lines.append(
            f"| {s.split} | {s.n_patients:,} | {s.n_invalid:,} | "
            f"{_pct(s.pathology_in_differential, s.n_patients)} | "
            f"{_describe(s.evidences_per_patient)} | {_describe(s.differential_size)} |"
        )

    total_path: Counter[str] = Counter()
    total_adult: Counter[str] = Counter()
    total_age: Counter[str] = Counter()
    total_sev: Counter[int] = Counter()
    total_sex: Counter[str] = Counter()
    for s in all_stats:
        total_path += s.pathology
        total_adult += s.pathology_adult
        total_age += s.age_band
        total_sev += s.severity
        total_sex += s.sex
    n_total = sum(total_path.values())

    lines += ["", "## Age bands (all splits)", "", "| Band | Patients | Share |", "|---|---:|---:|"]
    for band in ("<1", "1-4", "5-17", "18-39", "40-64", "65+"):
        lines.append(f"| {band} | {total_age[band]:,} | {_pct(total_age[band], n_total)} |")
    lines += ["", "## Sex (all splits)", "", "| Sex | Patients | Share |", "|---|---:|---:|"]
    for sex, count in sorted(total_sex.items()):
        lines.append(f"| {sex} | {count:,} | {_pct(count, n_total)} |")
    lines += [
        "",
        "## Severity of ground-truth pathology (1 = most severe)",
        "",
        "| Severity | Patients | Share |",
        "|---:|---:|---:|",
    ]
    for severity in sorted(total_sev):
        lines.append(
            f"| {severity} | {total_sev[severity]:,} | {_pct(total_sev[severity], n_total)} |"
        )
    lines += [
        "",
        "## Pathologies (all splits)",
        "",
        "| Pathology | ICD-10 | Severity | Patients | Share |"
        " Adult (18+) share of this pathology |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, count in total_path.most_common():
        condition = release.conditions.get(name)
        icd = condition.icd10_id if condition else "?"
        sev = str(condition.severity) if condition else "?"
        lines.append(
            f"| {name} | {icd} | {sev} | {count:,} | {_pct(count, n_total)} | "
            f"{_pct(total_adult[name], count)} |"
        )

    issues = [i for s in all_stats for i in s.sample_issues]
    if definition_issues or issues:
        lines += ["", "## Sample issues", ""]
        lines += [f"- definitions: {i}" for i in definition_issues[:_MAX_LISTED_ISSUES]]
        lines += [f"- {i}" for i in issues[:_MAX_LISTED_ISSUES]]
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DDXPlus integrity check and statistics")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="patients per split (debug)")
    args = parser.parse_args(argv)

    release = DDXPlusRelease.from_dir(args.data_dir)
    all_stats = [
        compute_split_stats(split, release.patients(split, limit=args.limit), release)
        for split in SPLITS
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(release, all_stats), encoding="utf-8")
    invalid = sum(s.n_invalid for s in all_stats)
    n_patients = sum(s.n_patients for s in all_stats)
    print(f"Wrote {args.out} ({n_patients:,} patients, {invalid} invalid)")
    return 1 if invalid or release.validate_definitions() else 0


if __name__ == "__main__":
    raise SystemExit(main())
