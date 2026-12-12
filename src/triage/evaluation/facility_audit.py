"""Phase 6 audit: what can open map data tell a user in India? (EVALUATION.md §3d)

Runs on the Overture extracts built by ``make facilities``. For each region:

1. completeness of the facility records;
2. access: share of reference points with a facility of each type within 2/5/10/25 km;
3. what the user would see: the app's own ``FacilityFinder`` (local provider, the same code the
   app runs) for EMERGENCY and for each recommended specialist at ROUTINE;
4. pooled: agreement of name keywords with Overture categories.

Usage: ``python -m triage.evaluation.facility_audit --config configs/phase6.yaml``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict

from triage.domain import Specialist, Urgency
from triage.evaluation.metrics import bootstrap_mean
from triage.facilities.finder import FacilityFinder, FinderSettings, SearchStatus
from triage.facilities.geo import haversine_many_km
from triage.facilities.model import Coordinates, Emergency, Facility, FacilityKind, SpecialitySource
from triage.facilities.overture import ATTRIBUTION, LICENCE, ExtractConfig
from triage.facilities.providers.local import LocalExtractProvider
from triage.facilities.specialities import FacilityKnowledge, default_knowledge
from triage.knowledge.conditions import load_condition_map
from triage.paths import REPO_ROOT
from triage.pipeline.provenance import git_state

FloatArray = npt.NDArray[np.float64]
OUTCOMES_EMERGENCY = ("emergency_department", "hospital_ed_unconfirmed", "nothing")
OUTCOMES_ROUTINE = ("specialist", "hospital", "general", "nothing")


class AuditConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    report_dir: Path
    points_per_region: int = 500
    seed: int = 0
    radii_km: tuple[float, ...] = (2, 5, 10, 25)
    headline_radius_km: float = 10
    at: datetime
    bootstrap_resamples: int = 1000


class Phase6Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    extract: ExtractConfig
    audit: AuditConfig


def radius_key(radius: float) -> str:
    """Stable key for a radius in metrics.json ("10", not "10.0" or "10")."""
    return f"{float(radius):g}"


def load_config(path: Path) -> Phase6Config:
    with path.open(encoding="utf-8") as handle:
        return Phase6Config.model_validate(yaml.safe_load(handle))


def load_extract(path: Path) -> list[Facility]:
    with path.open(encoding="utf-8") as handle:
        return [Facility.model_validate_json(line) for line in handle if line.strip()]


def recommended_specialists() -> list[Specialist]:
    """Specialists the condition map can recommend outside an emergency."""
    found = {c.primary_specialist for c in load_condition_map().conditions}
    return sorted(found - {Specialist.EMERGENCY_MEDICINE}, key=lambda s: s.value)


def is_general(f: Facility) -> bool:
    if Specialist.GENERAL_PHYSICIAN in f.specialities:
        return True
    return not f.specialities and not f.other_speciality and f.kind is not FacilityKind.HOSPITAL


def facility_classes(
    facilities: Sequence[Facility], specialists: Sequence[Specialist]
) -> dict[str, list[Facility]]:
    classes: dict[str, list[Facility]] = {
        "emergency_department": [f for f in facilities if f.emergency is Emergency.YES],
        "hospital": [f for f in facilities if f.kind is FacilityKind.HOSPITAL],
        "general_practice": [f for f in facilities if is_general(f)],
    }
    for s in specialists:
        classes[f"{s.value}:tag"] = [
            f
            for f in facilities
            if s in f.specialities and f.speciality_source is SpecialitySource.TAG
        ]
        classes[f"{s.value}:any"] = [f for f in facilities if s in f.specialities]
    return classes


def nearest_km(points: FloatArray, facilities: Sequence[Facility]) -> FloatArray:
    """Distance from each point to its nearest facility (inf if there is none)."""
    if not facilities:
        return np.full(len(points), np.inf)
    lats = np.array([f.location.lat for f in facilities])
    lons = np.array([f.location.lon for f in facilities])
    out = np.empty(len(points))
    for i, (lat, lon) in enumerate(points):
        out[i] = np.min(haversine_many_km(Coordinates(lat=lat, lon=lon), lats, lons))
    return out


def completeness(facilities: Sequence[Facility]) -> dict[str, Any]:
    n = len(facilities)

    def share(predicate: Callable[[Facility], bool]) -> float | None:
        return sum(1 for f in facilities if predicate(f)) / n if n else None

    return {
        "facilities": n,
        "kinds": dict(Counter(f.kind.value for f in facilities)),
        "speciality_from_category": share(lambda f: f.speciality_source is SpecialitySource.TAG),
        "speciality_from_name_only": share(lambda f: f.speciality_source is SpecialitySource.NAME),
        "other_speciality": share(lambda f: f.other_speciality),
        "phone": share(lambda f: bool(f.phone)),
        "website": share(lambda f: bool(f.website)),
        "emergency_confirmed": share(lambda f: f.emergency is Emergency.YES),
        "opening_hours": share(lambda f: bool(f.opening_hours)),
        "confidence_below_0_5": share(lambda f: f.confidence is not None and f.confidence < 0.5),
    }


def user_view(
    finder: FacilityFinder,
    points: FloatArray,
    specialists: Sequence[Specialist],
) -> dict[str, dict[str, Any]]:
    """Run the app's finder at every point: which group would the user see first?"""
    out: dict[str, dict[str, Any]] = {}
    jobs: list[tuple[str, Specialist, Urgency]] = [
        ("emergency", Specialist.EMERGENCY_MEDICINE, Urgency.EMERGENCY)
    ] + [(s.value, s, Urgency.ROUTINE) for s in specialists]
    for key, specialist, urgency in jobs:
        first: Counter[str] = Counter()
        widened = 0
        for lat, lon in points:
            result = finder.find(Coordinates(lat=lat, lon=lon), specialist, urgency)
            if result.status is SearchStatus.OK:
                first[result.groups[0].kind.value] += 1
                widened += (
                    result.radius_km is not None and result.radius_km > finder.settings.radius_km
                )
            else:
                first["nothing"] += 1
        n = len(points)
        out[key] = {
            "first_group": {k: first.get(k, 0) / n for k in _outcomes(urgency)},
            "widened_to_fallback": widened / n,
            "n": n,
        }
    return out


def _outcomes(urgency: Urgency) -> tuple[str, ...]:
    return OUTCOMES_EMERGENCY if urgency is Urgency.EMERGENCY else OUTCOMES_ROUTINE


def name_agreement(
    facilities: Sequence[Facility], knowledge: FacilityKnowledge, specialists: Sequence[Specialist]
) -> dict[str, Any]:
    """Name keywords vs Overture categories, on facilities that have a category specialty."""
    tagged = [f for f in facilities if f.speciality_source is SpecialitySource.TAG]
    rows: dict[str, Any] = {}
    tp_all = pred_all = true_all = 0
    for s in specialists:
        predicted = [s in knowledge.from_name(f.name) for f in tagged]
        truth = [s in f.specialities for f in tagged]
        tp = sum(p and t for p, t in zip(predicted, truth, strict=True))
        n_pred, n_true = sum(predicted), sum(truth)
        rows[s.value] = {
            "tagged": n_true,
            "name_says": n_pred,
            "precision": tp / n_pred if n_pred else None,
            "recall": tp / n_true if n_true else None,
        }
        tp_all, pred_all, true_all = tp_all + tp, pred_all + n_pred, true_all + n_true
    return {
        "facilities_with_category_specialty": len(tagged),
        "per_specialist": rows,
        "micro_precision": tp_all / pred_all if pred_all else None,
        "micro_recall": tp_all / true_all if true_all else None,
    }


def audit(config: Phase6Config) -> dict[str, Any]:
    extract_dir = config.extract.out()
    manifest = json.loads((extract_dir / "manifest.json").read_text(encoding="utf-8"))
    knowledge = default_knowledge()
    specialists = recommended_specialists()
    a = config.audit
    regions: dict[str, Any] = {}
    pooled: list[Facility] = []
    for index, region in enumerate(config.extract.regions):
        facilities = load_extract(extract_dir / f"{region.name}.jsonl")
        pooled += facilities
        reference = np.array(
            json.loads((extract_dir / f"{region.name}.points.json").read_text(encoding="utf-8")),
            dtype=np.float64,
        ).reshape(-1, 2)
        rng = np.random.default_rng([a.seed, index])
        take = min(a.points_per_region, len(reference))
        points = reference[np.sort(rng.choice(len(reference), size=take, replace=False))]
        classes = facility_classes(facilities, specialists)
        access: dict[str, Any] = {}
        for name, members in classes.items():
            distance = nearest_km(points, members)
            finite = distance[np.isfinite(distance)]
            access[name] = {
                "count": len(members),
                "median_nearest_km": float(np.median(distance)) if len(points) else None,
                "share_with_none_in_region": float(np.mean(~np.isfinite(distance))),
                "within": {
                    radius_key(r): asdict(
                        bootstrap_mean(
                            distance <= r, n_resamples=a.bootstrap_resamples, seed=a.seed + index
                        )
                    )
                    for r in a.radii_km
                },
                "nearest_p90_km": float(np.percentile(finite, 90)) if len(finite) else None,
            }
        provider = LocalExtractProvider.from_facilities(
            facilities, attribution=ATTRIBUTION, licence=LICENCE
        )
        finder = FacilityFinder(
            [provider],
            FinderSettings(radius_km=a.headline_radius_km, timeout_seconds=60.0),
            clock=lambda: a.at,
        )
        regions[region.name] = {
            "label": region.label,
            "setting": region.setting,
            "places_in_region": manifest["regions"][region.name]["places"],
            "points": len(points),
            "completeness": completeness(facilities),
            "access": access,
            "user_view": user_view(finder, points, specialists),
        }
        print(f"{region.name}: {len(facilities)} facilities, {len(points)} points", flush=True)
    return {
        "name": config.name,
        "release": config.extract.release,
        "attribution": ATTRIBUTION,
        "licence": LICENCE,
        "knowledge_version": knowledge.version,
        "specialists": [s.value for s in specialists],
        "settings": {
            "points_per_region": a.points_per_region,
            "radii_km": list(a.radii_km),
            "headline_radius_km": a.headline_radius_km,
            "at": a.at.isoformat(),
            "bootstrap_resamples": a.bootstrap_resamples,
        },
        "extract_manifest": {
            k: {kk: v[kk] for kk in ("facilities", "places", "rejected_licence", "sha256")}
            for k, v in manifest["regions"].items()
        },
        "regions": regions,
        "name_agreement": name_agreement(pooled, knowledge, specialists),
        "provenance": {"git": git_state()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    from triage.evaluation.facility_report import write_report

    parser = argparse.ArgumentParser(description="Phase 6 facility finder audit.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase6.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    payload = audit(config)
    out = config.audit.report_dir
    out = out if out.is_absolute() else REPO_ROOT / out
    write_report(payload, out)
    print(f"Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
