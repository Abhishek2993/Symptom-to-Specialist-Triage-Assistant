"""Build offline facility extracts from Overture Maps places (open data on Amazon S3).

Overture's places files are GeoParquet, sorted by location, with a bounding box per row group.
Only the row groups that overlap a region are downloaded (HTTP range requests), so a city costs
tens of megabytes, not the 12 GB global file. Places data is licensed CDLA-Permissive-2.0; each
record's source licences are checked and counted.

Output per region (``data/facilities/overture/<release>/``):
- ``<region>.jsonl``: health facilities as ``Facility`` records (``LocalExtractProvider`` input);
- ``<region>.points.json``: a seeded sample of all places in the region (any category), used by
  the Phase 6 audit as "places people go" when measuring distances to care;
- ``manifest.json``: release, files, row groups read, bytes, counts, licences, SHA-256 of outputs.

Usage: ``python -m triage.facilities.overture --config configs/phase6.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml
from defusedxml import ElementTree
from pydantic import BaseModel, ConfigDict, Field

from triage.facilities.model import (
    Coordinates,
    Emergency,
    Facility,
    FacilityKind,
    SpecialitySource,
)
from triage.facilities.providers.local import write_extract
from triage.facilities.specialities import FacilityKnowledge, default_knowledge
from triage.paths import REPO_ROOT

BUCKET_URL = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"
ATTRIBUTION = "© Overture Maps Foundation (places: CDLA-Permissive-2.0)"
LICENCE = "CDLA-Permissive-2.0"
ACCEPTED_LICENCES = frozenset({"CDLA-Permissive-2.0"})
COLUMNS = [
    "id",
    "names",
    "taxonomy",
    "basic_category",
    "bbox",
    "confidence",
    "phones",
    "websites",
    "addresses",
    "operating_status",
    "sources",
]
_HOSPITAL = {"hospital", "specialty_hospital", "emergency_department", "childrens_hospital"}
_URGENT = {"emergency_or_urgent_care_facility", "walk_in_clinic", "urgent_care_clinic"}
_DOCTOR = {"doctors_office"}


class Region(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    label: str
    setting: str = Field(pattern=r"^(urban|rural|comparison)$")
    bbox: tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max


class ExtractConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    release: str
    regions: tuple[Region, ...]
    output_dir: Path = Path("data/facilities/overture")
    reference_points: int = 2000
    seed: int = 0

    def out(self) -> Path:
        root = self.output_dir if self.output_dir.is_absolute() else REPO_ROOT / self.output_dir
        return root / self.release


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (what pyarrow needs)."""

    def __init__(self, url: str, client: httpx.Client) -> None:
        self.url, self.client, self.pos, self.bytes_read = url, client, 0, 0
        head = client.head(url)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        if size <= 0:
            return b""
        for attempt in range(4):
            try:
                response = self.client.get(
                    self.url, headers={"Range": f"bytes={self.pos}-{self.pos + size - 1}"}
                )
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        data = response.content
        self.pos += len(data)
        self.bytes_read += len(data)
        return data

    def readinto(self, buffer: Any) -> int:  # noqa: ANN401 - any writable buffer
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def list_files(client: httpx.Client, release: str) -> list[str]:
    prefix = f"release/{release}/theme=places/type=place/"
    keys: list[str] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        response = client.get(BUCKET_URL + "/", params=params)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        ns = {"s3": root.tag.split("}")[0].strip("{")}
        keys += [k.text for k in root.findall("s3:Contents/s3:Key", ns) if k.text]
        token_el = root.find("s3:NextContinuationToken", ns)
        if token_el is None or not token_el.text:
            break
        token = token_el.text
    files = sorted(k for k in keys if k.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"no places files found for release {release}")
    return files


def overlapping_row_groups(
    metadata: pq.FileMetaData, bbox: tuple[float, float, float, float]
) -> list[int]:
    paths = {metadata.schema.column(i).path: i for i in range(metadata.num_columns)}
    lon_min, lat_min, lon_max, lat_max = bbox
    out = []
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        stats = {
            k: group.column(paths[f"bbox.{k}"]).statistics for k in ("xmin", "xmax", "ymin", "ymax")
        }
        if any(s is None or not s.has_min_max for s in stats.values()):
            out.append(i)  # no statistics: cannot rule it out
            continue
        if (
            stats["xmin"].min <= lon_max
            and stats["xmax"].max >= lon_min
            and stats["ymin"].min <= lat_max
            and stats["ymax"].max >= lat_min
        ):
            out.append(i)
    return out


def to_facility(row: dict[str, Any], knowledge: FacilityKnowledge) -> Facility | None:
    """Map one Overture place to a ``Facility``, or None if it is not an in-scope facility."""
    taxonomy = row.get("taxonomy") or {}
    hierarchy = [c for c in (taxonomy.get("hierarchy") or []) if c]
    primary = taxonomy.get("primary")
    if not hierarchy or hierarchy[0] != "health_care":
        return None
    if (row.get("operating_status") or "open") != "open":
        return None
    specialities, excluded = knowledge.from_overture(
        primary, hierarchy, taxonomy.get("alternates") or ()
    )
    if excluded:
        return None
    path = set(hierarchy) | {primary}
    kind = (
        FacilityKind.HOSPITAL
        if path & _HOSPITAL
        else FacilityKind.URGENT_CARE
        if path & _URGENT
        else FacilityKind.DOCTOR
        if path & _DOCTOR
        else FacilityKind.CLINIC
    )
    name = (row.get("names") or {}).get("primary")
    if knowledge.name_is_excluded(name, is_hospital=kind is FacilityKind.HOSPITAL):
        return None
    source = SpecialitySource.TAG if specialities else None
    if not specialities:
        specialities = knowledge.from_name(name)
        source = SpecialitySource.NAME if specialities else None
    bbox = row["bbox"]
    addresses = row.get("addresses") or []
    address = None
    if addresses:
        a = addresses[0]
        address = (
            ", ".join(p for p in (a.get("freeform"), a.get("locality"), a.get("postcode")) if p)
            or None
        )
    return Facility(
        id=f"overture:{row['id']}",
        name=name,
        kind=kind,
        location=Coordinates(
            lat=(bbox["ymin"] + bbox["ymax"]) / 2, lon=(bbox["xmin"] + bbox["xmax"]) / 2
        ),
        specialities=specialities,
        speciality_source=source,
        other_speciality=knowledge.overture_other_speciality(primary),
        emergency=Emergency.YES if "emergency_department" in path else Emergency.UNKNOWN,
        phone=(row.get("phones") or [None])[0],
        website=(row.get("websites") or [None])[0],
        address=address,
        source="overture",
        attribution=ATTRIBUTION,
        confidence=row.get("confidence"),
    )


@dataclass
class RegionResult:
    facilities: list[Facility]
    points: list[tuple[float, float]]  # (lat, lon) of all places, before sampling
    rows: int
    row_groups: int
    licences: Counter[str]
    rejected_licence: int


def _rows(table: Any) -> Iterator[dict[str, Any]]:  # noqa: ANN401 - pyarrow.Table
    yield from table.to_pylist()


def extract_regions(
    client: httpx.Client,
    files: Sequence[str],
    regions: Sequence[Region],
    knowledge: FacilityKnowledge,
    progress: Callable[[str], None] = print,
) -> tuple[dict[str, RegionResult], dict[str, int]]:
    """Read each file's footer once, then only the row groups overlapping each region."""
    results = {r.name: RegionResult([], [], 0, 0, Counter(), 0) for r in regions}
    megabytes = {r.name: 0 for r in regions}
    for number, key in enumerate(files, 1):
        handle = RangeFile(f"{BUCKET_URL}/{key}", client)
        parquet = pq.ParquetFile(handle)
        for region in regions:
            groups = overlapping_row_groups(parquet.metadata, region.bbox)
            if not groups:
                continue
            before = handle.bytes_read
            table = parquet.read_row_groups(groups, columns=COLUMNS)
            megabytes[region.name] += handle.bytes_read - before
            _collect(results[region.name], table, region, knowledge, len(groups))
        progress(f"file {number}/{len(files)}: {handle.bytes_read / 1e6:.1f} MB read")
    for region in regions:
        r = results[region.name]
        progress(
            f"{region.name}: {r.rows} places, {len(r.facilities)} facilities, "
            f"{r.row_groups} row groups, {megabytes[region.name] / 1e6:.1f} MB"
        )
    return results, megabytes


def _collect(
    result: RegionResult,
    table: Any,  # noqa: ANN401 - pyarrow.Table (untyped)
    region: Region,
    knowledge: FacilityKnowledge,
    groups: int,
) -> None:
    lon_min, lat_min, lon_max, lat_max = region.bbox
    result.row_groups += groups
    for row in _rows(table):
        b = row["bbox"]
        lat, lon = (b["ymin"] + b["ymax"]) / 2, (b["xmin"] + b["xmax"]) / 2
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            continue
        result.rows += 1
        result.points.append((lat, lon))
        facility = to_facility(row, knowledge)
        if facility is None:
            continue
        licences = {s.get("license") for s in row.get("sources") or [] if s.get("license")}
        result.licences.update(licences)
        if not licences or not licences <= ACCEPTED_LICENCES:
            result.rejected_licence += 1
            continue
        result.facilities.append(facility)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(config: ExtractConfig, *, transport: httpx.BaseTransport | None = None) -> Path:
    out = config.out()
    out.mkdir(parents=True, exist_ok=True)
    knowledge = default_knowledge()
    rng = np.random.default_rng(config.seed)
    manifest: dict[str, Any] = {
        "source": "Overture Maps Foundation, places theme",
        "release": config.release,
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
        "bucket": BUCKET_URL,
        "regions": {},
    }
    with httpx.Client(transport=transport, timeout=120, follow_redirects=True) as client:
        files = list_files(client, config.release)
        manifest["files"] = files
        results, megabytes = extract_regions(client, files, config.regions, knowledge)
        for region in config.regions:
            result, bytes_read = results[region.name], megabytes[region.name]
            facilities_path = out / f"{region.name}.jsonl"
            write_extract(result.facilities, facilities_path)
            points = np.array(result.points, dtype=np.float64).reshape(-1, 2)
            take = min(config.reference_points, len(points))
            sample = (
                points[np.sort(rng.choice(len(points), size=take, replace=False))]
                if take
                else points
            )
            points_path = out / f"{region.name}.points.json"
            points_path.write_text(
                json.dumps([[round(a, 6), round(b, 6)] for a, b in sample.tolist()]) + "\n",
                encoding="utf-8",
            )
            manifest["regions"][region.name] = {
                "label": region.label,
                "setting": region.setting,
                "bbox": list(region.bbox),
                "places": result.rows,
                "facilities": len(result.facilities),
                "row_groups": result.row_groups,
                "megabytes_read": round(bytes_read / 1e6, 1),
                "licences": dict(result.licences),
                "rejected_licence": result.rejected_licence,
                "sha256": {
                    facilities_path.name: sha256(facilities_path),
                    points_path.name: sha256(points_path),
                },
            }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def load_config(path: Path) -> ExtractConfig:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExtractConfig.model_validate(raw["extract"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Overture facility extracts.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase6.yaml")
    args = parser.parse_args(argv)
    out = build(load_config(args.config))
    print(f"extracts written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
