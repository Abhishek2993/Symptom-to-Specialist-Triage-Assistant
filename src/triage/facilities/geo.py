"""Distances and the coarsened search area that is all an external provider sees."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from triage.facilities.model import Coordinates

EARTH_RADIUS_KM = 6371.0088
DEFAULT_GRID_DEGREES = 0.01  # about 1.1 km north-south; less east-west away from the equator


def haversine_km(a: Coordinates, b: Coordinates) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def haversine_many_km(
    origin: Coordinates, lats: npt.NDArray[np.float64], lons: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    lat1, lon1 = math.radians(origin.lat), math.radians(origin.lon)
    lat2, lon2 = np.radians(lats), np.radians(lons)
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    out: npt.NDArray[np.float64] = 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(h)))
    return out


@dataclass(frozen=True)
class SearchArea:
    """A circle that contains the user's true search circle, centred on a grid point.

    The provider learns the grid cell (about 1 km), not the user's position; the radius is
    widened by the cell's half-diagonal so no facility within ``radius_km`` of the true
    position is missed.
    """

    center: Coordinates
    radius_km: float

    @property
    def radius_m(self) -> int:
        return math.ceil(self.radius_km * 1000)


def coarsen(point: Coordinates, grid_degrees: float = DEFAULT_GRID_DEGREES) -> Coordinates:
    lat = round(point.lat / grid_degrees) * grid_degrees
    lon = round(point.lon / grid_degrees) * grid_degrees
    return Coordinates(lat=round(max(-90.0, min(90.0, lat)), 6), lon=round(lon, 6))


def search_area(
    point: Coordinates, radius_km: float, grid_degrees: float = DEFAULT_GRID_DEGREES
) -> SearchArea:
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    center = coarsen(point, grid_degrees)
    # Largest distance between the true point and its grid point: a corner of the cell. The
    # corner nearer the equator is the farther one (meridians converge towards the poles).
    half = grid_degrees / 2
    slack = max(
        haversine_km(
            center,
            Coordinates(lat=max(-90.0, min(90.0, center.lat + dlat)), lon=center.lon + half),
        )
        for dlat in (-half, half)
    )
    return SearchArea(center=center, radius_km=radius_km + slack)
