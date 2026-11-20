"""Great-circle geometry helpers."""

from __future__ import annotations

from collections.abc import Mapping
from math import asin, cos, radians, sin, sqrt

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points in degrees."""
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * asin(sqrt(a)) * EARTH_RADIUS_KM


def distance_matrix(
    coordinates: Mapping[str, tuple[float, float]],
) -> dict[tuple[str, str], float]:
    """Pairwise great-circle distances (km) between every pair of named points."""
    keys = list(coordinates)
    out: dict[tuple[str, str], float] = {}
    for a in keys:
        la, lo = coordinates[a]
        for b in keys:
            if a == b:
                out[(a, b)] = 0.0
            elif (b, a) in out:
                out[(a, b)] = out[(b, a)]
            else:
                out[(a, b)] = haversine_km(la, lo, *coordinates[b])
    return out
