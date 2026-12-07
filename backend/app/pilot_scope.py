"""Single pilot-area configuration shared by all live VayuCommand feeds.

The operational pilot is the NSIT Dwarka CPCB reference area. A configurable
radius keeps regional connectors, monitor lists and map layers from mixing in
unrelated Delhi-NCR / interstate records.
"""
from __future__ import annotations

import math
import os

PILOT_NAME = os.getenv("VAYU_PILOT_NAME", "Dwarka, Delhi").strip() or "Dwarka, Delhi"
PILOT_LAT = float(os.getenv("VAYU_PILOT_LAT", "28.60909"))
PILOT_LON = float(os.getenv("VAYU_PILOT_LON", "77.0325413"))
PILOT_RADIUS_KM = max(1.0, min(float(os.getenv("VAYU_PILOT_RADIUS_KM", "8")), 25.0))
PILOT_REFERENCE_ID = "dwarka_nsit_cpcb"
PILOT_REFERENCE_NAME = "NSIT Dwarka, Delhi - CPCB"
# Operational zone for resident complaints and field tasks. This is separate
# from the synthetic NCR demo hex grid in sim.ZONE_META.
PILOT_ZONE_ID = "DWARKA-PILOT"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0088
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def distance_from_pilot(lat: float, lon: float) -> float:
    return haversine_km(PILOT_LAT, PILOT_LON, lat, lon)


def within_pilot_scope(lat: float | None, lon: float | None, *, radius_km: float | None = None) -> bool:
    if lat is None or lon is None:
        return False
    try:
        a, b = float(lat), float(lon)
        if not (-90 <= a <= 90 and -180 <= b <= 180):
            return False
        radius = PILOT_RADIUS_KM if radius_km is None else float(radius_km)
        return distance_from_pilot(a, b) <= radius
    except (TypeError, ValueError):
        return False


def pilot_bbox() -> dict[str, float]:
    """Bounding rectangle for upstream APIs; callers still apply circle filtering."""
    lat_delta = PILOT_RADIUS_KM / 110.574
    lon_delta = PILOT_RADIUS_KM / (111.320 * max(0.1, math.cos(math.radians(PILOT_LAT))))
    return {
        "west": PILOT_LON - lon_delta,
        "south": PILOT_LAT - lat_delta,
        "east": PILOT_LON + lon_delta,
        "north": PILOT_LAT + lat_delta,
    }


def public_config() -> dict:
    return {
        "name": PILOT_NAME,
        "reference_id": PILOT_REFERENCE_ID,
        "zone_id": PILOT_ZONE_ID,
        "reference_name": PILOT_REFERENCE_NAME,
        "latitude": PILOT_LAT,
        "longitude": PILOT_LON,
        "radius_km": PILOT_RADIUS_KM,
        "scope_note": f"Dwarka pilot area: {PILOT_RADIUS_KM:g} km around the NSIT Dwarka CPCB reference point. Nearby stations are supporting monitors, not additional wards.",
    }
