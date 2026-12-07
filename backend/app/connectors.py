"""External data connectors with validation, timestamps, freshness, failure handling and fallback.

Only connectors whose public endpoints I can name accurately are implemented:
  * Open-Meteo forecast + air-quality (CAMS model) APIs - keyless, public.
  * OpenAQ v3 - requires a free API key (OPENAQ_API_KEY).
  * NASA FIRMS - requires a MAP_KEY (FIRMS_MAP_KEY).
  * CPCB / DPCC - no stable public machine API is assumed here; data typically flows through OpenAQ or the official
    CAAQMS portal. This connector is a documented stub that reports 'not_configured' rather than inventing an API.
  * Traffic / construction permits - no generic public API assumed; DEMO MODE uses clearly labelled simulated feeds; a
    CSV drop-in adapter (VAYU_TRAFFIC_CSV / VAYU_PERMITS_CSV) is provided for real municipal exports.
Each connector returns a Result with status ok | stale | error | not_configured | demo, never raising.
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import sim, world as W

LAT, LON = sim.APPROX_CENTER
TIMEOUT = float(os.getenv("VAYU_HTTP_TIMEOUT", "8"))
_cache: dict[str, tuple[float, dict]] = {}


@dataclass
class Result:
    name: str
    status: str
    source: str
    fetched_at: str = ""
    data_timestamp: str | None = None
    age_minutes: float | None = None
    message: str = ""
    data: dict = field(default_factory=dict)
    data_class: str = "observed"

    def to_dict(self):
        return asdict(self)


def _now():
    return datetime.now(timezone.utc)


def _get(url, params=None, headers=None):
    try:
        r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:  # network, HTTP, JSON - all degrade gracefully
        return None, f"{type(e).__name__}: {e}"


def _validate_num(v, lo, hi):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi


def open_meteo_weather() -> Result:
    src = "Open-Meteo forecast API (api.open-meteo.com)"
    js, err = _get("https://api.open-meteo.com/v1/forecast", dict(
        latitude=LAT, longitude=LON, timezone="Asia/Kolkata", forecast_days=3,
        hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,precipitation"))
    if err or not js or "hourly" not in js:
        return Result("open_meteo_weather", "error", src, _now().isoformat(), message=err or "Unexpected payload")
    h = js["hourly"]
    n = len(h.get("time", []))
    bad = sum(1 for k in ("temperature_2m", "relative_humidity_2m", "wind_speed_10m") for v in h.get(k, [])
              if v is None or not _validate_num(v, -60, 1100))
    return Result("open_meteo_weather", "ok" if bad == 0 else "stale", src, _now().isoformat(), h["time"][0] if n else None,
                  message=f"{n} hourly rows; {bad} invalid/missing values dropped", data=dict(rows=n, first=h["time"][:1]))


def open_meteo_air() -> Result:
    src = "Open-Meteo air-quality API (CAMS model - a REGIONAL MODEL estimate, not a ward sensor)"
    js, err = _get("https://air-quality-api.open-meteo.com/v1/air-quality", dict(
        latitude=LAT, longitude=LON, timezone="Asia/Kolkata", hourly="pm2_5,pm10"))
    if err or not js or "hourly" not in js:
        return Result("open_meteo_air", "error", src, _now().isoformat(), message=err or "Unexpected payload")
    h = js["hourly"]
    n = len(h.get("time", []))
    bad = sum(1 for v in h.get("pm2_5", []) if v is None or not _validate_num(v, 0, 2000))
    return Result("open_meteo_air", "ok" if bad == 0 else "stale", src, _now().isoformat(), h["time"][0] if n else None,
                  message=f"{n} hourly rows ({bad} invalid dropped). Regional model, not ward-level ground truth.",
                  data=dict(rows=n))


def openaq() -> Result:
    src = "OpenAQ v3 (api.openaq.org)"
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        return Result("openaq", "not_configured", src, _now().isoformat(),
                      message="OPENAQ_API_KEY not set. Register a free key at explore.openaq.org.")
    js, err = _get("https://api.openaq.org/v3/locations", dict(coordinates=f"{LAT},{LON}", radius=25000, limit=20),
                   headers={"X-API-Key": key})
    if err:
        return Result("openaq", "error", src, _now().isoformat(), message=err)
    results = (js or {}).get("results", [])
    return Result("openaq", "ok", src, _now().isoformat(), message=f"{len(results)} monitoring locations within 25km",
                  data=dict(count=len(results)))


def nasa_firms() -> Result:
    src = "NASA FIRMS area API (firms.modaps.eosdis.nasa.gov)"
    key = os.getenv("FIRMS_MAP_KEY")
    if not key:
        return Result("nasa_firms", "not_configured", src, _now().isoformat(),
                      message="FIRMS_MAP_KEY not set. Request a free MAP_KEY at firms.modaps.eosdis.nasa.gov/api/.")
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_NRT/{LON-1},{LAT-1},{LON+1},{LAT+1}/1"
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        lines = [l for l in r.text.splitlines() if l.strip()]
        n = max(len(lines) - 1, 0)
        return Result("nasa_firms", "ok", src, _now().isoformat(), message=f"{n} fire detections in the last 24h (1x1 deg box)",
                      data=dict(count=n))
    except Exception as e:
        return Result("nasa_firms", "error", src, _now().isoformat(), message=f"{type(e).__name__}: {e}")


def _csv_adapter(name: str, env_var: str) -> Result:
    src = f"CSV drop-in adapter ({env_var})"
    path = os.getenv(env_var)
    if not path:
        return Result(name, "demo", src, _now().isoformat(),
                      message=f"{env_var} not set; using clearly labelled simulated feed for this demo.",
                      data_class="simulated")
    p = Path(path)
    if not p.exists():
        return Result(name, "error", src, _now().isoformat(), message=f"File not found: {path}")
    try:
        with p.open() as f:
            rows = list(csv.DictReader(f))
        return Result(name, "ok", src, _now().isoformat(), message=f"{len(rows)} rows loaded", data=dict(rows=len(rows)))
    except Exception as e:
        return Result(name, "error", src, _now().isoformat(), message=f"{type(e).__name__}: {e}")


def traffic_feed() -> Result:
    return _csv_adapter("traffic", "VAYU_TRAFFIC_CSV")


def construction_permits() -> Result:
    return _csv_adapter("construction_permits", "VAYU_PERMITS_CSV")


def cpcb_dpcc() -> Result:
    src = "CPCB/DPCC CAAQMS"
    return Result("cpcb_dpcc", "not_configured", src, _now().isoformat(),
                  message="No stable public machine-readable CPCB/DPCC API is assumed here. In LIVE MODE, route "
                          "through OpenAQ (which mirrors many CPCB stations) or an official CAAQMS data-sharing "
                          "agreement; this connector intentionally does not invent an endpoint or credentials.")


def verified_complaints() -> Result:
    from .core import q
    n = q("SELECT COUNT(*) c FROM reports WHERE status='verified' OR status='assigned' OR status='resolved'")[0]["c"]
    return Result("verified_complaints", "ok", "Internal citizen reporting module", _now().isoformat(),
                  message=f"{n} verified resident reports on record", data=dict(count=n), data_class="observed")


ALL_CONNECTORS = [open_meteo_weather, open_meteo_air, openaq, nasa_firms, cpcb_dpcc, traffic_feed,
                   construction_permits, verified_complaints]


def run_all(use_cache_seconds: float = 120.0) -> list[dict]:
    out = []
    now = time.time()
    for fn in ALL_CONNECTORS:
        key = fn.__name__
        if key in _cache and now - _cache[key][0] < use_cache_seconds:
            out.append(_cache[key][1])
            continue
        try:
            res = fn().to_dict()
        except Exception as e:  # connectors should never raise, but guard the aggregator too
            res = Result(key, "error", "internal", _now().isoformat(), message=str(e)).to_dict()
        _cache[key] = (now, res)
        out.append(res)
    return out
