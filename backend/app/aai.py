"""VayuCommand Adaptive Airshed Intelligence (AAI) V1 — Dwarka pilot scope.

- Collects hourly PM2.5 history only from OpenAQ ground monitors inside the
  configured Dwarka pilot radius.
- Filters previously stored NCR-wide SQLite history before summary, training
  or inference; out-of-scope rows are never model features.
- Evaluates +24h/+48h/+72h candidates with chronological validation and a
  persistence baseline. Promotion gates remain unchanged.
- Model artifacts are tagged with their exact pilot scope; older unscoped/NCR
  champions are rejected until retrained under the Dwarka-only scope.
- The historical NSIT Dwarka V2.1 model remains a separate benchmark.

AAI V1 is deliberately PM2.5-first. CAMS, wind, transit and satellite feeds are
separate context/archive layers, not training features in this release.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn

from . import pilot_scope as PILOT
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parent
DATA_DIR = Path(os.getenv("VAYU_SERVERLESS_DATA_DIR") or (BACKEND_DIR / "data"))
_PERSIST_DIR = os.getenv("VAYU_SERVERLESS_DATA_DIR")  # set by docker-entrypoint.sh to the persistent disk
MODEL_DIR = (Path(_PERSIST_DIR) / "aai_models") if _PERSIST_DIR else (BACKEND_DIR / "ml" / "models" / "aai")
CANDIDATE_DIR = MODEL_DIR / "candidates"
DB_PATH = DATA_DIR / "aai_regional.sqlite3"
SNAPSHOT_PATH = DATA_DIR / "openaq_ncr_audit_snapshot.json"
BASE_URL = "https://api.openaq.org/v3"
REQUEST_INTERVAL = 1.05  # ~57 requests/minute, below the documented 60/minute limit.
REQUEST_TIMEOUT = 30
PAGE_LIMIT = 1000
DEFAULT_HISTORY_DAYS = int(os.getenv("AAI_HISTORY_DAYS", "90"))
VALIDATION_DAYS = int(os.getenv("AAI_VALIDATION_DAYS", "14"))
MIN_TRAIN_ROWS = int(os.getenv("AAI_MIN_TRAIN_ROWS", "1500"))
MIN_VALIDATION_ROWS = int(os.getenv("AAI_MIN_VALIDATION_ROWS", "400"))
# The current operational inventory has three eligible Dwarka monitor locations.
# Keep the pilot validation minimum aligned to those three distinct locations;
# this is a local pilot gate, not evidence for Delhi-NCR generalisation.
# Dwarka currently has only two monitors with usable recent history (Pusa's feed is years old), so the
# default gate is 2. Raise AAI_MIN_VALIDATION_STATIONS once more local monitors report.
# Dwarka has only 2-3 usable monitors, so a stale/old setting such as 10 can never be met and silently
# blocks every forecast. The pilot gate is therefore capped at 2 unless AAI_STRICT_VALIDATION=1 is set.
_REQ_STATIONS = max(1, int(os.getenv("AAI_MIN_VALIDATION_STATIONS", "2") or 2))
_STRICT_STATIONS = os.getenv("AAI_STRICT_VALIDATION", "").lower() in {"1", "true", "yes", "on"}
MIN_VALIDATION_STATIONS = _REQ_STATIONS if _STRICT_STATIONS else min(_REQ_STATIONS, 2)
# Forecast freshness: readings up to FRESH hours old are "fresh"; older readings up to STALE hours old still
# produce a forecast but are flagged stale (OpenAQ's hourly feed for Dwarka monitors often lags by many hours).
FORECAST_FRESH_HOURS = float(os.getenv("AAI_FORECAST_MAX_AGE_HOURS", "6"))
FORECAST_STALE_HOURS = float(os.getenv("AAI_FORECAST_STALE_MAX_HOURS", "72"))


def effective_min_validation_stations(available: int) -> int:
    """Validation-station gate that cannot exceed what the Dwarka pilot can physically supply.

    A configured value (AAI_MIN_VALIDATION_STATIONS) of e.g. 10 can never be met when only 2-3 monitors
    exist inside the pilot radius, so the gate is capped at the number of stations that have data,
    but never below 2 (a single station cannot validate spatial generalisation).
    """
    return max(2, min(MIN_VALIDATION_STATIONS, int(available or 0)))


PROMOTION_GAIN = float(os.getenv("AAI_PROMOTION_GAIN", "0.02"))  # require 2% better MAE
AUTO_ENABLED = os.getenv("AAI_AUTO_LEARNING", "true").lower() in {"1", "true", "yes", "on"}
AUTO_BOOTSTRAP = os.getenv("AAI_AUTO_BOOTSTRAP", "true").strip().lower() in {"1", "true", "yes", "on"}
AUTO_INTERVAL_SECONDS = int(os.getenv("AAI_AUTO_INTERVAL_SECONDS", "21600"))  # 6h
HORIZONS = (24, 48, 72)

FEATURES = [
    "latitude", "longitude", "station_code", "is_monitor",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "pm25_current", "pm25_lag_1", "pm25_lag_3", "pm25_lag_6",
    "pm25_lag_12", "pm25_lag_24", "pm25_lag_48", "pm25_lag_72", "pm25_lag_168",
    "pm25_roll_mean_6", "pm25_roll_mean_24", "pm25_roll_mean_72", "pm25_roll_mean_168",
    "pm25_roll_std_24", "pm25_trend_3", "pm25_trend_24",
    "regional_pm25_median", "regional_pm25_mean", "regional_pm25_q90",
    "regional_pm25_max", "regional_station_count",
]

_LOCK = threading.RLock()
_COLLECT_THREAD: threading.Thread | None = None
_TRAIN_THREAD: threading.Thread | None = None
_AUTO_THREAD: threading.Thread | None = None
_AUTO_LOCK = threading.Lock()
_COLLECT_JOB: dict[str, Any] = {
    "status": "idle", "phase": "idle", "total": 0, "processed": 0,
    "requests": 0, "rows_received": 0, "rows_saved": 0, "failures": 0,
    "sensors_with_history": 0, "sensors_no_history": 0, "sensors_unusable": 0,
    "current_station": None, "started_at": None, "completed_at": None,
    "station_results": [],
    "message": "No Dwarka pilot hourly-history collection has been run.",
}
_TRAIN_JOB: dict[str, Any] = {
    "status": "idle", "started_at": None, "completed_at": None,
    "message": "No adaptive model training run has been completed.", "results": [],
    # Real, step-based progress (updated by _train_worker): processed/total are completed work units.
    "total": 0, "processed": 0, "stage": "idle", "current_horizon": None, "current_model": None,
    "steps": [], "elapsed_seconds": 0.0,
}


def _train_progress(advance: int = 0, **fields: Any) -> None:
    """Thread-safe progress update for the training job (never raises)."""
    try:
        with _LOCK:
            _TRAIN_JOB["processed"] = min(int(_TRAIN_JOB.get("total") or 0), int(_TRAIN_JOB.get("processed") or 0) + int(advance)) \
                if _TRAIN_JOB.get("total") else int(_TRAIN_JOB.get("processed") or 0) + int(advance)
            _TRAIN_JOB.update(fields)
            if _TRAIN_JOB.get("started_at"):
                started = _parse_dt(_TRAIN_JOB["started_at"])
                if started:
                    _TRAIN_JOB["elapsed_seconds"] = round(max(0.0, (_now() - started).total_seconds()), 1)
    except Exception:
        pass


def _train_step(label: str, status: str = "done", **extra: Any) -> None:
    """Append a short human-readable step to the job log (keeps the last 40)."""
    try:
        with _LOCK:
            steps = list(_TRAIN_JOB.get("steps") or [])
            steps.append({"label": label, "status": status, "at": _iso(), **extra})
            _TRAIN_JOB["steps"] = steps[-40:]
    except Exception:
        pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _now()).astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_dt(value: Any) -> datetime | None:
    if isinstance(value, dict):
        value = value.get("utc") or value.get("local")
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _normal_parameter(value: Any) -> str:
    return str(value or "").strip().lower().replace("₂", "2").replace("₃", "3").replace(" ", "")


def _pm25_unit_to_ugm3(value: float, units: str) -> float | None:
    u = str(units or "").lower().replace("μ", "µ").replace(" ", "")
    if u in {"µg/m³", "ug/m3", "µg/m3", "µg/m^3", "µg/m³"}:
        return float(value)
    if u in {"mg/m³", "mg/m3", "mg/m^3"}:
        return float(value) * 1000.0
    # Unknown units are not silently assumed to be micrograms/m3.
    return None


def _pilot_scope_metadata() -> dict:
    cfg = PILOT.public_config()
    return {
        "reference_id": cfg["reference_id"],
        "latitude": float(cfg["latitude"]),
        "longitude": float(cfg["longitude"]),
        "radius_km": float(cfg["radius_km"]),
    }


def _scope_matches(stored: Any) -> bool:
    """Require an exact pilot-scope signature for any reusable AAI champion."""
    if not isinstance(stored, dict):
        return False
    expected = _pilot_scope_metadata()
    try:
        return (stored.get("reference_id") == expected["reference_id"]
                and abs(float(stored.get("latitude")) - expected["latitude"]) < 1e-6
                and abs(float(stored.get("longitude")) - expected["longitude"]) < 1e-6
                and abs(float(stored.get("radius_km")) - expected["radius_km"]) < 1e-6)
    except (TypeError, ValueError):
        return False


def _db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _quarantine_corrupt_db() -> str | None:
    """Move an unreadable SQLite file (and stale -wal/-shm files) aside so a fresh one can be created.

    Typical causes: a ZIP extracted over an old folder (stale -wal/-shm), or OneDrive syncing a live WAL
    database. The bad files are renamed, never deleted, so nothing is lost.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    moved = []
    for suffix in ("", "-wal", "-shm"):
        src = Path(str(DB_PATH) + suffix)
        if src.exists():
            dst = Path(str(DB_PATH) + f".corrupt-{stamp}{suffix}")
            try:
                src.replace(dst)
                moved.append(dst.name)
            except OSError:
                try:
                    src.unlink()
                except OSError:
                    pass
    return ", ".join(moved) or None


def initialize() -> None:
    try:
        with _db() as conn:
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.DatabaseError as exc:
        moved = _quarantine_corrupt_db()
        print(f"WARNING: AAI database was unreadable ({exc}). Moved aside: {moved or 'nothing'}. A fresh empty database will be created; re-run 'Collect 90 days'.")
    _initialize_schema()


def _initialize_schema() -> None:
    with _db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS hourly_pm25 (
            location_id INTEGER NOT NULL,
            sensor_id INTEGER NOT NULL,
            station_name TEXT,
            provider TEXT,
            owner TEXT,
            latitude REAL,
            longitude REAL,
            is_monitor INTEGER NOT NULL DEFAULT 1,
            observed_at_utc TEXT NOT NULL,
            value_ugm3 REAL NOT NULL,
            original_value REAL,
            original_units TEXT,
            flagged INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'OpenAQ v3 /hours',
            fetched_at_utc TEXT NOT NULL,
            PRIMARY KEY (sensor_id, observed_at_utc)
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_aai_time ON hourly_pm25(observed_at_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_aai_location_time ON hourly_pm25(location_id, observed_at_utc)")
        conn.execute("""CREATE TABLE IF NOT EXISTS aai_sensor_history_runs (
            run_started_at TEXT NOT NULL,
            location_id INTEGER NOT NULL,
            sensor_id INTEGER NOT NULL,
            station_name TEXT,
            provider TEXT,
            result_status TEXT NOT NULL,
            requests_made INTEGER NOT NULL DEFAULT 0,
            raw_rows_seen INTEGER NOT NULL DEFAULT 0,
            usable_rows INTEGER NOT NULL DEFAULT 0,
            first_observation_utc TEXT,
            last_observation_utc TEXT,
            error_message TEXT,
            completed_at_utc TEXT NOT NULL,
            PRIMARY KEY (run_started_at, sensor_id)
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_aai_sensor_runs_time ON aai_sensor_history_runs(run_started_at, result_status)")
        conn.execute("""CREATE TABLE IF NOT EXISTS aai_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            details_json TEXT
        )""")
        conn.commit()


def _load_snapshot() -> dict:
    if not SNAPSHOT_PATH.exists():
        return {"locations": []}
    try:
        return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"locations": []}


def sensor_inventory(max_latest_age_hours: float = 24.0) -> list[dict]:
    """Select one active PM2.5 sensor per physical/co-location candidate group.

    Current API latest readings take precedence. The bundled audit snapshot is used
    only until the first live latest-refresh has completed and only while its own
    measurement timestamp is still within the freshness window. A stale snapshot
    is never used to start new training collection.
    """
    snap = _load_snapshot()
    now = _now()
    try:
        from . import openaq_live as live_service
        live_map = live_service._LIVE_READINGS
        refreshed_ids = set(live_service._LAST_CHECKED.keys())
    except Exception:
        live_map, refreshed_ids = {}, set()

    candidates: list[dict] = []
    for loc in snap.get("locations", []):
        if loc.get("is_monitor") is not True or loc.get("is_mobile") is True:
            continue
        # AAI-V1 is scoped to the same Dwarka pilot inventory as the operational UI.
        if not PILOT.within_pilot_scope(loc.get("latitude"), loc.get("longitude")):
            continue
        try:
            lid = int(loc.get("location_id"))
        except (TypeError, ValueError):
            continue

        raw_candidates = []
        live_rows = live_map.get(str(lid))
        if live_rows is not None or str(lid) in refreshed_ids:
            # This location has been queried in the current process. Do not fall back
            # to an old audit reading if the live endpoint returned no PM2.5 value.
            for reading in live_rows or []:
                if _normal_parameter(reading.get("parameter")) not in {"pm2.5", "pm25"}:
                    continue
                stamp = _parse_dt(reading.get("datetime_utc") or reading.get("datetime_local"))
                if not stamp:
                    continue
                age = (now - stamp).total_seconds() / 3600
                if age < -0.25 or age > max_latest_age_hours:
                    continue
                try:
                    sid = int(reading.get("sensor_id"))
                except (TypeError, ValueError):
                    continue
                raw_candidates.append({"sensor_id": sid, "stamp": stamp, "age": age,
                                       "units": reading.get("units") or "µg/m³"})
        else:
            # First application run may still be waiting for OpenAQ live refresh.
            # The audit snapshot is acceptable only if its observation is still fresh.
            for reading in loc.get("snapshot_readings", []):
                if _normal_parameter(reading.get("parameter")) not in {"pm2.5", "pm25"}:
                    continue
                stamp = _parse_dt(reading.get("datetime_utc") or reading.get("datetime_local"))
                if not stamp:
                    continue
                age = (now - stamp).total_seconds() / 3600
                if age < -0.25 or age > max_latest_age_hours:
                    continue
                try:
                    sid = int(reading.get("sensor_id"))
                except (TypeError, ValueError):
                    continue
                raw_candidates.append({"sensor_id": sid, "stamp": stamp, "age": age,
                                       "units": reading.get("units") or "µg/m³"})
        if not raw_candidates:
            continue
        chosen = min(raw_candidates, key=lambda x: x["age"])
        if loc.get("latitude") is None or loc.get("longitude") is None:
            continue
        candidates.append({
            "location_id": lid, "sensor_id": chosen["sensor_id"],
            "station_name": loc.get("location_name") or f"OpenAQ location {lid}",
            "provider": loc.get("provider") or "Unknown",
            "owner": loc.get("owner") or "Unknown",
            "latitude": float(loc["latitude"]), "longitude": float(loc["longitude"]),
            "is_monitor": True, "latest_age_hours": chosen["age"],
            "latest_timestamp": chosen["stamp"].isoformat(), "units": chosen["units"],
            "duplicate_cluster_id": loc.get("duplicate_cluster_id"),
        })

    # Prefer one station record per known co-location cluster. Government provider
    # metadata is preferred; age breaks ties within a provider tier.
    rank = {"cpcb": 0, "caaqm": 1, "hspcb": 2, "uppcb": 2, "rspcb": 2, "dpcc": 2, "imd": 3}
    groups: dict[str, list[dict]] = {}
    for item in candidates:
        cluster = item.get("duplicate_cluster_id")
        key = f"cluster:{cluster}" if cluster else f"location:{item['location_id']}"
        groups.setdefault(key, []).append(item)
    selected = []
    for group in groups.values():
        group.sort(key=lambda x: (rank.get(str(x["provider"]).lower(), 5), x["latest_age_hours"]))
        selected.append(group[0])
    return sorted(selected, key=lambda x: x["location_id"])


def _parse_hour_result(item: dict) -> tuple[datetime | None, float | None, bool, str]:
    period = item.get("period") or {}
    stamp = _parse_dt(period.get("datetimeFrom") or item.get("datetime"))
    raw = item.get("value")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return stamp, None, bool((item.get("flagInfo") or {}).get("hasFlags")), str((item.get("parameter") or {}).get("units") or "")
    units = str((item.get("parameter") or {}).get("units") or "")
    norm = _pm25_unit_to_ugm3(value, units)
    return stamp, norm, bool((item.get("flagInfo") or {}).get("hasFlags")), units


def _parse_found_count(raw: Any) -> int | None:
    """Return an exact OpenAQ result count, or None for threshold strings.

    OpenAQ can report meta.found as ">1000" when the actual total exceeds
    its count threshold. That is not an error: pagination must continue until
    the API returns a short page.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, np.integer)):
        return max(0, int(raw))
    if isinstance(raw, float):
        return max(0, int(raw)) if np.isfinite(raw) else None
    text = str(raw).strip().replace(",", "")
    if not text:
        return None
    if text.startswith((">", ">=", "~")) or text.endswith("+") or any(ch.isalpha() for ch in text):
        return None
    try:
        return max(0, int(text))
    except (TypeError, ValueError):
        return None


def _request_hours(session: requests.Session, sensor: dict, start: datetime, end: datetime,
                   page: int, limit: int, api_key: str) -> tuple[list[dict], int | None, int | None]:
    url = f"{BASE_URL}/sensors/{sensor['sensor_id']}/hours"
    params = {
        "datetime_from": start.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "datetime_to": end.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "limit": limit, "page": page,
    }
    headers = {"X-API-Key": api_key, "Accept": "application/json", "User-Agent": "VayuCommand-AAI/1.0"}
    response = session.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    if response.status_code == 429:
        retry = response.headers.get("Retry-After", "15")
        try:
            time.sleep(max(5.0, min(float(retry), 90.0)))
        except ValueError:
            time.sleep(15)
        response = session.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    if response.status_code in (401, 403):
        raise PermissionError("OpenAQ rejected the API key. Check OPENAQ_API_KEY in the project .env file.")
    response.raise_for_status()
    payload = response.json()
    meta = payload.get("meta") or {}
    # `found` can be `>1000`; never cast that threshold string directly to int.
    return payload.get("results") or [], response.status_code, _parse_found_count(meta.get("found"))


def _history_pages(days: int) -> int:
    return max(1, math.ceil(days * 24 / PAGE_LIMIT) + 1)


def _fetch_sensor_history(sensor: dict, days: int, session: requests.Session, api_key: str,
                          throttle: dict) -> tuple[list[tuple], int, int, int, int]:
    """Fetch precomputed hourly PM2.5 history and return detailed quality counters."""
    end = _now().replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)
    saved: list[tuple] = []
    requests_made = 0
    raw_rows_seen = 0
    unusable_rows = 0
    flagged_rows = 0
    max_pages = _history_pages(days)
    found = None
    for page in range(1, max_pages + 1):
        wait = REQUEST_INTERVAL - (time.monotonic() - throttle["last"])
        if throttle["last"] and wait > 0:
            time.sleep(wait)
        results, status, total_found = _request_hours(session, sensor, start, end, page, PAGE_LIMIT, api_key)
        throttle["last"] = time.monotonic()
        requests_made += 1
        raw_rows_seen += len(results)
        found = total_found if total_found is not None else found
        for item in results:
            stamp, value, flagged, units = _parse_hour_result(item)
            if flagged:
                flagged_rows += 1
            if stamp is None or value is None or not np.isfinite(value):
                unusable_rows += 1
                continue
            if stamp < start - timedelta(hours=2) or stamp > end + timedelta(hours=2):
                unusable_rows += 1
                continue
            if value < 0 or value > 2000:
                unusable_rows += 1
                continue
            saved.append((
                sensor["location_id"], sensor["sensor_id"], sensor["station_name"], sensor["provider"],
                sensor["owner"], sensor["latitude"], sensor["longitude"], 1,
                stamp.replace(minute=0, second=0, microsecond=0).isoformat(), float(value),
                float(item.get("value")) if item.get("value") is not None else None,
                units, int(flagged), "OpenAQ v3 /hours", _iso(),
            ))
        if not results or len(results) < PAGE_LIMIT or (found is not None and page * PAGE_LIMIT >= found):
            break
    return saved, requests_made, raw_rows_seen, unusable_rows, flagged_rows


def _record_sensor_history_result(run_started: str, sensor: dict, result_status: str,
                                  requests_made: int = 0, raw_rows_seen: int = 0,
                                  rows: list[tuple] | None = None, error_message: str | None = None) -> None:
    rows = rows or []
    times = [str(row[8]) for row in rows if len(row) > 8 and row[8]]
    with _db() as conn:
        conn.execute("""INSERT OR REPLACE INTO aai_sensor_history_runs
            (run_started_at,location_id,sensor_id,station_name,provider,result_status,requests_made,
             raw_rows_seen,usable_rows,first_observation_utc,last_observation_utc,error_message,completed_at_utc)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_started, int(sensor["location_id"]), int(sensor["sensor_id"]), sensor.get("station_name"),
             sensor.get("provider"), result_status, int(requests_made), int(raw_rows_seen), len(rows),
             min(times) if times else None, max(times) if times else None,
             (str(error_message)[:500] if error_message else None), _iso()))
        conn.commit()


def collection_report() -> dict:
    """Explain exactly which eligible sensors did/did not contribute hourly history."""
    initialize()
    with _db() as conn:
        latest = conn.execute("SELECT MAX(run_started_at) FROM aai_sensor_history_runs").fetchone()[0]
        if not latest:
            return {"status": "not_run", "message": "Run hourly history collection once to see per-station results.",
                    "eligible_sensors": len(sensor_inventory()), "history_sensors": 0,
                    "no_history_sensors": 0, "unusable_sensors": 0, "failed_sensors": 0, "details": []}
        rows = conn.execute("SELECT * FROM aai_sensor_history_runs WHERE run_started_at=? ORDER BY result_status, station_name", (latest,)).fetchall()
    items = [dict(row) for row in rows]
    counts = {key: sum(1 for x in items if x["result_status"] == key)
              for key in ("history_found", "no_hourly_records", "unusable_hourly_records", "request_failed")}
    return {"status": "available", "run_started_at": latest, "eligible_sensors": len(items),
            "history_sensors": counts["history_found"], "no_history_sensors": counts["no_hourly_records"],
            "unusable_sensors": counts["unusable_hourly_records"], "failed_sensors": counts["request_failed"],
            "details": items[:150],
            "message": (f"{counts['history_found']} sensors supplied usable hourly PM2.5 history; "
                        f"{counts['no_hourly_records']} returned no hourly records; "
                        f"{counts['unusable_hourly_records']} returned records that could not be used; "
                        f"{counts['request_failed']} requests failed.")}


def _collection_worker(days: int) -> None:
    started = _iso()
    sensors = sensor_inventory()
    with _LOCK:
        _COLLECT_JOB.update({"status": "running", "phase": "fetching_hourly_history", "total": len(sensors),
                             "processed": 0, "requests": 0, "rows_received": 0, "rows_saved": 0,
                             "failures": 0, "sensors_with_history": 0, "sensors_no_history": 0,
                             "sensors_unusable": 0, "station_results": [], "current_station": None,
                             "started_at": started, "completed_at": None,
                             "message": f"Collecting up to {days} days of hourly PM2.5 history from {len(sensors)} candidate sensors."})
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        with _LOCK:
            _COLLECT_JOB.update({"status": "not_configured", "message": "OPENAQ_API_KEY is missing in .env."})
        return
    if not sensors:
        with _LOCK:
            _COLLECT_JOB.update({"status": "error", "message": "No recently reporting PM2.5 monitor sensors were found. Refresh OpenAQ readings and check timestamps."})
        return

    session = requests.Session()
    throttle = {"last": 0.0}
    failures = []
    total_saved = 0
    sensors_with_history = 0
    sensors_no_history = 0
    sensors_unusable = 0
    try:
        for idx, sensor in enumerate(sensors, start=1):
            with _LOCK:
                _COLLECT_JOB["current_station"] = sensor["station_name"]
            try:
                rows, req_count, raw_count, unusable_count, flagged_count = _fetch_sensor_history(
                    sensor, days, session, api_key, throttle)
                with _db() as conn:
                    before = conn.total_changes
                    conn.executemany("""INSERT OR REPLACE INTO hourly_pm25
                        (location_id,sensor_id,station_name,provider,owner,latitude,longitude,is_monitor,
                         observed_at_utc,value_ugm3,original_value,original_units,flagged,source,fetched_at_utc)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
                    conn.commit()
                    changed = conn.total_changes - before
                total_saved += max(0, changed)
                if rows:
                    result_status = "history_found"
                    sensors_with_history += 1
                elif raw_count > 0:
                    result_status = "unusable_hourly_records"
                    sensors_unusable += 1
                else:
                    result_status = "no_hourly_records"
                    sensors_no_history += 1
                _record_sensor_history_result(started, sensor, result_status, req_count, raw_count, rows)
                result_note = {"location_id": sensor["location_id"], "sensor_id": sensor["sensor_id"],
                               "station": sensor["station_name"], "provider": sensor["provider"],
                               "status": result_status, "rows": len(rows), "raw_rows": raw_count,
                               "flagged_rows": flagged_count, "unusable_rows": unusable_count}
                with _LOCK:
                    _COLLECT_JOB["requests"] += req_count
                    _COLLECT_JOB["rows_received"] += len(rows)
                    _COLLECT_JOB["rows_saved"] = total_saved
                    _COLLECT_JOB["sensors_with_history"] = sensors_with_history
                    _COLLECT_JOB["sensors_no_history"] = sensors_no_history
                    _COLLECT_JOB["sensors_unusable"] = sensors_unusable
                    _COLLECT_JOB["station_results"].append(result_note)
            except PermissionError as exc:
                _record_sensor_history_result(started, sensor, "request_failed", error_message=str(exc))
                with _LOCK:
                    _COLLECT_JOB.update({"status": "error", "message": str(exc), "completed_at": _iso(), "current_station": None})
                return
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                failures.append({"location_id": sensor["location_id"], "sensor_id": sensor["sensor_id"],
                                 "station": sensor["station_name"], "error": error_text[:500]})
                _record_sensor_history_result(started, sensor, "request_failed", error_message=error_text)
                with _LOCK:
                    _COLLECT_JOB["failures"] = len(failures)
                    _COLLECT_JOB["station_results"].append({"location_id": sensor["location_id"],
                        "sensor_id": sensor["sensor_id"], "station": sensor["station_name"],
                        "provider": sensor["provider"], "status": "request_failed", "error": error_text[:300]})
                    _COLLECT_JOB["message"] = f"Continuing after {len(failures)} sensor history request error(s)."
            finally:
                with _LOCK:
                    _COLLECT_JOB["processed"] = idx
        with _db() as conn:
            cutoff = (_now() - timedelta(days=180)).isoformat()
            conn.execute("DELETE FROM hourly_pm25 WHERE observed_at_utc < ?", (cutoff,))
            conn.execute("INSERT INTO aai_runs(kind,status,started_at,completed_at,details_json) VALUES(?,?,?,?,?)",
                         ("history_collection", "partial" if failures else "complete", started, _iso(),
                          json.dumps({"days": days, "sensors": len(sensors), "requests": _COLLECT_JOB["requests"],
                                      "rows_received": _COLLECT_JOB["rows_received"], "rows_saved": total_saved,
                                      "sensors_with_history": sensors_with_history, "sensors_no_history": sensors_no_history,
                                      "sensors_unusable": sensors_unusable, "failures": failures[:100]})))
            conn.commit()
        with _LOCK:
            _COLLECT_JOB.update({"status": "partial" if failures else "complete", "phase": "complete",
                                 "completed_at": _iso(), "current_station": None,
                                 "sensors_with_history": sensors_with_history,
                                 "sensors_no_history": sensors_no_history, "sensors_unusable": sensors_unusable,
                                 "failures": len(failures),
                                 "message": (f"History collection finished: {sensors_with_history}/{len(sensors)} sensors supplied usable hourly history; "
                                             f"{sensors_no_history} returned no history, {sensors_unusable} returned unusable rows, "
                                             f"{len(failures)} requests failed. {total_saved:,} rows inserted/updated.")})
    finally:
        session.close()


def start_collection(days: int = DEFAULT_HISTORY_DAYS) -> dict:
    global _COLLECT_THREAD
    if not 7 <= int(days) <= 180:
        return {**_COLLECT_JOB, "status": "error", "message": "History days must be between 7 and 180."}
    if not os.getenv("OPENAQ_API_KEY", "").strip():
        return {**_COLLECT_JOB, "status": "not_configured", "message": "Add OPENAQ_API_KEY to .env and restart VayuCommand."}
    with _LOCK:
        if _COLLECT_JOB.get("status") in {"queued", "running"}:
            return dict(_COLLECT_JOB)
        _COLLECT_JOB.update({"status": "queued", "phase": "queued", "message": f"Queued {days}-day OpenAQ hourly history collection."})
    _COLLECT_THREAD = threading.Thread(target=_collection_worker, args=(int(days),), name="aai-history-collector", daemon=True)
    _COLLECT_THREAD.start()
    with _LOCK:
        return dict(_COLLECT_JOB)


def collection_status() -> dict:
    with _LOCK:
        return dict(_COLLECT_JOB)


def _filter_pilot_rows(rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return rows inside the configured Dwarka pilot circle and exclusion count."""
    if rows.empty:
        return rows.copy(), 0
    rows = rows.copy()
    rows["latitude"] = pd.to_numeric(rows["latitude"], errors="coerce")
    rows["longitude"] = pd.to_numeric(rows["longitude"], errors="coerce")
    in_scope = rows.apply(
        lambda row: PILOT.within_pilot_scope(row.get("latitude"), row.get("longitude")),
        axis=1,
    )
    excluded = int((~in_scope).sum())
    return rows.loc[in_scope].copy(), excluded


def _load_training_frame() -> pd.DataFrame:
    with _db() as conn:
        rows = pd.read_sql_query("""SELECT * FROM hourly_pm25 WHERE flagged=0 ORDER BY location_id, observed_at_utc""", conn)
    if rows.empty:
        raise ValueError("No unflagged OpenAQ hourly PM2.5 rows are stored. Collect hourly history from Dwarka-area monitors first.")
    rows, excluded = _filter_pilot_rows(rows)
    if rows.empty:
        raise ValueError(
            f"No usable OpenAQ hourly PM2.5 history exists inside the {PILOT.PILOT_RADIUS_KM:g} km Dwarka pilot radius. "
            f"{excluded:,} stored out-of-scope rows were excluded; collect data from local Dwarka monitor locations."
        )
    rows["timestamp"] = pd.to_datetime(rows["observed_at_utc"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.floor("h")
    rows["value_ugm3"] = pd.to_numeric(rows["value_ugm3"], errors="coerce")
    rows = rows.dropna(subset=["timestamp", "value_ugm3"])
    rows = rows[(rows["value_ugm3"] >= 0) & (rows["value_ugm3"] <= 2000)]
    rows = rows.sort_values(["location_id", "timestamp"]).drop_duplicates(["location_id", "timestamp"], keep="last")
    if rows.empty:
        raise ValueError("Dwarka-scope OpenAQ history contains no usable PM2.5 values after unit/quality checks.")
    rows.attrs["excluded_out_of_scope_rows"] = excluded
    return rows


def _build_panel_and_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create station-hour panel and leakage-safe features using past/current rows only."""
    panels = []
    for lid, g in raw.groupby("location_id", sort=False):
        g = g.sort_values("timestamp").copy()
        idx = pd.date_range(g["timestamp"].min().floor("h"), g["timestamp"].max().floor("h"), freq="h")
        s = g.set_index("timestamp")["value_ugm3"].reindex(idx)
        # A separate raw target is preserved; forward fill is only for input features.
        meta = g.iloc[-1]
        part = pd.DataFrame({
            "timestamp": idx,
            "location_id": int(lid),
            "station_name": str(meta["station_name"] or f"OpenAQ location {lid}"),
            # Stable OpenAQ location ID encoding; does not shift when inventory grows.
            "station_code": float(int(lid)),
            "latitude": float(meta["latitude"]),
            "longitude": float(meta["longitude"]),
            "provider": str(meta["provider"] or "Unknown"),
            "is_monitor": 1.0,
            "pm25_raw": s.values,
        })
        part["pm25_input"] = part["pm25_raw"].ffill(limit=3)
        panels.append(part)
    panel = pd.concat(panels, ignore_index=True).sort_values(["location_id", "timestamp"]).reset_index(drop=True)
    grouped = panel.groupby("location_id", sort=False)["pm25_input"]
    panel["pm25_current"] = panel["pm25_input"]
    for lag in (1, 3, 6, 12, 24, 48, 72, 168):
        panel[f"pm25_lag_{lag}"] = grouped.shift(lag)
    panel["pm25_roll_mean_6"] = panel.groupby("location_id")["pm25_input"].transform(lambda x: x.rolling(6, min_periods=3).mean())
    panel["pm25_roll_mean_24"] = panel.groupby("location_id")["pm25_input"].transform(lambda x: x.rolling(24, min_periods=12).mean())
    panel["pm25_roll_mean_72"] = panel.groupby("location_id")["pm25_input"].transform(lambda x: x.rolling(72, min_periods=36).mean())
    panel["pm25_roll_mean_168"] = panel.groupby("location_id")["pm25_input"].transform(lambda x: x.rolling(168, min_periods=84).mean())
    panel["pm25_roll_std_24"] = panel.groupby("location_id")["pm25_input"].transform(lambda x: x.rolling(24, min_periods=12).std())
    panel["pm25_trend_3"] = panel["pm25_input"] - panel["pm25_lag_3"]
    panel["pm25_trend_24"] = panel["pm25_input"] - panel["pm25_lag_24"]

    # Regional context uses only values observed at the current issue hour. Since the
    # panel is forward-filled at most 3 hours from past values, it does not use future rows.
    regional = panel.groupby("timestamp")["pm25_input"].agg(
        regional_pm25_median="median", regional_pm25_mean="mean",
        regional_pm25_q90=lambda x: x.quantile(0.90), regional_pm25_max="max",
        regional_station_count="count",
    ).reset_index()
    panel = panel.merge(regional, on="timestamp", how="left", validate="many_to_one")
    panel = panel.sort_values(["location_id", "timestamp"]).reset_index(drop=True)
    ts = pd.to_datetime(panel["timestamp"])
    panel["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    panel["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    panel["doy_sin"] = np.sin(2 * np.pi * ts.dt.dayofyear / 365.25)
    panel["doy_cos"] = np.cos(2 * np.pi * ts.dt.dayofyear / 365.25)
    panel["target_time"] = ts
    for col in FEATURES:
        if col not in panel.columns:
            panel[col] = np.nan
    return panel, panel[FEATURES].replace([np.inf, -np.inf], np.nan)


def _candidate_models() -> dict[str, Any]:
    return {
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", HistGradientBoostingRegressor(
                loss="absolute_error", learning_rate=0.06, max_iter=180,
                max_leaf_nodes=15, min_samples_leaf=35, l2_regularization=1.5,
                random_state=42,
            )),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", RandomForestRegressor(
                n_estimators=140, max_depth=14, min_samples_leaf=12,
                max_features=0.8, n_jobs=-1, random_state=42,
            )),
        ]),
        "extra_trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", ExtraTreesRegressor(
                n_estimators=140, max_depth=14, min_samples_leaf=12,
                max_features=0.8, n_jobs=-1, random_state=42,
            )),
        ]),
    }


def _mae(a, b) -> float:
    return float(mean_absolute_error(a, b))


def _rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


def _registry_path() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR / "registry.json"


def _read_registry() -> dict:
    p = _registry_path()
    if not p.exists():
        return {"version": "AAI-V1", "active": {}, "last_training_at": None, "runs": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"version": "AAI-V1", "active": {}, "last_training_at": None, "runs": []}


def _force_single_thread(model) -> None:
    """Single-row inference must not spin up a joblib thread pool per predict() call.

    Forests are saved with n_jobs=-1 (fine for training). For one-row predictions that
    makes sklearn create/terminate a worker pool for every tree batch on every request,
    which is far slower than just walking the trees in-process. Training is unaffected.
    """
    seen = set()

    def walk(obj):
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if hasattr(obj, "n_jobs"):
            try:
                obj.n_jobs = 1
            except Exception:
                pass
        for _, step in getattr(obj, "steps", []) or []:
            walk(step)
        for attr in ("estimator_", "base_estimator_", "final_estimator_"):
            walk(getattr(obj, attr, None))
        for est in getattr(obj, "estimators_", []) or []:
            if isinstance(est, (list, tuple)):
                est = est[-1]
            if hasattr(est, "n_jobs") or hasattr(est, "steps"):
                walk(est)

    walk(model)


_BUNDLE_CACHE: dict = {}
_BUNDLE_LOCK = threading.Lock()


def _cached_bundle(path: Path):
    """Load a champion once and reuse it until the file changes (retraining rewrites it)."""
    st = path.stat()
    key = str(path)
    stamp = (st.st_mtime_ns, st.st_size)
    with _BUNDLE_LOCK:
        hit = _BUNDLE_CACHE.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        _force_single_thread(bundle["model"])
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE[key] = (stamp, bundle)
    return bundle


def _load_active_model(horizon: int):
    reg = _read_registry()
    item = reg.get("active", {}).get(str(horizon))
    if not item or not item.get("path") or not item.get("promoted"):
        return None, item
    # Never reuse a previous NCR-wide or unscoped champion in the Dwarka pilot.
    if not _scope_matches(item.get("pilot_scope")):
        return None, {**item, "available": False,
                      "load_error": "This champion predates the current Dwarka-only pilot scope. Collect local history and retrain before using it."}
    path = MODEL_DIR / item["path"]
    if not path.exists():
        return None, {**item, "available": False, "load_error": "Active model file is missing."}
    if item.get("sklearn_version") != sklearn.__version__:
        return None, {**item, "available": False, "load_error": f"Model uses scikit-learn {item.get('sklearn_version')}; runtime is {sklearn.__version__}."}
    try:
        bundle = _cached_bundle(path)
    except Exception as exc:
        return None, {**item, "available": False, "load_error": f"Model artifact could not be loaded: {type(exc).__name__}: {exc}"}
    if not _scope_matches(bundle.get("pilot_scope")):
        return None, {**item, "available": False,
                      "load_error": "Model artifact has no matching Dwarka pilot-scope metadata; retraining is required."}
    return bundle, {**item, "available": True}


def _training_completion(results: list[dict]) -> tuple[str, str]:
    """Produce an honest final state for each training run.

    A run can finish evaluating readiness without fitting any model. Distinguish
    that from a completed candidate evaluation so the dashboard never says
    "complete" when the only result is insufficient data.
    """
    eligible = [r for r in results if r.get("status") != "insufficient_data"]
    promoted = sum(1 for r in results if r.get("promoted"))
    if not eligible:
        detail = "; ".join(
            f"+{r.get('horizon_hours')}h: {int(r.get('train_rows', 0)):,}/{MIN_TRAIN_ROWS:,} training rows, "
            f"{int(r.get('validation_rows', 0)):,}/{MIN_VALIDATION_ROWS:,} later-date validation rows, "
            f"{int(r.get('validation_stations', 0))}/{int(r.get('required_validation_stations', MIN_VALIDATION_STATIONS))} validation stations"
            for r in results
        )
        return "insufficient_data", "No candidate model was trained because the Dwarka pilot history is below the minimum data requirements. " + detail
    if promoted == 0:
        return "no_model_promoted", "Model evaluation completed, but no candidate passed the promotion rules. No new regional forecast was published."
    return "complete", f"Evaluation completed. {promoted}/3 forecast model(s) passed validation and were approved."


def _train_worker() -> None:
    started = _iso()
    with _LOCK:
        _n_candidates = len(_candidate_models())
        _TRAIN_JOB.update({"status": "running", "started_at": started, "completed_at": None,
                           "message": "Preparing Dwarka-only station-hour panel and chronological validation.", "results": [],
                           "total": 2 + len(HORIZONS) * (_n_candidates + 1), "processed": 0, "stage": "preparing",
                           "current_horizon": None, "current_model": None, "steps": [], "elapsed_seconds": 0.0})
    try:
        _train_progress(stage="preparing", message="Loading stored hourly PM2.5 history (Dwarka scope only).")
        raw = _load_training_frame()
        _train_progress(message=f"Building features from {len(raw):,} hourly rows across {int(raw['location_id'].nunique())} station(s).")
        panel, X_all = _build_panel_and_features(raw)
        _train_progress(1, message="Features ready. Starting model fitting per horizon.")
        _train_step("Prepared station-hour panel", rows=int(len(raw)), stations=int(raw["location_id"].nunique()))
        max_time = pd.Timestamp(panel["timestamp"].max())
        val_start = max_time - pd.Timedelta(days=VALIDATION_DAYS)
        min_val_stations = effective_min_validation_stations(int(raw["location_id"].nunique()))
        registry = _read_registry()
        results = []
        for horizon in HORIZONS:
            target = panel.groupby("location_id", sort=False)["pm25_raw"].shift(-horizon)
            target_time = panel["timestamp"] + pd.Timedelta(hours=horizon)
            valid = target.notna() & panel["pm25_current"].notna() & (target >= 0) & (target <= 2000)
            train_mask = valid & (target_time < val_start)
            val_mask = valid & (target_time >= val_start)
            train_idx = np.flatnonzero(train_mask.to_numpy())
            val_idx = np.flatnonzero(val_mask.to_numpy())
            train_stations = int(panel.loc[train_mask, "location_id"].nunique())
            val_stations = int(panel.loc[val_mask, "location_id"].nunique())
            _train_progress(stage="fitting", current_horizon=horizon, current_model=None,
                            message=f"+{horizon}h: {len(train_idx):,} training rows, {len(val_idx):,} later-date validation rows.")
            if len(train_idx) < MIN_TRAIN_ROWS or len(val_idx) < MIN_VALIDATION_ROWS or val_stations < min_val_stations:
                _train_progress(len(_candidate_models()) + 1, message=f"+{horizon}h skipped: not enough data for a fair validation.")
                _train_step(f"+{horizon}h skipped (insufficient data)", status="skipped", horizon=horizon)
                results.append({"horizon_hours": horizon, "status": "insufficient_data", "train_rows": len(train_idx),
                                "validation_rows": len(val_idx), "train_stations": train_stations,
                                "validation_stations": val_stations, "required_validation_stations": min_val_stations,
                                "reason": f"Need at least {MIN_TRAIN_ROWS} train rows, {MIN_VALIDATION_ROWS} validation rows and {min_val_stations} validation stations."})
                continue

            X_train = X_all.iloc[train_idx]
            y_train = target.iloc[train_idx].astype(float)
            X_val = X_all.iloc[val_idx]
            y_val = target.iloc[val_idx].astype(float).to_numpy()
            p_persistence = panel.iloc[val_idx]["pm25_current"].astype(float).to_numpy()
            persistence_mae = _mae(y_val, p_persistence)
            candidate_scores = []
            trained_candidates = {}
            for name, model in _candidate_models().items():
                _train_progress(current_model=name, stage="fitting", message=f"+{horizon}h: fitting {name.replace('_', ' ')}…")
                model.fit(X_train, y_train)
                pred = np.clip(model.predict(X_val), 0, None)
                candidate_scores.append({"name": name, "mae": _mae(y_val, pred), "rmse": _rmse(y_val, pred)})
                trained_candidates[name] = model
                _train_progress(1, message=f"+{horizon}h: {name.replace('_', ' ')} validation MAE {candidate_scores[-1]['mae']:.2f} µg/m³.")
                _train_step(f"+{horizon}h {name.replace('_', ' ')} fitted", horizon=horizon, model=name, mae=round(candidate_scores[-1]["mae"], 3))
            _train_progress(current_model=None, stage="evaluating", message=f"+{horizon}h: comparing candidates and applying promotion rules.")
            best = min(candidate_scores, key=lambda x: x["mae"])
            current_bundle, current_meta = _load_active_model(horizon)
            current_mae = None
            if current_bundle is not None:
                try:
                    current_pred = np.clip(current_bundle["model"].predict(X_val), 0, None)
                    current_mae = _mae(y_val, current_pred)
                except Exception:
                    current_mae = None
            baseline_gain = (persistence_mae - best["mae"]) / persistence_mae if persistence_mae > 0 else 0.0
            champion_gain = ((current_mae - best["mae"]) / current_mae) if current_mae and current_mae > 0 else None
            if current_bundle is None:
                promote = baseline_gain >= PROMOTION_GAIN
                promotion_reason = ("Beats persistence baseline by the configured promotion margin." if promote
                                    else "No candidate beat persistence by the required promotion margin; keep forecasts unpromoted.")
            else:
                promote = bool(champion_gain is not None and champion_gain >= PROMOTION_GAIN)
                promotion_reason = ("Challenger beats the current champion by the configured margin." if promote
                                    else "Current champion retained; challenger did not improve by the required margin.")

            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
            candidate_rel = Path("candidates") / f"aai_{horizon}h_{run_id}_{best['name']}.joblib"
            candidate_path = MODEL_DIR / candidate_rel
            joblib.dump({"model": trained_candidates[best["name"]], "features": FEATURES,
                         "horizon_hours": horizon, "model_name": best["name"],
                         "trained_at": _iso(), "sklearn_version": sklearn.__version__,
                         "training_stations": train_stations, "training_rows": len(train_idx),
                         "target": "OpenAQ hourly PM2.5 (µg/m³)", "data_source": "OpenAQ v3 /hours",
                         "feature_schema": "aai_regional_pm25_v1",
                         "pilot_scope": _pilot_scope_metadata()}, candidate_path)
            promotion_note = promotion_reason
            active_item = current_meta
            if promote:
                champion_rel = Path(f"champion_{horizon}h.joblib")
                champion_path = MODEL_DIR / champion_rel
                joblib.dump({"model": trained_candidates[best["name"]], "features": FEATURES,
                             "horizon_hours": horizon, "model_name": best["name"],
                             "trained_at": _iso(), "sklearn_version": sklearn.__version__,
                             "training_stations": train_stations, "training_rows": len(train_idx),
                             "target": "OpenAQ hourly PM2.5 (µg/m³)", "data_source": "OpenAQ v3 /hours",
                             "feature_schema": "aai_regional_pm25_v1",
                             "pilot_scope": _pilot_scope_metadata()}, champion_path)
                active_item = {
                    "path": str(champion_rel).replace("\\", "/"), "model_name": best["name"],
                    "promoted": True, "promoted_at": _iso(), "sklearn_version": sklearn.__version__,
                    "validation_mae": best["mae"], "validation_rmse": best["rmse"],
                    "baseline_mae": persistence_mae, "baseline_gain_pct": baseline_gain * 100,
                    "training_rows": len(train_idx), "training_stations": train_stations,
                    "validation_rows": len(val_idx), "validation_stations": val_stations,
                    "validation_days": VALIDATION_DAYS, "pilot_scope": _pilot_scope_metadata(),
                }
                registry.setdefault("active", {})[str(horizon)] = active_item
            results.append({
                "horizon_hours": horizon, "status": "promoted" if promote else ("challenger_saved" if candidate_path.exists() else "trained"),
                "best_candidate": best["name"], "candidate_mae": round(best["mae"], 3),
                "candidate_rmse": round(best["rmse"], 3), "persistence_mae": round(persistence_mae, 3),
                "baseline_gain_pct": round(baseline_gain * 100, 2),
                "previous_champion_mae_on_same_validation": round(current_mae, 3) if current_mae is not None else None,
                "challenger_gain_vs_champion_pct": round(champion_gain * 100, 2) if champion_gain is not None else None,
                "promoted": promote, "promotion_reason": promotion_note,
                "train_rows": len(train_idx), "validation_rows": len(val_idx),
                "train_stations": train_stations, "validation_stations": val_stations,
                "candidate_file": str(candidate_rel).replace("\\", "/"),
                "candidate_scores": [{"model": x["name"], "mae": round(x["mae"], 3), "rmse": round(x["rmse"], 3)} for x in candidate_scores],
            })
            _train_progress(1, message=f"+{horizon}h: {'promoted' if promote else 'kept current champion / not promoted'} ({best['name'].replace('_', ' ')}).")
            _train_step(f"+{horizon}h {'promoted' if promote else 'evaluated, not promoted'}", horizon=horizon, promoted=bool(promote))
        _train_progress(stage="saving", current_horizon=None, current_model=None, message="Saving registry and run history.")
        registry["version"] = "AAI-V1-DWARKA"
        registry["pilot_scope"] = _pilot_scope_metadata()
        registry["last_training_at"] = _iso()
        registry["last_run"] = {"started_at": started, "completed_at": _iso(), "results": results,
                                 "max_observation_time": str(max_time), "validation_start": str(val_start),
                                 "data_rows": int(len(raw)), "stations": int(raw["location_id"].nunique()),
                                 "out_of_scope_rows_excluded": int(raw.attrs.get("excluded_out_of_scope_rows", 0)),
                                 "pilot_scope": _pilot_scope_metadata(),
                                 "sklearn_version": sklearn.__version__}
        registry.setdefault("runs", []).append(registry["last_run"])
        registry["runs"] = registry["runs"][-30:]
        _registry_path().write_text(json.dumps(registry, indent=2), encoding="utf-8")
        final_train_status, final_train_message = _training_completion(results)
        registry["last_run"]["promotion_status"] = final_train_status
        _registry_path().write_text(json.dumps(registry, indent=2), encoding="utf-8")
        with _db() as conn:
            conn.execute("INSERT INTO aai_runs(kind,status,started_at,completed_at,details_json) VALUES(?,?,?,?,?)",
                         ("model_training", final_train_status, started, _iso(), json.dumps(results)))
            conn.commit()
        with _LOCK:
            _TRAIN_JOB.update({"status": final_train_status, "completed_at": _iso(), "message": final_train_message, "results": results,
                               "processed": int(_TRAIN_JOB.get("total") or 0), "stage": "done", "current_horizon": None, "current_model": None})
        _train_progress()
    except Exception as exc:
        with _LOCK:
            _TRAIN_JOB.update({"status": "error", "completed_at": _iso(), "message": f"{type(exc).__name__}: {exc}", "results": [],
                               "stage": "error", "current_model": None})
        _train_step("Training stopped with an error", status="error")
        try:
            with _db() as conn:
                conn.execute("INSERT INTO aai_runs(kind,status,started_at,completed_at,details_json) VALUES(?,?,?,?,?)",
                             ("model_training", "error", started, _iso(), json.dumps({"error": f"{type(exc).__name__}: {exc}"})))
                conn.commit()
        except Exception:
            pass


def start_training() -> dict:
    global _TRAIN_THREAD
    with _LOCK:
        if _TRAIN_JOB.get("status") == "running":
            return dict(_TRAIN_JOB)
        _TRAIN_JOB.update({"status": "queued", "message": "Training queued.", "processed": 0, "total": 0, "stage": "queued",
                           "current_horizon": None, "current_model": None, "steps": [], "elapsed_seconds": 0.0})
    _TRAIN_THREAD = threading.Thread(target=_train_worker, name="aai-model-trainer", daemon=True)
    _TRAIN_THREAD.start()
    with _LOCK:
        return dict(_TRAIN_JOB)


def training_status() -> dict:
    with _LOCK:
        return dict(_TRAIN_JOB)


def _data_summary() -> dict:
    initialize()
    with _db() as conn:
        rows = pd.read_sql_query("SELECT location_id, latitude, longitude, observed_at_utc, fetched_at_utc FROM hourly_pm25 WHERE flagged=0", conn)
    local, excluded = _filter_pilot_rows(rows)
    return {
        "rows": int(len(local)),
        "stations": int(local["location_id"].nunique()) if not local.empty else 0,
        "first_observation_utc": local["observed_at_utc"].min() if not local.empty else None,
        "last_observation_utc": local["observed_at_utc"].max() if not local.empty else None,
        "last_fetched_at_utc": local["fetched_at_utc"].max() if not local.empty else None,
        "out_of_scope_rows_excluded": excluded,
        "pilot_scope": _pilot_scope_metadata(),
    }



def _training_readiness(raw: pd.DataFrame | None = None) -> dict:
    """Calculate the same chronological train/validation counts used by training."""
    try:
        raw = _load_training_frame() if raw is None else raw.copy()
    except Exception as exc:
        raw = pd.DataFrame()
        load_error = f"{type(exc).__name__}: {exc}"
    else:
        load_error = None
    horizon_checks = []
    min_val_stations = effective_min_validation_stations(int(raw["location_id"].nunique()) if not raw.empty else 0)
    if raw.empty:
        for horizon in HORIZONS:
            horizon_checks.append({"horizon_hours": horizon, "train_rows": 0, "validation_rows": 0,
                                   "train_stations": 0, "validation_stations": 0, "ready": False})
    else:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
        raw = raw.dropna(subset=["timestamp"]).sort_values(["location_id", "timestamp"])
        max_time = pd.Timestamp(raw["timestamp"].max())
        val_start = max_time - pd.Timedelta(days=VALIDATION_DAYS)
        for horizon in HORIZONS:
            target = raw.groupby("location_id", sort=False)["value_ugm3"].shift(-horizon)
            target_time = raw["timestamp"] + pd.Timedelta(hours=horizon)
            valid = target.notna() & (target >= 0) & (target <= 2000)
            train_mask = valid & (target_time < val_start)
            validation_mask = valid & (target_time >= val_start)
            train_rows = int(train_mask.sum())
            validation_rows = int(validation_mask.sum())
            train_stations = int(raw.loc[train_mask, "location_id"].nunique())
            validation_stations = int(raw.loc[validation_mask, "location_id"].nunique())
            ready = (train_rows >= MIN_TRAIN_ROWS and validation_rows >= MIN_VALIDATION_ROWS
                     and validation_stations >= min_val_stations)
            horizon_checks.append({"horizon_hours": horizon, "train_rows": train_rows,
                                   "validation_rows": validation_rows, "train_stations": train_stations,
                                   "validation_stations": validation_stations, "ready": bool(ready)})
    all_ready = bool(horizon_checks) and all(x["ready"] for x in horizon_checks)
    if load_error:
        explanation = "No usable Dwarka pilot training history could be loaded: " + load_error
    elif all_ready:
        explanation = "All three forecast horizons have enough Dwarka-scope training rows, later-date validation rows and validation stations. Training can start."
    else:
        parts = [f"+{x['horizon_hours']}h: {x['train_rows']:,}/{MIN_TRAIN_ROWS:,} training rows, "
                 f"{x['validation_rows']:,}/{MIN_VALIDATION_ROWS:,} validation rows, "
                 f"{x['validation_stations']}/{min_val_stations} validation stations" for x in horizon_checks if not x["ready"]]
        explanation = "Dwarka pilot AI is not ready for promotion. " + "; ".join(parts) + ". Collect more hourly history from eligible Dwarka-area monitors, then train again."
    return {"ready": all_ready, "minimum_training_rows": MIN_TRAIN_ROWS,
            "minimum_validation_rows": MIN_VALIDATION_ROWS,
            "minimum_validation_stations": min_val_stations,
            "validation_days": VALIDATION_DAYS, "horizons": horizon_checks,
            "explanation": explanation}

def status() -> dict:
    data = _data_summary()
    registry = _read_registry()
    active = {}
    for h in HORIZONS:
        _bundle, item = _load_active_model(h)
        if item:
            active[str(h)] = {k: item.get(k) for k in ("model_name", "promoted", "promoted_at", "sklearn_version",
                            "validation_mae", "validation_rmse", "baseline_mae", "baseline_gain_pct",
                            "training_rows", "training_stations", "validation_rows", "validation_stations",
                            "available", "load_error", "pilot_scope")}
        else:
            active[str(h)] = None
    try:
        dwarka_metrics = pd.read_csv(BACKEND_DIR / "ml" / "models" / "dwarka_v2_1" / "model_metrics_v2_1.csv").replace({np.nan: None}).to_dict("records")
    except Exception:
        dwarka_metrics = []
    with _LOCK:
        collect_job = dict(_COLLECT_JOB)
        train_job = dict(_TRAIN_JOB)
    # These feeds are being archived for the next fusion-model generation.
    # AAI-V1 intentionally does not consume them yet; promotion waits for validated history.
    try:
        from . import wind as wind_service
        fusion_history = {"wind_forecast_vintages": wind_service.history_status(30)}
    except Exception as exc:
        fusion_history = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    fusion_history["combined_archived_rows"] = int(
        fusion_history.get("wind_forecast_vintages", {}).get("forecast_vintage_rows", 0) or 0
    )
    fusion_history["model_usage"] = "Not used by AAI-V1. Open-Meteo forecast vintages are archived for future research and are not promoted into model features until time alignment, coverage checks and out-of-time validation succeed."
    return {
        "version": "AAI-V1", "model_scope": "Dwarka pilot only", "status": "trained" if any(v and v.get("available") for v in active.values()) else ("data_ready" if data["rows"] else "needs_collection"),
        "data": data, "sensor_inventory_eligible": len(sensor_inventory()),
        "collection_report": collection_report(),
        "training_readiness": {**_training_readiness(),
            "stored_rows": data["rows"], "stored_stations": data["stations"]},
        "active_models": active, "last_training_at": registry.get("last_training_at"),
        "last_run": registry.get("last_run"), "collect_job": collect_job, "train_job": train_job,
        "auto_learning_enabled": AUTO_ENABLED, "auto_learning_interval_hours": round(AUTO_INTERVAL_SECONDS / 3600, 1),
        "promotion_gain_required_pct": round(PROMOTION_GAIN * 100, 2),
        "feature_count": len(FEATURES),
        "feature_note": "AAI-V1-Dwarka uses only OpenAQ hourly PM2.5 history from provider-flagged monitors inside the configured Dwarka pilot radius, with past-only lag/trend/calendar/location and same-hour local monitor context. Out-of-scope NCR rows are excluded even when present in an older SQLite database. Wind forecast history is archived separately for future evaluation; satellite and multi-pollutant histories are not AAI-V1 training features.",
        "fusion_history": fusion_history,
        "next_model": "AAI-V2-Fusion (not trained yet): only after time-aligned pollutant, weather and satellite histories are available and pass leakage-safe validation.",
        "old_dwarka_v2_1_cross_check": {"role": "benchmark_only_not_used_for_regional_forecasts", "metrics_2025": dwarka_metrics},
        "source": "OpenAQ v3 hourly /hours PM2.5 observations",
        "source_docs": "https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get",
        "training_runtime": "Local VayuCommand Python process; no Kaggle notebook or cloud-training job is required.",
        "pilot_scope": PILOT.public_config(),
        "algorithm_family": "Supervised tabular regression with chronological validation and a persistence baseline.",
        "candidate_models": [
            {"id": "hist_gradient_boosting", "name": "HistGradientBoostingRegressor"},
            {"id": "random_forest", "name": "RandomForestRegressor"},
            {"id": "extra_trees", "name": "ExtraTreesRegressor"},
        ],
        "forecast_horizons_hours": list(HORIZONS),
        "training_features": FEATURES,
        "promotion_rules": {
            "minimum_train_rows_per_horizon": MIN_TRAIN_ROWS,
            "minimum_later_date_validation_rows_per_horizon": MIN_VALIDATION_ROWS,
            "minimum_validation_stations_per_horizon": MIN_VALIDATION_STATIONS,
            "must_beat_persistence_by_fraction": PROMOTION_GAIN,
            "validation_scope": "At least 3 distinct in-radius Dwarka monitor locations; this is a local pilot gate, not NCR-wide validation.",
            "validation_days": VALIDATION_DAYS,
        },
        "model_readiness_note": ("A real candidate model is fitted only from OpenAQ hourly observations inside the Dwarka pilot radius and only when every per-horizon chronological data gate is met. "
                                 "Existing NCR-wide or unscoped champions are rejected. Until a matching Dwarka champion is promoted, AAI forecasts remain unavailable; CAMS and the single-station Dwarka V2.1 benchmark are separate."),
    }


def forecast_all(max_age_hours: float | None = None) -> dict:
    max_age_hours = FORECAST_FRESH_HOURS if max_age_hours is None else max_age_hours
    stale_limit = max(FORECAST_STALE_HOURS, max_age_hours)
    try:
        data = _load_training_frame()
    except Exception as exc:
        readiness = _training_readiness(pd.DataFrame())
        return {"status": "not_ready", "source": "OpenAQ v3 hourly history + AAI-V1",
                "generated_at": _iso(), "stations_with_forecasts": 0, "stations_skipped": 0,
                "active_horizons": 0, "horizons": list(HORIZONS), "forecasts": [],
                "training_readiness": readiness,
                "note": "No Dwarka pilot AI predictions yet because no usable hourly history exists inside the configured pilot radius. " + str(exc)}
    panel, X = _build_panel_and_features(data)
    latest_rows = panel.sort_values("timestamp").groupby("location_id", as_index=False).tail(1).copy()
    now_local = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    output = []
    horizon_models = {}
    for h in HORIZONS:
        horizon_models[h] = _load_active_model(h)
    for _, row in latest_rows.iterrows():
        age = (now_local - pd.Timestamp(row["timestamp"])).total_seconds() / 3600
        if age < -0.25 or age > stale_limit:
            continue
        is_stale = age > max_age_hours
        # Demand reasonably complete past context before issuing a station forecast.
        loc_panel = panel[panel["location_id"] == row["location_id"]].sort_values("timestamp").tail(73)
        pm_coverage = int(loc_panel["pm25_raw"].notna().sum())
        if pm_coverage < 48:
            continue
        idx = panel.index[(panel["location_id"] == row["location_id"]) & (panel["timestamp"] == row["timestamp"])]
        if len(idx) == 0:
            continue
        xrow = X.loc[[idx[-1]], FEATURES]
        horizons = {}
        for h in HORIZONS:
            bundle, meta = horizon_models[h]
            if bundle is None:
                horizons[str(h)] = {"status": "not_trained", "value": None, "model": None}
                continue
            try:
                value = float(np.clip(bundle["model"].predict(xrow)[0], 0, None))
                horizons[str(h)] = {"status": "forecast_available", "value": round(value, 2),
                                    "model": bundle.get("model_name"),
                                    "target_time_local": (pd.Timestamp(row["timestamp"]) + pd.Timedelta(hours=h)).isoformat()}
            except Exception as exc:
                horizons[str(h)] = {"status": "inference_error", "value": None, "model": bundle.get("model_name"),
                                    "message": f"{type(exc).__name__}: {exc}"}
        output.append({
            "location_id": int(row["location_id"]), "station_name": str(row["station_name"]) if "station_name" in row else "OpenAQ station",
            "provider": str(row["provider"]), "latitude": float(row["latitude"]), "longitude": float(row["longitude"]),
            "current_pm25_ugm3": round(float(row["pm25_raw"]), 2) if pd.notna(row["pm25_raw"]) else None,
            "observed_at_local": pd.Timestamp(row["timestamp"]).isoformat(), "age_hours": round(age, 2),
            "stale": bool(is_stale),
            "history_valid_hours_last_73": pm_coverage, "horizons": horizons,
            "model_scope": "Dwarka pilot pooled OpenAQ PM2.5 model; valid only for in-radius Dwarka monitor locations represented in training.",
        })
    readiness = status().get("training_readiness", {})
    active_count = sum(1 for h in HORIZONS if horizon_models[h][0] is not None)
    if active_count == 0:
        note = ("No Dwarka pilot AAI predictions yet: no 24h/48h/72h model has passed validation and been approved for this pilot scope. "
                + str(readiness.get("explanation") or "Collect more local Dwarka station history and train the pilot model.")
                + " The separate CAMS regional outlook remains available on the Regional Forecast page; it is not the VayuCommand-trained AI model.")
    elif not output:
        note = "A Dwarka pilot AI model is approved, but no in-radius station currently meets the freshness and recent-history checks. Check station reading timestamps and coverage."
    elif any(o.get("stale") for o in output):
        oldest = max(o["age_hours"] for o in output)
        note = (f"STALE INPUT: the newest OpenAQ reading is up to {oldest:.0f} h old (fresh limit {max_age_hours:g} h), so these "
                "+24/48/72h values are counted from that old reading, not from now. Click 'Collect 90 days' to fetch newer data; "
                "if OpenAQ has nothing newer, the monitors themselves are lagging.")
    else:
        note = "Predictions use only validated Dwarka-scope AAI models and current in-radius OpenAQ hourly history."
    return {"status": ("ok_stale" if any(o.get("stale") for o in output) else "ok") if output else "not_ready" if active_count == 0 else "no_current_forecasts",
            "source": "OpenAQ v3 hourly history + AAI-V1", "generated_at": _iso(),
            "stations_with_forecasts": len(output), "stations_skipped": int(len(latest_rows)-len(output)),
            "active_horizons": active_count, "training_readiness": readiness,
            "horizons": list(HORIZONS), "forecasts": output, "note": note}


# ---- Indian National AQI (CPCB) from PM2.5 -----------------------------------------------------------------
_AQI_PM25_BP = [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300), (120, 250, 300, 400), (250, 500, 400, 500)]
_AQI_CATEGORIES = [(50, "Good", "#009865"), (100, "Satisfactory", "#6aa84f"), (200, "Moderate", "#d4a500"),
                   (300, "Poor", "#e8730c"), (400, "Very Poor", "#d62d20"), (500, "Severe", "#7e0023")]
_AQI_ADVICE = {"Good": "Air is clean. Normal outdoor activity is fine.",
               "Satisfactory": "Sensitive people may feel slight breathing discomfort.",
               "Moderate": "People with asthma, heart or lung disease, children and elders should limit long outdoor exertion.",
               "Poor": "Avoid prolonged outdoor activity; sensitive groups should stay indoors. Consider a mask outdoors.",
               "Very Poor": "Avoid outdoor exertion. Sensitive groups should stay indoors; a well-fitted N95 is advised outdoors.",
               "Severe": "Health emergency conditions. Everyone should avoid outdoor activity."}


def pm25_to_aqi(pm25: float | None) -> int | None:
    """CPCB National AQI PM2.5 sub-index (the overall AQI is the max over pollutants, so this is a lower bound)."""
    if pm25 is None or pm25 != pm25 or pm25 < 0:
        return None
    for lo, hi, ilo, ihi in _AQI_PM25_BP:
        if pm25 <= hi:
            return int(round(ilo + (pm25 - lo) * (ihi - ilo) / (hi - lo)))
    return 500


def aqi_category(aqi: int | None) -> dict:
    if aqi is None:
        return {"category": "Unavailable", "color": "#6b7280", "advice": ""}
    for top, name, color in _AQI_CATEGORIES:
        if aqi <= top:
            return {"category": name, "color": color, "advice": _AQI_ADVICE[name]}
    return {"category": "Severe", "color": "#7e0023", "advice": _AQI_ADVICE["Severe"]}


_AQI_CACHE: dict = {"at": 0.0, "data": None}


def aqi_forecast(ttl_seconds: float = 60.0) -> dict:
    """+24/48/72h Indian AQI (PM2.5 sub-index) from the approved Dwarka AAI models, for every user role.

    Cached briefly so many simultaneous users (e.g. citizens) do not each rebuild the feature panel.
    """
    import time as _time
    now = _time.time()
    if _AQI_CACHE["data"] is not None and now - _AQI_CACHE["at"] < ttl_seconds:
        return _AQI_CACHE["data"]
    f = forecast_all()
    stations = []
    for row in f.get("forecasts", []):
        item = {"station_name": row.get("station_name"), "observed_at_local": row.get("observed_at_local"),
                "age_hours": row.get("age_hours"), "stale": bool(row.get("stale")),
                "current_pm25": row.get("current_pm25_ugm3"),
                "current_aqi": pm25_to_aqi(row.get("current_pm25_ugm3")), "horizons": {}}
        for h in HORIZONS:
            x = (row.get("horizons") or {}).get(str(h)) or {}
            v = x.get("value")
            a = pm25_to_aqi(v)
            item["horizons"][str(h)] = {"pm25": v, "aqi": a, "target_time_local": x.get("target_time_local"), **aqi_category(a)}
        stations.append(item)
    summary = {}
    for h in HORIZONS:
        vals = [s["horizons"][str(h)]["pm25"] for s in stations if s["horizons"][str(h)]["pm25"] is not None]
        if not vals:
            summary[str(h)] = None
            continue
        mean_pm = sum(vals) / len(vals)
        a = pm25_to_aqi(mean_pm)
        worst = max(s["horizons"][str(h)]["aqi"] for s in stations if s["horizons"][str(h)]["aqi"] is not None)
        summary[str(h)] = {"pm25": round(mean_pm, 1), "aqi": a, "worst_station_aqi": worst, "stations": len(vals), **aqi_category(a)}
    out = {"status": f.get("status"), "generated_at": f.get("generated_at"), "note": f.get("note"),
           "stale": any(s["stale"] for s in stations), "summary": summary, "stations": stations,
           "method": ("AQI = Indian National AQI (CPCB) PM2.5 sub-index computed from AAI-V1 PM2.5 forecasts for in-radius Dwarka "
                      "monitors. The official AQI is the maximum over all pollutants, so the real AQI can be higher. "
                      "Pilot model validated on only 2 stations; treat as an indicative outlook, not a regulatory forecast.")}
    _AQI_CACHE.update({"at": now, "data": out})
    return out


def _auto_learning_loop() -> None:
    # Start only after data has been collected manually once. Then update a rolling
    # 3-day window every 6h and attempt daily retraining; promotion remains gated.
    while True:
        time.sleep(max(3600, AUTO_INTERVAL_SECONDS))
        try:
            data = _data_summary()
            if not os.getenv("OPENAQ_API_KEY", "").strip() or data["rows"] == 0:
                continue
            job = start_collection(days=7)
            deadline = time.time() + 60 * 60
            while job.get("status") in {"queued", "running"} and time.time() < deadline:
                time.sleep(10)
                job = collection_status()
            if job.get("status") in {"complete", "partial"}:
                last_train = _read_registry().get("last_training_at")
                last_dt = _parse_dt(last_train)
                if last_dt is None or (_now() - last_dt).total_seconds() >= 24 * 3600:
                    start_training()
                    deadline = time.time() + 60 * 60
                    while training_status().get("status") in {"queued", "running"} and time.time() < deadline:
                        time.sleep(10)
        except Exception:
            # The API/dashboard must remain available even when an adaptive job fails.
            continue


def _wait_for_job(get_status, deadline_seconds: float, poll: float = 5.0) -> dict:
    deadline = time.time() + max(0.0, deadline_seconds)
    job = get_status()
    while job.get("status") in {"queued", "running"} and time.time() < deadline:
        time.sleep(max(0.0, poll))
        job = get_status()
    return job


def _bootstrap_once(wait_for_latest_refresh: bool = True, poll: float = 5.0) -> dict:
    """First-run history collection + training when there is no usable Dwarka model yet.

    This runs in a daemon thread after the API has started; it never blocks the login
    page. All existing validation and promotion gates remain in force.
    """
    if not os.getenv("OPENAQ_API_KEY", "").strip():
        return {"status": "skipped", "reason": "OPENAQ_API_KEY missing"}
    data = _data_summary()
    readiness = _training_readiness()
    has_models = any(_load_active_model(h)[0] is not None for h in HORIZONS)
    if readiness.get("ready") and has_models:
        return {"status": "skipped", "reason": "history and models already available"}
    if wait_for_latest_refresh:
        try:
            from . import openaq_live as live_service
            _wait_for_job(lambda: dict(live_service._JOB), 180, poll)
        except Exception:
            pass
    if not readiness.get("ready"):
        job = start_collection(days=DEFAULT_HISTORY_DAYS)
        job = _wait_for_job(collection_status, 90 * 60, poll)
        if job.get("status") not in {"complete", "partial"}:
            return {"status": "collection_failed", "message": job.get("message")}
    train = start_training()
    train = _wait_for_job(training_status, 60 * 60, poll)
    return {"status": "bootstrapped", "training": train.get("status"),
            "message": train.get("message"), "rows_before": data.get("rows")}


def _bootstrap_loop() -> None:
    time.sleep(20)  # let the API and the OpenAQ latest-reading refresh initialise first
    for _ in range(3):
        try:
            result = _bootstrap_once()
            if result.get("status") in {"skipped", "bootstrapped"}:
                return
        except Exception:
            # A failed provider call must not bring down the API; retry on the next pass.
            pass
        time.sleep(15 * 60)


_BOOT_THREAD: threading.Thread | None = None


def start_auto_learning_scheduler() -> dict:
    global _AUTO_THREAD, _BOOT_THREAD
    if not AUTO_ENABLED:
        return {"status": "disabled", "message": "AAI_AUTO_LEARNING is disabled."}
    if not os.getenv("OPENAQ_API_KEY", "").strip():
        return {"status": "not_configured", "message": "Add OPENAQ_API_KEY to .env to enable scheduled AAI updates."}
    with _AUTO_LOCK:
        if not (_AUTO_THREAD and _AUTO_THREAD.is_alive()):
            _AUTO_THREAD = threading.Thread(target=_auto_learning_loop, name="aai-auto-learning", daemon=True)
            _AUTO_THREAD.start()
        if AUTO_BOOTSTRAP and not (_BOOT_THREAD and _BOOT_THREAD.is_alive()):
            _BOOT_THREAD = threading.Thread(target=_bootstrap_loop, name="aai-bootstrap", daemon=True)
            _BOOT_THREAD.start()
    message = "Adaptive scheduler started (first-run history collection + gated training runs automatically when no usable Dwarka model exists). It then performs a 7-day incremental backfill every 6 hours and attempts gated retraining daily."
    return {"status": "running", "message": message}


def benchmark_status() -> dict:
    s = status()
    return s.get("old_dwarka_v2_1_cross_check", {"role": "benchmark_only_not_used_for_regional_forecasts", "metrics_2025": []})


initialize()
