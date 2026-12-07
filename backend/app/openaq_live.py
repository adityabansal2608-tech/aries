"""OpenAQ Dwarka pilot monitor inventory, timestamp-aware snapshot and live refresh.

Only provider-flagged stationary locations inside the configured Dwarka pilot
radius are exposed and queried. The complete NCR audit file remains untouched on
disk as provenance. API keys stay in .env.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from . import pilot_scope as PILOT

BASE_URL = "https://api.openaq.org/v3"
REQUEST_INTERVAL_SECONDS = 1.1
REQUEST_TIMEOUT_SECONDS = 12
AUTO_REFRESH_INTERVAL_SECONDS = int(os.getenv("OPENAQ_REFRESH_INTERVAL_SECONDS", "900"))
SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "data" / "openaq_ncr_audit_snapshot.json"

_LOCK = threading.RLock()
_LIVE_READINGS: dict[str, list[dict]] = {}
_LAST_CHECKED: dict[str, str] = {}
_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_JOB: dict[str, Any] = {
    "status": "idle", "total": 0, "processed": 0, "success": 0,
    "failures": 0, "current_station": None, "started_at": None,
    "completed_at": None, "message": "No live refresh has been started.",
    "last_http_status": None,
}


def _load_snapshot() -> dict:
    if not SNAPSHOT_PATH.exists():
        return {"audit_summary": {}, "sensor_metadata": {}, "locations": []}
    with SNAPSHOT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


_SNAPSHOT = _load_snapshot()
_SENSOR_META = _SNAPSHOT.get("sensor_metadata", {})
_ALL_LOCATIONS = _SNAPSHOT.get("locations", [])
# Operational inventory is restricted to provider-flagged, stationary monitors
# inside the configured Dwarka pilot radius. The full NCR audit file is retained
# untouched on disk as provenance/reference material, but is not queried or shown.
_LOCATIONS = [
    loc for loc in _ALL_LOCATIONS
    if loc.get("is_monitor") is True and loc.get("is_mobile") is not True
    and PILOT.within_pilot_scope(loc.get("latitude"), loc.get("longitude"))
]
_LOCAL_AUDIT_SUMMARY = {
    "audit_time_utc": _SNAPSHOT.get("audit_summary", {}).get("audit_time_utc"),
    "source_snapshot_location_records": len(_ALL_LOCATIONS),
    "source_snapshot_sensor_metadata_entries": len(_SENSOR_META),
    "dwarka_pilot_location_records": len(_LOCATIONS),
    "possible_colocated_listing_pairs": 0,
    "possible_colocated_groups": 0,
    "locations_in_possible_colocated_groups": 0,
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().isoformat(timespec="seconds")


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


def _freshness(stamp: Any, now: datetime | None = None) -> tuple[str, float | None]:
    dt = _parse_dt(stamp)
    if dt is None:
        return "timestamp_unavailable", None
    age = ((_utc_now() if now is None else now) - dt).total_seconds() / 3600
    if age < -0.25:
        return "future_timestamp_review", round(age, 2)
    if age <= 2:
        return "fresh", round(max(age, 0), 2)
    if age <= 6:
        return "delayed", round(age, 2)
    if age <= 24:
        return "stale", round(age, 2)
    return "very_stale", round(age, 2)


def _parameter_display(raw: str) -> str:
    value = str(raw or "Unknown").strip()
    return value.replace("₂", "₂").replace("₃", "₃")


def _reading_row(sensor_id: Any, value: Any, dt_obj: Any, sensor_meta: dict | None = None) -> dict | None:
    meta = sensor_meta or {}
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not (number == number and abs(number) != float("inf")):
        return None
    if isinstance(dt_obj, dict):
        utc = dt_obj.get("utc") or ""
        local = dt_obj.get("local") or ""
    else:
        utc, local = str(dt_obj or ""), ""
    raw_param = str(meta.get("parameter") or "Unknown (sensor not in audit index)")
    freshness, age = _freshness(utc or local)
    return {
        "sensor_id": str(sensor_id) if sensor_id is not None else None,
        "parameter": _parameter_display(raw_param),
        "value": round(number, 4),
        "units": str(meta.get("units") or ""),
        "datetime_utc": str(utc),
        "datetime_local": str(local),
        "age_hours": age,
        "freshness": freshness,
    }


def _format_station(location: dict, now: datetime | None = None) -> dict:
    lid = str(location.get("location_id"))
    with _LOCK:
        live = _LIVE_READINGS.get(lid)
        last_checked = _LAST_CHECKED.get(lid)
    raw_readings = live if live is not None else (location.get("snapshot_readings") or [])
    readings = []
    for raw in raw_readings:
        row = dict(raw)
        freshness, age = _freshness(row.get("datetime_utc") or row.get("datetime_local"), now)
        row["freshness"] = freshness
        row["age_hours"] = age
        row["data_class"] = "ground_station_observation" if live is not None else "historical_audit_snapshot"
        if row.get("value") is not None:
            readings.append(row)
    # Prefer the newest timestamp for the same displayed parameter, without combining units.
    by_param: dict[str, dict] = {}
    for row in readings:
        name = row["parameter"]
        old = by_param.get(name)
        dt = _parse_dt(row.get("datetime_utc") or row.get("datetime_local"))
        old_dt = _parse_dt((old or {}).get("datetime_utc") or (old or {}).get("datetime_local"))
        if old is None or (dt and (old_dt is None or dt > old_dt)):
            by_param[name] = row
    pm_candidates = [r for r in readings if r["parameter"].casefold().replace("₂", "2").replace(".", "") in {"pm2.5", "pm25", "pm₂.₅".casefold()}]
    pm25 = None
    for row in pm_candidates:
        if pm25 is None or (row.get("age_hours") is not None and (pm25.get("age_hours") is None or row["age_hours"] < pm25["age_hours"])):
            pm25 = row
    pm10_candidates = [r for r in readings if r["parameter"].casefold().replace(".", "") == "pm10"]
    pm10 = min(pm10_candidates, key=lambda r: r.get("age_hours") if r.get("age_hours") is not None else 1e12) if pm10_candidates else None
    if pm25:
        pm_status = pm25["freshness"]
        station_status = pm_status
    elif not readings:
        station_status = "no_latest_readings"
        pm_status = "no_pm25"
    else:
        station_status = "no_pm25"
        pm_status = "no_pm25"
    data_class = "ground_station_observation" if live is not None else "historical_audit_snapshot"
    return {
        "id": location.get("location_id"),
        "name": location.get("location_name"),
        "locality": location.get("locality"),
        "latitude": location.get("latitude"),
        "longitude": location.get("longitude"),
        "distance_from_pilot_km": round(PILOT.distance_from_pilot(location.get("latitude"), location.get("longitude")), 2) if location.get("latitude") is not None and location.get("longitude") is not None else None,
        "is_monitor": location.get("is_monitor"),
        "is_mobile": location.get("is_mobile"),
        "provider": location.get("provider"),
        "owner": location.get("owner"),
        "metadata_sensor_count": location.get("metadata_sensor_count", 0),
        "latest_reading_count": len(readings),
        "pm2_5_ugm3": pm25.get("value") if pm25 else None,
        "pm10_ugm3": pm10.get("value") if pm10 else None,
        "pm2_5_time_local": pm25.get("datetime_local") or pm25.get("datetime_utc") if pm25 else None,
        "pm10_time_local": pm10.get("datetime_local") or pm10.get("datetime_utc") if pm10 else None,
        "pm2_5_age_hours": pm25.get("age_hours") if pm25 else None,
        "pm2_5_status": pm_status,
        "station_status": station_status,
        "data_class": data_class,
        "source": "OpenAQ v3",
        "last_checked_at": last_checked,
        "duplicate_cluster_id": location.get("duplicate_cluster_id"),
        "possible_colocated_ids": location.get("possible_colocated_ids") or [],
        "readings": sorted(readings, key=lambda r: (r.get("parameter", ""), r.get("age_hours") if r.get("age_hours") is not None else 1e12)),
    }


def _freshness_counts(stations: list[dict]) -> dict:
    counts = {k: 0 for k in ("fresh", "delayed", "stale", "very_stale", "future_timestamp_review", "no_pm25", "no_latest_readings")}
    for station in stations:
        key = station.get("pm2_5_status") or "no_pm25"
        counts[key] = counts.get(key, 0) + 1
    return counts


_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("VAYU_SERVERLESS"))
_LAST_ON_DEMAND = 0.0


def _refresh_on_demand_if_stale() -> None:
    """Serverless only: no scheduler thread survives between requests, so refresh inline (cached 15 min)."""
    global _LAST_ON_DEMAND
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not (_SERVERLESS and api_key and _LOCATIONS):
        return
    if time.monotonic() - _LAST_ON_DEMAND < max(300, AUTO_REFRESH_INTERVAL_SECONDS) and _LAST_ON_DEMAND:
        return
    with _SCHEDULER_LOCK:
        if _LAST_ON_DEMAND and time.monotonic() - _LAST_ON_DEMAND < max(300, AUTO_REFRESH_INTERVAL_SECONDS):
            return
        _LAST_ON_DEMAND = time.monotonic()
        try:
            _refresh_worker(api_key)
        except Exception:
            pass


def get_station_data() -> dict:
    _refresh_on_demand_if_stale()
    now = _utc_now()
    stations = [_format_station(loc, now) for loc in _LOCATIONS]
    with _LOCK:
        job = dict(_JOB)
        live_count = len(_LIVE_READINGS)
    key_configured = bool(os.getenv("OPENAQ_API_KEY", "").strip())
    completed = sum(1 for s in stations if s["data_class"] == "ground_station_observation")
    audit = _LOCAL_AUDIT_SUMMARY
    if completed:
        status = "ok" if completed == len(stations) else "partial"
        message = f"Live latest readings refreshed for {completed}/{len(stations)} Dwarka pilot monitor locations. Timestamps are rechecked per reading."
    elif not _LOCATIONS:
        status = "not_configured"
        message = "No packaged OpenAQ inventory is available."
    else:
        status = "snapshot"
        message = "Showing a historical audit snapshot, not a live refresh. Press ‘Refresh all OpenAQ stations’ to query the current API."
        if not key_configured:
            message += " OPENAQ_API_KEY is not configured in the local .env file."
    monitor_count = sum(1 for x in stations if x.get("is_monitor") is True)
    non_monitor_count = len(stations) - monitor_count
    metadata_sensor_count = sum(int(x.get("metadata_sensor_count") or 0) for x in _LOCATIONS)
    return {
        "status": status,
        "source": "OpenAQ v3",
        "source_url": "https://api.openaq.org/docs",
        "pilot_scope": PILOT.public_config(),
        "data_class": "ground_station_observation" if completed else "historical_audit_snapshot",
        "api_key_configured": key_configured,
        "station_count": len(stations),
        "monitor_location_records": monitor_count,
        "non_monitor_location_records": non_monitor_count,
        "metadata_sensor_count": metadata_sensor_count,
        "live_refreshed_locations": completed,
        "locations_with_pm25": sum(1 for s in stations if s["pm2_5_ugm3"] is not None),
        "latest_reading_rows": sum(s["latest_reading_count"] for s in stations),
        "freshness_counts": _freshness_counts(stations),
        "audit_summary": audit,
        "pilot_scope": PILOT.public_config(),
        "audit_time_utc": audit.get("audit_time_utc"),
        "possible_colocated_listing_pairs": audit.get("possible_colocated_listing_pairs", 0),
        "possible_colocated_groups": audit.get("possible_colocated_groups", 0),
        "locations_in_possible_colocated_groups": audit.get("locations_in_possible_colocated_groups", 0),
        "live_refresh_job": job,
        "message": message,
        "stations": stations,
        "note": f"Only stationary provider-flagged monitor locations within {PILOT.PILOT_RADIUS_KM:g} km of the NSIT Dwarka CPCB pilot reference are included. station_count is provider-location records, not unique devices; metadata_sensor_count is provider sensor metadata, not a live-reading count. Only this local inventory is queried by the refresh worker.",
    }


def _fetch_location_latest(session: requests.Session, location: dict, api_key: str) -> tuple[list[dict], int | None, str | None]:
    lid = int(location["location_id"])
    response = session.get(
        f"{BASE_URL}/locations/{lid}/latest",
        params={"limit": 1000, "page": 1},
        headers={"X-API-Key": api_key, "Accept": "application/json", "User-Agent": "VayuCommand-OpenAQ-NCR/1.0"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    status = response.status_code
    if status in (401, 403):
        return [], status, "OpenAQ rejected the API key. Rotate/check OPENAQ_API_KEY in .env."
    if status == 429:
        retry = response.headers.get("Retry-After", "10")
        try:
            wait = max(5.0, min(float(retry), 60.0))
        except ValueError:
            wait = 10.0
        time.sleep(wait)
        response = session.get(
            f"{BASE_URL}/locations/{lid}/latest",
            params={"limit": 1000, "page": 1},
            headers={"X-API-Key": api_key, "Accept": "application/json", "User-Agent": "VayuCommand-OpenAQ-NCR/1.0"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        status = response.status_code
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("results", []) if isinstance(payload, dict) else []
    readings = []
    for item in rows:
        sid = item.get("sensorsId") or item.get("sensorId")
        meta = _SENSOR_META.get(str(sid), {}) if sid is not None else {}
        row = _reading_row(sid, item.get("value"), item.get("datetime"), meta)
        if row:
            readings.append(row)
    return readings, status, None


def _refresh_worker(api_key: str) -> None:
    started = _iso_now()
    with _LOCK:
        _JOB.update({"status": "running", "total": len(_LOCATIONS), "processed": 0, "success": 0,
                     "failures": 0, "current_station": None, "started_at": started,
                     "completed_at": None, "message": "Refreshing only Dwarka pilot-area monitor locations at a rate-limited pace.",
                     "last_http_status": None})
    session = requests.Session()
    last_request_at = 0.0
    try:
        for index, location in enumerate(_LOCATIONS, start=1):
            wait = REQUEST_INTERVAL_SECONDS - (time.monotonic() - last_request_at)
            if index > 1 and wait > 0:
                time.sleep(wait)
            with _LOCK:
                _JOB["current_station"] = location.get("location_name")
            try:
                readings, http_status, fatal = _fetch_location_latest(session, location, api_key)
                last_request_at = time.monotonic()
                if fatal:
                    with _LOCK:
                        _JOB.update({"status": "error", "message": fatal, "last_http_status": http_status,
                                     "completed_at": _iso_now(), "current_station": None})
                    return
                with _LOCK:
                    _LIVE_READINGS[str(location["location_id"])] = readings
                    _LAST_CHECKED[str(location["location_id"])] = _iso_now()
                    _JOB["success"] += 1
                    _JOB["last_http_status"] = http_status
            except requests.HTTPError as exc:
                last_request_at = time.monotonic()
                code = exc.response.status_code if exc.response is not None else None
                with _LOCK:
                    _JOB["failures"] += 1
                    _JOB["last_http_status"] = code
                    _JOB["message"] = f"Some locations returned HTTP errors; continuing. Last status: {code or 'unknown'}."
            except Exception as exc:
                last_request_at = time.monotonic()
                with _LOCK:
                    _JOB["failures"] += 1
                    _JOB["message"] = f"Some locations could not be refreshed ({type(exc).__name__}); continuing."
            finally:
                with _LOCK:
                    _JOB["processed"] = index
        with _LOCK:
            _JOB.update({"status": "complete" if _JOB["failures"] == 0 else "partial",
                         "completed_at": _iso_now(), "current_station": None,
                         "message": f"Finished {len(_LOCATIONS)} Dwarka pilot-area monitor requests: {_JOB['success']} successful, {_JOB['failures']} failed."})
    finally:
        session.close()


def start_refresh() -> dict:
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        with _LOCK:
            _JOB.update({"status": "not_configured", "message": "Add OPENAQ_API_KEY to the project .env file, restart, and try again."})
            return dict(_JOB)
    if not _LOCATIONS:
        with _LOCK:
            _JOB.update({"status": "error", "message": "Packaged OpenAQ station inventory is missing."})
            return dict(_JOB)
    with _LOCK:
        if _JOB.get("status") in ("running", "queued"):
            return dict(_JOB)
        _JOB.update({"status": "queued", "message": "Live refresh queued."})
    thread = threading.Thread(target=_refresh_worker, args=(api_key,), name="openaq-ncr-refresh", daemon=True)
    thread.start()
    with _LOCK:
        return dict(_JOB)


def _auto_refresh_loop() -> None:
    """Refresh the OpenAQ location inventory on a conservative 15-minute cadence."""
    while True:
        try:
            start_refresh()
        except Exception:
            # Keep the service alive; the UI still exposes the last refresh status.
            pass
        time.sleep(max(300, AUTO_REFRESH_INTERVAL_SECONDS))


def start_auto_refresh_scheduler() -> dict:
    """Start one process-local periodic refresh loop when an API key is configured."""
    global _SCHEDULER_STARTED
    if not os.getenv("OPENAQ_API_KEY", "").strip():
        return {"status": "not_configured", "message": "OPENAQ_API_KEY is missing; automatic refresh is disabled."}
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return {"status": "already_started", "message": "OpenAQ periodic refresh is already running."}
        _SCHEDULER_STARTED = True
        thread = threading.Thread(target=_auto_refresh_loop, name="openaq-auto-refresh", daemon=True)
        thread.start()
    return {"status": "started", "interval_seconds": max(300, AUTO_REFRESH_INTERVAL_SECONDS),
            "message": f"Dwarka OpenAQ monitor readings ({len(_LOCATIONS)} locations) will refresh on startup and at the configured cadence."}


def get_refresh_status() -> dict:
    with _LOCK:
        job = dict(_JOB)
    total = int(job.get("total") or len(_LOCATIONS) or 0)
    processed = int(job.get("processed") or 0)
    job["progress_percent"] = round(100 * processed / total, 1) if total else 0.0
    job["api_key_configured"] = bool(os.getenv("OPENAQ_API_KEY", "").strip())
    return job
