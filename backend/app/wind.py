"""Regional wind forecast connector with meteorological from/towards bearings."""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from threading import RLock
from zoneinfo import ZoneInfo

import requests

from . import regional
from . import pilot_scope as PILOT

IST = ZoneInfo("Asia/Kolkata")
URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = float(os.getenv("VAYU_HTTP_TIMEOUT", "10"))
HOURLY = ["wind_speed_10m", "wind_direction_10m", "wind_speed_80m", "wind_direction_80m",
          "relative_humidity_2m", "temperature_2m", "precipitation", "boundary_layer_height"]
CURRENT = ["wind_speed_10m", "wind_direction_10m", "wind_speed_80m", "wind_direction_80m",
          "relative_humidity_2m", "temperature_2m"]
_LOCK = RLock()
_CACHE = {"at": 0.0, "payload": None}
HISTORY_DB_PATH = Path(os.getenv("VAYU_SERVERLESS_DATA_DIR") or (Path(__file__).resolve().parents[1] / "data")) / "aai_regional.sqlite3"
HISTORY_INTERVAL_SECONDS = max(3600, int(os.getenv("VAYU_WIND_HISTORY_INTERVAL_SECONDS", "21600")))
_LAST_HISTORY_STORE = 0.0
_HISTORY_THREAD = None
_HISTORY_STOP = threading.Event()
_HISTORY_LOCK = RLock()


def _cardinal(deg: float | None) -> str | None:
    if deg is None:
        return None
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]


def _num(value):
    try:
        return round(float(value), 2) if value is not None else None
    except (TypeError, ValueError):
        return None


def _iso_parse(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)
    except Exception:
        return None


def _find_horizon(hourly: dict, issue: datetime, horizon: int, key: str):
    target = issue + timedelta(hours=horizon)
    times, values = hourly.get("time", []), hourly.get(key, [])
    best = None
    for i, stamp in enumerate(times):
        t = _iso_parse(stamp)
        if t is None or i >= len(values) or values[i] is None:
            continue
        d = abs((t - target).total_seconds())
        if best is None or d < best[0]:
            best = (d, t, values[i])
    if best is None:
        return {"value": None, "valid_time": None}
    return {"value": _num(best[2]), "valid_time": best[1].isoformat(timespec="minutes"),
            "offset_from_target_hours": round((best[1] - target).total_seconds() / 3600, 2)}


def _history_connect():
    HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(HISTORY_DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def initialize_history() -> None:
    with _history_connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS wind_forecast_vintages (
            site_id TEXT NOT NULL,
            site_name TEXT,
            state TEXT,
            latitude REAL,
            longitude REAL,
            retrieved_at_utc TEXT NOT NULL,
            issue_time_local TEXT,
            horizon_hours INTEGER NOT NULL,
            valid_time_local TEXT,
            wind_speed_10m_ms REAL,
            wind_direction_from_10m_deg REAL,
            wind_speed_80m_ms REAL,
            wind_direction_from_80m_deg REAL,
            boundary_layer_height_m REAL,
            temperature_2m_c REAL,
            relative_humidity_2m_pct REAL,
            precipitation_mm REAL,
            source TEXT NOT NULL DEFAULT 'Open-Meteo forecast vintage',
            PRIMARY KEY(site_id,retrieved_at_utc,horizon_hours)
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_wind_vintage_time ON wind_forecast_vintages(retrieved_at_utc)")
        conn.commit()


def _persist_vintage_rows(sites_out: list[dict], retrieved_at_utc: str) -> None:
    initialize_history()
    rows = []
    for site in sites_out:
        for horizon in (24, 48, 72):
            f = site.get("forecast", {}).get(str(horizon), {})
            def val(field):
                obj = f.get(field) or {}
                return obj.get("value")
            valid = (f.get("wind_speed_10m") or {}).get("valid_time")
            rows.append((site.get("id"), site.get("name"), site.get("state"), site.get("lat"), site.get("lon"),
                retrieved_at_utc, site.get("issue_time_local"), horizon, valid,
                val("wind_speed_10m"), val("wind_direction_from_10m"), val("wind_speed_80m"),
                val("wind_direction_from_80m"), val("boundary_layer_height_m"),
                (site.get("current_weather") or {}).get("temperature_2m"),
                (site.get("current_weather") or {}).get("relative_humidity_2m"),
                val("precipitation_mm"), "Open-Meteo forecast vintage"))
    with _history_connect() as conn:
        conn.executemany("""INSERT OR REPLACE INTO wind_forecast_vintages
            (site_id,site_name,state,latitude,longitude,retrieved_at_utc,issue_time_local,horizon_hours,valid_time_local,
             wind_speed_10m_ms,wind_direction_from_10m_deg,wind_speed_80m_ms,wind_direction_from_80m_deg,
             boundary_layer_height_m,temperature_2m_c,relative_humidity_2m_pct,precipitation_mm,source)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=180)).isoformat(timespec="seconds")
        conn.execute("DELETE FROM wind_forecast_vintages WHERE retrieved_at_utc < ?", (cutoff,))
        conn.commit()


def history_status(days: int = 30) -> dict:
    initialize_history()
    days = max(1, min(int(days), 180))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with _history_connect() as conn:
        rows = conn.execute("""SELECT site_id, latitude, longitude, retrieved_at_utc
            FROM wind_forecast_vintages WHERE retrieved_at_utc >= ?""", (cutoff,)).fetchall()
    local = [r for r in rows if PILOT.within_pilot_scope(r[1], r[2])]
    stamps = [r[3] for r in local]
    return {"days": days, "forecast_vintage_rows": len(local), "sites": len({r[0] for r in local}),
            "first_retrieved_at_utc": min(stamps) if stamps else None,
            "last_retrieved_at_utc": max(stamps) if stamps else None,
            "out_of_scope_rows_excluded": len(rows) - len(local),
            "minimum_history_met": bool(len(local) >= max(1, len(regional.REGION_SITES)) * 3 * 4 * 7),
            "ready_for_fusion_model": False,
            "pilot_scope": regional.PILOT.public_config(),
            "note": "Only NSIT Dwarka pilot-point forecast vintages are counted; legacy NCR site rows are excluded. These are modelled weather fields, not anemometer observations. Future fusion requires issue-time-matched joins to local pollutant targets and out-of-time validation."}


def _history_scheduler_loop():
    while not _HISTORY_STOP.is_set():
        try:
            fetch(force=True)
        except Exception:
            pass
        _HISTORY_STOP.wait(HISTORY_INTERVAL_SECONDS)


def start_history_scheduler() -> dict:
    global _HISTORY_THREAD
    if os.getenv("VAYU_WIND_HISTORY_COLLECTION", "true").lower() not in {"1", "true", "yes", "on"}:
        return {"status": "disabled", "message": "Wind forecast-vintage collection is disabled by VAYU_WIND_HISTORY_COLLECTION."}
    initialize_history()
    with _HISTORY_LOCK:
        if _HISTORY_THREAD and _HISTORY_THREAD.is_alive():
            return {"status": "running", "message": "Wind forecast-vintage collector is already running."}
        _HISTORY_STOP.clear()
        _HISTORY_THREAD = threading.Thread(target=_history_scheduler_loop, name="wind-vintage-history", daemon=True)
        _HISTORY_THREAD.start()
    return {"status": "running", "message": f"Wind forecast-vintage collector started; cadence {HISTORY_INTERVAL_SECONDS // 3600}h."}


def fetch(force: bool = False) -> dict:
    with _LOCK:
        if not force and _CACHE["payload"] is not None and time.time() - _CACHE["at"] < 600:
            return _CACHE["payload"]
    sites = regional.REGION_SITES
    params = {
        "latitude": ",".join(str(s["lat"]) for s in sites),
        "longitude": ",".join(str(s["lon"]) for s in sites),
        "current": ",".join(CURRENT),
        "hourly": ",".join(HOURLY),
        "forecast_days": 4,
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "ms",
    }
    response = requests.get(URL, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    records = payload if isinstance(payload, list) else [payload]
    if len(records) != len(sites):
        raise ValueError(f"Open-Meteo wind endpoint returned {len(records)} points for {len(sites)} requested.")
    out = []
    for site, record in zip(sites, records):
        current = record.get("current") or {}
        hourly = record.get("hourly") or {}
        issue = _iso_parse(current.get("time")) or datetime.now(IST)
        speed10 = _num(current.get("wind_speed_10m"))
        from10 = _num(current.get("wind_direction_10m"))
        speed80 = _num(current.get("wind_speed_80m"))
        from80 = _num(current.get("wind_direction_80m"))
        down10 = (from10 + 180) % 360 if from10 is not None else None
        down80 = (from80 + 180) % 360 if from80 is not None else None
        forecast = {}
        for h in (24, 48, 72):
            forecast[str(h)] = {
                "wind_speed_10m": _find_horizon(hourly, issue, h, "wind_speed_10m"),
                "wind_direction_from_10m": _find_horizon(hourly, issue, h, "wind_direction_10m"),
                "wind_speed_80m": _find_horizon(hourly, issue, h, "wind_speed_80m"),
                "wind_direction_from_80m": _find_horizon(hourly, issue, h, "wind_direction_80m"),
                "boundary_layer_height_m": _find_horizon(hourly, issue, h, "boundary_layer_height"),
                "precipitation_mm": _find_horizon(hourly, issue, h, "precipitation"),
            }
        out.append({
            **site,
            "issue_time_local": issue.isoformat(timespec="minutes"),
            "wind_10m": {"speed_ms": speed10, "direction_from_deg": from10,
                         "direction_from_cardinal": _cardinal(from10), "towards_deg": down10,
                         "towards_cardinal": _cardinal(down10)},
            "wind_80m": {"speed_ms": speed80, "direction_from_deg": from80,
                         "direction_from_cardinal": _cardinal(from80), "towards_deg": down80,
                         "towards_cardinal": _cardinal(down80)},
            "current_weather": {k: _num(current.get(k)) for k in ("temperature_2m", "relative_humidity_2m")},
            "forecast": forecast,
            "data_class": "weather_model_forecast",
            "source": "Open-Meteo weather forecast API",
        })
    result = {
        "status": "ok", "source": "Open-Meteo Weather Forecast API",
        "source_url": "https://open-meteo.com/en/docs",
        "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
        "sites_count": len(out), "sites": out,
        "wind_convention": "direction_from is the direction wind comes FROM; towards is direction air is transported TO (from + 180 degrees).",
        "interpretation": "10 m represents near-surface wind; 80 m is an additional lower-atmosphere model level. These are modelled winds, not station anemometer readings. Direction alone does not prove a pollution source. Boundary-layer/trajectory analysis is needed for transport attribution.",
    }
    global _LAST_HISTORY_STORE
    now_mono = time.monotonic()
    if now_mono - _LAST_HISTORY_STORE >= HISTORY_INTERVAL_SECONDS:
        try:
            _persist_vintage_rows(out, datetime.now(timezone.utc).isoformat(timespec="seconds"))
            _LAST_HISTORY_STORE = now_mono
            result["history_store"] = {"status": "saved", "cadence_hours": HISTORY_INTERVAL_SECONDS / 3600}
        except Exception as exc:
            result["history_store"] = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    else:
        result["history_store"] = {"status": "waiting_for_next_collection_cycle", "cadence_hours": HISTORY_INTERVAL_SECONDS / 3600}
    with _LOCK:
        _CACHE.update({"at": time.time(), "payload": result})
    return result
