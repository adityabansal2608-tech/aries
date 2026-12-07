"""Regional airshed context for Delhi and neighbouring states.

CAMS Global is a coarse atmospheric-composition model feed, not a ground station.
OpenAQ station measurements and NASA FIRMS fire detections are optional, key-gated
feeds. Each source reports its provenance, timestamp and configuration status.
"""
from __future__ import annotations

import csv
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from threading import RLock
from zoneinfo import ZoneInfo

import requests

from . import pilot_scope as PILOT

IST = ZoneInfo("Asia/Kolkata")
TIMEOUT = float(os.getenv("VAYU_HTTP_TIMEOUT", "8"))
CAMSAQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
OPENAQ_URL = "https://api.openaq.org/v3"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
WAQI_MAP_BOUNDS_URL = "https://api.waqi.info/map/bounds/"

# The live product is deliberately scoped to one pilot region. OpenAQ provides
# nearby supporting monitors separately; CAMS / wind / satellite requests use
# this one NSIT Dwarka reference point and never seed other-city ward cards.
REGION_SITES = [{
    "id": PILOT.PILOT_REFERENCE_ID,
    "name": PILOT.PILOT_NAME,
    "state": "Delhi",
    "lat": PILOT.PILOT_LAT,
    "lon": PILOT.PILOT_LON,
}]

CAMS_VARIABLES = ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "aerosol_optical_depth", "dust"]
WEATHER_CURRENT = ["wind_speed_10m", "wind_direction_10m", "temperature_2m", "relative_humidity_2m", "precipitation"]
_CACHE: dict = {"at": 0.0, "payload": None}
_LOCK = RLock()


def _now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _request_json(url: str, params: dict, headers: dict | None = None) -> dict | list:
    response = requests.get(url, params=params, headers=headers or {}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=IST)
        return parsed.astimezone(IST)
    except Exception:
        return None


def _val(obj: dict, key: str):
    value = obj.get(key) if isinstance(obj, dict) else None
    try:
        return round(float(value), 3) if value is not None else None
    except (TypeError, ValueError):
        return None


def _nearest_forecast(times: list, values: list, issue: datetime, horizon_hours: int) -> dict:
    target = issue + timedelta(hours=horizon_hours)
    best = None
    best_delta = None
    for i, stamp in enumerate(times or []):
        t = _parse_time(stamp)
        if t is None or i >= len(values) or values[i] is None:
            continue
        delta = abs((t - target).total_seconds())
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best = {"value": _val({"v": values[i]}, "v"), "valid_time_local": t.isoformat(timespec="minutes"),
                    "offset_from_requested_hours": round((t - target).total_seconds() / 3600, 2)}
    return best or {"value": None, "valid_time_local": None, "offset_from_requested_hours": None}


def _cams_global() -> dict:
    latitudes = ",".join(str(s["lat"]) for s in REGION_SITES)
    longitudes = ",".join(str(s["lon"]) for s in REGION_SITES)
    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "current": ",".join(CAMS_VARIABLES),
        "hourly": ",".join(CAMS_VARIABLES),
        "forecast_days": 5,
        "timezone": "Asia/Kolkata",
        "domains": "cams_global",
        "timeformat": "iso8601",
    }
    # CAMS and current weather are independent Open-Meteo requests. Fetch them
    # concurrently so the page does not wait for two sequential network trips.
    weather_payload = None
    weather_error = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        cams_future = pool.submit(_request_json, CAMSAQ_URL, params)
        weather_future = pool.submit(_request_json, WEATHER_URL, {
            "latitude": latitudes, "longitude": longitudes,
            "current": ",".join(WEATHER_CURRENT), "timezone": "Asia/Kolkata", "forecast_days": 1, "wind_speed_unit": "ms",
        })
        payload = cams_future.result()
        try:
            weather_payload = weather_future.result()
        except Exception as exc:
            weather_error = f"{type(exc).__name__}: {exc}"
    records = payload if isinstance(payload, list) else [payload]
    if len(records) != len(REGION_SITES):
        raise ValueError(f"CAMS returned {len(records)} locations for {len(REGION_SITES)} requested points")
    weather_records = weather_payload if isinstance(weather_payload, list) else ([weather_payload] if weather_payload else [])

    sites = []
    for i, (site, record) in enumerate(zip(REGION_SITES, records)):
        current = record.get("current") or {}
        hourly = record.get("hourly") or {}
        issue = _parse_time(current.get("time")) or datetime.now(IST)
        forecasts = {}
        for horizon in (24, 48, 72):
            forecasts[str(horizon)] = _nearest_forecast(hourly.get("time", []), hourly.get("pm2_5", []), issue, horizon)
        weather = (weather_records[i].get("current") or {}) if i < len(weather_records) else {}
        sites.append({
            **site,
            "model_grid_latitude": _val(record, "latitude"),
            "model_grid_longitude": _val(record, "longitude"),
            "elevation_m": _val(record, "elevation"),
            "data_timestamp_local": _parse_time(current.get("time")).isoformat(timespec="minutes") if _parse_time(current.get("time")) else None,
            "current_modelled": {k: _val(current, k) for k in CAMS_VARIABLES},
            "pm25_forecast": forecasts,
            "weather": {k: _val(weather, k) for k in WEATHER_CURRENT},
            "data_class": "regional_model_estimate",
        })

    pm_values = [s["current_modelled"]["pm2_5"] for s in sites if s["current_modelled"]["pm2_5"] is not None]
    return {
        "status": "ok" if pm_values else "partial",
        "source": "Open-Meteo Air Quality API · CAMS Global",
        "source_url": "https://open-meteo.com/en/docs/air-quality-api",
        "model": "CAMS Global atmospheric composition forecast",
        "spatial_resolution_km": 45,
        "temporal_resolution_hours": 3,
        "forecast_days": 5,
        "updated_at": _now_iso(),
        "sites_returned": len(sites),
        "sites": sites,
        "summary": {
            "reference_point_median_pm25_ugm3": round((sorted(pm_values)[(len(pm_values)-1)//2] + sorted(pm_values)[len(pm_values)//2]) / 2, 1) if pm_values else None,
            "highest_current_pm25": max(sites, key=lambda s: s["current_modelled"]["pm2_5"] if s["current_modelled"]["pm2_5"] is not None else -1)["name"] if pm_values else None,
            "highest_current_pm25_ugm3": max(pm_values) if pm_values else None,
            "modelled_points_with_pm25": len(pm_values),
            "summary_note": "Single Dwarka reference-point CAMS estimate only; approximately 45 km grid resolution, not a ward-level measurement and not regulatory AQI.",
        },
        "weather_status": "ok" if weather_payload else "error",
        "weather_message": weather_error or ("Current wind/weather returned." if weather_payload else "Weather feed unavailable."),
        "interpretation": "Dwarka-coordinate regional model estimate, not a CPCB/DPCC ground observation. CAMS Global is approximately 45 km and 3-hourly; it cannot resolve a street or ward-level plume.",
        "attribution": "Weather and air-quality data by Open-Meteo; CAMS data by Copernicus. Attribution 4.0 International (CC BY 4.0).",
    }


def _openaq_ground_stations() -> dict:
    """Return only nearby stationary Dwarka pilot monitors plus live refresh state.

    The full packaged NCR audit remains available as provenance, but only the
    configured Dwarka-radius monitor list is exposed operationally or refreshed.
    Historical snapshot readings remain clearly labelled as non-live.
    """
    from . import openaq_live
    return openaq_live.get_station_data()


def _firms_hotspots() -> dict:
    key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if not key:
        return {"status": "not_configured", "source": "NASA FIRMS VIIRS NRT", "hotspots": [],
                "message": "Add FIRMS_MAP_KEY to .env. Request a free MAP_KEY from firms.modaps.eosdis.nasa.gov/api/."}
    bounds = PILOT.pilot_bbox()
    bbox = f"{bounds['west']:.4f},{bounds['south']:.4f},{bounds['east']:.4f},{bounds['north']:.4f}"
    url = f"{FIRMS_URL}/{key}/VIIRS_SNPP_NRT/{bbox}/2"
    try:
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(response.text)))
        hotspots = []
        for row in rows[:500]:
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
                if not PILOT.within_pilot_scope(lat, lon):
                    continue
                hotspots.append({
                    "latitude": lat, "longitude": lon,
                    "acq_date": row.get("acq_date"), "acq_time": row.get("acq_time"),
                    "confidence": row.get("confidence"), "frp": float(row["frp"]) if row.get("frp") else None,
                    "satellite": row.get("satellite"), "instrument": row.get("instrument"),
                    "data_class": "satellite_fire_thermal_anomaly",
                })
            except (KeyError, TypeError, ValueError):
                continue
        return {"status": "ok", "source": "NASA FIRMS · VIIRS S-NPP NRT", "hotspots": hotspots,
                "count": len(hotspots), "day_range": 2,
                "message": "Dwarka pilot-area near-real-time fire/thermal-anomaly detections. They are not proof of crop burning, waste burning or a local PM2.5 source.", "pilot_scope": PILOT.public_config()}
    except Exception as exc:
        return {"status": "error", "source": "NASA FIRMS · VIIRS S-NPP NRT", "hotspots": [],
                "message": f"FIRMS request failed: {type(exc).__name__}: {exc}"}


def _waqi_aqi_stations() -> dict:
    """Fetch current WAQI station AQI values inside the Dwarka pilot radius.

    WAQI reports its own AQI scale (US EPA scale); these values are never derived
    from CAMS/OpenAQ PM concentrations. The response is deliberately not cached
    or written to disk.
    """
    token = os.getenv("AERIS_WAQI_MAP_KEY", "").strip()
    if not token:
        return {
            "status": "not_configured", "source": "World Air Quality Index (WAQI)",
            "scale": "US AQI", "retrieved_at": None, "station_count": 0, "stations": [],
            "message": "AERIS_WAQI_MAP_KEY is not configured; no AQI values are substituted or calculated from PM2.5.",
        }

    bounds_box = PILOT.pilot_bbox()
    bounds = (f"{bounds_box['south']:.4f},{bounds_box['west']:.4f},"
              f"{bounds_box['north']:.4f},{bounds_box['east']:.4f}")
    try:
        payload = _request_json(WAQI_MAP_BOUNDS_URL, {"latlng": bounds, "token": token})
        if not isinstance(payload, dict) or payload.get("status") != "ok":
            provider_message = payload.get("data") if isinstance(payload, dict) else None
            return {
                "status": "error", "source": "World Air Quality Index (WAQI)", "scale": "US AQI",
                "retrieved_at": None, "station_count": 0, "stations": [],
                "message": f"WAQI did not return an OK response: {str(provider_message or 'provider error')[:180]}",
            }
        rows = payload.get("data") if isinstance(payload.get("data"), list) else []
        stations = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                lat, lon = float(row.get("lat")), float(row.get("lon"))
                aqi = float(row.get("aqi"))
            except (TypeError, ValueError):
                continue
            if not (0 <= aqi <= 1000) or not PILOT.within_pilot_scope(lat, lon):
                continue
            station = row.get("station") if isinstance(row.get("station"), dict) else {}
            raw_observed = station.get("time") or row.get("time")
            if isinstance(raw_observed, dict):
                raw_observed = raw_observed.get("s") or raw_observed.get("iso") or raw_observed.get("utc")
            observed_at = None
            age_hours = None
            is_fresh = False
            if raw_observed:
                try:
                    parsed = datetime.fromisoformat(str(raw_observed).replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=IST)
                    observed_at = parsed.isoformat(timespec="seconds")
                    age_hours = (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds() / 3600
                    # Do not display stale provider readings as current AQI.
                    is_fresh = -0.25 <= age_hours <= float(os.getenv("AERIS_WAQI_MAX_AGE_HOURS", "6") or 6)
                except (TypeError, ValueError):
                    observed_at = str(raw_observed)[:80]
            stations.append({
                "uid": row.get("uid"), "lat": lat, "lon": lon,
                "aqi": int(aqi) if aqi.is_integer() else round(aqi, 1),
                "name": str(station.get("name") or "WAQI monitoring station")[:180],
                "url": str(station.get("url") or "")[:500],
                "observed_at": observed_at,
                "age_hours": round(age_hours, 2) if age_hours is not None else None,
                "is_fresh": is_fresh,
            })
        return {
            "status": "ok" if stations else "empty",
            "source": "World Air Quality Index (WAQI)", "scale": "US AQI",
            "retrieved_at": _now_iso(), "station_count": len(stations), "stations": stations,
            "pilot_scope": PILOT.public_config(),
            "fresh_station_count": sum(1 for station in stations if station["is_fresh"]),
            "message": (
                f"WAQI returned {len(stations)} station records; {sum(1 for station in stations if station['is_fresh'])} have provider observation timestamps within six hours. Only those fresh values are eligible for current ward display, on the WAQI / US AQI scale."
                if stations else "WAQI returned no station AQI records inside the configured Dwarka pilot radius."
            ),
        }
    except Exception as exc:
        return {
            "status": "error", "source": "World Air Quality Index (WAQI)", "scale": "US AQI",
            "retrieved_at": None, "station_count": 0, "stations": [],
            "message": f"WAQI AQI request unavailable: {type(exc).__name__}: {str(exc)[:180]}",
        }


def _cpcb_station_aqi() -> dict:
    """CPCB CCR station AQI feed; kept separate from PM/model providers."""
    from . import cpcb_live
    return cpcb_live.get_nearby_aqi(force_refresh=False)


def get_airshed_overview(force_refresh: bool = False) -> dict:
    """Fetch cached, provenance-labelled regional feeds; external failures are isolated."""
    now = time.time()
    with _LOCK:
        if not force_refresh and _CACHE["payload"] is not None and now - _CACHE["at"] < 900:
            # CAMS/FIRMS can stay cached, but station freshness must be recalculated
            # on every request so a previously fresh snapshot does not look fresh
            # forever while the 15-minute regional cache is still valid.
            cached = dict(_CACHE["payload"])
        else:
            cached = None
    if cached is not None:
        cached["ground_stations"] = _openaq_ground_stations()
        # Live station feeds are independently cached by their connectors.
        cached["waqi_aqi"] = _waqi_aqi_stations()
        cached["cpcb_aqi"] = _cpcb_station_aqi()
        return cached
    # Run independent providers concurrently so one slow provider does not block the others serially.
    def safe_call(fn, source_label):
        try:
            return fn()
        except Exception as exc:
            return {"status": "error", "source": source_label, "message": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            "cams": pool.submit(safe_call, _cams_global, "Open-Meteo Air Quality API · CAMS Global"),
            "openaq": pool.submit(safe_call, _openaq_ground_stations, "OpenAQ v3"),
            "firms": pool.submit(safe_call, _firms_hotspots, "NASA FIRMS · VIIRS S-NPP NRT"),
            "waqi": pool.submit(_waqi_aqi_stations),
            "cpcb": pool.submit(safe_call, _cpcb_station_aqi, "CPCB Central Control Room (CCR)"),
        }
        cams = futures["cams"].result()
        openaq = futures["openaq"].result()
        firms = futures["firms"].result()
        waqi = futures["waqi"].result()
        cpcb = futures["cpcb"].result()
    if "sites" not in cams:
        cams.setdefault("sites", [])
        cams.setdefault("interpretation", "No regional forecast could be fetched. Do not substitute demo or Dwarka-only data.")
    if "stations" not in openaq:
        openaq["stations"] = []
    if "hotspots" not in firms:
        firms["hotspots"] = []
    try:
        from . import sentinel5p as S5P
        sentinel_status = S5P.status()
    except Exception as exc:
        sentinel_status = {"status": "connector_error", "message": f"Sentinel connector status unavailable: {type(exc).__name__}: {str(exc)[:180]}"}
    payload = {
        "generated_at": _now_iso(),
        "region_name": PILOT.PILOT_NAME,
        "pilot_scope": PILOT.public_config(),
        "states_covered_by_reference_points": ["Delhi"],
        "reference_point_count": len(REGION_SITES),
        "coverage_note": f"One live reference point at {PILOT.PILOT_REFERENCE_NAME}; supporting OpenAQ/WAQI/FIRMS records are restricted to {PILOT.PILOT_RADIUS_KM:g} km. CAMS Global has roughly 45 km spatial resolution, so it is regional model context, not street-scale or a municipal ward measurement.",
        "cams_global": cams,
        "ground_stations": openaq,
        "satellite_fire_detections": firms,
        "waqi_aqi": waqi,
        "cpcb_aqi": cpcb,
        "sentinel5p": sentinel_status,
        "data_policy": "Dwarka pilot only. Keep CPCB National AQI station observations, OpenAQ pollutant measurements, CAMS atmospheric model estimates, WAQI US-scale AQI and satellite retrievals as separate source-labelled layers. Never derive CPCB AQI from PM2.5 alone. Never average providers without a validated data-fusion method.",
    }
    with _LOCK:
        _CACHE["at"] = time.time()
        # Do not retain WAQI's live AQI payload in the regional cache. It is
        # fetched again on every response to respect the provider's no-archive policy.
        cache_copy = dict(payload)
        cache_copy.pop("waqi_aqi", None)
        _CACHE["payload"] = cache_copy
    return payload
