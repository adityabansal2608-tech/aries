"""CPCB National AQI station import connector.

CPCB publishes National AQI through its public CCR/AQI dashboard, but this project
does not rely on undocumented internal web endpoints. Place an official CPCB
station-wise CSV/JSON export in backend/data/cpcb_import/. The importer accepts
explicit AQI fields and timestamps only; it never derives CPCB AQI from PM2.5.

Input rows should include:
  station_name, city, state, latitude, longitude, aqi, observed_at
Optional fields: station_id, agency, source_url.
"""
from __future__ import annotations

import csv
import hashlib
import re
import xml.etree.ElementTree as ET
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from . import pilot_scope as PILOT

IST = ZoneInfo("Asia/Kolkata")
IMPORT_DIR = Path(os.getenv("AERIS_CPCB_IMPORT_DIR") or (Path(__file__).resolve().parents[1] / "data" / "cpcb_import"))
CACHE_TTL = max(30, min(int(os.getenv("AERIS_CPCB_CACHE_SECONDS", "180") or 180), 1800))
MAX_AGE_HOURS = max(1.0, min(float(os.getenv("AERIS_CPCB_MAX_AGE_HOURS", "3") or 3), 72.0))
RADIUS_KM = max(1.0, min(float(os.getenv("AERIS_CPCB_RADIUS_KM", "40") or 40), 150.0))
_MAX_ROWS = max(1, min(int(os.getenv("AERIS_CPCB_MAX_ROWS", "3000") or 3000), 10000))
_CACHE: dict[str, Any] = {"at": 0.0, "payload": None, "signature": None}
_LOCK = threading.RLock()
LIVE_FEED_URL = (os.getenv("AERIS_CPCB_LIVE_URL") or "https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates").strip()
LIVE_ENABLED = os.getenv("AERIS_CPCB_LIVE_FEED", "true").strip().lower() in {"1", "true", "yes", "on"}
LIVE_TTL = max(120, min(int(os.getenv("AERIS_CPCB_LIVE_TTL_SECONDS", "600") or 600), 3600))
LIVE_TIMEOUT = max(5.0, min(float(os.getenv("AERIS_CPCB_LIVE_TIMEOUT_SECONDS", "20") or 20), 60.0))
_LIVE: dict[str, Any] = {"at": 0.0, "rows": [], "error": None, "raw_count": 0}
_LIVE_SAMPLE = Path(os.getenv("VAYU_SERVERLESS_DATA_DIR") or (Path(__file__).resolve().parents[1] / "data")) / "cpcb_live_last_response.txt"
SOURCE_URL = "https://app.cpcbccr.com/AQIIndia"
SOURCE_LABEL = "CPCB National AQI official export (local import)"


def _now_ist() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _normalise_key(value: Any) -> str:
    return "".join(ch for ch in str(value or "").strip().lower() if ch.isalnum())


def _number(value: Any) -> float | None:
    try:
        number = float(str(value).replace(",", "").strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    from math import asin, cos, radians, sin, sqrt
    p1, p2 = radians(lat1), radians(lat2)
    dp, dl = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 6371.0 * 2 * asin(sqrt(max(0.0, min(1.0, a))))


def _parse_timestamp(value: Any, date_value: Any = None, time_value: Any = None) -> str | None:
    text = str(value or "").strip()
    if not text and date_value:
        text = f"{str(date_value).strip()} {str(time_value or '').strip()}".strip()
    if not text:
        return None
    if text.isdigit():
        try:
            stamp = float(text)
            if stamp > 10_000_000_000:
                stamp /= 1000
            if stamp > 1_500_000_000:
                return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")
        except (ValueError, OSError, OverflowError):
            return None
    iso = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=IST)
        return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")
    except ValueError:
        pass
    formats = (
        "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M",
        "%d-%m-%Y %I:%M:%S %p", "%d-%m-%Y %I:%M %p",
        "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
        "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p",
        "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
        "%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d",
    )
    for fmt in formats:
        try:
            parsed = datetime.strptime(text, fmt).replace(tzinfo=IST)
            return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")
        except ValueError:
            continue
    return None


def _aqi_band(value: float | None) -> str | None:
    """CPCB National AQI bands."""
    if value is None or value < 0 or value > 500:
        return None
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def _get(row: dict, aliases: tuple[str, ...]) -> Any:
    normalised = {_normalise_key(k): v for k, v in row.items()}
    for alias in aliases:
        value = normalised.get(_normalise_key(alias))
        if value is not None and str(value).strip() not in {"", "-", "NA", "N/A", "null"}:
            return value
    return None


def _parse_row(row: dict, source_file: str, file_hash: str) -> dict | None:
    if not isinstance(row, dict):
        return None
    aqi = _number(_get(row, ("aqi", "aqi_value", "air_quality_index", "national_aqi", "aqi index")))
    # Crucial: no AQI is inferred from PM concentrations.
    if aqi is None or not 0 <= aqi <= 500:
        return None
    station = str(_get(row, ("station_name", "station", "station name", "monitoring_station", "site_name", "location")) or "").strip()
    if not station:
        return None
    observed = _parse_timestamp(
        _get(row, ("observed_at", "last_update", "last_updated", "datetime", "timestamp", "date_time", "updated_at")),
        _get(row, ("date", "date_of_observation")),
        _get(row, ("time", "time_of_observation")),
    )
    lat = _number(_get(row, ("latitude", "lat")))
    lon = _number(_get(row, ("longitude", "lon", "lng")))
    if lat is not None and lon is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        lat = lon = None
    return {
        "station_id": str(_get(row, ("station_id", "site_code", "station_code", "site")) or "").strip() or None,
        "name": station[:180],
        "city": str(_get(row, ("city", "city_name")) or "").strip()[:100],
        "state": str(_get(row, ("state", "state_name")) or "").strip()[:100],
        "agency": str(_get(row, ("agency", "operating_agency", "operator")) or "").strip()[:120],
        "latitude": lat, "longitude": lon,
        "aqi": int(aqi) if float(aqi).is_integer() else round(aqi, 1),
        "aqi_category": _aqi_band(aqi),
        "scale": "CPCB National AQI",
        "observed_at_utc": observed,
        "source_url": str(_get(row, ("source_url", "url")) or SOURCE_URL),
        "source_file": source_file,
        "source_file_sha256": file_hash,
        "data_class": "official_cpcb_aqi_user_import",
    }


# ---------------------------------------------------------------------------------------------
# Public CPCB CAAQMS coordinate-enabled RSS/feed endpoint on the CPCB host.
# It is treated as a best-effort feed, not as a guaranteed stable API contract.
# State, City, Station, Latitude, Longitude, timestamp and overall AQI may be present.
# Only an explicit overall AQI published by CPCB is used; nothing is derived from PM2.5.
# The official station-wise CSV/JSON importer remains available as a controlled fallback.
# ---------------------------------------------------------------------------------------------
# The live CAAQMS feed uses `airQualityIndexValue` on each station record.
# Keep explicit AQI keys only; pollutant averages are deliberately not fallback AQI.
_AQI_KEYS = {
    "aqi", "aqivalue", "airqualityindex", "airqualityindexvalue",
    "overallaqi", "nationalaqi", "aqiindex",
}
_STATION_KEYS = {"stationname", "station", "sitename", "monitoringstation", "stationid", "id", "name"}
_TS_KEYS = {"lastupdate", "lastupdated", "timestamp", "datetime", "updatedat", "observedat", "time"}


def _scalar_aqi(value: Any) -> float | None:
    if isinstance(value, dict):
        for k, v in value.items():
            if _normalise_key(k) in {"value", "avg", "average", "aqi", "overall"}:
                n = _number(v)
                if n is not None:
                    return n
        return None
    if isinstance(value, list):
        for item in value:
            n = _scalar_aqi(item)
            if n is not None:
                return n
        return None
    return _number(value)


def _station_from_mapping(node: dict, state: str, city: str) -> dict | None:
    flat = {_normalise_key(k): v for k, v in node.items() if not isinstance(v, (dict, list))}
    name = next((str(flat[k]).strip() for k in ("stationname", "station", "sitename", "monitoringstation", "name", "id") if flat.get(k)), "")
    aqi = None
    for k, v in node.items():
        if _normalise_key(k) in _AQI_KEYS:
            aqi = _scalar_aqi(v)
            if aqi is not None:
                break
    if not name or aqi is None:
        return None
    ts = next((flat[k] for k in ("lastupdate", "lastupdated", "timestamp", "datetime", "updatedat", "observedat") if flat.get(k)), None)
    return {
        "station_name": name, "state": flat.get("state") or flat.get("statename") or state,
        "city": flat.get("city") or flat.get("cityname") or city, "latitude": flat.get("latitude") or flat.get("lat"),
        "longitude": flat.get("longitude") or flat.get("lon") or flat.get("lng"), "aqi": aqi, "observed_at": ts,
        "station_id": flat.get("stationid") or flat.get("siteid") or flat.get("sitecode") or flat.get("stationcode"),
        "agency": "CPCB / State Pollution Control Board", "source_url": LIVE_FEED_URL,
    }


def _rows_from_json(obj: Any, state: str = "", city: str = "", out: list | None = None) -> list[dict]:
    out = [] if out is None else out
    if isinstance(obj, dict):
        row = _station_from_mapping(obj, state, city)
        if row:
            out.append(row)
            return out
        flat = {_normalise_key(k): v for k, v in obj.items() if not isinstance(v, (dict, list))}
        st = str(flat.get("state") or flat.get("statename") or flat.get("stateid") or state or "")
        ct = str(flat.get("city") or flat.get("cityname") or flat.get("cityid") or city or "")
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _rows_from_json(v, st, ct, out)
    elif isinstance(obj, list):
        for v in obj:
            _rows_from_json(v, state, city, out)
    return out


def _rows_from_xml(root: ET.Element) -> list[dict]:
    rows: list[dict] = []

    def attr(el: ET.Element, *names: str) -> str | None:
        low = {k.lower().replace("_", ""): v for k, v in el.attrib.items()}
        for n in names:
            if low.get(n):
                return low[n]
        for child in el:
            if child.tag.lower().replace("_", "") in names and (child.text or "").strip():
                return child.text.strip()
        return None

    def walk(el: ET.Element, state: str, city: str) -> None:
        tag = el.tag.lower().replace("_", "")
        if tag == "state":
            state = attr(el, "id", "name", "statename") or state
        elif tag == "city":
            city = attr(el, "id", "name", "cityname") or city
        if tag == "station" or ("station" in tag and attr(el, "latitude", "lat")):
            aqi = None
            for child in el.iter():
                if child is el:
                    continue
                ctag = child.tag.lower().replace("_", "")
                if ctag in _AQI_KEYS:
                    aqi = _number(attr(child, "value", "avg", "aqi")) if child.attrib else _number((child.text or "").strip())
                    if aqi is None:
                        aqi = _number((child.text or "").strip())
                    break
            if aqi is None:
                aqi = _number(attr(el, "aqi", "airqualityindex", "overallaqi"))
            name = attr(el, "id", "name", "stationname", "station")
            if name and aqi is not None:
                rows.append({
                    "station_name": name, "state": state, "city": city,
                    "latitude": attr(el, "latitude", "lat"), "longitude": attr(el, "longitude", "lon", "lng"),
                    "aqi": aqi, "observed_at": attr(el, "lastupdate", "lastupdated", "timestamp", "datetime"),
                    "agency": "CPCB / State Pollution Control Board", "source_url": LIVE_FEED_URL,
                })
            return
        for child in el:
            walk(child, state, city)

    walk(root, "", "")
    return rows


def parse_live_feed(text: str) -> list[dict]:
    """Parse the CPCB feed body (JSON or XML) into importer rows. Raises ValueError on unreadable bodies."""
    body = (text or "").lstrip("﻿").strip()
    if not body:
        raise ValueError("CPCB feed returned an empty body")
    if body[0] in "[{":
        return _rows_from_json(json.loads(body))
    if body[0] == "<":
        if re.search(r"<!DOCTYPE|<!ENTITY", body[:4000], re.I):
            raise ValueError("CPCB feed XML contains a DOCTYPE/ENTITY declaration; refusing to parse")
        return _rows_from_xml(ET.fromstring(body))
    raise ValueError("CPCB feed is neither JSON nor XML (first bytes: %r)" % body[:60])


def _live_rows(force: bool = False) -> tuple[list[dict], str | None]:
    """Fetch (cached) official CPCB feed rows. Never raises; a failure is returned as a message."""
    if not LIVE_ENABLED:
        return [], None
    with _LOCK:
        if not force and _LIVE["at"] and time.time() - _LIVE["at"] < LIVE_TTL:
            return list(_LIVE["rows"]), _LIVE["error"]
    rows: list[dict] = []
    error: str | None = None
    try:
        import requests
        resp = requests.get(LIVE_FEED_URL, timeout=LIVE_TIMEOUT, headers={
            "User-Agent": "Mozilla/5.0 (VayuCommand AERIS; +official CPCB feed client)",
            "Accept": "application/json, application/xml, text/xml, */*"})
        if resp.status_code != 200:
            raise RuntimeError(f"CPCB feed HTTP {resp.status_code}")
        if len(resp.content) > 25_000_000:
            raise RuntimeError("CPCB feed response is unexpectedly large")
        try:
            _LIVE_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
            _LIVE_SAMPLE.write_text(resp.text[:200_000], encoding="utf-8", errors="replace")
        except OSError:
            pass
        raw_rows = parse_live_feed(resp.text)
        digest = hashlib.sha256(resp.content).hexdigest()
        for raw in raw_rows[:_MAX_ROWS * 3]:
            parsed = _parse_row(raw, "live:CPCB caaqms feed", digest)
            if parsed:
                parsed["data_class"] = "official_cpcb_aqi_live_feed"
                rows.append(parsed)
        if not rows:
            error = (f"CPCB feed was reachable but no station AQI rows could be read from it "
                     f"({len(raw_rows)} station-like record(s)). Raw sample saved to {_LIVE_SAMPLE.name}.")
    except Exception as exc:
        error = f"CPCB live feed unavailable: {type(exc).__name__}: {str(exc)[:200]}"
    with _LOCK:
        _LIVE.update({"at": time.time(), "rows": rows, "error": error, "raw_count": len(rows)})
    return list(rows), error


def _cached_live_sample_rows() -> tuple[list[dict], str | None]:
    """Parse the last saved official feed response when the current request fails.

    The timestamp on each station is still subjected to the normal freshness gate.
    A cached response is never silently promoted to a current network observation.
    """
    try:
        if not _LIVE_SAMPLE.is_file():
            return [], None
        raw = _LIVE_SAMPLE.read_text(encoding="utf-8-sig", errors="replace")
        parsed_rows = parse_live_feed(raw)
        digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()
        rows: list[dict] = []
        for raw_row in parsed_rows[:_MAX_ROWS * 3]:
            parsed = _parse_row(raw_row, f"cached:{_LIVE_SAMPLE.name}", digest)
            if parsed:
                parsed["data_class"] = "official_cpcb_aqi_cached_live_feed"
                rows.append(parsed)
        if not rows:
            return [], "The saved CPCB response could not yield a station with an explicit overall AQI."
        return rows, None
    except Exception as exc:
        return [], f"Saved CPCB response could not be parsed: {type(exc).__name__}: {str(exc)[:160]}"


def _source_files() -> list[Path]:
    if not IMPORT_DIR.exists():
        return []
    return sorted(
        p for p in IMPORT_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".json"}
        and p.name.lower() != "cpcb_aqi_import_template.csv"
    )


def _signature(paths: list[Path]) -> str:
    parts = []
    for path in paths:
        try:
            stat = path.stat()
            parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
        except OSError:
            continue
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _read_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        # CPCB exports are commonly UTF-8 with BOM; tolerate a few common encodings.
        last_error = None
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                with path.open("r", encoding=encoding, newline="") as handle:
                    return list(csv.DictReader(handle))[:_MAX_ROWS]
            except UnicodeDecodeError as exc:
                last_error = exc
        if last_error:
            raise last_error
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return raw[:_MAX_ROWS]
    if isinstance(raw, dict):
        for key in ("records", "data", "results", "stations"):
            if isinstance(raw.get(key), list):
                return raw[key][:_MAX_ROWS]
    raise ValueError("JSON export must contain a records/data/results/stations array")


def _load_imported_rows(live_rows: list[dict] | None = None) -> tuple[list[dict], list[str], str]:
    paths = _source_files()
    signature = _signature(paths)
    rows: list[dict] = list(live_rows or [])
    errors: list[str] = []
    for path in paths:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records = _read_rows(path)
            for source_row in records:
                parsed = _parse_row(source_row, path.name, digest)
                if parsed:
                    rows.append(parsed)
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {str(exc)[:180]}")
    # Latest timestamp for each station wins. Rows without coordinates remain
    # visible but are not used for complaint proximity scoring.
    dedup: dict[str, dict] = {}
    for row in rows:
        key = (row.get("station_id") or row["name"]).strip().lower()
        previous = dedup.get(key)
        if previous is None or (row.get("observed_at_utc") or "") > (previous.get("observed_at_utc") or ""):
            dedup[key] = row
    return list(dedup.values()), errors, signature


def get_nearby_aqi(force_refresh: bool = False) -> dict:
    now = time.time()
    paths = _source_files()
    live_rows, live_error = _live_rows(force=force_refresh)
    cached_sample_used = False
    cached_sample_error = None
    if not live_rows and live_error:
        cached_rows, cached_sample_error = _cached_live_sample_rows()
        if cached_rows:
            live_rows = cached_rows
            cached_sample_used = True
            live_error = (live_error + " " if live_error else "") + (
                "Using the last saved official CPCB feed response; station timestamps are still freshness-checked."
            )
        elif cached_sample_error:
            live_error = (live_error + " " if live_error else "") + cached_sample_error
    sample_signature = ""
    if cached_sample_used:
        try:
            sample_signature = f"|sample:{_LIVE_SAMPLE.stat().st_size}:{_LIVE_SAMPLE.stat().st_mtime_ns}"
        except OSError:
            sample_signature = "|sample:unavailable"
    signature = _signature(paths) + f"|live:{int(_LIVE['at'])}:{len(live_rows)}{sample_signature}"
    with _LOCK:
        if (not force_refresh and _CACHE["payload"] is not None
                and now - _CACHE["at"] < CACHE_TTL and signature == _CACHE["signature"]):
            return dict(_CACHE["payload"])
    if not paths and not live_rows:
        payload = {
            "status": "not_configured", "source": "CPCB National AQI",
            "source_url": SOURCE_URL, "scale": "CPCB National AQI",
            "retrieved_at": _now_ist(), "station_count": 0, "fresh_station_count": 0,
            "stations": [], "live_feed_error": live_error, "message": (
                (live_error + " " if live_error else "")
                + f"No official CPCB CSV/JSON export found in {IMPORT_DIR}. Download a station-wise AQI export "
                "from the CPCB CCR/AQI dashboard and place it in this folder."
            ),
            "note": "No undocumented internal CPCB endpoint is scraped. No AQI is inferred from PM2.5 or another provider.",
            "import_directory": str(IMPORT_DIR),
        }
    else:
        rows, errors, _file_sig = _load_imported_rows(live_rows)
        now_utc = datetime.now(timezone.utc)
        stations = []
        for row in rows:
            observed = row.get("observed_at_utc")
            age = None
            fresh = False
            if observed:
                try:
                    stamp = datetime.fromisoformat(observed.replace("Z", "+00:00"))
                    age = (now_utc - stamp.astimezone(timezone.utc)).total_seconds() / 3600
                    fresh = -0.25 <= age <= MAX_AGE_HOURS
                except Exception:
                    pass
            row = dict(row)
            row.update({
                "age_hours": round(age, 2) if age is not None else None,
                "is_fresh": bool(fresh),
                "status": "ok" if row.get("aqi") is not None else "aqi_not_returned",
                "message": ("Official CPCB live-feed AQI row." if row.get("data_class") == "official_cpcb_aqi_live_feed"
                            else "Imported CPCB AQI row; confirm that the file was downloaded from the official source.") if fresh
                           else "Imported value is not current enough for live display/priority adjustment.",
            })
            lat, lon = row.get("latitude"), row.get("longitude")
            distance = _distance_km(PILOT.PILOT_LAT, PILOT.PILOT_LON, lat, lon) if lat is not None and lon is not None else None
            row["distance_km"] = round(distance, 2) if distance is not None else None
            # With coordinates, include only stations inside the Dwarka radius.
            # Without coordinates, include only clearly Delhi-labelled rows and
            # never use them for proximity-based complaint priority.
            local_without_coords = (
                distance is None and (
                    "delhi" in row.get("city", "").lower()
                    or "delhi" in row.get("state", "").lower()
                    or "dwarka" in row.get("name", "").lower()
                )
            )
            if (distance is not None and distance <= RADIUS_KM) or local_without_coords:
                stations.append(row)
        fresh = [r for r in stations if r.get("is_fresh") and r.get("aqi") is not None]
        geolocated_fresh = [r for r in fresh if r.get("distance_km") is not None]
        payload = {
            "status": "ok" if geolocated_fresh else ("partial" if stations else "empty"),
            "source": (
                "CPCB National AQI last saved official feed response"
                if cached_sample_used else
                ("CPCB National AQI official live feed" + (" + local import" if paths else "")) if live_rows else SOURCE_LABEL
            ),
            "source_url": LIVE_FEED_URL if live_rows else SOURCE_URL, "scale": "CPCB National AQI",
            "live_feed_rows": 0 if cached_sample_used else len(live_rows),
            "cached_feed_rows": len(live_rows) if cached_sample_used else 0,
            "live_feed_error": live_error,
            "retrieved_at": _now_ist(), "station_count": len(stations),
            "fresh_station_count": len(fresh),
            "fresh_geolocated_station_count": len(geolocated_fresh),
            "nearest_fresh_station": min(geolocated_fresh, key=lambda r: r.get("distance_km") or 0) if geolocated_fresh else None,
            "stations": sorted(stations, key=lambda r: r.get("distance_km") if r.get("distance_km") is not None else 999999),
            "errors": errors[:10],
            "message": (
                f"Loaded {len(geolocated_fresh)} fresh, geolocated CPCB station AQI row(s) from the last saved official feed response."
                if geolocated_fresh and cached_sample_used else
                f"Loaded {len(geolocated_fresh)} fresh, geolocated CPCB station AQI row(s) from the official live feed/import."
                if geolocated_fresh else
                ("CPCB export has fresh rows but station coordinates are missing or outside the Dwarka reference radius."
                 if fresh else
                 "CPCB export found, but no timestamped station AQI is fresh enough for current display/priority.")
            ),
            "note": (
                ("Last saved CPCB feed snapshot, not a new network response. " if cached_sample_used else "")
                + "CPCB station AQI is a station observation, not a ward-level Dwarka measurement. "
                "The file source, timestamp and coordinates are retained. Only explicit overall AQI fields are used; "
                "stale or future-dated records are not eligible for live complaint-priority corroboration."
            ),
            "import_directory": str(IMPORT_DIR),
        }
    with _LOCK:
        _CACHE["at"] = time.time()
        _CACHE["payload"] = payload
        _CACHE["signature"] = signature
    return dict(payload)


def get_status() -> dict:
    return get_nearby_aqi(force_refresh=False)
