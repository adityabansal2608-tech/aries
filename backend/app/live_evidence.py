"""Multi-source, evidence-aware pollution screening for VayuCommand officers.

This is a transparent rules-based evidence organiser, not a trained source-
apportionment model. It keeps ground observations, weather forecasts, CAMS model
fields and satellite retrievals separate. It never reports source percentages or
confirms a named emitter.
"""
from __future__ import annotations

import os
import math
from datetime import datetime, timezone
from typing import Any


PARAM_ALIASES = {
    "pm25": {"pm2.5", "pm25", "pm2.5mass", "pm25mass"},
    "pm10": {"pm10", "pm10mass"},
    "no2": {"no2", "no2mass"},
    "nox": {"nox", "noxmass"},
    "co": {"co", "comass"},
    "so2": {"so2", "so2mass"},
    "o3": {"o3", "o3mass", "ozone"},
    "benzene": {"benzene"},
    "toluene": {"toluene"},
    "wind_speed": {"windspeed", "wind_speed"},
    "wind_direction": {"winddirection", "wind_direction"},
}

FACTOR_META = {
    "traffic": {
        "title": "Traffic / vehicle-combustion indicators",
        "plain_title": "Road traffic and vehicle exhaust",
        "explanation": "Fresh NO₂/NOx/CO patterns can be consistent with combustion, including vehicles, but these gases also come from other sources.",
        "officer_check": "Compare the exact hour with authorised all-vehicle traffic counts/speeds, roadside CCTV or traffic-police observations. Check whether roadside monitors rise together and whether the wind direction is consistent.",
    },
    "industrial_combustion": {
        "title": "Industrial / fuel-combustion indicators",
        "plain_title": "Factory or fuel-burning activity (not facility-confirmed)",
        "explanation": "SO₂/CO/NOx ground readings and Sentinel-5P columns can support a combustion-plume investigation. They cannot identify a particular factory or distinguish it conclusively from other combustion sources.",
        "officer_check": "Check the official facility register, OCEMS/stack readings, operating hours, wind path and a safe on-site inspection. Do not name a facility from pollutant patterns alone.",
    },
    "road_construction_dust": {
        "title": "Road / construction dust indicators",
        "plain_title": "Road dust or construction activity",
        "explanation": "A higher coarse-particle share (PM₁₀ relative to PM₂.₅), dry conditions and wind can fit a dust pattern. This does not prove that a construction site or road is responsible.",
        "officer_check": "Check municipal road-work/C&D permits, work-zone logs, uncovered material, truck movement, water-sprinkling and geotagged site photos.",
    },
    "open_burning": {
        "title": "Possible open burning",
        "plain_title": "Possible fire or open-burning event",
        "explanation": "A nearby FIRMS thermal anomaly, Sentinel aerosol signal or resident report can justify a fire check. A hotspot does not tell us whether it is waste, crop residue, a cooking fire or another heat source.",
        "officer_check": "Time-match the FIRMS detection, wind direction and complaint. Verify safely at the location and record what material, if any, is burning.",
    },
    "regional_inflow": {
        "title": "Regional pollution transport",
        "plain_title": "Pollution may be moving in from another area",
        "explanation": "Several upwind/downwind monitors, wind direction and CAMS regional context can support a transport pattern. A single station or a coarse model cell cannot establish the origin or full route.",
        "officer_check": "Compare multiple upwind and downwind stations at matching times, vertical wind/trajectory information, CAMS fields and CAQM/neighbouring-state bulletins.",
    },
    "poor_dispersion": {
        "title": "Poor pollutant dispersion",
        "plain_title": "Weather may be trapping pollution near the ground",
        "explanation": "Low wind and a shallow mixing layer can reduce dilution. This is a weather condition that can worsen concentrations; it is not an emission source.",
        "officer_check": "Review 10 m/80 m wind, boundary-layer height, humidity, precipitation and mixing conditions. Keep this separate from the question of who emitted pollution.",
    },
    "satellite_aerosol": {
        "title": "Satellite aerosol-plume context",
        "plain_title": "Satellite sees an aerosol pattern overhead",
        "explanation": "Sentinel-5P UV Aerosol Index responds to some absorbing aerosols, including smoke and dust. It is an atmospheric-column indicator, not ground-level PM₂.₅ and not source-specific.",
        "officer_check": "Review the image footprint, cloud/overpass timing, nearby FIRMS detections, surface monitors and wind together. Do not infer a street-level source from a satellite pixel.",
    },
}


def _number(value: Any) -> float | None:
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _angle_diff(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180) % 360 - 180)


def _param_key(value: Any) -> str:
    raw = str(value or "").lower().replace("₂", "2").replace("₃", "3").replace("µ", "u")
    raw = raw.replace(" ", "").replace("_", "")
    # OpenAQ parameter labels may append a unit in parentheses.
    raw = raw.split("(", 1)[0]
    return raw


GROUND_MAX_AGE_H = float(os.getenv("AERIS_GROUND_MAX_AGE_HOURS", "6") or 6)


def _fresh_parameter(station: dict, key: str, max_age_h: float = GROUND_MAX_AGE_H) -> dict | None:
    accepted = PARAM_ALIASES.get(key, {key})
    rows = []
    for row in station.get("readings") or []:
        if _param_key(row.get("parameter")) not in accepted:
            continue
        value = _number(row.get("value"))
        age = _number(row.get("age_hours"))
        if value is None or age is None or age < 0 or age > max_age_h:
            continue
        rows.append({**row, "value": value, "age_hours": age})
    return min(rows, key=lambda x: x["age_hours"]) if rows else None


def _unique_stations(stations: list[dict]) -> list[dict]:
    chosen: dict[str, dict] = {}
    for station in stations:
        cluster = station.get("duplicate_cluster_id")
        key = f"cluster:{cluster}" if cluster else f"location:{station.get('id')}"
        old = chosen.get(key)
        age = _number((station.get("_params") or {}).get("pm25", {}).get("age_hours"))
        old_age = _number(((old or {}).get("_params") or {}).get("pm25", {}).get("age_hours"))
        if old is None or (age is not None and (old_age is None or age < old_age)):
            chosen[key] = station
    return list(chosen.values())


def _median(values: list[float]) -> float | None:
    vals = sorted(x for x in values if x is not None and math.isfinite(x))
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def _percentile_rank(value: float, peers: list[float]) -> float | None:
    vals = [x for x in peers if x is not None and math.isfinite(x)]
    if len(vals) < 5:
        return None
    return sum(x <= value for x in vals) / len(vals) * 100.0


def _status(signals: list[dict], independent_sources: int) -> str:
    supporting = [s for s in signals if s.get("supports")]
    reported = [s for s in signals if s.get("reported_only")]
    available = [s for s in signals if s.get("available")]
    if independent_sources >= 2:
        return "multiple_independent_feeds"
    if independent_sources == 1:
        return "one_environmental_feed"
    if reported and not supporting:
        return "reported_or_photo_clue_only"
    if available:
        return "data_available_no_clear_anomaly"
    return "insufficient_data"


def _make_factor(key: str, signals: list[dict], missing: list[str]) -> dict:
    meta = FACTOR_META[key]
    supporting = [s for s in signals if s.get("supports")]
    groups = sorted({str(s.get("evidence_group") or s.get("source") or "unknown") for s in supporting})
    reported = [s for s in signals if s.get("reported_only")]
    available = [s for s in signals if s.get("available")]
    return {
        "key": key,
        "title": meta["title"],
        "plain_title": meta["plain_title"],
        "status": _status(signals, len(groups)),
        "supporting_signal_count": len(supporting),
        "independent_evidence_sources": len(groups),
        "evidence_groups": groups,
        "reported_clue_count": len(reported),
        "available_signal_count": len(available),
        "signals": signals,
        "missing_evidence": missing,
        "explanation": meta["explanation"],
        "officer_check": meta["officer_check"],
        "confirmed": False,
    }


def assess(lat: float, lon: float, regional_data: dict | None = None,
           wind_data: dict | None = None, sentinel_data: dict | None = None,
           complaint_text: str = "", image_candidates: list[dict] | None = None) -> dict:
    """Assess the incident point against every feed supplied by the application.

    Only time-fresh, provider-labelled ground observations enter ground comparisons.
    Every other feed stays a distinct evidence class. This function never claims a
    named source or computes a calibrated cause probability.
    """
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude or longitude is outside valid geographic bounds.")
    regional_data = regional_data or {}
    wind_data = wind_data or {}
    sentinel_data = sentinel_data or {}
    image_candidates = image_candidates or []

    ground = regional_data.get("ground_stations") or {}
    live_stations = []
    for original in ground.get("stations") or []:
        if original.get("data_class") != "ground_station_observation":
            continue
        slat, slon = _number(original.get("latitude")), _number(original.get("longitude"))
        if slat is None or slon is None:
            continue
        station = dict(original)
        station["_distance_km"] = _distance_km(lat, lon, slat, slon)
        station["_params"] = {key: _fresh_parameter(station, key, GROUND_MAX_AGE_H) for key in PARAM_ALIASES}
        station["_params"] = {k: v for k, v in station["_params"].items() if v is not None}
        if station["_params"]:
            live_stations.append(station)

    within10 = sorted([s for s in live_stations if s["_distance_km"] <= 10], key=lambda s: s["_distance_km"])
    within25 = sorted([s for s in live_stations if s["_distance_km"] <= 25], key=lambda s: s["_distance_km"])
    within45 = _unique_stations([s for s in live_stations if s["_distance_km"] <= 45])

    # Relative comparison is by the same pollutant and same reported unit only.
    # It is a screening percentile against nearby monitors, not a regulatory limit.
    peer_stats: dict[str, list[dict]] = {}
    peer_percentiles: dict[str, dict] = {}
    for key in ("pm25", "pm10", "no2", "nox", "co", "so2"):
        grouped: dict[str, list[tuple[dict, dict]]] = {}
        for station in within25:
            row = station["_params"].get(key)
            if not row:
                continue
            unit = str(row.get("units") or "unknown").strip().casefold()
            grouped.setdefault(unit, []).append((station, row))
        stats = []
        for unit, pairs in grouped.items():
            distinct = _unique_stations([x[0] for x in pairs])
            # Use one freshest reading per unique location for peer distribution.
            chosen_pairs = []
            seen = set()
            for station, row in sorted(pairs, key=lambda z: z[1].get("age_hours", 999)):
                k = str(station.get("duplicate_cluster_id") or station.get("id"))
                if k in seen:
                    continue
                seen.add(k)
                chosen_pairs.append((station, row))
            values = [row["value"] for _, row in chosen_pairs]
            stats.append({"units": unit, "count": len(values), "median": _median(values),
                          "peer_values": values, "stations": chosen_pairs})
        peer_stats[key] = stats
        # For the incident site, use the nearest available monitor's value and compare
        # it with the same-unit 25 km peer group (at least five distinct monitors).
        nearest = next((s for s in within10 if s["_params"].get(key)), None)
        if nearest:
            row = nearest["_params"][key]
            unit = str(row.get("units") or "unknown").strip().casefold()
            stat = next((x for x in stats if x["units"] == unit), None)
            rank = _percentile_rank(row["value"], stat["peer_values"]) if stat else None
            peer_percentiles[key] = {
                "station": nearest.get("name"), "value": row["value"], "units": row.get("units"),
                "age_hours": round(row["age_hours"], 2), "peer_count": stat["count"] if stat else 0,
                "peer_median": stat["median"] if stat else None, "peer_percentile": round(rank, 1) if rank is not None else None,
                "above_peer_75th": bool(rank is not None and rank >= 75),
            }

    # Nearest valid weather grid point and both 10m/80m wind levels.
    nearest_wind = None
    wind_candidates = []
    for site in wind_data.get("sites") or []:
        slat, slon = _number(site.get("lat")), _number(site.get("lon"))
        if slat is not None and slon is not None:
            wind_candidates.append((_distance_km(lat, lon, slat, slon), site))
    if wind_candidates:
        d, site = min(wind_candidates, key=lambda x: x[0])
        if d <= 35:
            nearest_wind = {**site, "_distance_km": d}
    w10 = (nearest_wind or {}).get("wind_10m") or {}
    w80 = (nearest_wind or {}).get("wind_80m") or {}
    wind_speed = _number(w10.get("speed_ms"))
    wind_from = _number(w10.get("direction_from_deg"))
    wind_to = _number(w10.get("towards_deg"))
    humidity = _number(((nearest_wind or {}).get("current_weather") or {}).get("relative_humidity_2m"))

    # Directional comparison: wind direction is the direction wind comes FROM.
    upwind, downwind = [], []
    for station in within45:
        pm = station["_params"].get("pm25")
        if pm is None or wind_from is None:
            continue
        bearing = _bearing_deg(lat, lon, float(station["latitude"]), float(station["longitude"]))
        rec = {"name": station.get("name"), "provider": station.get("provider"),
               "distance_km": round(station["_distance_km"], 2), "pm25_ugm3": round(pm["value"], 2),
               "units": pm.get("units"), "age_hours": round(pm["age_hours"], 2),
               "bearing_from_incident_deg": round(bearing, 1)}
        if _angle_diff(bearing, wind_from) <= 55:
            upwind.append(rec)
        if _angle_diff(bearing, (wind_from + 180) % 360) <= 55:
            downwind.append(rec)
    upwind_pm = _median([x["pm25_ugm3"] for x in upwind])
    downwind_pm = _median([x["pm25_ugm3"] for x in downwind])
    gradient = upwind_pm - downwind_pm if upwind_pm is not None and downwind_pm is not None else None

    # Preserve raw nearby observations and PM10:PM2.5 pairs only for the same station,
    # comparable units and close measurement times.
    station_details, nearby_readings, pm_pairs = [], [], []
    for station in within25[:15]:
        params = station["_params"]
        station_details.append({
            "id": station.get("id"), "name": station.get("name"), "provider": station.get("provider"),
            "distance_km": round(station["_distance_km"], 2),
            "duplicate_cluster_id": station.get("duplicate_cluster_id"),
            "pollutants": {k: {**v, "age_hours": round(v["age_hours"], 2)} for k, v in params.items()},
        })
        for key, row in params.items():
            if key not in {"pm25", "pm10", "no2", "nox", "co", "so2", "o3", "benzene", "toluene"}:
                continue
            nearby_readings.append({"station": station.get("name"), "provider": station.get("provider"),
                "distance_km": round(station["_distance_km"], 2), "parameter": key.upper(),
                "value": row["value"], "units": row.get("units"), "age_hours": round(row["age_hours"], 2),
                "measurement_time": row.get("datetime_utc") or row.get("datetime_local")})
        pm25, pm10 = params.get("pm25"), params.get("pm10")
        if pm25 and pm10 and pm25["value"] > 0:
            same_units = str(pm25.get("units") or "").strip().casefold() == str(pm10.get("units") or "").strip().casefold()
            close_time = abs(pm25["age_hours"] - pm10["age_hours"]) <= 2
            if same_units and close_time:
                ratio = pm10["value"] / pm25["value"]
                pm_pairs.append({"station": station.get("name"), "ratio": round(ratio, 2),
                    "pm25": pm25["value"], "pm10": pm10["value"], "units": pm25.get("units"),
                    "age_hours": round(max(pm25["age_hours"], pm10["age_hours"]), 2)})

    # CAMS model point nearest incident. This is a separate atmospheric model class.
    cams = regional_data.get("cams_global") or {}
    cams_candidates = []
    for site in cams.get("sites") or []:
        slat, slon = _number(site.get("lat")), _number(site.get("lon"))
        if slat is not None and slon is not None:
            cams_candidates.append((_distance_km(lat, lon, slat, slon), site))
    nearest_cams = None
    cams_median = None
    if cams_candidates:
        d, site = min(cams_candidates, key=lambda x: x[0])
        cams_values = [_number((x.get("current_modelled") or {}).get("pm2_5")) for _, x in cams_candidates]
        cams_median = _median(cams_values)
        nearest_cams = {"name": site.get("name"), "state": site.get("state"), "distance_km": round(d, 2),
                        "current_modelled": site.get("current_modelled") or {},
                        "pm25_forecast": site.get("pm25_forecast") or {},
                        "regional_reference_median_pm25": round(cams_median, 2) if cams_median is not None else None,
                        "data_class": "regional_model_estimate"}

    # FIRMS thermal anomalies: regional API requests a 2-day window. Check the point
    # distance and estimated upwind sector; no detection is not evidence of no fire.
    hotspots = (regional_data.get("satellite_fire_detections") or {}).get("hotspots") or []
    nearby_hotspots = []
    for hit in hotspots:
        hlat, hlon = _number(hit.get("latitude")), _number(hit.get("longitude"))
        if hlat is None or hlon is None:
            continue
        distance = _distance_km(lat, lon, hlat, hlon)
        if distance > 20:
            continue
        bearing = _bearing_deg(lat, lon, hlat, hlon)
        diff = _angle_diff(bearing, wind_from) if wind_from is not None else None
        nearby_hotspots.append({"distance_km": round(distance, 2), "bearing_deg": round(bearing, 1),
            "upwind_sector": bool(diff is not None and diff <= 60),
            "wind_alignment_difference_deg": round(diff, 1) if diff is not None else None,
            "acq_date": hit.get("acq_date"), "acq_time": hit.get("acq_time"),
            "confidence": hit.get("confidence"), "frp_mw": hit.get("frp"),
            "satellite": hit.get("satellite"), "data_class": "satellite_thermal_anomaly"})
    nearby_hotspots.sort(key=lambda x: x["distance_km"])

    # Sentinel L3 composite sample nearest reference point. 14-day atmospheric context
    # is not time-matched to an individual complaint unless exact overpass data is added.
    s5p_samples = sentinel_data.get("samples") or []
    s5p_nearest = None
    s5p_candidates = []
    for sample in s5p_samples:
        slat, slon = _number(sample.get("latitude")), _number(sample.get("longitude"))
        if slat is not None and slon is not None:
            s5p_candidates.append((_distance_km(lat, lon, slat, slon), sample))
    if s5p_candidates:
        d, row = min(s5p_candidates, key=lambda x: x[0])
        s5p_nearest = {**row, "distance_km": round(d, 2),
            "data_class": "sentinel5p_atmospheric_column_or_aerosol_index",
            "window_start_utc": sentinel_data.get("window_start_utc"),
            "window_end_utc": sentinel_data.get("window_end_utc")}

    # Determine whether a local ground reading is unusually high relative to same-unit
    # monitors around the point. A percentile is descriptive, not an AQI or source score.
    def peer_signal(parameter: str, display: str) -> dict | None:
        x = peer_percentiles.get(parameter)
        if not x:
            return None
        return {"available": True, "supports": bool(x["above_peer_75th"]),
            "label": f"{display} compared with nearby monitors",
            "detail": (f'{x["station"]}: {x["value"]} {x["units"]}; {x["peer_percentile"]}th percentile among '
                       f'{x["peer_count"]} same-unit nearby monitor(s). This is a local comparison, not a regulatory threshold.'
                       if x["peer_percentile"] is not None else
                       f'{x["station"]}: {x["value"]} {x["units"]}; only {x["peer_count"]} comparable monitors, so a robust peer percentile is not available.'),
            "source": "OpenAQ ground monitor network", "evidence_group": "ground_monitors"}

    signals: dict[str, list[dict]] = {k: [] for k in FACTOR_META}
    missing: dict[str, list[str]] = {k: [] for k in FACTOR_META}

    # Traffic / combustion: only unusually high NO2/NOx vs a minimum same-unit peer
    # set can support a screening lead.
    for key, label in (("no2", "NO₂"), ("nox", "NOx")):
        signal = peer_signal(key, label)
        if signal:
            signals["traffic"].append(signal)
        else:
            missing["traffic"].append(f"No fresh {label} value with at least five comparable same-unit stations within 25 km.")
    missing["traffic"].append("An authorised all-vehicle speed/count feed is not connected; a traffic cause cannot be confirmed.")

    # Industrial/fuel combustion: same-unit peer elevation for SO2/CO. NOx/NO2 can
    # provide context but are not facility fingerprints. Facility records absent.
    for key, label in (("so2", "SO₂"), ("co", "CO")):
        signal = peer_signal(key, label)
        if signal:
            signals["industrial_combustion"].append(signal)
        else:
            missing["industrial_combustion"].append(f"No robust fresh {label} comparison against at least five nearby same-unit monitors.")
    missing["industrial_combustion"].append("Facility register and OCEMS/stack-monitoring feed are not connected; no individual factory can be identified.")

    # Road/construction dust: same-station PM ratio with matched units/timestamps.
    if pm_pairs:
        high_ratio = [x for x in pm_pairs if x["ratio"] >= 1.8]
        signals["road_construction_dust"].append({"available": True, "supports": bool(high_ratio),
            "label": "PM₁₀ / PM₂.₅ ratio at the same monitor",
            "detail": "; ".join(f'{x["station"]}: ratio {x["ratio"]} (same units; measurements no more than 2h apart)' for x in pm_pairs[:5]) + ". Ratio ≥1.8 is an exploratory coarse-particle screening rule, not proof of construction dust.",
            "source": "OpenAQ paired ground measurements", "evidence_group": "ground_monitors"})
    else:
        missing["road_construction_dust"].append("No nearby station has a PM₁₀/PM₂.₅ pair with matching units and close timestamps.")
    if wind_speed is not None:
        dry_windy = wind_speed >= 2 and humidity is not None and humidity <= 55
        signals["road_construction_dust"].append({"available": True, "supports": False,
            "label": "Dry/windy conditions (dust can be resuspended)",
            "detail": f"10 m wind {wind_speed:.1f} m/s; relative humidity {humidity if humidity is not None else 'not available'}%. Conditions can help lift exposed dust but do not identify a road or worksite.",
            "source": "Open-Meteo weather forecast", "evidence_group": "weather_conditions"})
    else:
        missing["road_construction_dust"].append("No nearby weather reference point for wind/humidity.")
    missing["road_construction_dust"].append("Municipal construction/C&D permit and road-work registers are not connected.")

    # Dispersion: weather-only factor, explicitly not an emissions source.
    if wind_speed is not None:
        signals["poor_dispersion"].append({"available": True, "supports": bool(wind_speed < 1.5),
            "label": "Near-surface wind speed",
            "detail": f"10 m wind speed {wind_speed:.1f} m/s. Below 1.5 m/s is used here as a simple low-wind screening flag, not a regulatory threshold.",
            "source": "Open-Meteo weather forecast", "evidence_group": "weather_conditions"})
    else:
        missing["poor_dispersion"].append("No fresh 10 m wind value at a nearby weather point.")
    blds = []
    for site in (wind_data.get("sites") or []):
        for horizon in (site.get("forecast") or {}).values():
            v = _number(horizon.get("boundary_layer_height_m"))
            if v is not None:
                blds.append(v)
    if blds:
        signals["poor_dispersion"].append({"available": True, "supports": False,
            "label": "Forecast boundary-layer height (future hours)",
            "detail": f"Available future model values span {min(blds):.0f}–{max(blds):.0f} m across forecast points/horizons. These are model forecasts, not current local soundings.",
            "source": "Open-Meteo weather forecast", "evidence_group": "weather_conditions"})
    else:
        missing["poor_dispersion"].append("Boundary-layer-height forecasts are unavailable from the current weather feed.")

    # FIRMS hotspot support requires a nearby hotspot in the meteorological upwind sector.
    if nearby_hotspots:
        upwind_hits = [x for x in nearby_hotspots if x["upwind_sector"]]
        signals["open_burning"].append({"available": True, "supports": bool(upwind_hits),
            "label": "FIRMS thermal anomalies near the incident",
            "detail": f"{len(nearby_hotspots)} detections within 20 km; {len(upwind_hits)} are in the estimated upwind sector. FIRMS identifies thermal anomalies, not the material burning.",
            "source": "NASA FIRMS VIIRS", "evidence_group": "thermal_satellite"})
        if upwind_hits:
            signals["regional_inflow"].append({"available": True, "supports": True,
                "label": "Upwind FIRMS thermal anomaly context",
                "detail": f"{len(upwind_hits)} FIRMS detection(s) lie within 60° of the meteorological wind-FROM direction.",
                "source": "NASA FIRMS + Open-Meteo", "evidence_group": "thermal_satellite"})
    else:
        missing["open_burning"].append("No FIRMS detection within 20 km in the configured 2-day feed, or the feed is unavailable. Non-detection does not prove no burning.")

    # Satellite L3 composites: compare sampled values with peer reference points in the
    # same composite window. Different column products remain separate variables.
    s5p_percentiles = {}
    if s5p_nearest:
        fields = {"uvai": "uv_aerosol_index", "no2": "no2_tropospheric_column_mol_m2",
                  "co": "co_total_column_mol_m2", "so2": "so2_total_column_mol_m2"}
        for key, field in fields.items():
            value = _number(s5p_nearest.get(field))
            peers = [_number(x.get(field)) for x in s5p_samples]
            peers = [x for x in peers if x is not None]
            rank = _percentile_rank(value, peers) if value is not None else None
            s5p_percentiles[key] = rank
        uvai = _number(s5p_nearest.get("uv_aerosol_index"))
        if uvai is not None:
            rank = s5p_percentiles.get("uvai")
            signals["satellite_aerosol"].append({"available": True, "supports": bool(rank is not None and rank >= 75 and uvai > 0),
                "label": "Sentinel-5P UV Aerosol Index",
                "detail": f"14-day sample UVAI={uvai:.2f}; regional reference percentile {f'{rank:.0f}th' if rank is not None else 'not available (fewer than five valid points)'}. It can respond to smoke/dust but is not surface PM₂.₅ or source-specific.",
                "source": "Copernicus Sentinel-5P/TROPOMI", "evidence_group": "atmospheric_satellite"})
        for key, field, label, factor in (
            ("no2", "no2_tropospheric_column_mol_m2", "Sentinel-5P tropospheric NO₂ column", "traffic"),
            ("co", "co_total_column_mol_m2", "Sentinel-5P CO total column", "industrial_combustion"),
            ("so2", "so2_total_column_mol_m2", "Sentinel-5P SO₂ total column", "industrial_combustion"),
        ):
            value = _number(s5p_nearest.get(field))
            if value is None:
                continue
            rank = s5p_percentiles.get(key)
            signals[factor].append({"available": True, "supports": bool(rank is not None and rank >= 75),
                "label": label,
                "detail": f"14-day atmospheric column={value:.7g} mol/m²; regional reference percentile {f'{rank:.0f}th' if rank is not None else 'not available'}. A column measurement is not a ground concentration or facility fingerprint.",
                "source": "Copernicus Sentinel-5P/TROPOMI", "evidence_group": "atmospheric_satellite"})
        missing["satellite_aerosol"].append("Sentinel-5P uses a 14-day composite window; exact complaint-time overpass comparison is not available in this screen.")
    else:
        msg = sentinel_data.get("message") or "No Sentinel-5P sample available for this point/window."
        missing["satellite_aerosol"].append(str(msg)[:240])
        missing["open_burning"].append("No valid Sentinel-5P UV Aerosol Index sample is available for this point/window.")
        missing["industrial_combustion"].append("No valid Sentinel-5P CO/SO₂ column sample is available for this point/window.")
        missing["traffic"].append("No valid Sentinel-5P NO₂ column sample is available for this point/window.")

    # Ground upwind/downwind gradient, requiring at least one actual monitor in each sector.
    if upwind and downwind and gradient is not None:
        signals["regional_inflow"].append({"available": True, "supports": bool(gradient >= 10),
            "label": "Upwind vs downwind ground PM₂.₅ pattern",
            "detail": f"Upwind median {upwind_pm:.1f} µg/m³ ({len(upwind)} monitor(s)); downwind median {downwind_pm:.1f} µg/m³ ({len(downwind)} monitor(s)); upwind-minus-downwind {gradient:+.1f} µg/m³. Needs more stations and trajectory validation.",
            "source": "OpenAQ ground monitors + Open-Meteo wind", "evidence_group": "ground_wind_gradient"})
    else:
        missing["regional_inflow"].append("Insufficient fresh, directionally aligned upwind and downwind PM₂.₅ monitors within 45 km.")
    if nearest_cams:
        model_pm = _number((nearest_cams.get("current_modelled") or {}).get("pm2_5"))
        rank_values = [_number((x.get("current_modelled") or {}).get("pm2_5")) for x in cams.get("sites", [])]
        rank_values = [x for x in rank_values if x is not None]
        rank = _percentile_rank(model_pm, rank_values) if model_pm is not None else None
        signals["regional_inflow"].append({"available": model_pm is not None, "supports": bool(rank is not None and rank >= 75),
            "label": "CAMS regional model context",
            "detail": (f"Nearest model grid PM₂.₅ estimate {model_pm:.1f} µg/m³; {rank:.0f}th percentile of selected regional model points. This is a coarse model estimate, not a ground reading." if model_pm is not None and rank is not None else "Nearest CAMS point available, but not enough PM₂.₅ model values for regional comparison."),
            "source": "CAMS Global via Open-Meteo", "evidence_group": "regional_atmospheric_model"})
    else:
        missing["regional_inflow"].append("CAMS regional model data is unavailable for this request.")

    # User-submitted text/photo are clues for the investigator, not environmental proof.
    text = (complaint_text or "").lower()
    report_patterns = {
        "traffic": ("traffic", "vehicle", "bus", "truck", "diesel", "jam", "gaadi", "gadi", "ट्रैफिक", "वाहन"),
        "industrial_combustion": ("factory", "industrial", "chimney", "stack", "boiler", "फैक्टरी", "कारखाना"),
        "road_construction_dust": ("dust", "roadwork", "road work", "construction", "malba", "धूल", "निर्माण"),
        "open_burning": ("burning", "fire", "smoke", "kachra jal", "parali", "aag", "धुआ", "आग"),
        "regional_inflow": ("regional haze", "outside delhi", "neighbouring", "hawa ke sath", "wind brings"),
    }
    for factor, patterns in report_patterns.items():
        matched = [p for p in patterns if p in text]
        if matched:
            signals[factor].append({"available": True, "supports": False, "reported_only": True,
                "label": "Resident description clue (not independently verified)",
                "detail": f"Description contains: {', '.join(matched[:4])}. Treat as a reported lead and cross-check with independent feeds.",
                "source": "Resident complaint", "evidence_group": "resident_report"})

    visual_patterns = {
        "traffic": ("road traffic", "vehicle exhaust"),
        "industrial_combustion": ("industrial chimney", "factory outlet"),
        "road_construction_dust": ("construction", "demolition", "dusty road", "road excavation"),
        "open_burning": ("open waste fire", "open fire"),
    }
    for factor, patterns in visual_patterns.items():
        matching = [str(x.get("label", "")) for x in image_candidates
                    if any(pattern in str(x.get("label", "")).lower() for pattern in patterns)]
        if matching:
            best = next((x for x in image_candidates if x.get("label") == matching[0]), {})
            score = _number(best.get("similarity_score"))
            signals[factor].append({"available": True, "supports": False, "reported_only": True,
                "label": "Resident photo visual-similarity candidate (unverified)",
                "detail": f"Image model ranked {matching[0]}{f' (similarity {score:.3f})' if score is not None else ''}. This does not confirm the source; image location/time and on-site verification are needed.",
                "source": "Resident photo · SigLIP", "evidence_group": "resident_photo"})

    # If an entire feed failed, record why instead of interpreting missing data as zero.
    feed_status = {
        "ground_observations": {"status": ground.get("status", "unavailable"), "live_station_count": len(live_stations),
            "stations_within_10km": len(within10), "stations_within_25km": len(within25)},
        "wind_weather": {"status": wind_data.get("status", "unavailable"), "reference_point": nearest_wind.get("name") if nearest_wind else None},
        "cams": {"status": cams.get("status", "unavailable"), "reference_point": nearest_cams.get("name") if nearest_cams else None},
        "firms": {"status": (regional_data.get("satellite_fire_detections") or {}).get("status", "unavailable"), "hotspots_within_20km": len(nearby_hotspots)},
        "sentinel5p": {"status": sentinel_data.get("status", "unavailable"), "sample_available": bool(s5p_nearest), "message": sentinel_data.get("message")},
    }

    factors = [_make_factor(key, signals[key], missing[key]) for key in FACTOR_META]
    source_factors = [x for x in factors if x["key"] != "poor_dispersion"]
    ranked = sorted([x for x in source_factors if x["independent_evidence_sources"] > 0],
                    key=lambda x: (x["independent_evidence_sources"], x["supporting_signal_count"]), reverse=True)
    report_only = [x for x in source_factors if x["reported_clue_count"] > 0 and not x["supporting_signal_count"]]
    if ranked and ranked[0]["independent_evidence_sources"] >= 2:
        headline = ("Multiple connected feeds support checking: " + ", ".join(x["plain_title"] for x in ranked[:3]) +
                    ". These are investigation leads, not confirmed emitters or contribution percentages.")
    elif ranked:
        headline = (f"One environmental feed supports checking: {ranked[0]['plain_title']}. "
                    "Seek a second independent feed and field evidence before attributing a cause.")
    elif report_only:
        headline = ("Resident text/photo suggests checking: " + ", ".join(x["plain_title"] for x in report_only[:3]) +
                    ". No independent environmental feed currently corroborates these reported clues.")
    else:
        headline = "No source can be prioritised from the current evidence. Keep the cause unknown; check missing feeds and gather more observations."

    return {
        "status": "assessed", "reference_point": {"latitude": lat, "longitude": lon},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "headline": headline, "decision": "human_verification_required",
        "method": "Transparent multi-feed screening rules; no trained source-apportionment model and no calibrated source probability.",
        "data_coverage": {
            "live_ground_stations_within_10km": len(within10), "live_ground_stations_within_25km": len(within25),
            "wind_reference_point": nearest_wind.get("name") if nearest_wind else None,
            "wind_reference_distance_km": round(nearest_wind["_distance_km"], 1) if nearest_wind else None,
            "cams_reference_point": nearest_cams.get("name") if nearest_cams else None,
            "cams_reference_distance_km": nearest_cams.get("distance_km") if nearest_cams else None,
            "firms_hotspots_within_20km": len(nearby_hotspots),
            "firms_upwind_hotspots_within_20km": sum(1 for x in nearby_hotspots if x["upwind_sector"]),
            "sentinel_sample_available": bool(s5p_nearest),
        },
        "feed_status": feed_status, "factors": factors, "priority_leads": ranked,
        "ground_observations": station_details, "nearby_measurements": nearby_readings[:120],
        "pollutant_peer_comparisons": peer_percentiles, "pm10_pm25_matched_pairs": pm_pairs,
        "wind_context": {"reference_point": nearest_wind.get("name") if nearest_wind else None,
            "distance_km": round(nearest_wind["_distance_km"], 1) if nearest_wind else None,
            "wind_10m": w10, "wind_80m": w80, "relative_humidity_pct": humidity,
            "direction_from_note": "FROM = where wind comes from; TOWARDS = where it moves. Upwind locations are searched in the FROM direction.",
            "data_class": "weather_model_forecast" if nearest_wind else "unavailable"},
        "upwind_downwind_comparison": {"upwind_stations": upwind, "downwind_stations": downwind,
            "upwind_pm25_median": upwind_pm, "downwind_pm25_median": downwind_pm,
            "upwind_minus_downwind_pm25": gradient,
            "note": "Simple directional screen using 10 m model wind and station positions; not a 3-D trajectory or proof of transport."},
        "cams_context": nearest_cams, "firms_nearby_hotspots": nearby_hotspots,
        "sentinel5p_context": s5p_nearest or {"status": sentinel_data.get("status", "not_available"),
            "message": sentinel_data.get("message", "No valid Sentinel-5P sample available for this point/window."),
            "data_class": "unavailable"},
        "human_review": {"required": True,
            "instruction": "An officer must verify the site, check missing evidence, record the verified source and add notes before any enforcement action."},
        "limitations": [
            "Evidence groups are not source percentages, calibrated probabilities, or proof of causation.",
            "Ground readings, CAMS model estimates, Sentinel-5P atmospheric columns, FIRMS thermal anomalies, weather and resident reports are separate data classes.",
            "Ground peer percentiles compare nearby same-unit monitor readings; they are not AQI categories or regulatory limits.",
            "OpenAQ values are provider-supplied and require timestamp, unit and co-location checks.",
            "Sentinel-5P samples use a 14-day composite window and are not necessarily time-matched to a complaint or a current hourly event.",
            "No named factory, road or burning activity can be confirmed by this automated screen. Field verification and official records are necessary.",
        ],
    }


def assess_live_point(lat: float, lon: float, complaint_text: str = "",
                      image_candidates: list[dict] | None = None,
                      refresh_feeds: bool = False) -> dict:
    """Load cached/refreshable live feeds and assess one point.

    Provider failures are isolated and returned as feed_errors. An absent optional
    provider never blocks the remaining evidence sources from being assessed.
    """
    from . import regional, wind, sentinel5p

    errors: dict[str, str] = {}

    def safe(name: str, fn, fallback: dict) -> dict:
        try:
            value = fn()
            return value if isinstance(value, dict) else fallback
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {str(exc)[:220]}"
            return fallback

    regional_data = safe("regional", lambda: regional.get_airshed_overview(force_refresh=refresh_feeds),
                         {"ground_stations": {"status": "error", "stations": []},
                          "cams_global": {"status": "error", "sites": []},
                          "satellite_fire_detections": {"status": "error", "hotspots": []}})
    wind_data = safe("wind", lambda: wind.fetch(force=refresh_feeds), {"status": "error", "sites": []})
    sentinel_data = safe("sentinel5p", lambda: sentinel5p.fetch_samples(days=14, force=refresh_feeds),
                         {"status": "error", "samples": [], "message": "Sentinel-5P connector request failed."})

    result = assess(lat, lon, regional_data, wind_data, sentinel_data,
                    complaint_text=complaint_text, image_candidates=image_candidates)
    result["feed_errors"] = errors
    return result
