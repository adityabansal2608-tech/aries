"""NSIT Dwarka CPCB PM2.5 V2.1 inference service.

This model is separate from the synthetic multi-zone NCR demonstration forecast.
It consumes a CPCB-format station CSV and uses the exact past-only feature layout
used by the Kaggle V2.1 notebook. It does not fetch or claim live CPCB data itself.
"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo
import gzip
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

MODEL_DIR = Path(__file__).resolve().parent.parent / "ml" / "models" / "dwarka_v2_1"
STATION_ID = "site_115"
STATION_NAME = "NSIT Dwarka, Delhi - CPCB"
PM = "PM2.5 (ug/m3)"
HORIZONS = (24, 48, 72)
MAX_CSV_BYTES = 50 * 1024 * 1024

POLL = [
    "PM2.5 (ug/m3)", "PM10 (ug/m3)", "NO (ug/m3)", "NO2 (ug/m3)", "NOx (ppb)",
    "NH3 (ug/m3)", "SO2 (ug/m3)", "CO (mg/m3)", "Ozone (ug/m3)", "Benzene (ug/m3)",
    "Toluene (ug/m3)", "Eth-Benzene (ug/m3)", "MP-Xylene (ug/m3)",
]
WX = ["RH (%)", "WS (m/s)", "WD (deg)", "SR (W/mt2)"]
MODEL_FILES = {h: MODEL_DIR / f"vayucommand_pm25_{h}h_v2_1.pkl" for h in HORIZONS}


def _artifact_path(horizon: int) -> Path | None:
    """Plain .pkl, or the lossless gzip copy (.pkl.gz) shipped to keep the repo small."""
    plain = MODEL_FILES[horizon]
    if plain.is_file():
        return plain
    packed = plain.with_name(plain.name + ".gz")
    return packed if packed.is_file() else None


def status() -> dict:
    """Artifact inventory and held-out test metrics; does not deserialize model files."""
    files = {str(h): _artifact_path(h) is not None for h in HORIZONS}
    metrics_path = MODEL_DIR / "model_metrics_v2_1.csv"
    validation_path = MODEL_DIR / "validation_results_v2_1.csv"
    metrics = []
    validation = []
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path).replace({np.nan: None}).to_dict(orient="records")
    if validation_path.is_file():
        validation = pd.read_csv(validation_path).replace({np.nan: None}).to_dict(orient="records")
    try:
        summary = json.loads((MODEL_DIR / "run_summary_v2_1.json").read_text(encoding="utf-8"))
    except Exception:
        summary = {}
    return {
        "available": all(files.values()),
        "model_files": files,
        "model_version": "V2.1",
        "training_station_id": STATION_ID,
        "training_station_name": STATION_NAME,
        "training_period": "2024-01-01 to 2025-12-31",
        "sklearn_trained_version": summary.get("sklearn_version", "1.6.1"),
        "runtime_sklearn_version": sklearn.__version__,
        "metrics": metrics,
        "validation_results": validation,
        "data_source_note": "Historical NSIT Dwarka CPCB V2.1 model trained on 2024-2025 station data. It is not applied to all NCR stations. The Live Portal regional outlook is provided separately by CAMS Global; OpenAQ supplies current ground observations.",
    }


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


@lru_cache(maxsize=3)
def _load_bundle(horizon: int) -> dict:
    path = _artifact_path(horizon)
    if path is None:
        raise FileNotFoundError(f"Missing V2.1 model artifact: {MODEL_FILES[horizon].name}")
    # Check the serialized artifact's recorded library version BEFORE joblib.load.
    # Loading sklearn pickles with a different sklearn release is unsupported.
    try:
        run_info = json.loads((MODEL_DIR / "run_summary_v2_1.json").read_text(encoding="utf-8"))
        expected_version = run_info.get("sklearn_version")
    except Exception:
        expected_version = "1.6.1"
    if expected_version and expected_version != sklearn.__version__:
        raise RuntimeError(
            f"V2.1 models were saved with scikit-learn {expected_version}, "
            f"but this backend has {sklearn.__version__}. Run start.bat again so it installs "
            "the pinned requirements, then restart VayuCommand."
        )
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            bundle = joblib.load(fh)
    else:
        bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError(f"Invalid model bundle format: {path.name}")
    _force_single_thread(bundle["model"])
    recorded = bundle.get("sklearn_version")
    if recorded and recorded != sklearn.__version__:
        raise RuntimeError(
            f"Model {horizon}h was saved with scikit-learn {recorded}, "
            f"but this backend has {sklearn.__version__}. Install the pinned requirements and restart."
        )
    return bundle


def _read_station_csv(csv_bytes: bytes) -> tuple[pd.DataFrame, pd.Timestamp, list[str]]:
    if not csv_bytes:
        raise ValueError("Uploaded CSV is empty.")
    if len(csv_bytes) > MAX_CSV_BYTES:
        raise ValueError("CSV is larger than 50 MB. Upload a smaller CPCB export.")
    try:
        source = pd.read_csv(BytesIO(csv_bytes), low_memory=False)
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc

    required = ["Station ID", "Timestamp", PM]
    missing_required = [c for c in required if c not in source.columns]
    if missing_required:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing_required))

    source["Station ID"] = source["Station ID"].astype(str).str.strip()
    source = source[source["Station ID"] == STATION_ID].copy()
    if source.empty:
        raise ValueError(f"No rows found for Station ID={STATION_ID} ({STATION_NAME}).")

    timestamps = pd.to_datetime(source["Timestamp"], errors="coerce")
    if isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        timestamps = timestamps.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    source["Timestamp"] = timestamps
    source = source.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    if source.empty:
        raise ValueError("No valid timestamps remain after parsing the CSV.")

    latest_raw_timestamp = pd.Timestamp(source["Timestamp"].max())
    expected = POLL + WX
    missing_features = [c for c in expected if c not in source.columns]
    for column in expected:
        if column not in source.columns:
            source[column] = np.nan
        source[column] = pd.to_numeric(source[column], errors="coerce")

    # Match the Kaggle training transformation: duplicate-safe hourly means,
    # followed by an unfilled continuous hourly calendar.
    indexed = source.set_index("Timestamp")
    hourly = indexed[expected].groupby(level=0).mean().resample("1h").mean()
    if hourly.empty:
        raise ValueError("No hourly station observations could be created from this CSV.")
    full_index = pd.date_range(hourly.index.min().floor("h"), hourly.index.max().floor("h"), freq="1h")
    hourly = hourly.reindex(full_index)

    if len(hourly) < 73:
        raise ValueError(f"Need at least 73 hourly slots for 72-hour lag features; found {len(hourly)}.")
    if not hourly[PM].notna().any():
        raise ValueError("No valid PM2.5 values found for this station.")

    return hourly, latest_raw_timestamp, missing_features


def _feature_row(hourly: pd.DataFrame, horizon: int, feature_names: list[str]) -> tuple[pd.DataFrame, float, pd.Timestamp, list[str]]:
    # Exactly the training-time fill rule: use up to 3 previous hourly values only.
    f = hourly.copy().ffill(limit=3)
    pm = f[PM]
    issue_time = f.index[-1]
    current_pm = pm.iloc[-1]
    if pd.isna(current_pm):
        raise ValueError("Latest PM2.5 is unavailable, including after the 3-hour past-only fill.")

    row: dict[str, float] = {}
    for column in POLL + ["RH (%)", "WS (m/s)", "SR (W/mt2)"]:
        row[column] = f[column].iloc[-1]

    wind_speed = f["WS (m/s)"].iloc[-1]
    wind_direction = f["WD (deg)"].iloc[-1]
    radians = np.deg2rad(wind_direction)
    row["wind_u"] = -wind_speed * np.sin(radians)
    row["wind_v"] = -wind_speed * np.cos(radians)

    for lag in [1, 3, 6, 12, 24, 48, 72]:
        row[f"pm25_lag_{lag}h"] = pm.iloc[-1 - lag] if len(pm) > lag else np.nan

    row["pm25_roll_mean_6h"] = pm.iloc[-6:].mean() if pm.iloc[-6:].notna().sum() >= 3 else np.nan
    row["pm25_roll_mean_24h"] = pm.iloc[-24:].mean() if pm.iloc[-24:].notna().sum() >= 12 else np.nan
    row["pm25_roll_std_24h"] = pm.iloc[-24:].std() if pm.iloc[-24:].notna().sum() >= 12 else np.nan
    row["pm25_roll_max_24h"] = pm.iloc[-24:].max() if pm.iloc[-24:].notna().sum() >= 12 else np.nan
    row["pm25_trend_3h"] = current_pm - pm.iloc[-4] if len(pm) >= 4 and pd.notna(pm.iloc[-4]) else np.nan
    row["pm25_trend_24h"] = current_pm - pm.iloc[-25] if len(pm) >= 25 and pd.notna(pm.iloc[-25]) else np.nan

    target_time = issue_time + pd.Timedelta(hours=horizon)
    row["tgt_hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    row["tgt_hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    row["tgt_doy_sin"] = np.sin(2 * np.pi * target_time.dayofyear / 365.25)
    row["tgt_doy_cos"] = np.cos(2 * np.pi * target_time.dayofyear / 365.25)

    # Preserve exact training feature order. Any not-present training columns remain NaN
    # and are handled by the fitted imputer / HistGradientBoosting missing-value support.
    feature_frame = pd.DataFrame([{name: row.get(name, np.nan) for name in feature_names}], columns=feature_names)
    warnings = []
    if len(pm) >= 73 and pm.iloc[-73:].isna().any():
        warnings.append("Some PM2.5 history slots are missing; model missing-value handling was used.")
    if len(pm) >= 73 and pm.iloc[-73:].notna().sum() < 60:
        warnings.append("Fewer than 60 of the last 73 hourly PM2.5 values are available; forecast reliability may be reduced.")
    return feature_frame, float(current_pm), target_time, warnings



def _last_value(frame: pd.DataFrame, column: str):
    if column not in frame.columns:
        return None
    series = pd.to_numeric(frame[column], errors='coerce').dropna()
    return float(series.iloc[-1]) if len(series) else None


def _recent_baseline(frame: pd.DataFrame, column: str, hours: int = 168):
    if column not in frame.columns:
        return None
    series = pd.to_numeric(frame[column], errors='coerce').tail(hours).dropna()
    return float(series.median()) if len(series) else None


def _pollutant_evidence(frame: pd.DataFrame, column: str, unit: str):
    value = _last_value(frame, column)
    baseline = _recent_baseline(frame, column)
    if value is None or baseline is None:
        return {
            "name": column, "value": value, "unit": unit, "recent_7d_median": baseline,
            "status": "unavailable", "relative_change_pct": None,
            "note": "This measurement is unavailable in the uploaded station CSV."
        }, None
    if baseline <= 1e-9:
        # A zero/near-zero reference median makes a ratio unstable; do not
        # manufacture a high source signal from division by zero.
        ratio = None
        score = None
        status = "baseline_too_low"
        change = None
    else:
        ratio = value / baseline
        change = (ratio - 1.0) * 100.0
        score = float(np.clip((ratio - 1.20) / 0.80, 0.0, 1.0))
        status = "high" if ratio >= 1.75 else ("elevated" if ratio >= 1.35 else "within_recent_range")
    return {
        "name": column, "value": round(value, 3), "unit": unit,
        "recent_7d_median": round(baseline, 3),
        "status": status, "relative_change_pct": round(change, 1) if change is not None else None,
        "note": ("Compared with this CSV's recent 7-day median; screening comparison, not a regulatory threshold."),
    }, score


def _source_screening(hourly: pd.DataFrame) -> dict:
    """Conservative rule-based screening from station observations, not source apportionment."""
    f = hourly.copy().ffill(limit=3)
    units = {
        "NO2 (ug/m3)": "µg/m³", "NOx (ppb)": "ppb", "CO (mg/m3)": "mg/m³",
        "SO2 (ug/m3)": "µg/m³", "Benzene (ug/m3)": "µg/m³", "Toluene (ug/m3)": "µg/m³",
        "PM10 (ug/m3)": "µg/m³", "PM2.5 (ug/m3)": "µg/m³", "WS (m/s)": "m/s",
        "RH (%)": "%", "WD (deg)": "degrees",
    }
    evidence = {c: _pollutant_evidence(f, c, units.get(c, "")) for c in units}

    def group_score(columns):
        scores = [evidence[c][1] for c in columns if evidence[c][1] is not None]
        elevated_n = sum(1 for c in columns if evidence[c][0]["status"] in ("elevated", "high"))
        return (float(np.mean(scores)) if scores else None), elevated_n, len(scores)

    traffic_cols = ["NO2 (ug/m3)", "NOx (ppb)", "CO (mg/m3)", "Benzene (ug/m3)", "Toluene (ug/m3)"]
    industry_cols = ["SO2 (ug/m3)", "NOx (ppb)", "CO (mg/m3)", "Benzene (ug/m3)"]
    t_score, t_n, t_available = group_score(traffic_cols)
    i_score, i_n, i_available = group_score(industry_cols)

    pm10 = _last_value(f, "PM10 (ug/m3)")
    pm25 = _last_value(f, PM)
    pm_ratio = (pm10 / pm25) if pm10 is not None and pm25 is not None and pm25 > 0 else None
    wind_speed = _last_value(f, "WS (m/s)")
    wind_direction = _last_value(f, "WD (deg)")
    humidity = _last_value(f, "RH (%)")
    dust_evidence = []
    if pm_ratio is not None:
        dust_evidence.append({"name": "PM10:PM2.5 ratio", "value": round(pm_ratio, 2), "unit": "ratio",
                              "status": "elevated_coarse_fraction" if pm_ratio >= 1.8 else "not_elevated",
                              "note": "A higher coarse-particle fraction can be consistent with dust, but does not identify a construction site."})
    if wind_speed is not None:
        dust_evidence.append({"name": "Wind speed", "value": round(wind_speed, 2), "unit": "m/s",
                              "status": "resuspension_possible" if wind_speed >= 2.0 else "low_wind",
                              "note": "Wind can resuspend or disperse particles; it is not itself a pollution emission source."})
    if humidity is not None:
        dust_evidence.append({"name": "Relative humidity", "value": round(humidity, 1), "unit": "%",
                              "status": "dry_conditions" if humidity <= 45 else "not_dry",
                              "note": "Dry conditions can support dust resuspension; this is contextual evidence only."})
    dust_flags = sum(1 for x in dust_evidence if x["status"] in ("elevated_coarse_fraction", "resuspension_possible", "dry_conditions"))

    def confidence(n, available):
        if available == 0:
            return "Not assessable"
        if n >= 3:
            return "Medium screening evidence"
        if n >= 1:
            return "Low screening evidence"
        return "No clear elevation vs recent baseline"

    traffic = {
        "key": "traffic_combustion_proxy", "name": "Traffic / combustion-like pollutant pattern",
        "score": round(t_score, 2) if t_score is not None else None,
        "confidence": confidence(t_n, t_available),
        "status": "signals_elevated" if t_n >= 2 else ("some_signal" if t_n == 1 else ("no_clear_signal" if t_available else "not_assessable")),
        "evidence": [evidence[c][0] for c in traffic_cols],
        "interpretation": "NO₂, NOx, CO and aromatic VOCs can be associated with combustion and traffic. A single station cannot separate traffic from generators, industry or other combustion sources.",
        "officer_check": "Compare with traffic speed/count data and inspect congested corridors at the matching hour. Do not assign a traffic cause from pollutants alone.",
        "confirm_with": ["traffic speed/count feed", "time-matched roadside inspection", "nearby upwind/downwind station comparison"],
        "confirmed": False,
    }
    industry = {
        "key": "industrial_combustion_proxy", "name": "Industrial / factory combustion proxy",
        "score": round(i_score, 2) if i_score is not None else None,
        "confidence": confidence(i_n, i_available),
        "status": "signals_elevated" if i_n >= 2 else ("some_signal" if i_n == 1 else ("no_clear_signal" if i_available else "not_assessable")),
        "evidence": [evidence[c][0] for c in industry_cols],
        "interpretation": "SO₂ with NOx/CO/VOCs can be consistent with combustion or industrial influence, but these measurements do NOT identify a factory or prove an industrial plume.",
        "officer_check": "Cross-check the upwind direction against the official industrial-unit/stack register and consent records; compare upwind/downwind station readings and arrange a field inspection before naming any facility.",
        "confirm_with": ["official industrial-unit and stack inventory", "wind trajectory / plume transport evidence", "upwind and downwind station readings", "verified inspection or stack-monitoring record"],
        "confirmed": False,
    }
    dust = {
        "key": "dust_resuspension_proxy", "name": "Road / construction dust indicators",
        "score": round(min(1.0, dust_flags / max(1, len(dust_evidence))), 2) if dust_evidence else None,
        "confidence": confidence(dust_flags, len(dust_evidence)),
        "status": "signals_elevated" if dust_flags >= 2 else ("some_signal" if dust_flags == 1 else ("no_clear_signal" if dust_evidence else "not_assessable")),
        "evidence": dust_evidence,
        "interpretation": "A higher PM10:PM2.5 ratio together with dry/windy conditions can be consistent with coarse dust. This cannot distinguish road dust from construction dust without location and permit evidence.",
        "officer_check": "Check active construction permits, road-work sites, uncovered material and sweeping/water-suppression compliance near the station catchment.",
        "confirm_with": ["active construction/road-work permit register", "geotagged site inspection", "road dust-control compliance record"],
        "confirmed": False,
    }

    def compass(deg):
        if deg is None:
            return None
        return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg % 360 + 22.5) // 45) % 8]

    if wind_speed is None or wind_direction is None:
        wind_context = {"status": "incomplete", "speed_mps": wind_speed, "direction_degrees": wind_direction,
                        "direction_compass": compass(wind_direction), "interpretation": "Wind impact cannot be assessed because wind speed or direction is missing."}
    else:
        label = "calm / limited transport" if wind_speed < 1 else ("light" if wind_speed < 2 else ("moderate" if wind_speed < 5 else "strong"))
        wind_context = {"status": label, "speed_mps": round(wind_speed, 2), "direction_degrees": round(wind_direction, 1),
                        "direction_compass": compass(wind_direction),
                        "interpretation": f"Wind is {label} from {compass(wind_direction)} ({wind_direction:.0f}°). It can move or dilute pollution; this station alone cannot tell which factory/road/area the air came from."}

    missing_external = ["satellite fire detections", "verified citizen complaints", "nearby upwind/downwind station readings", "traffic counts/speeds", "factory stack/industrial inventory"]
    candidates = [industry, traffic, dust]
    candidates.sort(key=lambda item: item.get("score") if item.get("score") is not None else -1, reverse=True)
    not_assessable = [
        {"name": "Open waste burning", "status": "Not assessable from this CSV alone",
         "needed": ["NASA FIRMS / satellite fire detections", "time-matched verified complaint", "on-site inspection"]},
        {"name": "Regional pollution inflow", "status": "Not assessable from one station alone",
         "needed": ["upwind and downwind station observations", "wind trajectory / transport analysis"]},
        {"name": "Specific factory / facility identity", "status": "Not assessable from pollutant fingerprint alone",
         "needed": ["official industrial-unit/stack register", "wind trajectory", "facility inspection or stack-monitoring evidence"]},
    ]
    return {
        "method": "transparent rule-based screening against this CSV's recent 7-day station median; not a trained source-apportionment model",
        "score_meaning": "Screening evidence strength only. Scores are not pollutant source percentages, causal probabilities, or confirmed findings.",
        "candidates": candidates,
        "not_assessable_sources": not_assessable,
        "wind_context": wind_context,
        "not_assessable_without": missing_external,
        "explicit_limits": [
            "Factory-specific attribution is not possible from a single CPCB station CSV alone.",
            "Wind direction describes transport direction at the station; it does not identify an emitter.",
            "Industrial, traffic and other combustion signatures overlap. An officer must verify with independent records and field evidence."
        ],
    }


def _officer_workflow(forecasts: list[dict], screening: dict, freshness: str) -> list[dict]:
    workflow = [{
        "step": 1, "title": "Validate the input data", "priority": "High" if freshness in ("stale", "future_timestamp_check") else "Normal",
        "owner": "Data desk", "why": "Check timestamp, station ID, missing fields and whether this file represents a current observation or a historical replay.",
        "action": "Confirm station site_115, latest observation time, column coverage and source-file provenance.",
    }]
    vals = [x["pm25_forecast_ugm3"] for x in forecasts]
    current = forecasts[0]["current_pm25_ugm3"] if forecasts else None
    peak = max(vals) if vals else None
    if current is not None and peak is not None:
        workflow.append({
            "step": 2, "title": "Review the 24–72 hour PM2.5 outlook", "priority": "High" if peak >= current * 1.25 else "Normal",
            "owner": "Zonal officer", "why": f"Current PM2.5 is {current:.1f} µg/m³; highest modelled horizon is {peak:.1f} µg/m³.",
            "action": "Compare the forecast against the applicable official alert protocol and issue public-health advice only after checking the latest verified reading.",
        })
    candidates = screening.get("candidates", [])
    ranked = sorted([c for c in candidates if c.get("score") is not None], key=lambda c: c.get("score", 0), reverse=True)
    if ranked:
        top = ranked[0]
        workflow.append({
            "step": 3, "title": f"Verify suspected signal: {top['name']}",
            "priority": "High" if top.get("status") == "signals_elevated" else "Normal",
            "owner": "Field inspector + relevant department",
            "why": top.get("interpretation", "Screening indicators need verification."),
            "action": top.get("officer_check", "Inspect and cross-check independent data."),
        })
    workflow.extend([
        {"step": len(workflow)+1, "title": "Cross-check independent evidence", "priority": "High", "owner": "Control-room analyst",
         "why": "Station pollutants and wind context cannot prove a specific emitter.",
         "action": "Obtain upwind/downwind station data, relevant traffic/permit/industrial register records and satellite fire detections where applicable."},
        {"step": len(workflow)+2, "title": "Field verification and supervisor sign-off", "priority": "High", "owner": "Field inspector / supervisor",
         "why": "No suspected source is confirmed by this model output.",
         "action": "Record location, time, geotagged photos, inspection findings and supervisor decision before naming a source or initiating enforcement."},
        {"step": len(workflow)+3, "title": "Measure outcome after action", "priority": "Normal", "owner": "Monitoring desk",
         "why": "An action should be evaluated against observations after it is completed.",
         "action": "Compare the next 6–24 hours of station readings with pre-action conditions and document whether PM2.5/PM10 decreased."},
    ])
    return workflow

def forecast_csv(csv_bytes: bytes) -> dict:
    """Generate three station-specific forecasts from an uploaded CPCB-format CSV."""
    hourly, latest_raw_timestamp, missing_columns = _read_station_csv(csv_bytes)
    results = []
    common_warnings = []
    if missing_columns:
        common_warnings.append("CSV did not contain these training input columns; model missing-value handling was used: " + ", ".join(missing_columns))

    last_pm_idx = hourly[PM].last_valid_index()
    pm_age_hours = (hourly.index[-1] - last_pm_idx).total_seconds() / 3600 if last_pm_idx is not None else None
    if pm_age_hours is not None and pm_age_hours > 0:
        common_warnings.append(f"Latest PM2.5 measurement is {pm_age_hours:.0f} hour(s) older than the latest CSV hour; the training-compatible 3-hour forward fill was applied where possible.")

    current_local = pd.Timestamp.now(tz=ZoneInfo("Asia/Kolkata")).tz_localize(None)
    data_age_minutes = max(0.0, (current_local - latest_raw_timestamp).total_seconds() / 60)
    if latest_raw_timestamp > current_local + pd.Timedelta(hours=1):
        freshness = "future_timestamp_check"
        common_warnings.append("CSV timestamp is more than one hour in the future relative to server local time. Check the station timestamp/timezone.")
    elif data_age_minutes <= 120:
        freshness = "fresh"
    elif data_age_minutes <= 360:
        freshness = "delayed"
        common_warnings.append("Input data is delayed by more than 2 hours.")
    else:
        freshness = "stale"
        common_warnings.append("Input data is older than 6 hours. Treat this as a historical/replay forecast, not a current live forecast.")

    for horizon in HORIZONS:
        bundle = _load_bundle(horizon)
        if int(bundle.get("horizon_hours", horizon)) != horizon:
            raise ValueError(f"The {horizon}h model bundle has inconsistent horizon metadata.")
        feature_names = list(bundle["features"])
        X, current_pm, target_time, feature_warnings = _feature_row(hourly, horizon, feature_names)
        model_output = float(bundle["model"].predict(X)[0])
        if bundle.get("use_log_target"):
            model_output = float(np.expm1(model_output))
        model_output = max(0.0, model_output)

        choice = str(bundle.get("choice", "model"))
        weight = float(bundle.get("blend_weight", 1.0))
        if choice == "persistence":
            prediction = current_pm
        elif choice == "blend":
            prediction = weight * model_output + (1.0 - weight) * current_pm
        else:
            prediction = model_output

        results.append({
            "horizon_hours": horizon,
            "target_time_local": target_time.isoformat(sep=" "),
            "pm25_forecast_ugm3": round(float(max(prediction, 0.0)), 2),
            "current_pm25_ugm3": round(current_pm, 2),
            "model_only_pm25_ugm3": round(model_output, 2),
            "strategy": choice,
            "model_name": bundle.get("model_name"),
            "blend_weight": weight,
            "sklearn_version": bundle.get("sklearn_version"),
            "validation_warnings": feature_warnings,
        })

    screening = _source_screening(hourly)
    workflow = _officer_workflow(results, screening, freshness)
    # Send a compact, chart-ready recent history and latest observed indicators.
    hist = hourly.tail(72)
    history = [{"time_local": idx.isoformat(sep=" "), "pm25": (None if pd.isna(row[PM]) else round(float(row[PM]), 2))}
               for idx, row in hist.iterrows()]
    f_now = hourly.copy().ffill(limit=3)
    pollutant_snapshot = []
    for column in POLL:
        value = _last_value(f_now, column)
        base = _recent_baseline(f_now, column)
        pollutant_snapshot.append({"name": column, "value": round(value, 3) if value is not None else None,
                                   "recent_7d_median": round(base, 3) if base is not None else None,
                                   "unit": "mg/m³" if column == "CO (mg/m3)" else ("ppb" if column == "NOx (ppb)" else "µg/m³")})
    weather_snapshot = {"relative_humidity_pct": _last_value(f_now, "RH (%)"),
                        "wind_speed_mps": _last_value(f_now, "WS (m/s)"),
                        "wind_direction_degrees": _last_value(f_now, "WD (deg)"),
                        "solar_radiation_wm2": _last_value(f_now, "SR (W/mt2)")}
    return {
        "station_id": STATION_ID,
        "station_name": STATION_NAME,
        "model_version": "V2.1",
        "source": "User-uploaded CPCB-format station CSV",
        "data_mode": "CSV_UPLOAD",
        "data_class": "uploaded_observation_plus_model_prediction",
        "as_of_hour_local": hourly.index[-1].isoformat(sep=" "),
        "latest_csv_timestamp_local": latest_raw_timestamp.isoformat(sep=" "),
        "latest_pm25_observation_hour_local": last_pm_idx.isoformat(sep=" ") if last_pm_idx is not None else None,
        "data_age_minutes": round(data_age_minutes, 1),
        "pm25_age_hours": round(float(pm_age_hours), 2) if pm_age_hours is not None else None,
        "freshness": freshness,
        "hourly_slots": int(len(hourly)),
        "pm25_hourly_observations": int(hourly[PM].notna().sum()),
        "missing_training_columns": missing_columns,
        "warnings": common_warnings,
        "forecasts": results,
        "hourly_history_72h": history,
        "pollutant_snapshot": pollutant_snapshot,
        "weather_snapshot": weather_snapshot,
        "source_screening": screening,
        "officer_workflow": workflow,
        "important_note": "The selected model was trained and tested on NSIT Dwarka CPCB data from 2024–2025. Freshness depends on the uploaded CSV. No automatic CPCB API polling is configured. Source screening is heuristic evidence only, not source apportionment or confirmation.",
    }
