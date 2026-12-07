"""Evidence-aware resident complaint triage.

Text rules are transparent triage heuristics, not a trained source classifier.
Optional local SigLIP provides zero-shot visual similarity scores; scores are not
calibrated probabilities and never confirm an emissions source. Human labels are
stored separately for future supervised fine-tuning.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core import DATA_DIR, UPLOAD_DIR, ApiError, ex, q, q1

DB_PATH = Path(os.getenv("VAYU_DB_PATH", DATA_DIR / "vayu.db"))
VISION_ENABLED = os.getenv("VAYU_ENABLE_LOCAL_VISION", "false").lower() in {"1", "true", "yes", "on"}
VISION_MODEL = os.getenv("VAYU_VISION_MODEL", "google/siglip-base-patch16-224")
_CLIP = None
_CLIP_ERROR: str | None = None
_CLIP_LOCK = threading.Lock()

VALID_SOURCES = {
    "open_burning", "construction_dust", "road_dust", "traffic_exhaust",
    "industrial_emissions", "regional_inflow", "other", "unknown",
}
TEXT_TERMS = {
    "open_burning": ["burning", "open fire", "kachra jal", "kachra jal raha", "waste burning", "garbage fire", "dhua", "dhuan", "smoke", "aag", "jal raha", "jal rahi", "parali", "stubble"],
    "construction_dust": ["construction", "building site", "cement", "malba", "debris", "construction dust", "demolition", "निर्माण", "मलबा"],
    "road_dust": ["road dust", "roadwork", "road work", "dusty road", "sadak ki dhool", "dhool", "mitti ud", "sweeping", "road digging"],
    "traffic_exhaust": ["traffic", "vehicle", "bus", "truck", "diesel", "idling", "jam", "exhaust", "tailpipe", "gaadi", "gadi", "वाहन", "ट्रैफिक"],
    "industrial_emissions": ["factory", "industrial", "chimney", "stack", "boiler", "plant emission", "chemical smell", "factory smoke", "कारखाना", "फैक्टरी"],
    "regional_inflow": ["smoke coming from outside", "coming from neighbouring", "regional haze", "stubble smoke", "parali ka dhua", "hawa ke sath", "wind brings"],
}
IMAGE_LABELS = [
    "A ground-level photo showing an open waste fire with visible flames and smoke.",
    "A photo of dust from an active construction or demolition site, exposed soil, cement or debris.",
    "A photo of a dusty road, road excavation, or dust being raised by vehicles.",
    "A photo showing dark exhaust smoke visibly emitted from a vehicle tailpipe.",
    "A photo showing smoke coming from an industrial chimney, stack or factory outlet.",
    "A photo of general atmospheric haze or smog where the specific source is not visible.",
    "A photo unrelated to air pollution or with insufficient visual evidence.",
]
IMAGE_LABEL_CATEGORIES = {
    IMAGE_LABELS[0]: "open_burning",
    IMAGE_LABELS[1]: "construction_dust",
    IMAGE_LABELS[2]: "road_dust",
    IMAGE_LABELS[3]: "traffic_exhaust",
    IMAGE_LABELS[4]: "industrial_emissions",
    IMAGE_LABELS[5]: "regional_inflow",
    IMAGE_LABELS[6]: "other",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize() -> None:
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS report_ai_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_code TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            engine_version TEXT NOT NULL,
            result_json TEXT NOT NULL,
            UNIQUE(report_code)
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS report_source_labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_code TEXT NOT NULL,
            verified_source TEXT NOT NULL,
            notes TEXT,
            actor TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            photo_sha256 TEXT
        )""")
        conn.commit()


def _token_text(text: str) -> dict:
    s = (text or "").lower()
    scores = []
    for source, terms in TEXT_TERMS.items():
        hits = [term for term in terms if term in s]
        if hits:
            scores.append({"source": source, "matched_terms": hits, "rule_score": min(0.9, 0.35 + 0.15 * len(hits))})
    scores.sort(key=lambda x: x["rule_score"], reverse=True)
    return {"engine": "transparent_keyword_triage_v1", "status": "suggestions" if scores else "no_clear_text_signal",
            "candidates": scores[:3], "note": "Text-rule suggestions only; not a trained classifier or confirmed source."}


_CLIP_ERROR_AT = 0.0
_CLIP_RETRY_SECONDS = 600.0


def _vision_error_text(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if "Protobuf" in text and "Gencode" in text:
        text += (" FIX: the installed protobuf runtime is older than the one sentencepiece was built with. "
                 "Run install-vision.bat (it installs protobuf>=7.36.1) or: .venv\\Scripts\\python.exe -m pip install -U \"protobuf>=7.36.1,<8\", then restart start.bat.")
    return text


def _load_vision_model():
    global _CLIP, _CLIP_ERROR, _CLIP_ERROR_AT
    if not VISION_ENABLED:
        return None, "Disabled. Set VAYU_ENABLE_LOCAL_VISION=true and install backend/requirements-vision.txt."
    with _CLIP_LOCK:
        if _CLIP is not None:
            return _CLIP, None
        if _CLIP_ERROR and time.time() - _CLIP_ERROR_AT < _CLIP_RETRY_SECONDS:
            return None, _CLIP_ERROR
        try:
            import torch
            from transformers import pipeline
            use_cuda = bool(torch.cuda.is_available())
            device = 0 if use_cuda else -1
            _CLIP = pipeline("zero-shot-image-classification", model=VISION_MODEL, device=device)
            _CLIP_ERROR = None
            return _CLIP, None
        except Exception as exc:
            _CLIP_ERROR = _vision_error_text(exc)
            _CLIP_ERROR_AT = time.time()
            return None, _CLIP_ERROR


def _image_similarity(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {"status": "no_image", "candidates": [], "note": "No resident photo was attached."}
    model, err = _load_vision_model()
    if model is None:
        return {"status": "not_configured", "candidates": [], "note": err,
                "important": "Image AI is optional and is not active until its local model dependencies and setting are enabled."}
    try:
        from PIL import Image
        with Image.open(path) as im:
            image = im.convert("RGB")
            result = model(image, candidate_labels=IMAGE_LABELS)
        candidates = []
        for item in result[:5]:
            prompt = str(item.get("label") or "")
            candidates.append({
                "label": prompt,
                "category": IMAGE_LABEL_CATEGORIES.get(prompt, "other"),
                "similarity_score": round(float(item.get("score") or 0), 4),
                "score_type": "zero_shot_similarity_not_probability",
            })
        best = candidates[0] if candidates else None
        return {
            "status": "ok", "model": VISION_MODEL,
            "device": "cuda" if _CLIP is not None and getattr(_CLIP, "device", None) is not None and str(getattr(_CLIP, "device", "")).startswith("cuda") else "auto",
            "candidates": candidates,
            "top_suggestion": ({
                "category": best["category"], "label": best["label"],
                "similarity_score": best["similarity_score"],
                "status": "unverified_suggestion",
            } if best else None),
            "note": "SigLIP zero-shot visual similarity only. Scores are not calibrated probabilities and cannot confirm an emission source. Officer verification is required.",
        }
    except Exception as exc:
        return {"status": "error", "candidates": [], "note": f"{type(exc).__name__}: {exc}"}


def _distance_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = math.radians(b_lat - a_lat), math.radians(b_lon - a_lon)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(x))


def _environment_context(lat: float, lon: float, complaint_text: str = "", image_candidates: list[dict] | None = None) -> dict:
    """Gather connected feeds once and run one combined location assessment.

    Optional provider failures are isolated: an unavailable satellite or transport feed
    is reported as unknown rather than preventing the other feeds from being assessed.
    """
    context: dict[str, Any] = {
        "nearest_monitor": None, "nearest_cpcb_station": None, "cpcb_aqi": None,
        "wind": None, "nearby_firms_hotspots": [], "sentinel5p": None,
        "multi_source_assessment": None, "feed_errors": {},
    }
    regional_data: dict[str, Any] = {}
    wind_data: dict[str, Any] = {}
    sentinel_data: dict[str, Any] = {}

    try:
        from . import regional
        regional_data = regional.get_airshed_overview(force_refresh=False)
        cpcb_payload = regional_data.get("cpcb_aqi") or {}
        cpcb_stations = cpcb_payload.get("stations") or []
        cpcb_candidates = []
        for station in cpcb_stations:
            if station.get("latitude") is None or station.get("longitude") is None:
                continue
            d_cpcb = _distance_km(lat, lon, float(station["latitude"]), float(station["longitude"]))
            if d_cpcb <= 25 and station.get("aqi") is not None and station.get("is_fresh"):
                cpcb_candidates.append((d_cpcb, station))
        if cpcb_candidates:
            cpcb_distance, cpcb_station = min(cpcb_candidates, key=lambda item: item[0])
            context["nearest_cpcb_station"] = {
                "name": cpcb_station.get("name"), "agency": cpcb_station.get("agency"),
                "distance_km": round(cpcb_distance, 2), "aqi": cpcb_station.get("aqi"),
                "category": cpcb_station.get("aqi_category"),
                "observed_at_utc": cpcb_station.get("observed_at_utc"),
                "age_hours": cpcb_station.get("age_hours"), "is_fresh": True,
                "scale": "CPCB National AQI", "data_class": "official_cpcb_station_aqi",
            }
        context["cpcb_aqi"] = {
            "status": cpcb_payload.get("status", "unavailable"),
            "fresh_station_count": cpcb_payload.get("fresh_station_count", 0),
            "message": cpcb_payload.get("message"),
            "source_url": cpcb_payload.get("source_url"),
        }
        stations = (regional_data.get("ground_stations") or {}).get("stations", [])
        candidates = []
        for station in stations:
            if station.get("data_class") != "ground_station_observation" or station.get("latitude") is None or station.get("longitude") is None:
                continue
            d = _distance_km(lat, lon, float(station["latitude"]), float(station["longitude"]))
            age = station.get("pm2_5_age_hours")
            if d <= 25 and age is not None and 0 <= age <= 6:
                candidates.append((d, station))
        if candidates:
            d, station = min(candidates, key=lambda x: x[0])
            context["nearest_monitor"] = {"name": station.get("name"), "provider": station.get("provider"),
                "distance_km": round(d, 2), "pm25_ugm3": station.get("pm2_5_ugm3"),
                "pm25_age_hours": station.get("pm2_5_age_hours"), "data_class": "ground_station_observation"}
        hotspots = (regional_data.get("satellite_fire_detections") or {}).get("hotspots", [])
        nearby = []
        for hit in hotspots:
            if hit.get("latitude") is None or hit.get("longitude") is None:
                continue
            d = _distance_km(lat, lon, float(hit["latitude"]), float(hit["longitude"]))
            if d <= 20:
                nearby.append({"latitude": hit["latitude"], "longitude": hit["longitude"],
                    "distance_km": round(d, 2), "acq_date": hit.get("acq_date"),
                    "acq_time": hit.get("acq_time"), "confidence": hit.get("confidence"),
                    "frp": hit.get("frp"), "data_class": "satellite_thermal_anomaly"})
        context["nearby_firms_hotspots"] = nearby[:30]
    except Exception as exc:
        context["feed_errors"]["regional_ground_cams_firms"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        context["feed_errors"]["ground_station_context_error"] = type(exc).__name__

    try:
        from . import wind
        wind_data = wind.fetch()
        sites = wind_data.get("sites", [])
        candidates = []
        for site in sites:
            try:
                d = _distance_km(lat, lon, float(site["lat"]), float(site["lon"]))
                candidates.append((d, site))
            except (KeyError, TypeError, ValueError):
                continue
        if candidates:
            d, nearest = min(candidates, key=lambda x: x[0])
            if d <= 35:
                context["wind"] = {"reference_point": nearest.get("name"), "distance_km": round(d, 2),
                    "wind_10m": nearest.get("wind_10m"), "wind_80m": nearest.get("wind_80m"),
                    "current_weather": nearest.get("current_weather"), "data_class": "weather_model_forecast"}
    except Exception as exc:
        context["feed_errors"]["wind"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    try:
        from . import sentinel5p
        sentinel_data = sentinel5p.fetch_samples(days=14, force=False)
        context["sentinel5p"] = {"status": sentinel_data.get("status"),
            "message": sentinel_data.get("message"), "sample_count": sentinel_data.get("sample_count", 0),
            "latest_image_time_utc": sentinel_data.get("latest_image_time_utc"),
            "data_class": "atmospheric_column_or_aerosol_index"}
    except Exception as exc:
        context["feed_errors"]["sentinel5p"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        sentinel_data = {"status": "error", "samples": [], "message": "Sentinel-5P request failed."}

    try:
        from . import live_evidence
        context["multi_source_assessment"] = live_evidence.assess(
            lat, lon, regional_data, wind_data, sentinel_data,
            complaint_text=complaint_text, image_candidates=image_candidates or [],
        )
        context["multi_source_assessment"]["feed_errors"] = dict(context["feed_errors"])
    except Exception as exc:
        context["feed_errors"]["multi_source_assessment"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    return context


def _candidate_factor_key(source: str) -> str | None:
    """Map a resident's plain-language clue to the environmental factor card."""
    return {
        "open_burning": "open_burning",
        "construction_dust": "road_construction_dust",
        "road_dust": "road_construction_dust",
        "traffic_exhaust": "traffic",
        "industrial_emissions": "industrial_combustion",
        "regional_inflow": "regional_inflow",
    }.get(source)


def _build_suspected_sources(text_result: dict, image_result: dict, assessment: dict | None) -> list[dict]:
    """Summarise resident clues alongside only independently supporting evidence.

    Generic context such as wind availability or a nearby bus is never counted as
    environmental support for every complaint candidate. Text/photo are reported
    clues only; the factor assessment supplies the independent evidence status.
    """
    text_candidates = text_result.get("candidates") or []
    image_candidates = image_result.get("candidates") or []
    grouped: dict[str, dict[str, list[str]]] = {}

    def add(source: str, kind: str, description: str) -> None:
        factor_key = _candidate_factor_key(source)
        if not factor_key:
            return
        bucket = grouped.setdefault(factor_key, {"text": [], "photo": []})
        bucket[kind].append(description)

    for item in text_candidates:
        source = str(item.get("source") or "")
        matched = item.get("matched_terms") or []
        add(source, "text", f"Resident text mentioned: {', '.join(map(str, matched[:5])) or source}.")

    label_to_source = (
        ("open waste fire", "open_burning"), ("open fire", "open_burning"),
        ("construction", "construction_dust"), ("demolition", "construction_dust"),
        ("dusty road", "road_dust"), ("road excavation", "road_dust"),
        ("road traffic", "traffic_exhaust"), ("vehicle exhaust", "traffic_exhaust"),
        ("industrial chimney", "industrial_emissions"), ("factory outlet", "industrial_emissions"),
    )
    for candidate in image_candidates[:5]:
        label = str(candidate.get("label") or "")
        lowered = label.lower()
        source = next((src for token, src in label_to_source if token in lowered), None)
        if source:
            score = candidate.get("similarity_score")
            try:
                score_text = f" (similarity {float(score):.3f}; not a probability)" if score is not None else ""
            except (TypeError, ValueError):
                score_text = ""
            add(source, "photo", f"Photo model candidate: {label}{score_text}.")

    factor_rows = (assessment or {}).get("factors") or []
    factor_map = {str(item.get("key")): item for item in factor_rows}
    results: list[dict] = []
    for factor_key, clues in grouped.items():
        factor = factor_map.get(factor_key) or {}
        signals = factor.get("signals") or []
        supporting = [x for x in signals if x.get("supports") and not x.get("reported_only")]
        context_signals = [x for x in signals if x.get("available") and not x.get("supports") and not x.get("reported_only")]
        environmental_evidence = [
            {"source": str(x.get("source") or "Environmental feed"),
             "label": str(x.get("label") or "Supporting signal"),
             "detail": str(x.get("detail") or "")}
            for x in supporting
        ]
        context_evidence = [
            {"source": str(x.get("source") or "Context feed"),
             "label": str(x.get("label") or "Context"),
             "detail": str(x.get("detail") or "")}
            for x in context_signals
        ]
        independent_count = int(factor.get("independent_evidence_sources") or 0)
        if independent_count >= 2:
            assessment_label = "Multiple independent feeds support further checking"
        elif independent_count == 1:
            assessment_label = "One environmental feed supports further checking"
        elif clues["text"] or clues["photo"]:
            assessment_label = "Resident clue only — not independently confirmed"
        else:
            assessment_label = "No independent support currently available"
        results.append({
            "source": factor.get("plain_title") or factor_key,
            "factor_key": factor_key,
            "assessment": assessment_label,
            "factor_status": factor.get("status", "insufficient_data"),
            "independent_evidence_sources": independent_count,
            "environmental_support_count": len(environmental_evidence),
            "reported_clue_count": len(clues["text"]) + len(clues["photo"]),
            "reported_clues": clues,
            "evidence": environmental_evidence,
            "context_only": context_evidence,
            "verification_needed": list(factor.get("missing_evidence") or []),
            "officer_check": factor.get("officer_check"),
            "confirmed": False,
        })
    results.sort(key=lambda x: (x["independent_evidence_sources"], x["reported_clue_count"]), reverse=True)
    return results


def analyze_report(report_code: str) -> dict:
    initialize()
    from . import reporting
    report = reporting.get(report_code)
    photo_path = (UPLOAD_DIR / Path(report["photo"]).name) if report.get("photo") else None
    text_result = _token_text(report.get("description", ""))
    image_result = _image_similarity(photo_path)
    context = _environment_context(float(report["lat"]), float(report["lon"]), report.get("description", ""), image_result.get("candidates", []))
    multi_source = context.get("multi_source_assessment")
    candidates = _build_suspected_sources(text_result, image_result, multi_source)
    result = {
        "report_code": report_code,
        "generated_at_utc": _utc_now(),
        "engine": "VayuCommand Complaint Evidence Triage V2",
        "text_triage": text_result,
        "image_analysis": image_result,
        "visual_prediction": image_result.get("top_suggestion"),
        "context": context,
        "multi_source_assessment": multi_source,
        "suspected_sources": candidates,
        "decision": "human_review_required",
        "limits": [
            "The text component is transparent Hindi/Hinglish/English keyword triage, not a trained NLP model.",
            "Optional SigLIP output is visual similarity, not calibrated confidence or source confirmation.",
            "Resident text/photo are reported clues only; only environmental signals marked as supporting count as corroboration.",
            "Wind, a nearby monitor or a high pollutant value by itself does not confirm a traffic, factory or construction source.",
            "Satellite S5P atmospheric rasters are not analysed as ordinary resident photos; they require geospatial raster/time-series processing.",
            "No source is confirmed by this automated assessment. An officer must verify the site and record a human label.",
        ],
    }
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        conn.execute("INSERT INTO report_ai_assessments(report_code,created_at_utc,engine_version,result_json) VALUES(?,?,?,?) "
                     "ON CONFLICT(report_code) DO UPDATE SET created_at_utc=excluded.created_at_utc,engine_version=excluded.engine_version,result_json=excluded.result_json",
                     (report_code, _utc_now(), "complaint-triage-v3-cpcb-visual-priority", json.dumps(result)))
        conn.commit()
    return result


def get_analysis(report_code: str) -> dict | None:
    initialize()
    row = q1("SELECT result_json FROM report_ai_assessments WHERE report_code=?", (report_code,))
    return json.loads(row["result_json"]) if row else None


def label_source(report_code: str, source: str, notes: str, actor: str) -> dict:
    if source not in VALID_SOURCES:
        raise ApiError(422, f"verified_source must be one of {sorted(VALID_SOURCES)}")
    from . import reporting
    report = reporting.get(report_code)
    digest = None
    if report.get("photo"):
        p = UPLOAD_DIR / Path(report["photo"]).name
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
    initialize()
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        cur = conn.execute("INSERT INTO report_source_labels(report_code,verified_source,notes,actor,created_at_utc,photo_sha256) VALUES(?,?,?,?,?,?)",
                            (report_code, source, (notes or "")[:1000], actor, _utc_now(), digest))
        conn.commit()
        return {"label_id": cur.lastrowid, "report_code": report_code, "verified_source": source,
                "actor": actor, "created_at_utc": _utc_now(), "photo_sha256": digest,
                "message": "Human-verified label saved for future supervised training; it does not retroactively alter model predictions."}


def dataset_summary() -> dict:
    initialize()
    rows = q("SELECT verified_source, COUNT(*) AS n FROM report_source_labels GROUP BY verified_source ORDER BY n DESC")
    total = sum(int(x["n"]) for x in rows)
    return {"verified_labels": total, "class_counts": rows,
            "model_training_status": "not_ready_without_labelled_image_and_text_examples",
            "recommended_next_step": "Collect and review human-labelled examples per class before fine-tuning; do not train from keyword suggestions."}
