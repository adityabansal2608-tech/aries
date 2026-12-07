from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load project-root .env before importing modules that read API keys at import/request time.
# Existing process environment variables take precedence over the local .env file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

from fastapi import Depends, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import attribution as A
from . import dwarka_model as DWARKA_MODEL
from . import connectors as C
from . import forecast as F
from . import impact as I
from . import notify as NOTIFY
from . import ops as OPS
from . import reporting as REPORTING
from . import regional as REGIONAL
from . import openaq_live as OPENAQ_LIVE
from . import aai as AAI
from . import wind as WIND
from . import sentinel5p as SENTINEL5P
from . import complaint_intelligence as COMPLAINT_AI
from . import supabase_sync as SUPABASE_SYNC
from . import backup as BACKUP
from . import live_evidence as LIVE_EVIDENCE
from . import pilot_scope as PILOT
from . import sensors as SENSORS
from . import sim
from . import world as W
from .core import (DEFAULT_PASSWORD, INGEST_API_KEY, ApiError, authenticate, create_user, decode_token, get_user_by_username,
                    init_db, issue_token, public_user, q, q1, ex, now_iso, _lock, require_role)

app = FastAPI(title="VayuCommand NCR API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    """Lightweight process health endpoint for local startup checks."""
    return {"status": "ok", "service": "vayucommand-ncr"}


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content={"error": exc.message, "code": exc.code})


def current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise ApiError(401, "Missing bearer token", "no_auth")
    payload = decode_token(authorization.removeprefix("Bearer ").strip())
    u = get_user_by_username(payload["sub"])
    if not u or not u["active"]:
        raise ApiError(401, "User not found or inactive", "no_auth")
    return u


def optional_user(authorization: Optional[str] = Header(None)) -> Optional[dict]:
    if not authorization:
        return None
    try:
        return current_user(authorization)
    except ApiError:
        return None


# Who may use what (enforced here, not only hidden in the UI)
STAFF = ("admin", "officer", "inspector")   # anyone who works in the control room or field
MGMT = ("admin", "officer")                 # decision makers
# citizen: own air forecast + own complaints only

# ------------------------------------------------------------------ startup / seed
DEMO_USERS = [
    ("admin", "System Administrator", "admin"),
    ("officer_priya", "Priya Sharma (Zonal Officer)", "officer"),
    ("inspector_ravi", "Ravi Kumar (Field Inspector)", "inspector"),
    ("inspector_sana", "Sana Khan (Field Inspector)", "inspector"),
    ("citizen_amit", "Amit Verma (Resident)", "citizen"),
]


SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("VAYU_SERVERLESS"))
LOW_MEMORY = os.getenv("VAYU_LOW_MEMORY", "").strip().lower() in {"1", "true", "yes", "on"}


@app.on_event("startup")
def on_startup():
    # Free-host persistence: restore the SQLite DB from Supabase BEFORE the schema/seed step.
    restore_state = BACKUP.restore()
    print("Backup restore:", restore_state.get("restore"), restore_state.get("last_error") or "")
    init_db()
    for username, full_name, role in DEMO_USERS:
        if not get_user_by_username(username):
            create_user(username, full_name, role, password=DEFAULT_PASSWORD)
    if SERVERLESS:
        # Serverless functions are frozen between requests, so daemon scheduler threads are not reliable there.
        # Live OpenAQ readings are refreshed on demand (see openaq_live.get_station_data) and the demo forecast
        # model is trained lazily on first use. Use the Dockerfile / start.bat for always-on schedulers.
        print("Serverless mode: background schedulers disabled; on-demand refresh active.")
        if not os.getenv("VAYU_JWT_SECRET"):
            print("WARNING: VAYU_JWT_SECRET is not set; logins will break across serverless instances. Set it in Vercel.")
        return
    BACKUP.start()
    if LOW_MEMORY:
        print("Low-memory mode: demo forecast model trains lazily on first use.")
    try:
        if not LOW_MEMORY:
            F.train_all(force=False)
    except Exception as e:
        print("WARNING: forecast model training failed at startup:", e)
    try:
        refresh_state = OPENAQ_LIVE.start_auto_refresh_scheduler()
        print("OpenAQ scheduler:", refresh_state.get("message", refresh_state.get("status")))
        aai_state = AAI.start_auto_learning_scheduler()
        print("AAI adaptive scheduler:", aai_state.get("message", aai_state.get("status")))
        wind_state = WIND.start_history_scheduler()
        print("Wind forecast-vintage scheduler:", wind_state.get("message", wind_state.get("status")))
        COMPLAINT_AI.initialize()
    except Exception as e:
        print("WARNING: Optional live-data scheduler could not start:", e)
    try:
        SUPABASE_SYNC.initialize()
        sync_state = SUPABASE_SYNC.start_scheduler()
        print("Supabase sync:", sync_state.get("message", sync_state.get("status")))
    except Exception as e:
        print("WARNING: Supabase sync scheduler could not start:", type(e).__name__, str(e)[:180])


@app.on_event("shutdown")
def on_shutdown():
    BACKUP.stop_and_flush()


# ------------------------------------------------------------------ auth
class LoginBody(BaseModel):
    username: str
    password: str


@app.post("/api/auth/login")
def login(body: LoginBody):
    u = authenticate(body.username, body.password)
    return dict(token=issue_token(u), user=public_user(u))


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return public_user(user)


@app.get("/api/auth/demo-accounts")
def demo_accounts():
    return [dict(username=u, full_name=n, role=r, password="vayu@demo") for u, n, r in DEMO_USERS]


# ------------------------------------------------------------------ meta / world
@app.get("/api/meta")
def meta():
    return dict(mode=W.get_mode(), clock_h=W.get_clock(), thresholds=W.thresholds(), zones=list(sim.ZONE_META.values()),
                spike_zone=sim.SPIKE_ZONE, pilot_name="MCD Shahdara South Zone, East Delhi (illustrative pilot area)",
                feeds_down=W.feeds_down(), sim_effect_scale=W.sim_effect_scale(), now_iso=sim.clock_to_iso(W.get_clock()))


class ClockBody(BaseModel):
    set_hours: Optional[float] = None
    advance_hours: Optional[float] = None


@app.post("/api/world/clock")
def set_clock(body: ClockBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    if body.set_hours is not None:
        return dict(clock_h=W.set_clock(body.set_hours))
    return dict(clock_h=W.advance_clock(body.advance_hours or 1.0))


@app.post("/api/world/reset")
def reset_world(user=Depends(current_user)):
    require_role(user, "admin")
    W.reset_world()
    W.set_clock(0)
    q("DELETE FROM plans"); q("DELETE FROM tasks"); q("DELETE FROM reports"); q("DELETE FROM report_events")
    q("DELETE FROM notifications"); q("DELETE FROM kv WHERE k='frozen_forecast_t0'")
    from .core import ex
    ex("DELETE FROM plans"); ex("DELETE FROM tasks"); ex("DELETE FROM reports"); ex("DELETE FROM report_events")
    ex("DELETE FROM notifications"); ex("DELETE FROM kv WHERE k='frozen_forecast_t0'")
    F.train_all.cache_clear() if hasattr(F.train_all, "cache_clear") else None
    F._bundle.cache_clear()
    return dict(status="reset")


class ModeBody(BaseModel):
    mode: str


@app.post("/api/world/mode")
def set_mode(body: ModeBody, user=Depends(current_user)):
    require_role(user, "admin")
    return dict(mode=W.set_mode(body.mode))


class ThresholdsBody(BaseModel):
    moderate: Optional[float] = None
    elevated: Optional[float] = None
    high: Optional[float] = None
    severe: Optional[float] = None
    warn_prob: Optional[float] = None


@app.post("/api/world/thresholds")
def set_thresholds(body: ThresholdsBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return W.set_thresholds({k: v for k, v in body.dict().items() if v is not None})


class FeedsBody(BaseModel):
    feeds_down: list[str]


@app.post("/api/world/feeds")
def set_feeds(body: FeedsBody, user=Depends(current_user)):
    require_role(user, "admin")
    return dict(feeds_down=W.set_feeds_down(body.feeds_down))


class EffectScaleBody(BaseModel):
    scale: float


@app.post("/api/world/effect-scale")
def set_effect_scale(body: EffectScaleBody, user=Depends(current_user)):
    require_role(user, "admin")
    return dict(sim_effect_scale=W.set_sim_effect_scale(body.scale))


# ------------------------------------------------------------------ dashboard / zones
@app.get("/api/dashboard/overview")
def dashboard_overview(user=Depends(current_user)):
    snaps = W.all_zone_snapshots()
    th = W.thresholds()
    risk_counts = {}
    for s in snaps:
        risk_counts[s["risk"]] = risk_counts.get(s["risk"], 0) + 1
    tasks = q("SELECT status FROM tasks")
    pending = sum(1 for t in tasks if t["status"] not in ("verified", "rejected"))
    completed = sum(1 for t in tasks if t["status"] == "verified")
    reports = q("SELECT status FROM reports")
    health = SENSORS.network_health_summary()
    fc_metrics = F.metrics()
    avg_mae = round(sum(m["mae"] for m in fc_metrics["metrics"].values()) / len(fc_metrics["metrics"]), 2)
    return dict(clock_h=W.get_clock(), mode=W.get_mode(), zones=snaps, risk_counts=risk_counts,
                high_risk_zones=[s["zone_id"] for s in snaps if s["risk"] in ("high", "severe")],
                pending_tasks=pending, completed_tasks=completed, total_tasks=len(tasks),
                citizen_reports=dict(total=len(reports),
                                     by_status={st: sum(1 for r in reports if r["status"] == st)
                                                for st in ("reported", "verified", "assigned", "resolved")}),
                sensor_health=health, forecast_confidence=dict(avg_mae=avg_mae, note=fc_metrics["note"]),
                data_freshness=dict(world_clock=sim.clock_to_iso(W.get_clock()), mode=W.get_mode()))


@app.get("/api/zones")
def zones():
    return W.all_zone_snapshots()


@app.get("/api/zones/geojson")
def zones_geojson():
    feats = []
    snaps = {s["zone_id"]: s for s in W.all_zone_snapshots()}
    for zid, meta in sim.ZONE_META.items():
        _, ring = sim.hex_polygon(*meta["hex"])
        feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ring]),
                          properties={**meta, **snaps[zid], "zone_id": zid}))
    return dict(type="FeatureCollection", features=feats,
                note="Illustrative hex grid near the pilot area - NOT official MCD ward boundaries.")


@app.get("/api/zones/{zone_id}")
def zone_detail(zone_id: str, clock: Optional[float] = None):
    if zone_id not in sim.ZONE_META:
        raise ApiError(404, "Unknown zone")
    snap = W.zone_snapshot(zone_id, clock)
    fc = F.forecast_now(clock)[zone_id]
    hh = F.hourly(fc, W.thresholds())
    attr = A.analyse(zone_id, clock)
    tasks = OPS.list_tasks(zone=zone_id)
    return dict(**snap, forecast=hh, attribution=attr, tasks=tasks)


# ------------------------------------------------------------------ forecasting
@app.get("/api/forecast")
def forecast_all(clock: Optional[float] = None):
    fc = F.forecast_now(clock)
    th = W.thresholds()
    return {z: F.hourly(hz, th) for z, hz in fc.items()}


@app.get("/api/forecast/{zone_id}")
def forecast_zone(zone_id: str, clock: Optional[float] = None):
    if zone_id not in sim.ZONE_META:
        raise ApiError(404, "Unknown zone")
    fc = F.forecast_now(clock)[zone_id]
    return F.hourly(fc, W.thresholds())


@app.get("/api/forecast-metrics")
def forecast_metrics():
    return F.metrics()


# ------------------------------------------------------------------ NSIT Dwarka CPCB V2.1 model (separate from synthetic NCR demo)
@app.get("/api/dwarka-model/status")
def dwarka_model_status(user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return DWARKA_MODEL.status()


@app.get("/api/aeris/config")
def aeris_public_config(user=Depends(current_user)):
    """Return only browser-needed AERIS map configuration after authentication.

    The WAQI tile token is used by Leaflet in the browser, so it is inherently a
    public client token; keeping it in .env avoids committing it into source files.
    No server-side provider secrets are returned here.
    """
    map_key = os.getenv("AERIS_WAQI_MAP_KEY", "").strip()
    return {
        "mapKey": map_key,
        "overlayUrl": "https://tiles.aqicn.org/tiles/usepa-aqi/{z}/{x}/{y}.png?token={key}" if map_key else "",
        "waqiOverlayEnabled": bool(map_key),
        "pilot": PILOT.public_config(),
    }


@app.get("/api/regional/airshed")
def regional_airshed(refresh: bool = Query(False), user=Depends(current_user)):
    """Regional CAMS grid forecast + optional OpenAQ ground stations + NASA FIRMS detections."""
    require_role(user, "admin", "officer", "inspector", "citizen")
    return REGIONAL.get_airshed_overview(force_refresh=refresh)


@app.get("/api/regional/evidence-assessment")
def regional_evidence_assessment(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    refresh: bool = Query(False),
    user=Depends(current_user),
):
    """Assess all available pollutant, weather, CAMS and satellite evidence at a point."""
    require_role(user, "admin", "officer", "inspector")
    if not PILOT.within_pilot_scope(lat, lon):
        return JSONResponse(status_code=422, content={"error": f"Evidence location must be inside the {PILOT.PILOT_RADIUS_KM:g} km Dwarka pilot radius."})
    try:
        return LIVE_EVIDENCE.assess_live_point(lat, lon, refresh_feeds=refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={
            "status": "error",
            "message": f"Evidence assessment unavailable: {type(exc).__name__}: {str(exc)[:220]}",
        })


class EvidenceAlertBody(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    place_name: str = Field(default="Selected regional reference point", max_length=160)
    refresh: bool = True


@app.post("/api/regional/evidence-alert")
def queue_regional_evidence_alert(body: EvidenceAlertBody, user=Depends(current_user)):
    """Assess available live signals and queue the strongest investigation lead for officers."""
    require_role(user, "admin", "officer")
    if not PILOT.within_pilot_scope(body.lat, body.lon):
        return JSONResponse(status_code=422, content={"error": f"Officer evidence alerts are restricted to the {PILOT.PILOT_RADIUS_KM:g} km Dwarka pilot radius."})
    try:
        assessment = LIVE_EVIDENCE.assess_live_point(body.lat, body.lon, refresh_feeds=body.refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={"error": f"Live evidence could not be assessed: {type(exc).__name__}: {str(exc)[:200]}"})

    leads = assessment.get("priority_leads") or []
    place = str(body.place_name or "Selected regional reference point")[:160]
    if leads:
        lead = leads[0]
        title = str(lead.get("plain_title") or lead.get("title") or "Environmental source screening lead")
        supported = [s for s in lead.get("signals", []) if s.get("available") and s.get("supports")]
        evidence_lines = []
        for signal in supported[:5]:
            line = str(signal.get("label") or signal.get("source") or "Signal")
            detail = str(signal.get("detail") or "")
            evidence_lines.append(f"- {line}: {detail}"[:600])
        dispersion = next((x for x in (assessment.get("factors") or []) if x.get("key") == "poor_dispersion"), None)
        dispersion_support = [x for x in (dispersion or {}).get("signals", []) if x.get("available") and x.get("supports")]
        dispersion_lines = []
        for signal in dispersion_support[:3]:
            dispersion_lines.append(f"- {signal.get('label') or signal.get('source') or 'Dispersion signal'}: {signal.get('detail') or ''}"[:500])
        dispersion_block = (
            "\nPossible accumulation condition (not an emission source): poor pollutant dispersion is supported by current weather context.\n"
            + "\n".join(dispersion_lines) + "\n"
            + f"Weather verification: {dispersion.get('officer_check') or 'Review fresh wind and boundary-layer observations.'}\n"
            if dispersion_support else
            "\nPoor-dispersion condition: no independent current support returned; do not assume stagnation.\n"
        )
        body_text = (
            f"LIVE AIR-QUALITY INVESTIGATION LEAD\nArea/reference point: {place}\n"
            f"Coordinates: {body.lat:.5f}, {body.lon:.5f}\n"
            f"Highest-priority source lead: {title}\n"
            f"Independent evidence groups: {int(lead.get('independent_evidence_sources') or 0)}; "
            f"supporting signals: {int(lead.get('supporting_signal_count') or 0)}\n"
            f"Assessment: {lead.get('explanation') or assessment.get('headline') or 'Review the attached assessment.'}\n"
            + ("Supporting source signals:\n" + "\n".join(evidence_lines) + "\n" if evidence_lines else "No individual supporting signal details were returned.\n")
            + dispersion_block
            + f"Officer source verification: {lead.get('officer_check') or 'Verify on site and consult official records.'}\n"
            + "IMPORTANT: This is a ranked investigation lead from available feeds, not a confirmed cause, source percentage or calibrated probability. Verify on site before enforcement."
        )
        summary = {"lead": title, "independent_evidence_sources": int(lead.get("independent_evidence_sources") or 0),
                   "supporting_signal_count": int(lead.get("supporting_signal_count") or 0), "assessment_headline": assessment.get("headline")}
    else:
        title = "AQI elevated — cause not established"
        body_text = (
            f"LIVE AIR-QUALITY INVESTIGATION NOTICE\nArea/reference point: {place}\n"
            f"Coordinates: {body.lat:.5f}, {body.lon:.5f}\n"
            "No source currently has enough independent environmental support to be prioritised. Do not guess a cause. "
            "Please review missing feed status, check nearby official ground monitors and request a field inspection.\n"
            f"Assessment: {assessment.get('headline') or 'No defensible source lead is available.'}\n"
            "This notice is not a confirmed source attribution."
        )
        summary = {"lead": None, "independent_evidence_sources": 0, "supporting_signal_count": 0,
                   "assessment_headline": assessment.get("headline")}

    notification = NOTIFY.queue_officer_evidence_alert(
        subject=f"VayuCommand · {title} · {place}", body=body_text,
        related=f"evidence:{body.lat:.5f},{body.lon:.5f}", actor=user.get("username", "officer"),
    )
    return {"status": "queued", "message": "Evidence brief saved in the VayuCommand officer inbox. External SMS/WhatsApp/IVR delivery was not attempted.",
            "notification": notification, "assessment_summary": summary,
            "decision": assessment.get("decision", "human_verification_required")}


@app.get("/api/regional/sentinel5p")
def regional_sentinel5p(refresh: bool = Query(False), days: int = Query(14, ge=3, le=30), user=Depends(current_user)):
    """Return cached Sentinel-5P samples or query them on first use; refresh=true bypasses cache."""
    require_role(user, "admin", "officer", "inspector")
    try:
        # Always call the cached query path: the first visit runs the imagery query;
        # subsequent visits reuse successful samples for six hours. `refresh=true` bypasses cache.
        return SENTINEL5P.fetch_samples(days=days, force=refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "query_error", "message": f"Sentinel-5P request failed: {type(exc).__name__}: {str(exc)[:240]}"})


@app.get("/api/regional/wind")
def regional_wind(refresh: bool = Query(False), user=Depends(current_user)):
    """Multi-point 10m/80m wind, direction-from/towards and 24/48/72h forecast context."""
    require_role(user, "admin", "officer", "inspector")
    try:
        return WIND.fetch(force=refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "error", "error": f"{type(exc).__name__}: {exc}", "source": "Open-Meteo"})


@app.get("/api/regional/wind/history")
def regional_wind_history(days: int = Query(30, ge=1, le=180), user=Depends(current_user)):
    """Archived forecast vintages for leakage-safe future model training."""
    require_role(user, "admin", "officer", "inspector")
    return WIND.history_status(days)


@app.get("/api/regional/openaq-network")
def regional_openaq_network(user=Depends(current_user)):
    """Dwarka-only provider-flagged monitor locations with timestamp-aware reading status."""
    require_role(user, "admin", "officer", "inspector")
    return OPENAQ_LIVE.get_station_data()


@app.post("/api/regional/openaq-refresh")
def regional_openaq_refresh_start(user=Depends(current_user)):
    """Start a background, rate-limited refresh across Dwarka pilot monitor locations only."""
    require_role(user, "admin", "officer")
    return OPENAQ_LIVE.start_refresh()


@app.get("/api/regional/openaq-refresh")
def regional_openaq_refresh_status(user=Depends(current_user)):
    """Return progress of the current OpenAQ background refresh job."""
    require_role(user, "admin", "officer", "inspector")
    return OPENAQ_LIVE.get_refresh_status()


@app.get("/api/admin/backup")
def backup_status(user=Depends(current_user)):
    """Supabase DB backup/restore status (free-hosting persistence)."""
    require_role(user, "admin")
    return BACKUP.status()


@app.post("/api/admin/backup/run")
def backup_run(user=Depends(current_user)):
    require_role(user, "admin")
    return BACKUP.backup_now()


# ------------------------------------------------------------------ Adaptive Airshed Intelligence (regional PM2.5 model lifecycle)
@app.get("/api/aai/status")
def aai_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return AAI.status()


@app.post("/api/aai/collect")
def aai_collect(days: int = Query(90, ge=7, le=180), user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return AAI.start_collection(days=days)


@app.get("/api/aai/collect")
def aai_collect_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return AAI.collection_status()


@app.post("/api/aai/train")
def aai_train(user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return AAI.start_training()


@app.get("/api/aai/train")
def aai_train_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return AAI.training_status()


@app.get("/api/aai/aqi-forecast")
def aai_aqi_forecast(user=Depends(current_user)):
    """AQI outlook shown in every role's window (admin, officer, inspector and citizen)."""
    try:
        return AAI.aqi_forecast()
    except Exception as exc:
        return JSONResponse(status_code=503, content={"error": f"AQI forecast unavailable: {type(exc).__name__}: {exc}", "code": "aqi_forecast_unavailable"})


@app.get("/api/aai/forecast")
def aai_forecast(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    try:
        return AAI.forecast_all()
    except ValueError as exc:
        return JSONResponse(status_code=409, content={"error": str(exc), "code": "aai_not_ready"})
    except Exception as exc:
        return JSONResponse(status_code=503, content={"error": f"AAI forecast unavailable: {type(exc).__name__}: {exc}", "code": "aai_forecast_unavailable"})


@app.get("/api/aai/benchmark")
def aai_benchmark(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return AAI.benchmark_status()


@app.post("/api/dwarka-model/forecast")
async def dwarka_model_forecast(file: UploadFile = File(...), user=Depends(current_user)):
    require_role(user, "admin", "officer")
    filename = (file.filename or "").lower()
    if filename and not filename.endswith(".csv"):
        raise ApiError(400, "Please upload a CSV file exported from the CPCB NSIT Dwarka station dataset.", "invalid_file_type")
    try:
        payload = await file.read(DWARKA_MODEL.MAX_CSV_BYTES + 1)
        return await run_in_threadpool(DWARKA_MODEL.forecast_csv, payload)
    except ValueError as exc:
        raise ApiError(400, str(exc), "dwarka_csv_invalid") from exc
    except FileNotFoundError as exc:
        raise ApiError(503, str(exc), "dwarka_model_missing") from exc
    except RuntimeError as exc:
        raise ApiError(503, str(exc), "dwarka_model_runtime_mismatch") from exc
    except Exception as exc:
        raise ApiError(500, f"Dwarka model inference failed: {type(exc).__name__}: {exc}", "dwarka_inference_error") from exc
    finally:
        await file.close()


# ------------------------------------------------------------------ attribution
@app.get("/api/attribution/{zone_id}")
def attribution(zone_id: str, clock: Optional[float] = None, user=Depends(current_user)):
    require_role(user, *STAFF)
    if zone_id not in sim.ZONE_META:
        raise ApiError(404, "Unknown zone")
    return A.analyse(zone_id, clock)


# ------------------------------------------------------------------ plans & tasks
class PlanBody(BaseModel):
    zone_id: str


@app.post("/api/plans")
def create_plan(body: PlanBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    if body.zone_id not in sim.ZONE_META:
        raise ApiError(404, "Unknown zone")
    return OPS.generate_plan(body.zone_id, user)


@app.get("/api/plans")
def plans(zone_id: Optional[str] = None, user=Depends(current_user)):
    require_role(user, *STAFF)
    return OPS.list_plans(zone_id)


@app.get("/api/plans/{plan_id}")
def plan_detail(plan_id: int, user=Depends(current_user)):
    require_role(user, *STAFF)
    return OPS.get_plan(plan_id)


@app.post("/api/plans/{plan_id}/approve")
def approve_plan(plan_id: int, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return OPS.approve_plan(plan_id, user)


class RejectBody(BaseModel):
    reason: str = ""


@app.post("/api/plans/{plan_id}/reject")
def reject_plan(plan_id: int, body: RejectBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return OPS.reject_plan(plan_id, user, body.reason)


@app.get("/api/team/inspectors")
def team_inspectors(user=Depends(current_user)):
    """Return assignable active inspector identities without exposing passwords or secrets."""
    require_role(user, "admin", "officer")
    return q("SELECT username, full_name, role FROM users WHERE role='inspector' AND active=1 ORDER BY full_name")


@app.get("/api/tasks")
def tasks(zone_id: Optional[str] = None, assignee: Optional[str] = None, status: Optional[str] = None,
          user=Depends(current_user)):
    require_role(user, *STAFF)
    return OPS.list_tasks(zone_id, assignee, status)


@app.get("/api/tasks/analytics")
def task_analytics(user=Depends(current_user)):
    require_role(user, *MGMT)
    return OPS.performance_analytics()


class AssignBody(BaseModel):
    assignee: str


@app.post("/api/tasks/{task_id}/assign")
def assign_task(task_id: int, body: AssignBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return OPS.assign_task(task_id, body.assignee, user)


@app.post("/api/tasks/{task_id}/accept")
def accept_task(task_id: int, user=Depends(current_user)):
    require_role(user, *STAFF)
    return OPS.accept_task(task_id, user)


@app.post("/api/tasks/{task_id}/start")
def start_task(task_id: int, user=Depends(current_user)):
    require_role(user, *STAFF)
    return OPS.start_task(task_id, user)


class SubmitBody(BaseModel):
    before_photo: Optional[str] = None
    after_photo: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    note: str = ""


@app.post("/api/tasks/{task_id}/submit")
def submit_task(task_id: int, body: SubmitBody, user=Depends(current_user)):
    require_role(user, "admin", "inspector")
    return OPS.submit_task(task_id, user, body.before_photo, body.after_photo, body.lat, body.lon, body.note)


class VerifyBody(BaseModel):
    approve: bool
    reason: str = ""


@app.post("/api/tasks/{task_id}/verify")
def verify_task(task_id: int, body: VerifyBody, user=Depends(current_user)):
    require_role(user, *MGMT)
    return OPS.verify_task(task_id, user, body.approve, body.reason)


@app.get("/api/media/{filename}")
def media(filename: str):
    return FileResponse(OPS.task_photo_path(filename))


# ------------------------------------------------------------------ AERIS action ledger (server-side SHA-256 chain)
class AerisEventBody(BaseModel):
    action: str
    details: str = ""


@app.get("/api/aeris/events")
def list_aeris_events(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    rows = q("SELECT id,ts,actor,role,action,details,prev_hash,hash FROM aeris_events ORDER BY id DESC LIMIT 500")
    return [dict(idx=r["id"], ts=r["ts"], actor=r["actor"], role=r["role"], action=r["action"],
                 details=r["details"], prev_hash=r["prev_hash"], hash=r["hash"]) for r in rows]


@app.post("/api/aeris/events")
def append_aeris_event(body: AerisEventBody, user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector", "citizen")
    action = (body.action or "").strip()[:100]
    details = (body.details or "").strip()[:2000]
    if not action:
        raise ApiError(422, "Action is required")
    # RLock serializes appends so concurrent clients cannot fork the same chain head.
    with _lock:
        last = q1("SELECT id,hash FROM aeris_events ORDER BY id DESC LIMIT 1")
        prev_hash = last["hash"] if last else "0" * 64
        ts = now_iso()
        fingerprint = hashlib.sha256(f"{prev_hash}|{ts}|{action}|{details}".encode("utf-8")).hexdigest()
        event_id = ex("INSERT INTO aeris_events(ts,actor,role,action,details,prev_hash,hash) VALUES(?,?,?,?,?,?,?)",
                      (ts, user["username"], user["role"], action, details, prev_hash, fingerprint))
    return dict(idx=event_id, ts=ts, actor=user["username"], role=user["role"], action=action,
                details=details, prev_hash=prev_hash, hash=fingerprint)


# ------------------------------------------------------------------ sensors
@app.get("/api/sensors")
def sensors(clock: Optional[float] = None, user=Depends(current_user)):
    require_role(user, *STAFF)
    return SENSORS.network_status(clock)


@app.get("/api/sensors/health")
def sensors_health(clock: Optional[float] = None, user=Depends(current_user)):
    require_role(user, *MGMT)
    return SENSORS.network_health_summary(clock)


class IngestBody(BaseModel):
    node_id: str
    zone_id: str
    pm25: float
    pm10: Optional[float] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


@app.post("/api/ingest/reading")
def ingest_reading(body: IngestBody, x_api_key: Optional[str] = Header(None)):
    if x_api_key != INGEST_API_KEY:
        raise ApiError(401, "Invalid ingest API key")
    return SENSORS.ingest_reading(body.node_id, body.zone_id, body.pm25, body.pm10, body.lat, body.lon)


# ------------------------------------------------------------------ citizen reporting
class ReportBody(BaseModel):
    kind: str
    description: str
    lat: float
    lon: float
    photo_data_url: Optional[str] = None
    contact: Optional[str] = None
    is_demo: Optional[bool] = None


@app.post("/api/reports")
def submit_report(body: ReportBody, user=Depends(optional_user)):
    return REPORTING.submit(user, body.kind, body.description, body.lat, body.lon, body.photo_data_url, body.contact, body.is_demo)


@app.get("/api/reports")
def list_reports(mine: bool = False, user=Depends(current_user)):
    return REPORTING.list_reports(user, mine_only=mine)


@app.get("/api/reports/priority-queue")
def report_priority_queue(limit: int = Query(100, ge=1, le=250), user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return REPORTING.priority_queue(limit=limit)


@app.get("/api/reports/{code}")
def get_report(code: str, user=Depends(optional_user)):
    return REPORTING.public_view(code) if (not user or user["role"] == "citizen") else REPORTING.get(code)


class ReportActionBody(BaseModel):
    note: str = ""
    task_id: Optional[int] = None


@app.post("/api/reports/{code}/verify")
def verify_report(code: str, body: ReportActionBody, user=Depends(current_user)):
    return REPORTING.verify(code, user, body.note)


@app.post("/api/reports/{code}/assign")
def assign_report(code: str, body: ReportActionBody, user=Depends(current_user)):
    return REPORTING.assign(code, user, body.task_id, body.note)


@app.post("/api/reports/{code}/resolve")
def resolve_report(code: str, body: ReportActionBody, user=Depends(current_user)):
    return REPORTING.resolve(code, user, body.note)


@app.post("/api/reports/{code}/analyse")
def analyse_report_intelligence(code: str, user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    try:
        return COMPLAINT_AI.analyze_report(code)
    except ApiError:
        raise
    except Exception as exc:
        return JSONResponse(status_code=503, content={"error": f"Complaint analysis unavailable: {type(exc).__name__}: {exc}", "code": "complaint_analysis_unavailable"})


@app.get("/api/reports/{code}/analysis")
def get_report_intelligence(code: str, user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    result = COMPLAINT_AI.get_analysis(code)
    return result if result is not None else {"status": "not_analysed", "report_code": code}


class VerifiedSourceBody(BaseModel):
    verified_source: str
    notes: str = ""


@app.post("/api/reports/{code}/label-source")
def label_report_source(code: str, body: VerifiedSourceBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return COMPLAINT_AI.label_source(code, body.verified_source, body.notes, user["username"])


@app.get("/api/complaint-intelligence/dataset-summary")
def complaint_intelligence_dataset_summary(user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return COMPLAINT_AI.dataset_summary()


# ------------------------------------------------------------------ Supabase sync (server-side only)
@app.get("/api/supabase/status")
def supabase_status(user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return SUPABASE_SYNC.connection_status()


@app.post("/api/supabase/sync")
def supabase_manual_sync(user=Depends(current_user)):
    require_role(user, "admin")
    return SUPABASE_SYNC.sync_all()


# ------------------------------------------------------------------ notifications
@app.get("/api/notifications")
def notifications(user=Depends(current_user)):
    require_role(user, *STAFF)
    return NOTIFY.list_notifications()


@app.get("/api/notify/providers")
def notify_providers(user=Depends(current_user)):
    require_role(user, *MGMT)
    return NOTIFY.provider_status()


class SendAlertBody(BaseModel):
    zone_id: str
    channels: list[str] = ["web", "sms_hi", "whatsapp"]


@app.post("/api/notify/alert")
def send_alert(body: SendAlertBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    fc = F.forecast_now()[body.zone_id]
    hh = F.hourly(fc, W.thresholds())
    return NOTIFY.send_alert(body.zone_id, hh["risk_peak"], hh["peak"], hh["peak_hour"], tuple(body.channels))


@app.get("/api/notify/stream")
async def notify_stream(user=Depends(current_user)):
    """Authenticated server-sent event stream for operational staff dashboards."""
    require_role(user, "admin", "officer", "inspector")
    qq = NOTIFY.subscribe()

    async def gen():
        try:
            while True:
                try:
                    event = await asyncio.get_event_loop().run_in_executor(None, qq.get, True, 15)
                    yield f"data: {json.dumps(event)}\n\n"
                except Exception:
                    yield ": keepalive\n\n"
        finally:
            NOTIFY.unsubscribe(qq)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ------------------------------------------------------------------ connectors / impact / audit
@app.get("/api/connectors")
def connectors(user=Depends(current_user)):
    require_role(user, *MGMT)
    return C.run_all()


@app.get("/api/impact/{zone_id}")
def impact(zone_id: str, user=Depends(current_user)):
    require_role(user, *MGMT)
    if zone_id not in sim.ZONE_META:
        raise ApiError(404, "Unknown zone")
    return I.analyse(zone_id)


@app.get("/api/audit")
def audit_log(limit: int = 200, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return q("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))


# ------------------------------------------------------------------ 36-hour demo scenario
@app.get("/api/demo/state")
def demo_state(user=Depends(current_user)):
    require_role(user, *STAFF)
    zone = sim.SPIKE_ZONE
    clock = W.get_clock()
    fc = F.forecast_now()[zone]
    hh = F.hourly(fc, W.thresholds())
    attr = A.analyse(zone)
    plans = OPS.list_plans(zone)
    active_plan = plans[0] if plans else None
    tasks = OPS.list_tasks(zone=zone)
    impact_data = I.analyse(zone) if active_plan else None
    return dict(zone=zone, zone_name=sim.ZONE_META[zone]["name"], clock_h=clock, snapshot=W.zone_snapshot(zone),
                forecast=hh, attribution=attr, plan=active_plan, tasks=tasks, impact=impact_data,
                step=_demo_step(active_plan, tasks))


def _demo_step(plan, tasks) -> str:
    if not plan:
        return "detection"
    if plan["status"] == "draft":
        return "decision"
    verified_all = tasks and all(t["status"] in ("verified",) for t in tasks if t["category"] not in ("review",))
    if any(t["status"] in ("assigned", "accepted", "in_progress") for t in tasks):
        return "field_execution"
    if any(t["status"] == "submitted" for t in tasks):
        return "supervisor_verification"
    if verified_all:
        return "impact_monitoring"
    return "field_execution"


@app.post("/api/demo/reset")
def demo_reset(user=Depends(current_user)):
    require_role(user, "admin")
    return reset_world(user)


class AutoRunBody(BaseModel):
    speed: str = "fast"  # placeholder for future pacing control


@app.post("/api/demo/auto-run")
def demo_auto_run(user=Depends(current_user)):
    """Runs the full 36-hour signature demo end-to-end with simulated officer/inspector/supervisor actions,
    useful for a one-click showcase. Each step is also individually triggerable via the regular endpoints."""
    require_role(user, "admin", "officer")
    zone = sim.SPIKE_ZONE
    officer = get_user_by_username("officer_priya")
    inspector = get_user_by_username("inspector_ravi")
    W.set_clock(0)
    plan = OPS.generate_plan(zone, officer)
    OPS.approve_plan(plan["id"], officer)
    plan = OPS.get_plan(plan["id"])
    W.advance_clock(1)
    field_tasks = [t for t in plan["tasks"] if t["category"] in OPS.FIELD_CATEGORIES]
    TINY_PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
                "+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    for t in field_tasks:
        OPS.assign_task(t["id"], inspector["username"], officer)
        OPS.accept_task(t["id"], inspector)
        OPS.start_task(t["id"], inspector)
        clat, clon = OPS.zone_centre(zone)
        OPS.submit_task(t["id"], inspector, TINY_PNG, TINY_PNG, clat, clon, "Completed per SOP (auto-demo).")
    W.advance_clock(3)
    for t in field_tasks:
        OPS.verify_task(t["id"], officer, True, "Evidence checked, on site photos consistent with zone.")
    W.advance_clock(20)
    impact_data = I.analyse(zone)
    return dict(plan=OPS.get_plan(plan["id"]), impact=impact_data, clock_h=W.get_clock())


# ------------------------------------------------------------------ tested core (merged from vayucommand-ncr-core)
import json as _json
from pathlib import Path as _P
from .vayu_core.services import sop as _sop
from .vayu_core.attribution import rules as _rules


@app.get("/api/core/metrics")
def core_metrics(user=Depends(current_user)):
    require_role(user, *MGMT)
    p = _P(__file__).resolve().parent.parent / "ml" / "models" / "metrics.json"
    return _json.loads(p.read_text()) if p.exists() else dict(error="metrics.json not found")


@app.get("/api/core/sop")
def core_sop(user=Depends(current_user)):
    require_role(user, *STAFF)
    return dict(plan=[dict(offset_h=o, title=t, owner=r, priority=pr, conditional=c) for o, t, r, pr, c in _sop.PLAN], fairness=_sop.FAIRNESS,
                note="Reference SOP and fairness rule from the tested core; ops.py generates the live plan.")


def _frontend_file(name: str):
    return FileResponse(_P(__file__).resolve().parent.parent.parent / "frontend" / name)


@app.get("/")
def index():
    """AERIS is the primary front door with the original intro, role workspaces,
    live VayuCommand modules embedded in Commander, and a separate simulated Demo workspace.
    Authentication is performed through the VayuCommand API login dialog."""
    return _frontend_file("aeris.html")


@app.get("/login")
def login_page():
    """Optional classic account picker (kept for direct access)."""
    return _frontend_file("login.html")


@app.get("/assets/aeris-theme.css")
def aeris_theme_css():
    return FileResponse(_P(__file__).resolve().parent.parent.parent / "frontend" / "aeris-theme.css", media_type="text/css")


@app.get("/assets/vc-model-ui.js")
def vc_model_ui_js():
    """Interactive model-training / benchmark result views (replaces raw JSON-style dumps)."""
    return FileResponse(_P(__file__).resolve().parent.parent.parent / "frontend" / "vc-model-ui.js", media_type="application/javascript")


@app.get("/assets/vc-progress.js")
def vc_progress_js():
    """Shared progress bar / activity panel used by AERIS, the Demo portal and Live Intelligence."""
    return FileResponse(_P(__file__).resolve().parent.parent.parent / "frontend" / "vc-progress.js", media_type="application/javascript")


@app.get("/portals")
def portal_selector():
    return _frontend_file("portals.html")


@app.get("/demo")
def demo_portal():
    return _frontend_file("index.html")


@app.get("/live")
def live_portal():
    """Legacy route: Live Intelligence is now embedded in AERIS Commander."""
    return RedirectResponse(url="/aeris", status_code=307)


@app.get("/aeris")
def aeris_portal():
    """AERIS ward-action workspace (Commander / Inspector / Citizen), backed by VayuCommand APIs."""
    return _frontend_file("aeris.html")
