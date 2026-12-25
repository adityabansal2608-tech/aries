from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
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

from . import dwarka_model as DWARKA_MODEL
from . import connectors as C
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
from . import live_evidence as LIVE_EVIDENCE
from . import pilot_scope as PILOT
from . import sensors as SENSORS
from .core import (DEFAULT_PASSWORD, INGEST_API_KEY, ApiError, authenticate, create_user, decode_token, get_user_by_username,
                    init_db, issue_token, public_user, q, q1, ex, now_iso, _lock, require_role)

app = FastAPI(title="VayuCommand AERIS Dwarka API", version="R5")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


# Public judge-demo profiles. These are presentation identities only: every
# token remains backend role "guest" and read-only. Inspector tasks are filtered
# to the selected seeded inspector; citizen profiles see anonymised area summaries.
PUBLIC_DEMO_PROFILES = {
    "commander": {
        "portal": "commander",
        "label": "Zone Commander · Public Demo",
        "description": "Read-only access to live Dwarka environmental intelligence.",
    },
    "inspector_ravi": {
        "portal": "inspector",
        "label": "Ravi Kumar · Inspector Demo",
        "description": "Read-only view of real Dwarka tasks assigned to this seeded inspector account.",
        "assignee": "inspector_ravi",
    },
    "inspector_sana": {
        "portal": "inspector",
        "label": "Sana Khan · Inspector Demo",
        "description": "Read-only view of real Dwarka tasks assigned to this seeded inspector account.",
        "assignee": "inspector_sana",
    },
    "citizen_amit": {
        "portal": "citizen",
        "label": "Amit Verma · Resident Demo",
        "description": "Live Dwarka air-quality data and anonymised neighbourhood report summaries.",
    },
    "citizen_public": {
        "portal": "citizen",
        "label": "Dwarka Community Resident",
        "description": "Public neighbourhood view using the same live Dwarka environmental feeds.",
    },
}


@app.get("/health")
def health():
    """Lightweight process health endpoint for local startup checks."""
    return {"status": "ok", "service": "vayucommand-aeris-dwarka"}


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
    if u["username"] == "judge_guest":
        demo_enabled = os.getenv("AERIS_PUBLIC_DEMO_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
        if not demo_enabled:
            raise ApiError(401, "Public demo access is disabled", "demo_disabled")
        profile_key = payload.get("demo_profile") or "commander"
        profile = PUBLIC_DEMO_PROFILES.get(profile_key)
        if not profile:
            raise ApiError(401, "Invalid public demo profile", "no_auth")
        u = dict(u)
        u["role"] = "guest"  # Never elevate the signed token to an operational role.
        u["workspace_role"] = profile["portal"]
        u["demo_profile"] = profile_key
        u["access"] = "read_only"
        u["full_name"] = profile["label"]
        if profile.get("assignee"):
            u["demo_assignee"] = profile["assignee"]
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
INITIAL_USERS = [
    ("admin", "System Administrator", "admin"),
    ("officer_priya", "Priya Sharma (Zonal Officer)", "officer"),
    ("inspector_ravi", "Ravi Kumar (Field Inspector)", "inspector"),
    ("inspector_sana", "Sana Khan (Field Inspector)", "inspector"),
    ("citizen_amit", "Amit Verma (Resident)", "citizen"),
]


@app.on_event("startup")
def on_startup():
    init_db()
    for username, full_name, role in INITIAL_USERS:
        if not get_user_by_username(username):
            create_user(username, full_name, role, password=DEFAULT_PASSWORD)

    # Dedicated public-demo identity. It is stored as a citizen row for compatibility
    # with existing SQLite role constraints; current_user maps only this identity to
    # the restricted in-memory "guest" role. Its random password is never exposed.
    demo_user = get_user_by_username("judge_guest")
    if demo_user is None:
        create_user(
            "judge_guest",
            "AERIS Public Judge Demo",
            "citizen",
            password=secrets.token_urlsafe(48),
        )
    # Repair only the v2 resident-complaint misclassification; do not classify
    # operational reports by username. The default citizen account is a resident.
    try:
        restored_resident_reports = REPORTING.restore_dwarka_resident_reports()
        backfilled_zone_ids = REPORTING.backfill_dwarka_pilot_zone_ids()
        if restored_resident_reports:
            print(f"AERIS: restored {restored_resident_reports} in-scope resident complaint(s) to live operations")
        if backfilled_zone_ids:
            print(f"AERIS: repaired {backfilled_zone_ids} in-scope legacy report zone ID(s)")
    except Exception as e:
        print("WARNING: Resident complaint recovery/geography migration did not complete:", type(e).__name__, str(e)[:160])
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


# ------------------------------------------------------------------ auth
class LoginBody(BaseModel):
    username: str
    password: str


@app.post("/api/auth/login")
def login(body: LoginBody):
    u = authenticate(body.username, body.password)
    return dict(token=issue_token(u), user=public_user(u))


class DemoLoginBody(BaseModel):
    portal: str = "commander"
    profile: str = "commander"


@app.get("/api/auth/demo/profiles")
def public_demo_profiles(portal: str = Query(...)):
    """List safe, pre-approved public demo views. No account directory is exposed."""
    enabled = os.getenv("AERIS_PUBLIC_DEMO_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        raise ApiError(404, "Public demo access is disabled", "demo_disabled")
    if portal not in {"commander", "inspector", "citizen"}:
        raise ApiError(422, "Unknown AERIS workspace", "invalid_demo_portal")
    profiles = [
        {"id": key, "label": item["label"], "description": item["description"]}
        for key, item in PUBLIC_DEMO_PROFILES.items()
        if item["portal"] == portal
    ]
    return {"portal": portal, "access": "read_only", "profiles": profiles}


@app.post("/api/auth/demo")
def public_demo_login(body: Optional[DemoLoginBody] = None):
    """Issue a restricted public judge token for the selected AERIS workspace/profile."""
    enabled = os.getenv("AERIS_PUBLIC_DEMO_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        raise ApiError(404, "Public demo access is disabled", "demo_disabled")
    portal = (body.portal if body else "commander").strip().lower()
    profile_key = (body.profile if body else "commander").strip()
    profile = PUBLIC_DEMO_PROFILES.get(profile_key)
    if portal not in {"commander", "inspector", "citizen"} or not profile or profile["portal"] != portal:
        raise ApiError(422, "Choose a valid public demo profile for this workspace", "invalid_demo_profile")

    # Inspector profiles are limited to known seeded accounts. Never accept an
    # arbitrary assignee supplied by the browser.
    if profile.get("assignee"):
        assignee = get_user_by_username(profile["assignee"])
        if not assignee or not assignee["active"] or assignee["role"] != "inspector":
            raise ApiError(503, "The selected inspector demo profile is unavailable", "demo_profile_unavailable")

    demo_user = get_user_by_username("judge_guest")
    if not demo_user or not demo_user["active"] or demo_user["role"] != "citizen":
        raise ApiError(503, "Public demo account is unavailable", "demo_unavailable")

    guest = dict(demo_user)
    guest["role"] = "guest"
    guest["workspace_role"] = portal
    guest["demo_profile"] = profile_key
    guest["access"] = "read_only"
    guest["full_name"] = profile["label"]
    if profile.get("assignee"):
        guest["demo_assignee"] = profile["assignee"]

    token = issue_token(guest, extra_claims={"demo_profile": profile_key})
    return dict(token=token, user=public_user(guest), access="read_only",
                workspace=portal, profile=profile_key)


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return public_user(user)


# ------------------------------------------------------------------ Dwarka pilot metadata
@app.get("/api/meta")
def meta():
    """Compatibility metadata; synthetic multi-zone simulator data is retired."""
    return dict(mode="live", clock_h=None, thresholds={}, zones=[], spike_zone=None,
                pilot_name="Dwarka, Delhi (8 km pilot area around NSIT Dwarka CPCB reference)",
                feeds_down=[], now_iso=now_iso())


# ------------------------------------------------------------------ NSIT Dwarka CPCB V2.1 historical benchmark
@app.get("/api/dwarka-model/status")
def dwarka_model_status(user=Depends(current_user)):
    # Read-only model health is useful to commanders, officers and inspectors.
    require_role(user, *STAFF, "guest")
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
    require_role(user, "admin", "officer", "inspector", "citizen", "guest")
    if user["role"] == "guest":
        refresh = False
    return REGIONAL.get_airshed_overview(force_refresh=refresh)


@app.get("/api/regional/evidence-assessment")
def regional_evidence_assessment(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    refresh: bool = Query(False),
    user=Depends(current_user),
):
    """Assess all available pollutant, weather, CAMS and satellite evidence at a point."""
    require_role(user, "admin", "officer", "inspector", "guest")
    if user["role"] == "guest":
        refresh = False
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
    require_role(user, "admin", "officer", "inspector", "guest")
    if user["role"] == "guest":
        refresh = False
    try:
        # Always call the cached query path: the first visit runs the imagery query;
        # subsequent visits reuse successful samples for six hours. `refresh=true` bypasses cache.
        return SENTINEL5P.fetch_samples(days=days, force=refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "query_error", "message": f"Sentinel-5P request failed: {type(exc).__name__}: {str(exc)[:240]}"})


@app.get("/api/regional/wind")
def regional_wind(refresh: bool = Query(False), user=Depends(current_user)):
    """Multi-point 10m/80m wind, direction-from/towards and 24/48/72h forecast context."""
    require_role(user, "admin", "officer", "inspector", "guest")
    if user["role"] == "guest":
        refresh = False
    try:
        return WIND.fetch(force=refresh)
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "error", "error": f"{type(exc).__name__}: {exc}", "source": "Open-Meteo"})


@app.get("/api/regional/wind/history")
def regional_wind_history(days: int = Query(30, ge=1, le=180), user=Depends(current_user)):
    """Archived forecast vintages for leakage-safe future model training."""
    require_role(user, "admin", "officer", "inspector", "guest")
    return WIND.history_status(days)


@app.post("/api/regional/wind/history/capture")
def regional_wind_history_capture(user=Depends(current_user)):
    """Capture one fresh Open-Meteo forecast vintage for the Dwarka pilot archive."""
    require_role(user, "admin", "officer")
    return WIND.capture_history()


@app.get("/api/regional/openaq-network")
def regional_openaq_network(user=Depends(current_user)):
    """Dwarka-only provider-flagged monitor locations with timestamp-aware reading status."""
    require_role(user, "admin", "officer", "inspector", "guest")
    return OPENAQ_LIVE.get_station_data()


@app.post("/api/regional/openaq-refresh")
def regional_openaq_refresh_start(user=Depends(current_user)):
    """Start a background, rate-limited refresh across Dwarka pilot monitor locations only."""
    require_role(user, "admin", "officer")
    return OPENAQ_LIVE.start_refresh()


@app.get("/api/regional/openaq-refresh")
def regional_openaq_refresh_status(user=Depends(current_user)):
    """Return progress of the current OpenAQ background refresh job."""
    require_role(user, "admin", "officer", "inspector", "guest")
    return OPENAQ_LIVE.get_refresh_status()


# ------------------------------------------------------------------ Adaptive Airshed Intelligence (regional PM2.5 model lifecycle)
@app.get("/api/aai/status")
def aai_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector", "guest")
    return AAI.status()


@app.post("/api/aai/collect")
def aai_collect(days: int = Query(90, ge=7, le=180), user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return AAI.start_collection(days=days)


@app.get("/api/aai/collect")
def aai_collect_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector", "guest")
    return AAI.collection_status()


@app.post("/api/aai/train")
def aai_train(user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return AAI.start_training()


@app.get("/api/aai/train")
def aai_train_status(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector", "guest")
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
    require_role(user, "admin", "officer", "inspector", "guest")
    try:
        return AAI.forecast_all()
    except ValueError as exc:
        return JSONResponse(status_code=409, content={"error": str(exc), "code": "aai_not_ready"})
    except Exception as exc:
        return JSONResponse(status_code=503, content={"error": f"AAI forecast unavailable: {type(exc).__name__}: {exc}", "code": "aai_forecast_unavailable"})


@app.get("/api/aai/benchmark")
def aai_benchmark(user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector", "guest")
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


# ------------------------------------------------------------------ operational field tasks
@app.get("/api/team/inspectors")
def team_inspectors(user=Depends(current_user)):
    """Return assignable active inspector identities without exposing passwords or secrets."""
    require_role(user, "admin", "officer")
    return q("SELECT username, full_name, role FROM users WHERE role='inspector' AND active=1 ORDER BY full_name")


@app.get("/api/tasks")
def tasks(zone_id: Optional[str] = None, assignee: Optional[str] = None, status: Optional[str] = None,
          user=Depends(current_user)):
    if user["role"] == "guest":
        # Public inspector profiles may view only the real tasks assigned to the
        # pre-approved inspector identity in their signed token. Commander can
        # view a limited, anonymised Dwarka task summary. No write route accepts guest.
        demo_portal = user.get("workspace_role")
        if demo_portal == "inspector":
            selected_assignee = user.get("demo_assignee")
            if not selected_assignee:
                raise ApiError(403, "No inspector profile is selected", "demo_profile_required")
            rows = OPS.list_tasks(zone=zone_id, assignee=selected_assignee, status=status)
        elif demo_portal == "commander":
            rows = OPS.list_tasks(zone=PILOT.PILOT_ZONE_ID, status=status)
        elif demo_portal == "citizen":
            return []
        else:
            raise ApiError(403, "Field tasks are not available in this public workspace", "read_only_demo")

        public_rows = []
        for task in rows:
            if task.get("report_is_demo") not in (False, 0):
                continue
            lat, lon = task.get("report_lat"), task.get("report_lon")
            if not PILOT.within_pilot_scope(lat, lon):
                continue
            # Explicit allow-list: omit resident descriptions, photos, GPS evidence,
            # internal findings and contact/account details from anonymous sessions.
            public_rows.append({
                "id": task.get("id"),
                "zone_id": task.get("zone_id"),
                "zone_name": task.get("zone_name"),
                "category": task.get("category"),
                "title": task.get("title"),
                "priority": task.get("priority"),
                "priority_reason": task.get("priority_reason"),
                "status": task.get("status"),
                "due_clock": task.get("due_clock"),
                "created_real": task.get("created_real"),
                "assignee": (PUBLIC_DEMO_PROFILES.get(user.get("demo_profile"), {}).get("label")
                             if demo_portal == "inspector" else "Field Operations"),
                "report_code": task.get("report_code"),
                "report_is_demo": 0,
                "report_lat": round(float(lat), 2),
                "report_lon": round(float(lon), 2),
                "is_field_task": bool(task.get("is_field_task")),
                "description": "Resident details are hidden in the public demo.",
            })
        return public_rows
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
    if user and user["role"] == "guest":
        raise ApiError(403, "The public judge demo is read-only", "read_only_demo")
    return REPORTING.submit(user, body.kind, body.description, body.lat, body.lon, body.photo_data_url, body.contact, body.is_demo)


@app.get("/api/reports")
def list_reports(mine: bool = False, user=Depends(current_user)):
    if user["role"] == "guest":
        # Read-only neighbourhood summaries use real non-demo reports, but never
        # expose reporter IDs, contact details, free-text descriptions or photos.
        sql = (
            "SELECT r.id, r.code, r.kind, r.lat, r.lon, r.zone_id, r.status, "
            "r.created_real, r.linked_task_id, t.assignee AS assigned_to, "
            "t.status AS linked_task_status "
            "FROM reports r LEFT JOIN tasks t ON t.id=r.linked_task_id "
            "WHERE COALESCE(r.is_demo,0)=0"
        )
        args = []
        if user.get("workspace_role") == "inspector":
            selected_assignee = user.get("demo_assignee")
            if not selected_assignee:
                raise ApiError(403, "No inspector profile is selected", "demo_profile_required")
            sql += " AND t.assignee=?"
            args.append(selected_assignee)
        sql += " ORDER BY r.id DESC LIMIT 40"
        rows = q(sql, args)
        result = []
        for row in rows:
            lat, lon = row.get("lat"), row.get("lon")
            if not PILOT.within_pilot_scope(lat, lon):
                continue
            kind_label = str(row.get("kind") or "Neighbourhood report").replace("_", " ").title()
            result.append({
                "id": row.get("id"),
                "code": row.get("code"),
                "kind": row.get("kind"),
                "description": f"{kind_label} report · personal details hidden in public demo.",
                "lat": round(float(lat), 2),
                "lon": round(float(lon), 2),
                "zone_id": row.get("zone_id"),
                "status": row.get("status"),
                "created_real": row.get("created_real"),
                "linked_task_id": row.get("linked_task_id"),
                "assigned_to": None,
                "linked_task_status": row.get("linked_task_status"),
                "auto_assigned": bool(row.get("linked_task_id") and row.get("linked_task_status")),
                "photo_url": None,
                "is_demo": 0,
            })
        return result
    return REPORTING.list_reports(user, mine_only=mine)


@app.get("/api/reports/priority-queue")
def report_priority_queue(limit: int = Query(100, ge=1, le=250), user=Depends(current_user)):
    require_role(user, "admin", "officer", "inspector")
    return REPORTING.priority_queue(limit=limit)


@app.get("/api/reports/{code}")
def get_report(code: str, user=Depends(optional_user)):
    # Public and guest sessions receive only the redacted public report view.
    return REPORTING.public_view(code) if (not user or user["role"] in ("citizen", "guest")) else REPORTING.get(code)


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


class CommanderAlertBody(BaseModel):
    subject: str = Field(min_length=5, max_length=180)
    body: str = Field(min_length=10, max_length=3000)


@app.post("/api/notify/commander-alert")
def notify_commander_alert(body: CommanderAlertBody, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    try:
        return NOTIFY.send_commander_alert(body.subject, body.body, actor=user.get("username", ""))
    except ValueError as exc:
        raise ApiError(422, str(exc), "invalid_commander_alert") from exc


@app.get("/api/notify/stream")
async def notify_stream():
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


# ------------------------------------------------------------------ connectors / audit
@app.get("/api/connectors")
def connectors(user=Depends(current_user)):
    require_role(user, *MGMT)
    return C.run_all()


@app.get("/api/audit")
def audit_log(limit: int = 200, user=Depends(current_user)):
    require_role(user, "admin", "officer")
    return q("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))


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
    """Send visitors to the credential-based sign-in page."""
    return RedirectResponse(url="/login", status_code=307)


@app.get("/login")
def login_page():
    """Serve the credential-based sign-in page."""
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
    """Shared progress bar / activity panel used by AERIS and its live intelligence modules."""
    return FileResponse(_P(__file__).resolve().parent.parent.parent / "frontend" / "vc-progress.js", media_type="application/javascript")


@app.get("/portals")
def portal_selector():
    return _frontend_file("portals.html")


@app.get("/demo")
def demo_portal():
    """Retire the legacy synthetic NCR demo; keep old links safe."""
    return RedirectResponse(url="/aeris", status_code=307)


@app.get("/live")
def live_portal():
    """Legacy route: Live Intelligence is now embedded in AERIS Commander."""
    return RedirectResponse(url="/aeris", status_code=307)


@app.get("/aeris")
def aeris_portal():
    """AERIS ward-action workspace (Commander / Inspector / Citizen), backed by VayuCommand APIs."""
    return _frontend_file("aeris.html")
