"""Citizen reporting: Reported -> Verified -> Assigned -> Resolved."""
from __future__ import annotations

import secrets
from datetime import datetime, timezone

from . import forecast as F, notify, ops, sim, world as W, pilot_scope as PILOT
from .core import ApiError, audit, ex, now_iso, q, q1

KINDS = ("garbage_burning", "construction_dust", "road_dust", "other")
FLOW = {"reported": "verified", "verified": "assigned", "assigned": "resolved"}

# Base urgency for a field task created from a resident report, before the escalation
# signals in _compute_priority. Open burning is a direct smoke/fire exposure risk, so it
# starts highest; "other" starts lowest because the category alone tells us the least.
BASE_PRIORITY = {"garbage_burning": "high", "construction_dust": "medium", "road_dust": "medium", "other": "low"}
PRIORITY_ORDER = ["low", "medium", "high"]
REPEAT_WINDOW_H = 24        # look-back window (clock hours) for counting other active reports in the same ward
REPEAT_COUNT_THRESHOLD = 2  # this many other active reports of the same kind in the window escalates priority
AGING_ESCALATE_H = 12       # a report still waiting this long before a task is created escalates priority

# Accounts provisioned by the local quick-start build are training/demo identities,
# not verified public residents. Their submissions stay visible in their own history
# but must never enter the live field-operations queue.
def restore_dwarka_resident_reports() -> int:
    """Restore genuine in-pilot resident complaints hidden by the v2 demo filter.

    The default citizen_amit quick-start identity is also the app's default resident
    login. Valid Dwarka GPS complaints from this citizen must remain operational.
    Only existing rows incorrectly marked demo by v2 are considered, and only when
    kind, description and GPS all pass validation.
    """
    rows = q(
        "SELECT r.id, r.lat, r.lon, r.kind, r.description "
        "FROM reports r JOIN users u ON u.id=r.reporter_id "
        "WHERE u.username=? AND u.role='citizen' AND COALESCE(r.is_demo,0)=1",
        ("citizen_amit",),
    )
    restored = 0
    for row in rows:
        description = str(row.get("description") or "").strip()
        if (row.get("kind") in KINDS and len(description) >= 5
                and PILOT.within_pilot_scope(row.get("lat"), row.get("lon"))):
            ex(
                "UPDATE reports SET is_demo=0, zone_id=? WHERE id=? AND COALESCE(is_demo,0)=1",
                (PILOT.PILOT_REFERENCE_ID, row["id"]),
            )
            restored += 1
    return restored


def backfill_dwarka_pilot_zone_ids() -> int:
    """Repair legacy live reports with valid Dwarka GPS but an empty/retired zone ID.

    Only non-demo rows whose saved GPS falls inside the configured pilot are updated.
    Out-of-scope reports remain untouched and cannot be dispatched automatically.
    """
    rows = q("SELECT id, lat, lon FROM reports WHERE COALESCE(is_demo,0)=0 AND (zone_id IS NULL OR zone_id<>?)",
             (PILOT.PILOT_REFERENCE_ID,))
    updated = 0
    for row in rows:
        if PILOT.within_pilot_scope(row.get("lat"), row.get("lon")):
            ex("UPDATE reports SET zone_id=? WHERE id=? AND COALESCE(is_demo,0)=0",
               (PILOT.PILOT_REFERENCE_ID, row["id"]))
            updated += 1
    return updated


def _escalate(level: str) -> str:
    i = PRIORITY_ORDER.index(level) if level in PRIORITY_ORDER else 1
    return PRIORITY_ORDER[min(i + 1, len(PRIORITY_ORDER) - 1)]


def _compute_priority(report: dict) -> tuple[str, list[str]]:
    """Priority for the field task created from a verified resident report.

    Starts from a category baseline, then escalates (never downgrades) on objective
    signals an officer would also weigh: several similar active reports in the same
    ward (a real, spreading problem rather than a one-off), the ward's current
    measured air quality, and how long the report has already been waiting. This
    never guesses *who/what* is causing the pollution -- that stays a human call via
    Complaint Intelligence -- it only ranks how fast the resulting task should be worked.
    """
    priority = BASE_PRIORITY.get(report["kind"], "medium")
    reasons = [f"Base priority for '{report['kind']}' reports is '{priority}'"]
    clock = W.get_clock()

    if report.get("zone_id"):
        dup = q1(
            "SELECT COUNT(*) AS n FROM reports WHERE zone_id=? AND kind=? AND code<>? "
            "AND status IN ('reported','verified','assigned') AND created_clock >= ?",
            (report["zone_id"], report["kind"], report["code"], clock - REPEAT_WINDOW_H),
        )
        dup_count = dup["n"] if dup else 0
        if dup_count >= REPEAT_COUNT_THRESHOLD:
            priority = _escalate(priority)
            reasons.append(f"{dup_count} other active '{report['kind']}' reports in this ward in the last {REPEAT_WINDOW_H}h")

        try:
            th = W.thresholds()
            current_pm = F.forecast_now(clock)[report["zone_id"]][0]["pred"]
            risk = W.risk_level(current_pm, th)
            if risk in ("high", "severe"):
                priority = _escalate(priority)
                reasons.append(f"Ward AQI currently '{risk}' ({current_pm:.0f} ug/m3)")
        except Exception:
            pass  # forecast unavailable shouldn't block task creation

    created_clock = report.get("created_clock")
    age_h = clock - created_clock if created_clock is not None else 0
    if age_h >= AGING_ESCALATE_H:
        priority = _escalate(priority)
        reasons.append(f"Report has been waiting {age_h:.0f}h since it was submitted")

    return priority, reasons



def priority_queue(limit: int = 100) -> dict:
    """Return an officer-facing, explainable queue for active non-demo reports.

    Priority is urgency only; it is not source confirmation. CPCB contributes a
    small, freshness- and distance-gated context bonus only when the official
    station payload contains an explicit timestamped CPCB AQI.
    """
    limit = max(1, min(int(limit), 250))
    clock = W.get_clock()
    reports = q(
        "SELECT * FROM reports WHERE COALESCE(is_demo,0)=0 "
        "AND status IN ('reported','verified','assigned') ORDER BY id DESC"
    )
    cpcb_payload = {}
    try:
        from . import regional as REGIONAL
        cpcb_payload = REGIONAL.get_airshed_overview(force_refresh=False).get("cpcb_aqi") or {}
    except Exception as exc:
        cpcb_payload = {"status": "error", "stations": [],
                        "message": f"CPCB priority context unavailable: {type(exc).__name__}: {str(exc)[:140]}"}
    cpcb_stations = cpcb_payload.get("stations") or []

    base_scores = {"garbage_burning": 80, "construction_dust": 65, "road_dust": 60, "other": 45}
    ranked = []
    for report in reports:
        kind = str(report.get("kind") or "other")
        score = float(base_scores.get(kind, 45))
        reasons = [f"Category baseline: {kind.replace('_', ' ')}"]
        zone_id = report.get("zone_id")
        if zone_id:
            # Use wall-clock timestamps for real resident reports. The simulation
            # clock remains only a compatibility fallback for older rows.
            dup = q1(
                "SELECT COUNT(*) AS n FROM reports WHERE zone_id=? AND kind=? AND code<>? "
                "AND COALESCE(is_demo,0)=0 AND status IN ('reported','verified','assigned') "
                "AND ((created_real IS NOT NULL AND julianday(created_real) >= julianday('now') - (? / 24.0)) "
                "OR (created_real IS NULL AND created_clock >= ?))",
                (zone_id, kind, report["code"], float(REPEAT_WINDOW_H), clock - REPEAT_WINDOW_H),
            )
            repeat_count = int((dup or {}).get("n") or 0)
            if repeat_count >= REPEAT_COUNT_THRESHOLD:
                score += 10
                reasons.append(f"{repeat_count} similar active complaints in this ward in the last {REPEAT_WINDOW_H} hours")
            elif repeat_count == 1:
                score += 4
                reasons.append("One similar active complaint in this ward within 24 hours")
        created_real = report.get("created_real")
        age_h = None
        if created_real:
            try:
                created_dt = datetime.fromisoformat(str(created_real).replace("Z", "+00:00"))
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=timezone.utc)
                age_h = max(0.0, (datetime.now(timezone.utc) - created_dt.astimezone(timezone.utc)).total_seconds() / 3600)
            except (TypeError, ValueError, OverflowError):
                age_h = None
        if age_h is None:
            created_clock = report.get("created_clock")
            age_h = max(0.0, clock - float(created_clock)) if created_clock is not None else 0.0
        aging_bonus = min(15.0, age_h * 0.75)
        if aging_bonus > 0:
            score += aging_bonus
            reasons.append(f"Waiting {age_h:.1f} hours (+{aging_bonus:.1f} urgency points)")

        # Find the nearest fresh CPCB station to this complaint. Do not use CAMS,
        # WAQI, OpenAQ or estimated PM2.5 as a substitute for CPCB AQI.
        nearby_cpcb = []
        try:
            lat, lon = float(report["lat"]), float(report["lon"])
            for station in cpcb_stations:
                if not station.get("is_fresh") or station.get("aqi") is None:
                    continue
                if station.get("latitude") is None or station.get("longitude") is None:
                    continue
                # ops.hav returns metres; priority policy is expressed in kilometres.
                distance_km = ops.hav(lat, lon, float(station["latitude"]), float(station["longitude"])) / 1000.0
                if distance_km <= 15.0:
                    nearby_cpcb.append((distance_km, station))
        except (TypeError, ValueError, KeyError):
            pass
        cpcb_context = None
        if nearby_cpcb:
            distance, station = min(nearby_cpcb, key=lambda x: x[0])
            aqi = float(station["aqi"])
            cpcb_bonus = 0
            if aqi >= 401:
                cpcb_bonus = 12
            elif aqi >= 301:
                cpcb_bonus = 10
            elif aqi >= 201:
                cpcb_bonus = 7
            elif aqi >= 101:
                cpcb_bonus = 3
            if cpcb_bonus:
                score += cpcb_bonus
                reasons.append(f"Fresh CPCB station AQI {aqi:g} ({station.get('aqi_category') or 'category unavailable'}) at {station.get('name')} ({distance:.1f} km)")
            else:
                reasons.append(f"Nearby fresh CPCB AQI {aqi:g} at {station.get('name')} ({distance:.1f} km); no urgency uplift")
            cpcb_context = {
                "aqi": station.get("aqi"), "category": station.get("aqi_category"),
                "station": station.get("name"), "distance_km": round(distance, 2),
                "observed_at_utc": station.get("observed_at_utc"),
                "scale": "CPCB National AQI",
            }
        else:
            reasons.append("No fresh, timestamped CPCB station AQI within 15 km; no CPCB priority adjustment")

        score = int(round(min(100.0, score)))
        level = "critical" if score >= 95 else "high" if score >= 75 else "medium" if score >= 55 else "low"
        photo = report.get("photo")
        report["photo_url"] = f"/api/media/{photo}" if photo else None
        ranked.append({
            "report_code": report["code"], "kind": kind, "description": report.get("description") or "",
            "status": report.get("status"), "created_at": report.get("created_real"),
            "age_hours": round(age_h, 1), "zone_id": zone_id,
            "latitude": report.get("lat"), "longitude": report.get("lon"),
            "photo_url": report.get("photo_url"),
            "priority_score": score, "priority_level": level,
            "priority_label": level.upper(), "priority_reasons": reasons,
            "cpcb_context": cpcb_context,
        })
    ranked.sort(key=lambda row: (-row["priority_score"], row["created_at"] or "", row["report_code"]))
    for index, row in enumerate(ranked, start=1):
        row["priority_rank"] = index
    return {
        "status": "ok", "generated_at": now_iso(), "count": len(ranked),
        "items": ranked[:limit],
        "cpcb_status": cpcb_payload.get("status", "unavailable"),
        "cpcb_message": cpcb_payload.get("message", "CPCB status unavailable."),
        "note": "Priority ranks field urgency, not source certainty. CPCB only contributes when a fresh, explicit station AQI is available nearby. Missing CPCB data does not become zero and does not block queue ranking.",
    }

def zone_for(lat, lon):
    """Map operational reports to the single configured Dwarka pilot, never the legacy demo hex grid."""
    return PILOT.PILOT_REFERENCE_ID if PILOT.within_pilot_scope(lat, lon) else None


def submit(user: dict | None, kind, description, lat, lon, photo_data_url, contact, is_demo: bool | None = None):
    if kind not in KINDS:
        raise ApiError(422, f"kind must be one of {KINDS}")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ApiError(422, "Invalid coordinates")
    if len((description or "").strip()) < 5:
        raise ApiError(422, "Please add a short description (min 5 characters)")
    if len(description) > 1000:
        raise ApiError(422, "Description too long (max 1000)")
    if not isinstance(photo_data_url, str) or not photo_data_url.strip():
        raise ApiError(422, "A site photo is required to submit a resident report")
    photo, _ = ops._save_image(photo_data_url)
    code = "VC-" + secrets.token_hex(3).upper()
    # Demo mode is explicit/mode-based, never inferred from the resident username.
    # The default citizen account must submit real operational complaints.
    demo_flag = int(bool(is_demo)) if is_demo is not None else int(W.get_mode() == "demo")
    rid = ex("INSERT INTO reports(code,kind,description,lat,lon,zone_id,photo,status,reporter_id,reporter_contact,created_clock,"
             "created_real,is_demo) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
             (code, kind, description.strip(), lat, lon, zone_for(lat, lon), photo, "reported", user["id"] if user else None,
              contact, W.get_clock(), now_iso(), demo_flag))
    ex("INSERT INTO report_events(report_id,ts_real,clock_h,actor,status,note) VALUES(?,?,?,?,?,?)",
       (rid, now_iso(), W.get_clock(), user["username"] if user else "anonymous", "reported", "Submitted by resident"))
    audit(user["username"] if user else "anonymous", user["role"] if user else "citizen", "report.submit", "report", code,
          dict(kind=kind), W.get_clock())
    r = get(code)
    notify.report_status_notice(r, "reported")
    return r


def get(code: str) -> dict:
    r = q1("SELECT * FROM reports WHERE code=?", (code,))
    if not r:
        raise ApiError(404, "Report not found")
    r["events"] = q("SELECT ts_real,clock_h,actor,status,note FROM report_events WHERE report_id=? ORDER BY id", (r["id"],))
    r["photo_url"] = f"/api/media/{r['photo']}" if r["photo"] else None
    return r


def public_view(code: str) -> dict:
    r = get(code)
    return dict(code=r["code"], kind=r["kind"], status=r["status"], created_clock=r["created_clock"], zone_id=r["zone_id"],
                events=[dict(ts_real=e["ts_real"], status=e["status"], note=e["note"]) for e in r["events"]],
                resolution_note=r["resolution_note"])


def list_reports(user: dict, mine_only=False):
    # Demo/quick-start reports remain in the database for audit but are not part of
    # resident history, officer queues, map pins or field operations.
    if user["role"] == "citizen" or mine_only:
        rows = q("SELECT * FROM reports WHERE reporter_id=? AND COALESCE(is_demo,0)=0 ORDER BY id DESC", (user["id"],))
    else:
        rows = q("SELECT * FROM reports WHERE COALESCE(is_demo,0)=0 ORDER BY id DESC")
    for r in rows:
        r["photo_url"] = f"/api/media/{r['photo']}" if r["photo"] else None
    return rows


def _advance(code: str, actor: dict, to_status: str, note: str = ""):
    r = q1("SELECT * FROM reports WHERE code=?", (code,))
    if not r:
        raise ApiError(404, "Report not found")
    expected = FLOW.get(r["status"])
    if expected != to_status:
        raise ApiError(409, f"Cannot move report from '{r['status']}' to '{to_status}'", "bad_transition")
    ex("UPDATE reports SET status=? WHERE id=?", (to_status, r["id"]))
    ex("INSERT INTO report_events(report_id,ts_real,clock_h,actor,status,note) VALUES(?,?,?,?,?,?)",
       (r["id"], now_iso(), W.get_clock(), actor["username"], to_status, note))
    audit(actor["username"], actor["role"], f"report.{to_status}", "report", code, dict(note=note), W.get_clock())
    out = get(code)
    notify.report_status_notice(out, to_status)
    return out


def verify(code: str, actor: dict, note: str = ""):
    from .core import require_role
    require_role(actor, "officer", "admin", "inspector")
    return _advance(code, actor, "verified", note)


def assign(code: str, actor: dict, task_id: int | None = None, note: str = ""):
    """Link an existing task or create a field-verification task for a verified resident report."""
    from .core import require_role
    require_role(actor, "officer", "admin")
    report = q1("SELECT * FROM reports WHERE code=?", (code,))
    if not report:
        raise ApiError(404, "Report not found")
    if report.get("is_demo"):
        raise ApiError(409, "Demo reports cannot create live field tasks", "demo_report_not_operational")
    if report.get("linked_task_id") and not task_id:
        raise ApiError(409, "This report already has a linked field task", "already_assigned")
    created_task_id = task_id
    priority = None
    priority_reasons: list[str] = []
    if not created_task_id:
        if (report.get("zone_id") != PILOT.PILOT_REFERENCE_ID
                or not PILOT.within_pilot_scope(report.get("lat"), report.get("lon"))):
            raise ApiError(422, f"The report is outside the configured {PILOT.PILOT_RADIUS_KM:g} km Dwarka pilot action area. Keep it verified and route it for manual geographic review before creating a field task.", "outside_action_coverage")
        category_map = {
            "garbage_burning": "burn_verification",
            "construction_dust": "construction_inspection",
            "road_dust": "road_sweeping",
            "other": "support_outreach",
        }
        category = category_map.get(report["kind"], "support_outreach")
        title_map = {
            "garbage_burning": "Verify reported open-burning / waste-smoke location",
            "construction_dust": "Inspect reported construction-dust location",
            "road_dust": "Inspect reported road-dust location",
            "other": "Verify resident-reported air-quality concern",
        }
        from .ops import WINDOW_H
        clock = W.get_clock()
        priority, priority_reasons = _compute_priority(report)
        created_task_id = ex(
            "INSERT INTO tasks(plan_id,zone_id,category,title,description,offset_h,due_clock,priority,priority_reason,"
            "assignee_role,assignee,status,created_clock,created_real) VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (report["zone_id"], category, title_map.get(report["kind"], "Verify resident report"),
             f"Resident report {code}: {report.get('description') or ''}"[:1000], 0,
             clock + WINDOW_H.get(category, 4), priority, "; ".join(priority_reasons),
             "inspector", None, "unassigned", clock, now_iso()),
        )
    ex("UPDATE reports SET linked_task_id=? WHERE code=?", (created_task_id, code))
    audit_details = {"task_id": created_task_id}
    if priority:
        audit_details.update({"priority": priority, "priority_reasons": priority_reasons})
    audit(actor["username"], actor["role"], "report.task_created" if not task_id else "report.task_linked",
          "report", code, audit_details, W.get_clock())
    assign_note = note or f"Linked to field task {created_task_id}"
    if priority:
        assign_note += f" (priority: {priority})"
    return _advance(code, actor, "assigned", assign_note)


def resolve(code: str, actor: dict, note: str = ""):
    from .core import require_role
    require_role(actor, "officer", "admin", "inspector")
    r = q1("SELECT * FROM reports WHERE code=?", (code,))
    if r and r["status"] == "assigned":
        ex("UPDATE reports SET resolution_note=? WHERE id=?", (note, r["id"]))
    return _advance(code, actor, "resolved", note)
