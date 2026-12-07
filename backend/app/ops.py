"""Civic operations: preventive plan generation, task state machine, evidence, supervisor verification, audit.

Three things are kept strictly separate (and surfaced separately in the UI / report):
  1. WORK COMPLETION verification  - evidence checks + supervisor sign-off (this module)
  2. ENVIRONMENTAL IMPACT measurement - sensor trends vs. control zones (impact.py)
  3. ESTIMATED EFFECTIVENESS - cautious statistical estimate with uncertainty (impact.py)
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import uuid

from . import attribution as A, forecast as F, pilot_scope as PILOT, sim, world as W
from .core import MAX_UPLOAD_BYTES, UPLOAD_DIR, ApiError, audit, ex, now_iso, q, q1

FIELD_CATEGORIES = {"construction_inspection", "dust_compliance", "workshop_check", "burn_verification", "road_sweeping",
                    "water_sprinkling", "anti_smog_gun", "support_outreach"}
NOTE_CATEGORIES = {"traffic_coordination", "escalation"}
WINDOW_H = {"construction_inspection": 4, "workshop_check": 4, "burn_verification": 4, "support_outreach": 6,
            "traffic_coordination": 4, "escalation": 4, "road_sweeping": 3, "water_sprinkling": 3, "anti_smog_gun": 3}
GPS_TOLERANCE_M = 150
TRANSITIONS = {
    "unassigned": {"assigned"}, "assigned": {"accepted", "unassigned", "assigned"}, "accepted": {"in_progress"},
    "in_progress": {"submitted"}, "submitted": {"verified", "rejected"}, "rejected": {"in_progress"}, "verified": set(),
}


def hav(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def jl(s):
    return json.loads(s) if s else None


def _save_image(data_url: str) -> tuple[str, int]:
    m = re.match(r"^data:(image/\w+);base64,(.*)$", data_url or "", re.DOTALL)
    if not m:
        raise ApiError(422, "Expected a base64 image data URL")
    ext = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp"}.get(m.group(1), "bin")
    raw = base64.b64decode(m.group(2))
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ApiError(413, f"Image exceeds {MAX_UPLOAD_BYTES} bytes")
    name = f"{uuid.uuid4().hex}.{ext}"
    (UPLOAD_DIR / name).write_bytes(raw)
    return name, len(raw)


def zone_centre(zone: str):
    if zone == PILOT.PILOT_ZONE_ID:
        return PILOT.PILOT_LAT, PILOT.PILOT_LON
    (clat, clon), _ = sim.hex_polygon(*sim.ZONE_META[zone]["hex"])
    return clat, clon


# ------------------------------------------------------------------- plans
def generate_plan(zone: str, actor: dict) -> dict:
    clock = W.get_clock()
    th = W.thresholds()
    fc = F.forecast_now()[zone]
    hh = F.hourly(fc, th)
    attr = A.analyse(zone)
    S = {s["key"]: s for s in attr["sources"]}
    spike = hh["spike_hour"] if hh["spike_hour"] is not None else hh["peak_hour"]
    crossing = clock + spike
    lead = spike
    summary = (f"Forecast peak {hh['peak']:.0f} ug/m3 (model prediction, 10-90% band "
               f"{hh['lo'][hh['peak_hour']]:.0f}-{hh['hi'][hh['peak_hour']]:.0f}). "
               f"Anticipated exceedance of {th['high']} ug/m3 around +{spike}h (lead time {lead}h). "
               f"{attr['narrative']}")
    pid = ex("INSERT INTO plans(zone_id,created_clock,crossing_clock,status,summary,forecast_json,sources_json,created_by,data_class)"
             " VALUES(?,?,?,?,?,?,?,?,?)",
             (zone, clock, crossing, "draft", summary, json.dumps(hh), json.dumps(attr), actor["username"], "simulated"))

    def has(key, level=0.2):
        return S[key]["score"] >= level

    items = []
    # ----- T-24h
    items.append((24, "Officer reviews forecast and approves preventive plan",
                  "Human decision point: the forecast, evidence and uncertainty band are reviewed before any field action.",
                  "review", None, "officer", "high", 0))
    # ----- T-18h: inspections, gated on attribution evidence
    if has("construction_dust"):
        items.append((18, "Construction-site dust-control compliance inspection",
                      S["construction_dust"]["intervention"], "construction_inspection", "inspector", "inspector", "high", 1))
        items.append((17, "Dust-compliance check on adjacent road stretch",
                      "Barricading, covering of loose material, and water-suppression compliance check.",
                      "dust_compliance", "inspector", "inspector", "medium", 1))
    if has("open_burning", 0.3):
        items.append((18, "Field verification of possible open waste burning (verify BEFORE any removal action)",
                      S["open_burning"]["verify"], "burn_verification", "inspector", "inspector", "high", 1))
        items.append((17.5, "Support outreach for night guards / outdoor workers in the area",
                      "Offer warmth & shelter support; do not penalise vulnerable individuals near a burn site.",
                      "support_outreach", "inspector", "inspector", "medium", 1))
    if has("regional_inflow", 0.5):
        items.append((20, "Escalate upwind regional-inflow evidence to CAQM / neighbouring district",
                      S["regional_inflow"]["intervention"], "escalation", "officer", "officer", "medium", 0))
    # ----- T-12h: traffic
    if has("traffic"):
        items.append((12, "Traffic-police coordination for peak-hour diversions near the ward",
                      S["traffic"]["intervention"], "traffic_coordination", "officer", "officer", "medium", 0))
    # ----- T-6h: mechanised response, sweeping BEFORE sprinkling/anti-smog guns
    items.append((6, "Mechanised road sweeping on arterial/adjacent roads",
                  "Sweep first (dry removal) so subsequent sprinkling does not simply turn surface dust to mud.",
                  "road_sweeping", "inspector", "field_crew", "high", 1))
    items.append((5, "Water sprinkling on dust-prone stretches",
                  "Follows sweeping; focuses on stretches flagged by the dust-compliance check.",
                  "water_sprinkling", "inspector", "field_crew", "medium", 1))
    if S["construction_dust"]["score"] >= 0.55 or S["open_burning"]["score"] >= 0.6:
        items.append((4, "Deploy anti-smog gun (only where mechanised sweeping/sprinkling is insufficient)",
                      "Use sparingly; this is the most resource-intensive measure and is not a substitute for dust control.",
                      "anti_smog_gun", "inspector", "field_crew", "low", 1))

    for offset_h, title, desc, category, assignee_role, _tag, priority, is_field in items:
        due = crossing - offset_h
        ex("INSERT INTO tasks(plan_id,zone_id,category,title,description,offset_h,due_clock,priority,assignee_role,"
           "status,created_clock,created_real) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
           (pid, zone, category, title, desc, offset_h, due, priority, assignee_role, "unassigned", clock, now_iso()))
    audit(actor["username"], actor["role"], "plan.generate", "plan", pid,
          dict(zone=zone, crossing_clock=crossing, n_tasks=len(items)), clock)
    return get_plan(pid)


def get_plan(pid: int) -> dict:
    p = q1("SELECT * FROM plans WHERE id=?", (pid,))
    if not p:
        raise ApiError(404, "Plan not found")
    p["forecast"] = jl(p["forecast_json"])
    p["sources"] = jl(p["sources_json"])
    p["tasks"] = q("SELECT * FROM tasks WHERE plan_id=? ORDER BY due_clock", (pid,))
    return p


def list_plans(zone: str | None = None) -> list[dict]:
    rows = q("SELECT * FROM plans WHERE zone_id=? ORDER BY id DESC", (zone,)) if zone else q("SELECT * FROM plans ORDER BY id DESC")
    for p in rows:
        p["forecast"] = jl(p.pop("forecast_json"))
        p["sources"] = jl(p.pop("sources_json"))
        p["task_count"] = q1("SELECT COUNT(*) c FROM tasks WHERE plan_id=?", (p["id"],))["c"]
    return rows


def approve_plan(pid: int, actor: dict) -> dict:
    clock = W.get_clock()
    ex("UPDATE plans SET status='approved', approved_by=?, approved_clock=? WHERE id=?",
       (actor["username"], clock, pid))
    # assign every task on approval (demo auto-assignment to the matching role pool)
    ex("UPDATE tasks SET status='assigned' WHERE plan_id=? AND status='unassigned'", (pid,))
    audit(actor["username"], actor["role"], "plan.approve", "plan", pid, {}, clock)
    return get_plan(pid)


def reject_plan(pid: int, actor: dict, reason: str = "") -> dict:
    ex("UPDATE plans SET status='rejected' WHERE id=?", (pid,))
    audit(actor["username"], actor["role"], "plan.reject", "plan", pid, dict(reason=reason), W.get_clock())
    return get_plan(pid)


# ------------------------------------------------------------------- tasks
def _get_task(tid: int) -> dict:
    t = q1("SELECT * FROM tasks WHERE id=?", (tid,))
    if not t:
        raise ApiError(404, "Task not found")
    return t


def _transition(t: dict, new_status: str):
    allowed = TRANSITIONS.get(t["status"], set())
    if new_status not in allowed:
        raise ApiError(409, f"Cannot move task from '{t['status']}' to '{new_status}'", "bad_transition")


def list_tasks(zone: str = None, assignee: str = None, status: str = None) -> list[dict]:
    sql = ("SELECT tasks.*, reports.lat AS report_lat, reports.lon AS report_lon, reports.code AS report_code, reports.is_demo AS report_is_demo "
           "FROM tasks LEFT JOIN reports ON reports.linked_task_id=tasks.id WHERE 1=1")
    args = []
    if zone:
        sql += " AND tasks.zone_id=?"; args.append(zone)
    if assignee:
        sql += " AND tasks.assignee=?"; args.append(assignee)
    if status:
        sql += " AND tasks.status=?"; args.append(status)
    sql += " ORDER BY tasks.due_clock"
    rows = q(sql, args)
    for t in rows:
        t["is_field_task"] = t["category"] in FIELD_CATEGORIES
        t["zone_name"] = (PILOT.PILOT_NAME if t["zone_id"] == PILOT.PILOT_ZONE_ID
                          else sim.ZONE_META.get(t["zone_id"], {}).get("name", t["zone_id"]))
        # A task location is shown only when a linked resident report supplied GPS coordinates.
        t["lat"] = t.get("report_lat")
        t["lon"] = t.get("report_lon")
    return rows


def assign_task(tid: int, assignee_username: str, actor: dict) -> dict:
    t = _get_task(tid)
    _transition(t, "assigned")
    u = q1("SELECT * FROM users WHERE username=?", (assignee_username,))
    if not u:
        raise ApiError(404, "Assignee not found")
    if u.get("role") != "inspector":
        raise ApiError(422, "Field tasks can only be assigned to an inspector")
    ex("UPDATE tasks SET status='assigned', assignee=? WHERE id=?", (assignee_username, tid))
    audit(actor["username"], actor["role"], "task.assign", "task", tid, dict(assignee=assignee_username), W.get_clock())
    return _get_task(tid)


def accept_task(tid: int, actor: dict) -> dict:
    t = _get_task(tid)
    if t["assignee"] and t["assignee"] != actor["username"] and actor["role"] not in ("admin", "officer"):
        raise ApiError(403, "Task is assigned to someone else")
    _transition(t, "accepted")
    clock = W.get_clock()
    ex("UPDATE tasks SET status='accepted', assignee=?, accepted_clock=? WHERE id=?", (actor["username"], clock, tid))
    audit(actor["username"], actor["role"], "task.accept", "task", tid, {}, clock)
    return _get_task(tid)


def start_task(tid: int, actor: dict) -> dict:
    t = _get_task(tid)
    _transition(t, "in_progress")
    clock = W.get_clock()
    ex("UPDATE tasks SET status='in_progress', started_clock=? WHERE id=?", (clock, tid))
    audit(actor["username"], actor["role"], "task.start", "task", tid, {}, clock)
    return _get_task(tid)


def submit_task(tid: int, actor: dict, before_photo: str | None, after_photo: str | None,
                 lat: float | None, lon: float | None, note: str = "") -> dict:
    t = _get_task(tid)
    _transition(t, "submitted")
    clock = W.get_clock()
    is_field = t["category"] in FIELD_CATEGORIES
    gps_ok = None
    if is_field:
        if lat is None or lon is None:
            raise ApiError(422, "GPS coordinates are required for field tasks")
        # For a resident-linked field task, compare officer GPS with the actual
        # complaint pin, not the centre of the whole Dwarka pilot area. Legacy
        # simulation tasks retain their illustrative hex-hub tolerance.
        linked_report = q1("SELECT lat,lon FROM reports WHERE linked_task_id=?", (tid,))
        if linked_report and linked_report.get("lat") is not None and linked_report.get("lon") is not None:
            reference_lat, reference_lon = float(linked_report["lat"]), float(linked_report["lon"])
            dist = hav(lat, lon, reference_lat, reference_lon)
            gps_ok = dist <= 500.0
            if not gps_ok:
                raise ApiError(422, "Field GPS must be within 500 metres of the resident complaint pin. No site evidence was saved.", "gps_outside_report_radius")
        else:
            clat, clon = zone_centre(t["zone_id"])
            dist = hav(lat, lon, clat, clon)
            gps_ok = dist <= GPS_TOLERANCE_M * 25  # illustrative simulation hex tolerance
        if after_photo is None:
            raise ApiError(422, "An after/completion photo is required for field tasks")
    before_name = _save_image(before_photo)[0] if before_photo else None
    after_name = _save_image(after_photo)[0] if after_photo else None
    due = t["due_clock"]
    on_time = 1 if (due is None or clock <= due) else 0
    ex("UPDATE tasks SET status='submitted', submitted_clock=?, evidence_before=?, evidence_after=?, gps_lat=?, "
       "gps_lon=?, gps_ok=?, on_time=?, finding=? WHERE id=?",
       (clock, before_name, after_name, lat, lon, int(gps_ok) if gps_ok is not None else None, on_time, note, tid))
    audit(actor["username"], actor["role"], "task.submit", "task", tid,
          dict(gps_ok=gps_ok, on_time=bool(on_time)), clock)
    return _get_task(tid)


def verify_task(tid: int, actor: dict, approve: bool, reason: str = "") -> dict:
    from .core import require_role
    require_role(actor, "officer", "admin")
    t = _get_task(tid)
    _transition(t, "verified" if approve else "rejected")
    clock = W.get_clock()
    if approve:
        ex("UPDATE tasks SET status='verified', verified_clock=? WHERE id=?", (clock, tid))
        # AERIS resident reports move through human verification and assignment only
        # after an officer approves the inspector's submitted GPS/photo evidence.
        # Auto-dispatch never marks a resident allegation as verified by itself.
        linked = q1("SELECT code,status FROM reports WHERE linked_task_id=? AND is_demo=0", (tid,))
        if linked:
            from . import reporting
            code = linked["code"]
            current = linked["status"]
            verification_note = reason or "Field evidence reviewed and approved by officer"
            if current == "reported":
                reporting.verify(code, actor, verification_note)
                current = "verified"
            if current == "verified":
                reporting.assign(code, actor, task_id=tid, note="Linked to the officer-approved field task")
                current = "assigned"
            if current == "assigned":
                reporting.resolve(code, actor, reason or "Field task verified by officer")
    else:
        ex("UPDATE tasks SET status='rejected', rejection_reason=? WHERE id=?", (reason, tid))
    audit(actor["username"], actor["role"], "task.verify" if approve else "task.reject", "task", tid,
          dict(reason=reason), clock)
    return _get_task(tid)


def task_photo_path(filename: str):
    from .core import UPLOAD_DIR
    p = UPLOAD_DIR / filename
    if not p.exists() or ".." in filename:
        raise ApiError(404, "File not found")
    return p


def performance_analytics() -> dict:
    tasks = q("SELECT * FROM tasks")
    sub = [t for t in tasks if t["submitted_clock"] is not None]
    ver = [t for t in tasks if t["status"] == "verified"]
    by_cat = {}
    for t in tasks:
        by_cat.setdefault(t["category"], dict(total=0, verified=0, rejected=0, on_time=0, submitted=0))
        d = by_cat[t["category"]]
        d["total"] += 1
        if t["status"] == "verified":
            d["verified"] += 1
        if t["status"] == "rejected":
            d["rejected"] += 1
        if t["submitted_clock"] is not None:
            d["submitted"] += 1
            if t["on_time"]:
                d["on_time"] += 1
    return dict(total_tasks=len(tasks), submitted=len(sub), verified=len(ver),
                on_time_pct=round(100 * sum(1 for t in sub if t["on_time"]) / len(sub), 1) if sub else None,
                by_category=by_cat)
