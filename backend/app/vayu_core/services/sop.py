"""24-hour SOP plan, task workflow, complaint workflow, sensor status.
Task completion is an OPERATIONAL metric only; it does not prove pollution fell."""
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

STATES = ["Pending", "Assigned", "In Progress", "Evidence Submitted", "Supervisor Verified", "Completed"]
ALLOWED = {"Pending": {"Assigned"}, "Assigned": {"In Progress"}, "In Progress": {"Evidence Submitted"},
           "Evidence Submitted": {"Supervisor Verified", "Assigned"},  # Assigned = rejected / re-assign
           "Supervisor Verified": {"Completed"}, "Completed": set()}

PLAN = [(-24, "Review forecast and approve action plan", "Municipal Officer", "High", False),
        (-18, "Inspect construction sites and road-dust hotspots", "Field Inspector", "High", False),
        (-18, "Inspect workshops and other high-risk locations", "Field Inspector", "Medium", False),
        (-12, "Coordinate with traffic police and truck movement", "Traffic Coordination", "High", False),
        (-6, "Mechanised road sweeping (first)", "Sanitation / Roads", "High", False),
        (-6, "Water sprinkling (after sweeping)", "Sanitation / Roads", "High", False),
        (-6, "Anti-smog guns, only where operationally suitable", "Sanitation / Roads", "Low", True)]
FAIRNESS = ("Fines target verified commercial/construction violations. Do not penalise outdoor workers or "
            "unhoused people for being present; refer them to warmth and shelter support.")


@dataclass
class Task:
    task_id: str; title: str; department: str; priority: str; deadline: datetime
    ward: str = "Unspecified"; conditional: bool = False; status: str = "Pending"
    officer: str = ""; evidence: dict = field(default_factory=dict); history: list = field(default_factory=list)

    def move(self, new, actor, note="", now=None):
        now = now or datetime.now()
        if new not in ALLOWED[self.status]:
            raise ValueError(f"Illegal transition {self.status} -> {new}")
        if new == "Evidence Submitted":
            need = {"gps", "timestamp", "before_photo", "after_photo"}
            miss = need - {k for k, v in self.evidence.items() if v}
            if miss: raise ValueError(f"Missing evidence: {sorted(miss)}")
        if self.status == "Evidence Submitted" and new == "Assigned" and not note:
            raise ValueError("Rejection requires a reason")
        self.history.append((now.isoformat(), actor, self.status, new, note))
        self.status = new


def build_plan(spike_time, ward="Unspecified", plan_id="P1"):
    return [Task(f"{plan_id}-T{i:02d}", title, dept, pr, spike_time + timedelta(hours=off), ward, cond)
            for i, (off, title, dept, pr, cond) in enumerate(PLAN, 1)]


def on_time_rate(tasks, done_times):
    done = [t for t in tasks if t.task_id in done_times]
    return None if not done else sum(done_times[t.task_id] <= t.deadline for t in done) / len(done)


C_ALLOWED = {"Reported": {"Verified"}, "Verified": {"Assigned"}, "Assigned": {"Resolved"}, "Resolved": set()}


def _km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    x = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


class ComplaintBook:
    def __init__(self, dup_km=0.2, dup_hours=6, max_per_hour=5):
        self.items, self.dup_km, self.dup_h, self.max_ph = [], dup_km, dup_hours, max_per_hour

    def submit(self, reporter, category, lat, lon, desc, now):
        recent = [c for c in self.items if c["reporter"] == reporter and now - c["time"] < timedelta(hours=1)]
        if len(recent) >= self.max_ph:
            return {"accepted": False, "reason": "rate_limited"}
        for c in self.items:
            if c["category"] == category and now - c["time"] <= timedelta(hours=self.dup_h) \
                    and _km((lat, lon), (c["lat"], c["lon"])) <= self.dup_km:
                c["duplicates"] += 1
                return {"accepted": True, "duplicate_of": c["id"], "id": c["id"]}
        c = dict(id=f"C{len(self.items) + 1:04d}", reporter=reporter, category=category, lat=lat, lon=lon,
                 desc=desc, time=now, status="Reported", duplicates=0, department=None, resolution=None)
        self.items.append(c)
        return {"accepted": True, "id": c["id"], "duplicate_of": None}

    def advance(self, cid, new, department=None, resolution=None):
        c = next(x for x in self.items if x["id"] == cid)
        if new not in C_ALLOWED[c["status"]]: raise ValueError(f"Illegal {c['status']} -> {new}")
        if new == "Assigned" and not department: raise ValueError("department required")
        if new == "Resolved" and not resolution: raise ValueError("resolution required")
        c["status"] = new
        if department: c["department"] = department
        if resolution: c["resolution"] = resolution
        return c


def sensor_status(minutes_since_seen, pm25, battery_pct, calibrated):
    """Online <=15 min, Delayed <=60, else Offline; flags abnormal readings and low battery."""
    flags = []
    if pm25 is None: flags.append("missing PM2.5")
    elif pm25 < 0 or pm25 > 1000: flags.append("abnormal reading")
    if battery_pct is not None and battery_pct < 20: flags.append("low battery")
    if not calibrated: flags.append("calibration overdue")
    conn = "Online" if minutes_since_seen <= 15 else "Delayed" if minutes_since_seen <= 60 else "Offline"
    return {"connectivity": conn, "flags": flags}
