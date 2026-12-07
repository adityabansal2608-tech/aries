"""World state: demo clock, mode, thresholds, observed series (synthetic in DEMO mode), per-zone snapshots."""
from __future__ import annotations
import threading
import numpy as np, pandas as pd
from . import sim
from .core import kv_get, kv_set, q

_world = None; _lock = threading.Lock()
DEFAULT_THRESHOLDS = {"moderate": 60, "elevated": 120, "high": 200, "severe": 300, "warn_prob": 0.5}
EFFECT_STRENGTH = {  # SIMULATED fractional PM2.5 reduction per VERIFIED task (demo only; not evidence of real effectiveness)
    "construction_inspection": .06, "dust_compliance": .06, "traffic_coordination": .04, "road_sweeping": .05,
    "water_sprinkling": .04, "anti_smog_gun": .01, "workshop_check": .02, "burn_verification": 0, "support_outreach": 0,
    "review": 0, "escalation": 0, "notify": 0}

def world():
    global _world
    with _lock:
        if _world is None: _world = sim.build_world()
        return _world
def thresholds():
    t = dict(DEFAULT_THRESHOLDS); t.update(kv_get("thresholds", {}) or {}); return t
def set_thresholds(d):
    t = thresholds()
    for k, v in d.items():
        if k in t and isinstance(v, (int, float)) and v > 0: t[k] = v
    ks = ["moderate", "elevated", "high", "severe"]
    if any(t[a] >= t[b] for a, b in zip(ks, ks[1:])): raise ValueError("thresholds must be increasing")
    kv_set("thresholds", t); return t
def risk_level(pm, th=None):
    th = th or thresholds()
    for k in ("severe", "high", "elevated", "moderate"):
        if pm >= th[k]: return k
    return "low"
def get_clock(): return float(kv_get("clock_h", 0.0))
def set_clock(c): c = float(max(0.0, min(c, 72.0))); kv_set("clock_h", c); return c
def advance_clock(h): return set_clock(get_clock() + float(h))
def get_mode(): return kv_get("mode", "demo")
def set_mode(m):
    if m not in ("demo", "live"): raise ValueError("mode must be demo|live")
    kv_set("mode", m); return m
def feeds_down(): return list(kv_get("feeds_down", []))
def set_feeds_down(l):
    ok = {"traffic", "complaints", "construction", "weather", "fires"}
    l = sorted({x for x in l if x in ok}); kv_set("feeds_down", l); return l
def sim_effect_scale(): return float(kv_get("sim_effect_scale", 1.0))
def set_sim_effect_scale(s): s = float(max(0.0, min(s, 3.0))); kv_set("sim_effect_scale", s); return s
def reset_world():
    global _world
    with _lock: _world = None
    kv_set("clock_h", 0.0)

def effects_for(zone):
    out = []
    for r in q("SELECT category,submitted_clock,verified_clock FROM tasks WHERE zone_id=? AND status='verified'", (zone,)):
        s = EFFECT_STRENGTH.get(r["category"], 0) * sim_effect_scale()
        t0 = r["submitted_clock"] if r["submitted_clock"] is not None else r["verified_clock"]
        if s > 0 and t0 is not None: out.append((float(t0), s))
    return out
def effect_factor(zone):
    f = np.ones(sim.N); t = np.arange(sim.N) - sim.H_HIST
    for t0, s in effects_for(zone):
        dt = t - t0
        f *= 1 - np.where(dt >= 0, s * np.clip(dt / 3, 0, 1) * np.exp(-np.maximum(dt - 18, 0) / 24), 0)
    return f
def observed(zone, clock=None):
    """Full-length series (callers index up to the current clock). SYNTHETIC in demo mode, modified by simulated task effects."""
    z = world().zones[zone]; f = effect_factor(zone)
    return pd.DataFrame({"pm25": z["pm25"].values * f, "pm10": z["pm10"].values * f})
def zone_snapshot(zone, clock=None):
    from . import forecast as F
    clock = get_clock() if clock is None else clock
    i = sim.H_HIST + int(clock); o = observed(zone); th = thresholds()
    hh = F.hourly(F.forecast_now(clock)[zone], th); pm = float(o["pm25"].iloc[i])
    return dict(zone_id=zone, name=sim.ZONE_META[zone]["name"], pm25=round(pm, 1), pm10=round(float(o["pm10"].iloc[i]), 1),
                aqi=sim.aqi_pm25(pm), risk=risk_level(pm, th), forecast_24=hh["horizons"]["24"], forecast_48=hh["horizons"]["48"],
                forecast_72=hh["horizons"]["72"], peak=hh["peak"], peak_hour=hh["peak_hour"], spike_hour=hh["spike_hour"],
                risk_peak=hh["risk_peak"], data_class="simulated" if get_mode() == "demo" else "observed")
def state_key():
    """Fingerprint of everything that changes observed/forecast values EXCEPT the clock: world instance, mode, feed outages,
    simulated effect scale and the verified-task set. Used to cache expensive forecasts safely."""
    done = tuple((r["category"], r["submitted_clock"], r["verified_clock"]) for r in q("SELECT category,submitted_clock,verified_clock FROM tasks WHERE status='verified'"))
    return (id(world()), get_mode(), tuple(feeds_down()), sim_effect_scale(), done)

_snap_cache = {}
def all_zone_snapshots():
    clock = get_clock(); key = (state_key(), clock, tuple(sorted(thresholds().items())))
    hit = _snap_cache.get(key)
    if hit is None:
        hit = [zone_snapshot(z, clock) for z in sim.ZONE_IDS]
        if len(_snap_cache) > 16: _snap_cache.clear()
        _snap_cache[key] = hit
    return [dict(s) for s in hit]
