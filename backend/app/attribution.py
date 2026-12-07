"""Explainable rule-based source attribution (SUSPECTED sources only).

Each source gets graded signals (0..1) with weights. Evidence strength = weighted mean of available signals.
This is NOT a measured source apportionment: the numbers rank how much supporting evidence exists, they are not
percent contributions to PM2.5. Nothing is 'confirmed' until a supervisor-verified field task finds it so.
"""
from __future__ import annotations

import numpy as np

from . import sim, world as W
from .core import q

SOURCE_DEFS = {
    "traffic": dict(
        name="Traffic congestion", icon="traffic",
        intervention="Traffic-police coordination for peak-hour diversions and signal timing; restrict heavy-vehicle entry "
                     "windows where feasible.",
        verify="Traffic-police / field officer confirms congestion hotspots and idling queues on the ground.",
        sources=["Ward PM2.5 sensors", "Traffic speed/congestion feed", "Reference stations"]),
    "construction_dust": dict(
        name="Construction & road dust", icon="dust",
        intervention="Dust-control compliance inspection at active permit sites, then mechanised sweeping followed by water "
                     "sprinkling on adjacent roads.",
        verify="Field inspector visits active sites, checks barricading/covering/water suppression and records findings "
               "with geotagged photos.",
        sources=["Construction permits", "PM10/PM2.5 ratio from ward sensors", "Weather forecast (RH, wind)"]),
    "open_burning": dict(
        name="Possible open waste burning", icon="fire",
        intervention="On-site verification FIRST; only then remove/extinguish. Offer warmth & shelter support to night "
                     "guards / unhoused workers instead of penalties.",
        verify="Inspector verifies on site before any action; do not act on satellite or complaint signals alone.",
        sources=["Satellite fire detections (FIRMS)", "Citizen complaints", "Night-time sensor profile"]),
    "regional_inflow": dict(
        name="Regional pollution inflow", icon="wind",
        intervention="Escalate to CAQM / neighbouring districts with upwind evidence; issue public & vulnerable-group "
                     "advisories. Local controllable share still targeted.",
        verify="Cross-check with neighbouring district stations and CAQM bulletins; no local field action can verify this.",
        sources=["Upwind / neighbour station readings", "Wind direction", "Regional fire counts"]),
}


def _g(x, lo, hi):
    """graded 0..1 between lo (0) and hi (1); works for decreasing ranges too"""
    if hi == lo:
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _sig(name, value, unit, threshold, score, ts, src, note="", available=True):
    return dict(name=name, value=None if value is None else round(float(value), 2), unit=unit, threshold=threshold,
                score=round(float(score), 2), met=bool(score >= 0.5) if available else False, timestamp=ts,
                source=src, note=note, available=available, data_class="simulated")


def _conf(score, n_met, degraded):
    if degraded:
        return "Low (degraded inputs)"
    if score >= 0.65 and n_met >= 3:
        c = "High"
    elif score >= 0.40 and n_met >= 2:
        c = "Medium"
    elif score >= 0.20:
        c = "Low"
    else:
        c = "Not indicated"
    return c


def _weighted(sig_list, weights):
    avail = [(s, w) for s, w in zip(sig_list, weights) if s["available"]]
    if not avail:
        return 0.0
    tot_w = sum(w for _, w in avail)
    return sum(s["score"] * w for s, w in avail) / tot_w


def analyse(zone: str, clock: float | None = None) -> dict:
    clock = W.get_clock() if clock is None else clock
    i = sim.H_HIST + int(clock)
    w = W.world()
    city = w.city
    zd = w.zones[zone]
    ts = sim.clock_to_iso(clock)
    down = set(W.feeds_down())

    def avail(feed):
        return feed not in down

    obs = W.observed(zone)
    pm25, pm10 = obs["pm25"].values, obs["pm10"].values
    pm_ratio = float(pm10[i] / max(pm25[i], 1e-6))
    pm_trend6 = float(pm25[i] - pm25[max(i - 6, 0)])
    hod = float(city["hod"].values[i])
    is_night = 1.0 if (hod >= 22 or hod <= 2) else 0.0
    night_profile = float(np.mean(pm25[max(i - 2, 0):i + 1])) - float(np.mean(pm25[max(i - 14, 0):max(i - 8, 0)]) or 1)

    complaints24 = float(np.sum(zd["complaints"].values[max(i - 24, 0):i + 1]))
    traffic_now = float(zd["traffic"].values[i])
    construction_now = bool(zd["construction_active"].values[i])
    rh_now = float(city["rh"].values[i])
    ws_now = float(city["ws"].values[i])
    rain_recent = float(np.sum(city["rain"].values[max(i - 12, 0):i + 1]))
    align_now = float(city["align"].values[i])
    reg_now = float(city["reg"].values[i])
    fires_now = float(np.sum(city["fires"].values[max(i - 24, 0):i + 1]))

    out_sources = []

    # ---------------------------------------------------------- traffic
    sig_t = [
        _sig("Traffic congestion index", traffic_now, "0-1", ">= 0.55", _g(traffic_now, 0.25, 0.90), ts,
             "Simulated traffic speed/congestion feed", available=avail("traffic")),
        _sig("Nearby PM2.5 rise (6h)", pm_trend6, "ug/m3 / 6h", ">= 12", _g(pm_trend6, 2, 28), ts,
             "Ward PM2.5 sensors"),
        _sig("Peak-hour window", hod, "hour of day", "08-10 or 18-21",
             1.0 if (8 <= hod <= 10 or 18 <= hod <= 21) else 0.15, ts, "Clock / schedule"),
    ]
    w_t = [0.45, 0.35, 0.20]
    score_t = _weighted(sig_t, w_t)
    out_sources.append(_source("traffic", score_t, sig_t, down))

    # ---------------------------------------------------------- construction & road dust
    dryness = _g(100 - rh_now, 30, 75) * (1.0 if rain_recent < 0.5 else 0.3)
    sig_c = [
        _sig("Active construction permit in zone", 1.0 if construction_now else 0.0, "bool", "active",
             1.0 if construction_now else 0.0, ts, "Construction permit register", available=avail("construction")),
        _sig("Dry / low-humidity conditions", 100 - rh_now, "% (inverse RH)", ">= 55% inverse", dryness, ts,
             "Weather feed (RH, rainfall)", available=avail("weather")),
        _sig("PM10:PM2.5 ratio (coarse dust signature)", pm_ratio, "ratio", ">= 1.9", _g(pm_ratio, 1.5, 2.3), ts,
             "Ward PM10/PM2.5 sensors"),
        _sig("Wind supports local dust resuspension", ws_now, "m/s", "1.5-4.5",
             _g(ws_now, 1.0, 3.5) * (1.0 if ws_now < 5 else 0.4), ts, "Weather feed (wind speed)", available=avail("weather")),
    ]
    w_c = [0.40, 0.20, 0.25, 0.15]
    score_c = _weighted(sig_c, w_c)
    if not construction_now:
        score_c *= 0.35  # no permit on record: evidence capped hard, dust can still be road dust not construction
    out_sources.append(_source("construction_dust", score_c, sig_c, down))

    # ---------------------------------------------------------- possible open burning
    sig_b = [
        _sig("Night-time PM2.5 surge (22:00-02:00)", night_profile, "ug/m3 delta", ">= 15",
             _g(night_profile, 2, 25) * (0.3 + 0.7 * is_night), ts, "Ward PM2.5 sensors (diurnal profile)"),
        _sig("Verified citizen complaints (24h)", complaints24, "count", ">= 1", _g(complaints24, 0, 2), ts,
             "Citizen reporting portal", available=avail("complaints")),
        _sig("Satellite/local fire-related signal (24h)", fires_now, "detections", ">= 3",
             _g(fires_now, 0, 6) * (1.0 - 0.6 * align_now), ts, "Satellite fire detections (FIRMS-style feed)",
             available=avail("fires"), note="A high value here with strong regional wind alignment more likely reflects "
             "upwind agricultural burning than a local pile - see Regional inflow."),
    ]
    w_b = [0.40, 0.35, 0.25]
    score_b = _weighted(sig_b, w_b)
    out_sources.append(_source("open_burning", score_b, sig_b, down, hard_verify=True))

    # ---------------------------------------------------------- regional inflow
    sig_r = [
        _sig("Wind alignment with known upwind bearing", align_now, "0-1", ">= 0.5", _g(align_now, 0.2, 0.8), ts,
             "Weather feed (wind direction)", available=avail("weather")),
        _sig("Regional inflow index", reg_now, "index", ">= 0.4", _g(reg_now, 0.2, 0.7), ts,
             "Upwind/neighbour station proxy", available=avail("weather")),
        _sig("Regional fire activity (24h)", fires_now, "detections", ">= 3", _g(fires_now, 0, 8) * align_now, ts,
             "Satellite fire detections (regional)", available=avail("fires")),
    ]
    w_r = [0.40, 0.35, 0.25]
    score_r = _weighted(sig_r, w_r)
    out_sources.append(_source("regional_inflow", score_r, sig_r, down))

    out_sources.sort(key=lambda s: s["score"], reverse=True)
    top = out_sources[0]
    degraded_any = len(down) > 0
    if top["score"] < 0.2:
        narrative = ("No single suspected source stands out strongly from current signals; pollution looks close to "
                      "background levels for this zone.")
    else:
        others = [s["name"] for s in out_sources[1:] if s["score"] >= 0.3]
        narrative = f"Evidence most strongly points to {top['name'].lower()} (confidence: {top['confidence']})."
        if others:
            narrative += f" Secondary contributors with some supporting evidence: {', '.join(others)}."
        narrative += " All suspected sources require field or cross-station verification before any action is logged as confirmed."
    if degraded_any:
        narrative += f" Note: {', '.join(sorted(down))} feed(s) are currently marked down; confidence is reduced accordingly."

    return dict(zone_id=zone, clock_h=clock, ts=ts, sources=out_sources, narrative=narrative,
                degraded_feeds=sorted(down), data_class="simulated" if W.get_mode() == "demo" else "observed")


def _source(key, score, signals, down, hard_verify=False):
    d = SOURCE_DEFS[key]
    n_met = sum(1 for s in signals if s["met"])
    degraded = any(not s["available"] for s in signals)
    conf = _conf(score, n_met, degraded)
    evidence = [f"{s['name']}: {s['value']} {s['unit']}" for s in signals if s["available"] and s["met"]]
    if not evidence:
        evidence = ["No signals currently cross their alert threshold for this source."]
    return dict(key=key, name=d["name"], icon=d["icon"], score=round(float(score), 2), confidence=conf,
                signals=signals, evidence=evidence, intervention=d["intervention"], verify=d["verify"],
                data_sources=d["sources"], confirmed=False,
                verification_required=True if not hard_verify else True)
