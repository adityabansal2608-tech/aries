"""Explainable contributing-source INDICATORS (not scientific source apportionment).
A rule is evaluated only if every signal it needs is present; otherwise it is reported as not_evaluated."""

DISCLAIMER = "Indicator based on signal co-occurrence; correlation does not prove the source. Verify on site."
CFG = {"cong_idx": 0.7, "slow_kmph": 15, "station_rise_pct": 15, "humidity_max": 40, "wind_min": 4.0,
       "surge_pct": 30, "upwind_rise_pct": 20, "inflow_wind_min": 2.0}


def _need(s, keys):
    return [k for k in keys if s.get(k) is None]


def _toward_delhi(deg):  # wind blowing FROM the NW/N/W sector into Delhi
    return deg is not None and (270 <= deg <= 360 or 0 <= deg <= 45)


def _mk(source, signals, conf, s, action):
    return {"source": source, "supporting_signals": signals, "confidence": conf,
            "detected_at": s["time"].isoformat(), "ward": s.get("ward", "Unspecified"),
            "recommended_action": action, "verification_status": "Unverified", "disclaimer": DISCLAIMER}


def evaluate(s, cfg=None):
    c = {**CFG, **(cfg or {})}
    found, skipped = [], []

    def run(name, keys, fn):
        miss = _need(s, keys)
        if miss:
            skipped.append({"rule": name, "missing": miss}); return
        r = fn()
        if r: found.append(r)

    def traffic():
        sig = []
        if s["congestion_index"] >= c["cong_idx"]: sig.append(f"congestion index {s['congestion_index']:.2f}")
        if s["avg_speed_kmph"] <= c["slow_kmph"]: sig.append(f"avg speed {s['avg_speed_kmph']:.0f} km/h")
        if s["station_pm25_rise_pct"] >= c["station_rise_pct"]: sig.append(f"nearby station PM2.5 +{s['station_pm25_rise_pct']:.0f}%")
        return _mk("Local Traffic Congestion", sig, "High", s, "Coordinate with traffic police") if len(sig) == 3 else None

    def dust():
        sig = []
        if s["active_permits"] >= 1: sig.append(f"{int(s['active_permits'])} active construction permit(s)")
        if s["humidity"] <= c["humidity_max"] and s["rain_mm"] == 0: sig.append(f"dry (RH {s['humidity']:.0f}%, no rain)")
        if s["wind_speed"] >= c["wind_min"]: sig.append(f"windy ({s['wind_speed']:.1f} m/s)")
        return _mk("Road & Construction Dust", sig, "High", s, "Road sweeping and water sprinkling") if len(sig) == 3 else None

    def burning():
        h = s["time"].hour
        night = h >= 22 or h < 2
        surge = s["pm25_surge_pct"] >= c["surge_pct"]
        corro = s["verified_complaints"] >= 1 or bool(s["fire_signal"])
        if night and surge and corro:
            sig = [f"night-time surge +{s['pm25_surge_pct']:.0f}% at {h:02d}:00",
                   "verified complaint" if s["verified_complaints"] >= 1 else "satellite fire signal"]
            return _mk("Possible Open Waste Burning", sig, "Medium", s,
                       "Send inspection team before any enforcement action")

    def regional():
        if s["upwind_pm25_rise_pct"] >= c["upwind_rise_pct"] and _toward_delhi(s["wind_dir"]) and s["wind_speed"] >= c["inflow_wind_min"]:
            return _mk("Regional Pollution Inflow", [f"upwind PM2.5 +{s['upwind_pm25_rise_pct']:.0f}%",
                       f"wind from {s['wind_dir']:.0f}° at {s['wind_speed']:.1f} m/s"], "High", s,
                       "Escalate information to CAQM and neighbouring authorities")

    run("traffic", ["congestion_index", "avg_speed_kmph", "station_pm25_rise_pct"], traffic)
    run("dust", ["active_permits", "humidity", "rain_mm", "wind_speed"], dust)
    run("burning", ["pm25_surge_pct", "verified_complaints", "fire_signal"], burning)
    run("regional", ["upwind_pm25_rise_pct", "wind_dir", "wind_speed"], regional)
    return {"indicators": found, "not_evaluated": skipped}
