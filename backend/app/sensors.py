"""Simulated 30-node low-cost sensor network (3 per zone) + validated HTTP ingest (MQTT bridge can call ingest_reading)."""
from __future__ import annotations
import numpy as np
from . import sim, world as W
from .core import ex, now_iso, q

def _nodes():
    out = []
    for zi, z in enumerate(sim.ZONE_IDS):
        (clat, clon), _ = sim.hex_polygon(*sim.ZONE_META[z]["hex"])
        for k in range(3):
            n = zi * 3 + k; r = np.random.default_rng(1000 + n)
            out.append(dict(node_id=f"VN-{n+1:02d}", zone_id=z, lat=round(clat + r.uniform(-.006, .006), 5), lon=round(clon + r.uniform(-.006, .006), 5),
                            bias=float(r.normal(0, 4)), calibrated=bool(n % 7 != 3), offline_from=(18 if n % 13 == 7 else None), battery0=float(r.uniform(70, 100))))
    return out
NODES = _nodes()

def network_status(clock=None):
    clock = W.get_clock() if clock is None else clock; i = sim.H_HIST + int(clock); res = []
    for n in NODES:
        off = n["offline_from"] is not None and clock >= n["offline_from"]; o = W.observed(n["zone_id"]); r = np.random.default_rng(int(clock) * 97 + int(n["node_id"][3:]))
        pm25 = None if off else round(max(float(o["pm25"].iloc[i]) + n["bias"] + r.normal(0, 3), 1), 1)
        warn = []
        if not n["calibrated"]: warn.append("Calibration overdue vs reference station")
        if off: warn.append("No data - node offline")
        res.append(dict(sensor_id=n["node_id"], zone_id=n["zone_id"], lat=n["lat"], lon=n["lon"], pm25=pm25,
                        pm10=None if off else round(pm25 * 1.7, 1), status="offline" if off else "online",
                        last_comm=sim.clock_to_iso(n["offline_from"] if off else clock), calibration="calibrated" if n["calibrated"] else "overdue",
                        battery_pct=round(max(n["battery0"] - clock * .1, 5), 0), warnings=warn, data_class="simulated"))
    return res

def network_health_summary(clock=None):
    s = network_status(clock); on = [x for x in s if x["status"] == "online"]
    return dict(total=len(s), online=len(on), offline=len(s) - len(on), uptime_pct=round(100 * len(on) / len(s), 1),
                calibration_overdue=sum(x["calibration"] == "overdue" for x in s), with_warnings=sum(bool(x["warnings"]) for x in s), data_class="simulated")

def ingest_reading(node_id, zone_id, pm25, pm10=None, lat=None, lon=None):
    pm10 = pm25 * 1.7 if pm10 is None else pm10
    ok = zone_id in sim.ZONE_META and all(isinstance(v, (int, float)) and 0 <= v <= 2000 for v in (pm25, pm10)) and pm10 >= pm25 * 0.9
    ex("INSERT INTO ingested_readings(node_id,zone_id,pm25,pm10,lat,lon,ts_real,clock_h,source,valid) VALUES(?,?,?,?,?,?,?,?,?,?)",
       (node_id, zone_id, pm25, pm10, lat, lon, now_iso(), W.get_clock(), "http_ingest", 1 if ok else 0))
    return dict(accepted=bool(ok), reason=None if ok else "Failed validation (zone, range 0-2000, pm10>=pm25)")
