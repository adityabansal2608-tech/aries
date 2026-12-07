"""Direct multi-horizon PM2.5 forecasting: predict the NUMBER first, then threshold. Gradient boosting (sklearn HistGB; NaN-tolerant).
HONESTY: trained on SYNTHETIC history; MAE/RMSE are for a time-ordered held-out synthetic window and say nothing about real-world accuracy.
Target-time weather/traffic/permit inputs are the synthetic 'forecast' stand-in for an NWP feed (Open-Meteo in live mode)."""
from __future__ import annotations
from functools import lru_cache
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from . import sim, world as W

HORIZONS = [6, 12, 24, 36, 48, 72]; VAL = 24 * 21; GAP = 72
FEED_COLS = {"fires": ["fires"], "traffic": ["traffic_f"], "complaints": ["complaints24"], "construction": ["constr_f"],
             "weather": ["ws_f", "wd_sin_f", "wd_cos_f", "rh_f", "temp_f", "press_f", "rain_f"]}

def build_X(zone, idx, h, pm25, pm10, down=()):
    w = W.world(); c = w.city; zd = w.zones[zone]; m = sim.ZONE_META[zone]
    tg = np.minimum(idx + h, sim.N - 1); roll = pd.Series(pm25).rolling(24, min_periods=6).mean().values
    comp = pd.Series(zd["complaints"].values).rolling(24, min_periods=1).sum().values
    hod = c["hod"].values[tg]; wd = np.radians(c["wd"].values[tg])
    X = pd.DataFrame({"pm_now": pm25[idx], "pm_l3": pm25[idx-3], "pm_l6": pm25[idx-6], "pm_l12": pm25[idx-12], "pm_l24": pm25[idx-24],
        "pm_roll24": roll[idx], "pm_trend6": pm25[idx]-pm25[idx-6], "ratio": pm10[idx]/np.maximum(pm25[idx], 1), "reg_now": c["reg"].values[idx],
        "align_now": c["align"].values[idx], "fires": c["fires"].values[idx], "complaints24": comp[idx], "ws_f": c["ws"].values[tg],
        "wd_sin_f": np.sin(wd), "wd_cos_f": np.cos(wd), "rh_f": c["rh"].values[tg], "temp_f": c["temp"].values[tg], "press_f": c["press"].values[tg],
        "rain_f": c["rain"].values[tg], "hod_sin": np.sin(hod/24*6.2832), "hod_cos": np.cos(hod/24*6.2832), "season": c["season"].values[tg],
        "traffic_f": zd["traffic"].values[tg], "constr_f": zd["construction_active"].values[tg].astype(float),
        "road": m["road_density"], "emis": m["base_emis"]})
    for feed in down:
        for col in FEED_COLS.get(feed, []): X[col] = np.nan   # missing feed -> NaN, model degrades gracefully
    return X

@lru_cache(maxsize=1)
def _bundle():
    w = W.world(); lo, hi = 30, sim.H_HIST - VAL - GAP; models, val = {}, {}
    for h in HORIZONS:
        Xs, ys = [], []
        for z in sim.ZONE_IDS:
            idx = np.arange(lo, hi - h, 2); pm = w.zones[z]["pm25"].values
            Xs.append(build_X(z, idx, h, pm, w.zones[z]["pm10"].values)); ys.append(pm[idx + h])
        m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_depth=6, random_state=0).fit(pd.concat(Xs), np.concatenate(ys))
        vi = np.arange(sim.H_HIST - VAL, sim.H_HIST - h, 3); err, base = [], []
        for z in sim.ZONE_IDS:
            pm = w.zones[z]["pm25"].values; p = m.predict(build_X(z, vi, h, pm, w.zones[z]["pm10"].values))
            err.append(pm[vi + h] - p); base.append(pm[vi + h] - pm[vi])
        e = np.concatenate(err); b = np.concatenate(base)
        models[h] = m
        val[h] = dict(mae=round(float(np.abs(e).mean()), 2), rmse=round(float(np.sqrt((e**2).mean())), 2), persistence_mae=round(float(np.abs(b).mean()), 2),
                      q10=float(np.quantile(e, .1)), q90=float(np.quantile(e, .9)), n=int(len(e)))
    return dict(models=models, val=val)

def train_all(force=False):
    if force: _bundle.cache_clear()
    return _bundle()

_fc_cache = {}
def forecast_now(clock=None):
    """All-zone forecast. Cached per (world state, clock): previously every zone snapshot recomputed ALL zones (10x redundant work)."""
    clock = W.get_clock() if clock is None else clock
    key = (W.state_key(), float(clock), id(_bundle()))
    hit = _fc_cache.get(key)
    if hit is not None: return hit
    out = _forecast_compute(clock)
    if len(_fc_cache) > 32: _fc_cache.clear()
    _fc_cache[key] = out
    return out

def _forecast_compute(clock):
    i = np.array([sim.H_HIST + int(clock)]); b = _bundle(); out = {}
    for z in sim.ZONE_IDS:
        o = W.observed(z); pm, pm10 = o["pm25"].values, o["pm10"].values; d = {0: dict(pred=float(pm[i[0]]), lo=0.0, hi=0.0)}
        for h in HORIZONS:
            p = float(b["models"][h].predict(build_X(z, i, h, pm, pm10, W.feeds_down()))[0]); v = b["val"][h]
            d[h] = dict(pred=max(p, 5.0), lo=max(p + v["q10"], 3.0), hi=p + v["q90"])
        out[z] = d
    return out

@lru_cache(maxsize=4)
def _frozen(scale, tag): return forecast_now(0)
def frozen_t0_forecast(): return _frozen(W.sim_effect_scale(), tuple(W.feeds_down()))

def hourly(fc, th=None):
    th = th or W.thresholds(); ks = sorted(fc); hrs = np.arange(0, 73)
    pred, lo, hi = (np.interp(hrs, ks, [fc[k][f] for k in ks]) for f in ("pred", "lo", "hi"))
    pk = int(pred.argmax()); sp = next((int(h) for h in hrs if pred[h] >= th["high"]), None)
    return dict(hours=hrs.tolist(), pred=np.round(pred, 1).tolist(), lo=np.round(lo, 1).tolist(), hi=np.round(hi, 1).tolist(),
                peak=round(float(pred[pk]), 1), peak_hour=pk, spike_hour=sp, risk_peak=W.risk_level(pred[pk], th), risk_now=W.risk_level(pred[0], th),
                horizons={str(h): round(float(pred[h]), 1) for h in (24, 48, 72)}, threshold_high=th["high"], data_class="model_prediction")

def metrics():
    v = _bundle()["val"]
    return dict(metrics={str(h): dict(mae=x["mae"], rmse=x["rmse"], persistence_mae=x["persistence_mae"], n=x["n"]) for h, x in v.items()},
                note="Held-out, time-ordered SYNTHETIC validation window (3 weeks, 72h gap). Not real-world accuracy.")
