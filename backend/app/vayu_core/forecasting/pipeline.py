"""PM2.5 forecasting: predict the numeric value first, then classify against configurable thresholds.
All data produced by make_demo_data() is SYNTHETIC and must never be shown as CPCB/DPCC observations."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HORIZONS = (24, 48, 72)
# PM2.5 in ug/m3 (NOT AQI). Configurable; 200 is the brief's example cutoff for "High".
DEFAULT_THRESHOLDS = {"Moderate": 60, "Elevated": 120, "High": 200, "Critical": 300}
SOURCE_LABEL = "DEMO_SYNTHETIC"
RAW_COLS = ["pm25", "pm10", "temp", "humidity", "wind_speed", "wind_dir", "rain",
            "fire_index", "traffic_index", "construction_permits", "complaints"]


def classify(pm25, thresholds=None):
    """Map a predicted PM2.5 (ug/m3) to an alert category. Boundary values go to the higher class."""
    t = thresholds or DEFAULT_THRESHOLDS
    if pm25 is None or not np.isfinite(pm25):
        return "Unknown"
    level = "Low"
    for name, cut in sorted(t.items(), key=lambda kv: kv[1]):
        if pm25 >= cut:
            level = name
    return level


def make_demo_data(days=540, seed=7, end="2026-10-31 23:00"):
    """Synthetic hourly series with winter peaks, diurnal cycle and weather/fire/traffic effects."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=end, periods=days * 24, freq="h")
    n = len(idx)
    doy, hr = idx.dayofyear.values, idx.hour.values
    winter = 0.5 * (1 + np.cos(2 * np.pi * (doy - 335) / 365))            # peaks ~Dec 1
    temp = 25 - 13 * winter + 5 * np.sin(2 * np.pi * (hr - 9) / 24) + rng.normal(0, 1.5, n)
    humidity = np.clip(55 + 20 * winter - 15 * np.sin(2 * np.pi * (hr - 9) / 24) + rng.normal(0, 6, n), 10, 100)
    ep = np.repeat(rng.normal(0, 1, n // 24 + 1), 24)[:n]                   # multi-day weather regimes
    wind = np.clip(3.2 - 1.4 * winter - 0.9 * ep + rng.normal(0, 0.6, n), 0.2, 12)
    wind_dir = (300 + 40 * ep + rng.normal(0, 25, n)) % 360
    rain = (rng.random(n) < (0.01 + 0.03 * (1 - winter))) * rng.exponential(2.0, n)
    fire = np.clip(winter ** 3 * (0.6 + 0.4 * rng.random(n)) * (rng.random(n) < 0.5), 0, 1)
    traffic = np.clip(0.35 + 0.35 * np.exp(-((hr - 9) % 24) ** 2 / 8) + 0.4 * np.exp(-((hr - 18) % 24) ** 2 / 8)
                      + rng.normal(0, 0.05, n), 0, 1)
    permits = np.repeat(rng.integers(0, 6, n // 168 + 1), 168)[:n]
    complaints = rng.poisson(0.05 + 0.1 * winter, n)
    target = (45 + 170 * winter) * (1.15 - 0.45 * np.exp(-((hr - 15) % 24) ** 2 / 30)) \
        * (1.0 / (0.6 + wind / 3.0)) + 40 * fire + 25 * traffic + 4 * permits + 25 * ep * winter
    pm = np.zeros(n); pm[0] = target[0]
    noise = rng.normal(0, 6, n)
    for i in range(1, n):                       # persistent, mean-reverting process
        pm[i] = max(5, 0.94 * pm[i - 1] + 0.06 * target[i] * (0.2 if rain[i] > 1 else 1) + noise[i])
    pm10 = pm * (1.7 + 0.2 * rng.random(n))
    df = pd.DataFrame(dict(pm25=pm, pm10=pm10, temp=temp, humidity=humidity, wind_speed=wind, wind_dir=wind_dir,
                           rain=rain, fire_index=fire, traffic_index=traffic, construction_permits=permits,
                           complaints=complaints), index=idx)
    df.index.name = "timestamp"
    df.attrs["source"] = SOURCE_LABEL
    return df


def clean(df, clip_q=(0.001, 0.999), bounds=None):
    """Interpolate short gaps (<=6h), winsorize outliers using bounds (fit on training data when provided)."""
    d = df.copy()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))
    d[RAW_COLS] = d[RAW_COLS].interpolate(limit=6, limit_area="inside")
    if bounds is None:
        bounds = {c: (d[c].quantile(clip_q[0]), d[c].quantile(clip_q[1])) for c in RAW_COLS if d[c].notna().any()}
    for c, (lo, hi) in bounds.items():
        d[c] = d[c].clip(lo, hi)
    return d, bounds


def build_features(d):
    f = pd.DataFrame(index=d.index)
    for c in RAW_COLS:
        f[c] = d[c]
        f[c + "_missing"] = d[c].isna().astype(int)
    for lag in (1, 6, 24, 48, 72):
        f[f"pm25_lag{lag}"] = d["pm25"].shift(lag)
    for w in (6, 24, 72):
        f[f"pm25_mean{w}"] = d["pm25"].rolling(w, min_periods=max(2, w // 3)).mean()
    f["pm25_std24"] = d["pm25"].rolling(24, min_periods=8).std()
    f["pm25_trend6"] = d["pm25"] - d["pm25"].shift(6)
    f["wind_mean24"] = d["wind_speed"].rolling(24, min_periods=8).mean()
    f["rain_sum24"] = d["rain"].rolling(24, min_periods=8).sum()
    rad = np.deg2rad(d["wind_dir"])
    f["wind_u"], f["wind_v"] = -d["wind_speed"] * np.sin(rad), -d["wind_speed"] * np.cos(rad)
    h, doy, dow = d.index.hour, d.index.dayofyear, d.index.dayofweek
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    f["dow"] = dow
    return f


def chrono_split(index_len, horizon, test_frac=0.2):
    """Return (train_end, test_start). A gap of `horizon` rows keeps training labels from overlapping the test period."""
    test_start = int(index_len * (1 - test_frac))
    return test_start - horizon, test_start


def _metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def train_and_evaluate(df, out_dir=None, thresholds=None):
    d, _ = clean(df)
    n = len(d)
    # outlier bounds fit on the training span only, then applied to everything
    tr_end0, _ = chrono_split(n, max(HORIZONS))
    _, bounds = clean(df.iloc[:tr_end0])
    d, _ = clean(df, bounds=bounds)
    X = build_features(d)
    medians = None
    models, report = {}, {"data_source": df.attrs.get("source", "UNKNOWN"), "horizons": {}}
    cut = (thresholds or DEFAULT_THRESHOLDS)["High"]
    for h in HORIZONS:
        y = d["pm25"].shift(-h)
        tr_end, te_start = chrono_split(len(d), h)
        ok = (y.notna() & X["pm25_lag72"].notna()).values
        pos = np.arange(len(d))
        tr, te = np.where(ok & (pos < tr_end))[0], np.where(ok & (pos >= te_start))[0]
        medians = X.iloc[tr].median()
        m = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=300, random_state=0)
        m.fit(X.iloc[tr].fillna(medians), y.iloc[tr])
        pred = m.predict(X.iloc[te].fillna(medians))
        base_p = X["pm25"].iloc[te].fillna(medians["pm25"]).values
        base_m = X["pm25_mean24"].iloc[te].fillna(medians["pm25_mean24"]).values
        yt = y.iloc[te].values
        res = {"model": _metrics(yt, pred), "baseline_persistence": _metrics(yt, base_p),
               "baseline_24h_mean": _metrics(yt, base_m), "n_train": int(len(tr)), "n_test": int(len(te)),
               "test_period": [str(d.index[te.min()]), str(d.index[te.max()])]}
        res["model_beats_best_baseline_on_MAE"] = bool(res["model"]["MAE"] < min(
            res["baseline_persistence"]["MAE"], res["baseline_24h_mean"]["MAE"]))
        res["high_alert_recall"] = float(((pred >= cut) & (yt >= cut)).sum() / max((yt >= cut).sum(), 1))
        report["horizons"][h] = res
        models[h] = m
    artifact = {"models": models, "bounds": bounds, "medians": medians, "label": SOURCE_LABEL}
    if out_dir:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, out / "pm25_models.joblib")
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
    return artifact, report


def forecast_latest(artifact, df, thresholds=None):
    """Forecast from the newest row. Missing inputs are imputed and flagged, never hidden."""
    d, _ = clean(df, bounds=artifact["bounds"])
    X = build_features(d)
    row = X.iloc[[-1]]
    warnings = [c.replace("_missing", "") for c in row.columns if c.endswith("_missing") and row[c].iloc[0] == 1]
    xr = row.fillna(artifact["medians"])
    out = []
    for h, m in artifact["models"].items():
        v = float(m.predict(xr)[0])
        out.append({"horizon_h": h, "pm25_ugm3": round(v, 1), "category": classify(v, thresholds),
                    "kind": "predicted", "label": f"{artifact['label']} PREDICTION"})
    return {"as_of": str(d.index[-1]), "missing_inputs": warnings, "forecasts": out}
