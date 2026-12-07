"""Impact monitoring: (1) work completion, (2) observed vs frozen-T0 expected, (3) cautious forecast-adjusted DiD vs control zones.
Never claims causation: one treated ward, no randomisation."""
from __future__ import annotations
import numpy as np
from . import forecast as F, sim, world as W
from .core import q

def analyse(zone=None):
    zone = zone or sim.SPIKE_ZONE; clock = W.get_clock(); th = W.thresholds(); i0 = sim.H_HIST; n = int(clock)
    tasks = q("SELECT id,title,category,status,submitted_clock,verified_clock,due_clock,on_time,finding FROM tasks WHERE zone_id=? ORDER BY id", (zone,))
    sub = [t for t in tasks if t["submitted_clock"] is not None]; ver = [t for t in tasks if t["status"] == "verified"]
    work = dict(label="Work completion (human-verified evidence)", total_tasks=len(tasks), submitted=len(sub), verified=len(ver),
                rejected=sum(t["status"] == "rejected" for t in tasks), on_time_pct=round(100 * sum(1 for t in sub if t["on_time"]) / len(sub), 1) if sub else None, timeline=tasks)
    fz = F.frozen_t0_forecast(); exp = lambda z: np.array(F.hourly(fz[z], th)["pred"]); hrs = list(range(-48, n + 1))
    obs = lambda z: W.observed(z)["pm25"].values
    ex_t, ob_t = exp(zone), obs(zone)
    base = dict(zone=zone, clock=clock, work_verification=work, hours=hrs, observed=[round(float(ob_t[i0 + h]), 1) for h in hrs],
                expected=[round(float(ex_t[h]), 1) if 0 <= h <= 72 else None for h in hrs],
                weather=dict(ws=[round(float(W.world().city["ws"].values[i0 + h]), 2) for h in hrs], rh=[round(float(W.world().city["rh"].values[i0 + h]), 1) for h in hrs]),
                data_class="simulated" if W.get_mode() == "demo" else "observed")
    starts = [t["submitted_clock"] for t in ver]
    if not starts:
        return dict(base, environmental=None, estimate=None, verdict="inconclusive", control_zones=[], caveat="No supervisor-verified work yet, so no post-intervention window exists.")
    t0 = int(min(starts)); post = np.arange(t0 + 1, n + 1)
    if len(post) < 6:
        return dict(base, environmental=None, estimate=None, verdict="inconclusive", control_zones=[], caveat="Fewer than 6 post-intervention hours observed.")
    ctrl = [z for z in sim.ZONE_IDS if z != zone and not q("SELECT 1 FROM tasks WHERE zone_id=? LIMIT 1", (z,))]
    res = lambda z: np.log(obs(z)[i0 + post] / np.maximum(exp(z)[post], 1))
    tr = res(zone); cr = np.mean([res(z) for z in ctrl], axis=0); d = tr - cr
    rng = np.random.default_rng(7); bl = 6; nb = int(np.ceil(len(d) / bl)); st = np.arange(max(len(d) - bl + 1, 1))
    boot = np.array([np.concatenate([d[a:a + bl] for a in rng.choice(st, nb)])[:len(d)].mean() for _ in range(1500)])
    est, lo, hi = float(d.mean()), *np.quantile(boot, [.05, .95]); pct = lambda x: round(100 * (np.exp(x) - 1), 1)
    verdict = "positive" if hi < 0 and tr.mean() < 0 else "negative" if lo > 0 and tr.mean() > 0 else "inconclusive"
    return dict(base, control_zones=ctrl, post_window=[int(post[0]), int(post[-1])],
        environmental=dict(label="Environmental change (observed vs frozen pre-action forecast)", treated_vs_expected_pct=pct(float(tr.mean())), control_vs_expected_pct=pct(float(cr.mean()))),
        estimate=dict(label="Estimated effectiveness (forecast-adjusted diff-in-diff, 90% block-bootstrap)", effect_pct=pct(est), ci90_pct=[pct(float(lo)), pct(float(hi))]),
        verdict=verdict, caveat="One treated ward, no randomisation: association, not proof of causation. In demo mode the simulator injects the effect, so this tests the estimator, not real-world efficacy.")
