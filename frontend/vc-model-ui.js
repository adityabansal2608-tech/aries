/* VayuCommand model UI - interactive views for model training / benchmark results.
   Replaces raw key/value (JSON-style) dumps with tabs, charts, bars and expandable cards.
   Pure functions return HTML strings; one delegated click/hover handler adds interactivity.
   Exposes: window.VCModelUI = { aaiState, dwarkaStatus, dwarkaResult, trainingRow } */
(function () {
  'use strict';
  if (window.VCModelUI) return;

  var esc = function (v) { return String(v == null ? '' : v).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); };
  var n = function (v, d) { var x = Number(v); return v === null || v === undefined || v === '' || !isFinite(x) ? '\u2014' : x.toFixed(d == null ? 1 : d); };
  var label = function (k) { return String(k || '').replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); }); };
  var pct = function (a, b) { return b > 0 ? Math.max(0, Math.min(100, Math.round(100 * a / b))) : 0; };
  var uid = 0;

  var css = '' +
    '.vm{font-size:12px;color:var(--text-main)}.vm *{box-sizing:border-box}' +
    '.vm-tabs{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 10px}' +
    '.vm-tab{border:1px solid var(--border-subtle);border-radius:999px;padding:6px 12px;font-weight:800;font-size:11px;cursor:pointer;background:transparent;color:var(--text-muted)}' +
    '.vm-tab[aria-selected=true]{background:var(--accent,#0f938c);color:#fff;border-color:transparent}' +
    '.vm-pane{display:none}.vm-pane.on{display:block}' +
    '.vm-card{border:1px solid var(--border-subtle);border-radius:14px;padding:12px;background:var(--bg-card-solid,transparent)}' +
    '.vm-grid{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}' +
    '.vm-muted{color:var(--text-muted)}.vm-b{font-weight:800}.vm-mono{font-variant-numeric:tabular-nums}' +
    '.vm-badge{display:inline-block;border-radius:999px;padding:2px 9px;font-size:10px;font-weight:800;background:rgba(100,116,139,.2)}' +
    '.vm-ok{background:rgba(16,185,129,.2);color:#10b981}.vm-warn{background:rgba(245,158,11,.2);color:#d97706}.vm-bad{background:rgba(239,68,68,.2);color:#ef4444}' +
    '.vm-chip{cursor:pointer;border:1px solid var(--border-subtle);border-radius:12px;padding:8px 10px;text-align:left;background:transparent;color:inherit}' +
    '.vm-chip[aria-pressed=true]{outline:2px solid var(--accent,#0f938c)}' +
    '.vm-bar{height:8px;border-radius:8px;background:rgba(100,116,139,.22);overflow:hidden;position:relative}.vm-bar>i{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#0f938c,#34d399)}' +
    '.vm-bar.base>i{background:#94a3b8}.vm-bar.bad>i{background:#ef4444}.vm-bar.best>i{background:linear-gradient(90deg,#16a34a,#4ade80)}' +
    '.vm-row{display:grid;grid-template-columns:130px 1fr 64px;gap:8px;align-items:center;margin:5px 0}' +
    '.vm table{width:100%;border-collapse:collapse}.vm th,.vm td{padding:5px 6px;text-align:left;border-bottom:1px solid var(--border-subtle)}' +
    '.vm th[data-vm-sort]{cursor:pointer;user-select:none}' +
    '.vm details{border:1px solid var(--border-subtle);border-radius:12px;padding:8px 10px;margin:6px 0}.vm summary{cursor:pointer;font-weight:800}' +
    '.vm-tip{position:absolute;pointer-events:none;background:rgba(11,24,48,.95);color:#e8f0fa;border-radius:8px;padding:5px 8px;font-size:11px;white-space:nowrap;display:none;z-index:5}' +
    '.vm-steps{max-height:170px;overflow:auto;margin:6px 0 0;padding:0;list-style:none}.vm-steps li{padding:3px 0;border-top:1px solid var(--border-subtle)}' +
    '.vm-input{border:1px solid var(--border-subtle);border-radius:10px;padding:6px 9px;background:transparent;color:inherit;width:100%;max-width:260px}';
  function ensureCss() {
    if (document.getElementById('vm-css') || !document.head) return;
    var s = document.createElement('style'); s.id = 'vm-css'; s.textContent = css; document.head.appendChild(s);
  }

  function bar(value, max, cls) { return '<div class="vm-bar ' + (cls || '') + '"><i style="width:' + pct(value, max) + '%"></i></div>'; }
  function badge(text, kind) { return '<span class="vm-badge ' + (kind ? 'vm-' + kind : '') + '">' + esc(text) + '</span>'; }
  function tabs(id, items) {
    return '<div class="vm-tabs" role="tablist" data-vm-tabs="' + id + '">' + items.map(function (t, i) {
      return '<button type="button" class="vm-tab" role="tab" data-vm-tab="' + t.key + '" aria-selected="' + (i === 0) + '">' + esc(t.title) + '</button>';
    }).join('') + '</div>' + items.map(function (t, i) {
      return '<div class="vm-pane' + (i === 0 ? ' on' : '') + '" data-vm-pane="' + t.key + '">' + t.html + '</div>';
    }).join('');
  }
  function statusKind(s) { s = String(s || ''); return /complete|promoted|ok|fresh|available|done|ready/.test(s) ? 'ok' : (/error|fail|bad|stale/.test(s) ? 'bad' : 'warn'); }
  function fmtTime(sec) { sec = Math.round(Number(sec) || 0); return sec >= 60 ? Math.floor(sec / 60) + 'm ' + (sec % 60) + 's' : sec + 's'; }

  /* ---------- live training progress row (real processed/total from the backend) ---------- */
  function trainingRow(t) {
    t = t || {};
    var running = ['queued', 'running'].indexOf(t.status) >= 0;
    var total = Number(t.total) || 0, done = Number(t.processed) || 0;
    var p = total > 0 ? pct(done, total) : null;
    var tail = (t.steps || []).slice(-4).reverse().map(function (s) { return '<li class="vm-muted">' + (s.status === 'error' ? '\u2715 ' : s.status === 'skipped' ? '\u2013 ' : '\u2713 ') + esc(s.label) + '</li>'; }).join('');
    var where = t.current_horizon ? '+' + t.current_horizon + 'h' + (t.current_model ? ' \u00b7 ' + label(t.current_model) : '') : label(t.stage || '');
    return '<div class="vm" style="display:grid;gap:6px"><div style="display:flex;justify-content:space-between;font-weight:800"><span>Training and validating AAI models</span>' +
      '<span class="vm-muted">' + (running ? (p != null ? p + '%' : 'running') : esc(t.status || 'idle')) + '</span></div>' +
      '<div class="vc-bar' + (running && p == null ? ' ind' : '') + '"><span style="width:' + (running ? (p == null ? 35 : p) : 100) + '%' + (!running && t.status === 'error' ? ';background:#dc2626' : '') + '"></span></div>' +
      '<div class="vm-muted" style="font-size:11px">' + (total ? 'Step ' + Math.min(done, total) + ' of ' + total + ' \u00b7 ' : '') + esc(where) + (t.elapsed_seconds ? ' \u00b7 ' + fmtTime(t.elapsed_seconds) : '') + '</div>' +
      '<div class="vm-muted" style="font-size:11px">' + esc(t.message || '') + '</div>' + (tail ? '<ul class="vm-steps">' + tail + '</ul>' : '') + '</div>';
  }

  /* ---------- AAI state: training results, collection, readiness, models ---------- */
  function candidateChart(r) {
    var rows = (r.candidate_scores || []).slice();
    var max = Math.max.apply(null, rows.map(function (x) { return x.mae; }).concat([r.persistence_mae || 0, 1]));
    var best = rows.length ? Math.min.apply(null, rows.map(function (x) { return x.mae; })) : null;
    var html = '<div class="vm-row"><span class="vm-muted">Persistence (baseline)</span>' + bar(r.persistence_mae, max, 'base') + '<span class="vm-mono">' + n(r.persistence_mae, 2) + '</span></div>';
    html += rows.map(function (x) {
      return '<div class="vm-row"><span>' + esc(label(x.model)) + (x.mae === best ? ' \u2605' : '') + '</span>' + bar(x.mae, max, x.mae === best ? 'best' : '') + '<span class="vm-mono">' + n(x.mae, 2) + '</span></div>';
    }).join('');
    return html + '<div class="vm-muted" style="margin-top:4px">Validation MAE in \u00b5g/m\u00b3 \u2014 shorter bar is better.</div>';
  }
  function trainingPane(job, last) {
    var results = (job && job.results && job.results.length ? job.results : (last && last.results) || []);
    if (!results.length) {
      return '<p class="vm-muted">' + esc((job && job.message) || 'No training run has produced results yet. Use "Train / validate" after history is collected.') + '</p>';
    }
    var id = 'h' + (++uid);
    var chips = results.map(function (r, i) {
      var kind = r.status === 'insufficient_data' ? 'warn' : (r.promoted ? 'ok' : '');
      return '<button type="button" class="vm-chip" data-vm-pick="' + id + ':' + i + '" aria-pressed="' + (i === 0) + '"><div class="vm-b">+' + esc(r.horizon_hours) + 'h</div><div>' +
        badge(r.status === 'insufficient_data' ? 'Not enough data' : (r.promoted ? 'Promoted' : 'Not promoted'), kind) + '</div>' +
        (r.baseline_gain_pct != null ? '<div class="vm-muted">' + n(r.baseline_gain_pct, 1) + '% vs baseline</div>' : '') + '</button>';
    }).join('');
    var details = results.map(function (r, i) {
      if (r.status === 'insufficient_data') {
        return '<div class="vm-card vm-pane' + (i === 0 ? ' on' : '') + '" data-vm-view="' + id + ':' + i + '"><div class="vm-b">+' + esc(r.horizon_hours) + 'h \u2014 not enough data</div><p class="vm-muted">' + esc(r.reason || '') + '</p>' +
          '<div class="vm-row"><span>Training rows</span>' + bar(r.train_rows, 1500) + '<span class="vm-mono">' + esc(r.train_rows) + '</span></div>' +
          '<div class="vm-row"><span>Validation rows</span>' + bar(r.validation_rows, 400) + '<span class="vm-mono">' + esc(r.validation_rows) + '</span></div></div>';
      }
      return '<div class="vm-card vm-pane' + (i === 0 ? ' on' : '') + '" data-vm-view="' + id + ':' + i + '"><div class="vm-b" style="margin-bottom:6px">+' + esc(r.horizon_hours) + 'h \u2014 best: ' + esc(label(r.best_candidate)) + ' ' + badge(r.promoted ? 'Promoted' : 'Not promoted', r.promoted ? 'ok' : 'warn') + '</div>' +
        candidateChart(r) + '<p class="vm-muted" style="margin:8px 0 0">' + esc(r.promotion_reason || '') + '</p>' +
        '<div class="vm-muted">' + esc(r.train_rows) + ' train rows \u00b7 ' + esc(r.validation_rows) + ' validation rows \u00b7 ' + esc(r.validation_stations) + ' validation station(s)</div></div>';
    }).join('');
    var steps = (job && job.steps || []).length ? '<details><summary>Run log (' + job.steps.length + ' steps)</summary><ul class="vm-steps">' + job.steps.map(function (s) {
      return '<li>' + (s.status === 'error' ? '\u2715 ' : s.status === 'skipped' ? '\u2013 ' : '\u2713 ') + esc(s.label) + (s.mae != null ? ' <span class="vm-muted">MAE ' + n(s.mae, 2) + '</span>' : '') + '</li>';
    }).join('') + '</ul></details>' : '';
    return '<div class="vm-grid" style="margin-bottom:10px">' + chips + '</div>' + details + steps;
  }
  function readinessPane(r) {
    r = r || {};
    var hs = r.horizons || [];
    var head = '<p>' + badge(r.ready ? 'Ready to train' : 'Not ready', r.ready ? 'ok' : 'warn') + ' <span class="vm-muted">' + esc(r.explanation || '') + '</span></p>';
    return head + '<div class="vm-grid">' + hs.map(function (h) {
      return '<div class="vm-card"><div class="vm-b">+' + esc(h.horizon_hours) + 'h ' + badge(h.ready ? 'ready' : 'waiting', h.ready ? 'ok' : 'warn') + '</div>' +
        '<div class="vm-muted">Training rows ' + esc(h.train_rows) + ' / ' + esc(r.minimum_training_rows) + '</div>' + bar(h.train_rows, r.minimum_training_rows) +
        '<div class="vm-muted" style="margin-top:6px">Validation rows ' + esc(h.validation_rows) + ' / ' + esc(r.minimum_validation_rows) + '</div>' + bar(h.validation_rows, r.minimum_validation_rows) +
        '<div class="vm-muted" style="margin-top:6px">Validation stations ' + esc(h.validation_stations) + ' / ' + esc(r.minimum_validation_stations) + '</div>' + bar(h.validation_stations, r.minimum_validation_stations) + '</div>';
    }).join('') + '</div>';
  }
  function collectionPane(job, report) {
    job = job || {}; report = report || {};
    var total = Number(job.total) || 0, done = Number(job.processed) || 0;
    var det = (report.details || []);
    var table = det.length ? '<table><thead><tr><th>Station</th><th>Result</th><th>Rows</th></tr></thead><tbody>' + det.map(function (d) {
      return '<tr><td>' + esc(d.station_name || d.location_id) + '</td><td>' + badge(label(d.result_status), d.result_status === 'history_found' ? 'ok' : 'warn') + '</td><td class="vm-mono">' + esc(d.usable_rows) + '</td></tr>';
    }).join('') + '</tbody></table>' : '';
    return '<div class="vm-card" style="margin-bottom:8px"><div class="vm-b">' + esc(label(job.status || 'idle')) + '</div>' + (total ? bar(done, total) + '<div class="vm-muted">' + done + ' of ' + total + ' stations \u00b7 ' + esc(job.rows_saved || 0) + ' rows saved' + (job.failures ? ' \u00b7 ' + esc(job.failures) + ' failed' : '') + '</div>' : '') +
      '<div class="vm-muted">' + esc(job.message || report.message || '') + '</div></div>' + (report.message ? '<p class="vm-muted">' + esc(report.message) + '</p>' : '') + table;
  }
  function modelsPane(active) {
    active = active || {};
    return '<div class="vm-grid">' + [24, 48, 72].map(function (h) {
      var x = active[String(h)];
      if (!x) return '<div class="vm-card"><div class="vm-b">+' + h + 'h</div>' + badge('No active model', 'warn') + '</div>';
      return '<div class="vm-card"><div class="vm-b">+' + h + 'h ' + badge('Champion', 'ok') + '</div><div>' + esc(label(x.model_name)) + '</div>' +
        '<div class="vm-muted">Validation MAE ' + n(x.validation_mae, 2) + ' vs baseline ' + n(x.baseline_mae, 2) + ' (' + n(x.baseline_gain_pct, 1) + '% better)</div>' +
        '<div class="vm-muted">' + esc(x.training_rows) + ' train \u00b7 ' + esc(x.validation_rows) + ' validation rows \u00b7 sklearn ' + esc(x.sklearn_version) + '</div></div>';
    }).join('') + '</div>';
  }
  function aaiState(a, bench) {
    ensureCss(); a = a || {};
    var items = [
      { key: 'train', title: 'Training results', html: trainingPane(a.train_job, a.last_run) },
      { key: 'ready', title: 'Readiness', html: readinessPane(a.training_readiness) },
      { key: 'collect', title: 'Data collection', html: collectionPane(a.collect_job, a.collection_report) },
      { key: 'models', title: 'Active models', html: modelsPane(a.active_models) }
    ];
    if (bench && (bench.metrics_2025 || []).length) items.push({ key: 'bench', title: 'Benchmark', html: dwarkaMetrics(bench.metrics_2025) });
    return '<div class="vm">' + tabs('aai', items) + '</div>';
  }

  /* ---------- Dwarka V2.1 benchmark ---------- */
  function dwarkaMetrics(metrics) {
    var max = Math.max.apply(null, (metrics || []).map(function (m) { return Math.max(+m.baseline_mae || 0, +m.v2_1_mae || +m.mae || 0); }).concat([1]));
    return '<div class="vm-grid">' + (metrics || []).map(function (m) {
      var mae = m.v2_1_mae != null ? m.v2_1_mae : m.mae;
      return '<div class="vm-card"><div class="vm-b">+' + esc(m.horizon_hours) + 'h ' + badge(label(m.chosen_strategy || 'model'), 'ok') + '</div>' +
        '<div class="vm-row" style="grid-template-columns:90px 1fr 54px"><span class="vm-muted">Persistence</span>' + bar(m.baseline_mae, max, 'base') + '<span class="vm-mono">' + n(m.baseline_mae, 1) + '</span></div>' +
        '<div class="vm-row" style="grid-template-columns:90px 1fr 54px"><span class="vm-muted">V2.1 model</span>' + bar(mae, max, 'best') + '<span class="vm-mono">' + n(mae, 1) + '</span></div>' +
        '<div class="vm-muted">' + n(m.mae_improvement_vs_baseline, 1) + ' \u00b5g/m\u00b3 better MAE \u00b7 RMSE ' + n(m.v2_1_rmse, 1) + ' \u00b7 ' + esc(m.test_rows_2025) + ' test rows</div></div>';
    }).join('') + '</div><p class="vm-muted">MAE in \u00b5g/m\u00b3 on held-out 2025 data \u2014 historical evaluation, not a live accuracy guarantee.</p>';
  }
  function dwarkaStatus(d) {
    ensureCss(); d = d || {};
    if (!d || (!d.metrics && !d.model_files)) return '<p class="vm-muted">Model status not loaded yet.</p>';
    var files = d.model_files || {};
    var versionOk = !d.sklearn_trained_version || d.sklearn_trained_version === d.runtime_sklearn_version;
    var head = '<div class="vm-card" style="margin-bottom:10px"><div class="vm-b">NSIT Dwarka V2.1 ' + badge(d.available ? 'All 3 model files found' : 'Model file missing', d.available ? 'ok' : 'bad') + ' ' +
      badge('scikit-learn ' + (d.runtime_sklearn_version || '?') + (versionOk ? ' matches training' : ' \u2260 trained ' + d.sklearn_trained_version), versionOk ? 'ok' : 'bad') + '</div>' +
      '<div class="vm-muted" style="margin-top:4px">' + Object.keys(files).map(function (h) { return '+' + h + 'h ' + (files[h] ? '\u2713' : '\u2715'); }).join(' \u00b7 ') + ' \u00b7 ' + esc(d.training_period || '') + '</div>' +
      (versionOk ? '' : '<p class="vm-bad vm-badge" style="margin-top:6px">Run start.bat again so the pinned requirements are installed, then restart.</p>') + '</div>';
    var val = (d.validation_results || []);
    var byH = {}; val.forEach(function (r) { (byH[r.horizon_hours] = byH[r.horizon_hours] || []).push(r); });
    var valHtml = Object.keys(byH).length ? '<details><summary>Candidate comparison on validation split</summary>' + Object.keys(byH).map(function (h) {
      var rows = byH[h], max = Math.max.apply(null, rows.map(function (r) { return +r.validation_mae || 0; }).concat([1]));
      var best = Math.min.apply(null, rows.map(function (r) { return +r.validation_mae || Infinity; }));
      return '<div class="vm-b" style="margin-top:8px">+' + esc(h) + 'h</div>' + rows.map(function (r) {
        return '<div class="vm-row"><span>' + esc(r.candidate) + (+r.validation_mae === best ? ' \u2605' : '') + '</span>' + bar(r.validation_mae, max, r.candidate === 'persistence' ? 'base' : (+r.validation_mae === best ? 'best' : '')) + '<span class="vm-mono">' + n(r.validation_mae, 2) + '</span></div>';
      }).join('');
    }).join('') + '</details>' : '';
    return '<div class="vm">' + head + dwarkaMetrics(d.metrics) + valHtml + '<p class="vm-muted">' + esc(d.data_source_note || '') + '</p></div>';
  }

  /* ---------- Dwarka forecast result (CSV upload) ---------- */
  function pmBand(v) {
    v = Number(v);
    if (!isFinite(v)) return { name: 'Unknown', c: '#94a3b8' };
    if (v <= 30) return { name: 'Good', c: '#16a34a' };
    if (v <= 60) return { name: 'Satisfactory', c: '#65a30d' };
    if (v <= 90) return { name: 'Moderate', c: '#ca8a04' };
    if (v <= 120) return { name: 'Poor', c: '#ea580c' };
    if (v <= 250) return { name: 'Very Poor', c: '#dc2626' };
    return { name: 'Severe', c: '#7f1d1d' };
  }
  function forecastChart(r) {
    var hist = (r.hourly_history_72h || []).map(function (h, i, a) { return { x: i - (a.length - 1), y: h.pm25, t: h.time_local, kind: 'obs' }; }).filter(function (p) { return p.y != null; });
    var fc = (r.forecasts || []).map(function (f) { return { x: f.horizon_hours, y: f.pm25_forecast_ugm3, t: f.target_time_local, kind: 'fc', h: f.horizon_hours }; });
    var all = hist.concat(fc); if (!all.length) return '<p class="vm-muted">No chart data.</p>';
    var W = 640, H = 220, L = 38, R = 12, T = 12, B = 26;
    var xs = all.map(function (p) { return p.x; }), ys = all.map(function (p) { return p.y; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y1 = Math.max.apply(null, ys) * 1.1 || 1;
    var X = function (v) { return L + (v - x0) / (x1 - x0 || 1) * (W - L - R); }, Y = function (v) { return T + (1 - v / y1) * (H - T - B); };
    var line = hist.map(function (p, i) { return (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1); }).join(' ');
    var last = hist[hist.length - 1];
    var fline = last ? 'M' + X(last.x).toFixed(1) + ' ' + Y(last.y).toFixed(1) + fc.map(function (p) { return ' L' + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1); }).join('') : '';
    var grid = [0, .25, .5, .75, 1].map(function (f) { var v = y1 * f; return '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="currentColor" opacity=".12"/><text x="' + (L - 5) + '" y="' + (Y(v) + 3).toFixed(1) + '" text-anchor="end" font-size="9" fill="currentColor" opacity=".6">' + Math.round(v) + '</text>'; }).join('');
    var ticks = [-72, -48, -24, 0, 24, 48, 72].filter(function (v) { return v >= x0 && v <= x1; }).map(function (v) { return '<text x="' + X(v).toFixed(1) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="9" fill="currentColor" opacity=".6">' + (v > 0 ? '+' + v : v) + 'h</text>'; }).join('');
    var pts = all.map(function (p) {
      return '<circle cx="' + X(p.x).toFixed(1) + '" cy="' + Y(p.y).toFixed(1) + '" r="' + (p.kind === 'fc' ? 5 : 2.5) + '" fill="' + (p.kind === 'fc' ? pmBand(p.y).c : 'transparent') + '" stroke="' + (p.kind === 'fc' ? '#fff' : 'none') + '" data-vm-tip="' + esc((p.kind === 'fc' ? 'Forecast +' + p.h + 'h' : 'Observed') + ' \u00b7 ' + n(p.y, 1) + ' \u00b5g/m\u00b3 \u00b7 ' + (p.t || '')) + '" style="cursor:pointer"/>';
    }).join('');
    return '<div style="position:relative"><svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:auto;color:var(--text-main)" role="img" aria-label="PM2.5 last 72 hours and forecast">' + grid + ticks +
      '<line x1="' + X(0).toFixed(1) + '" x2="' + X(0).toFixed(1) + '" y1="' + T + '" y2="' + (H - B) + '" stroke="currentColor" opacity=".35" stroke-dasharray="4 3"/>' +
      '<path d="' + line + '" fill="none" stroke="#0f938c" stroke-width="2"/><path d="' + fline + '" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 4"/>' + pts + '</svg><div class="vm-tip" data-vm-tipbox></div></div>' +
      '<div class="vm-muted">Solid: observed PM2.5 (last 72 h) \u00b7 dashed: model forecast \u00b7 hover a point for details.</div>';
  }
  function forecastPane(r) {
    var id = 'f' + (++uid);
    var cards = (r.forecasts || []).map(function (f, i) {
      var b = pmBand(f.pm25_forecast_ugm3), d = f.pm25_forecast_ugm3 - f.current_pm25_ugm3;
      return '<button type="button" class="vm-chip" data-vm-pick="' + id + ':' + i + '" aria-pressed="' + (i === 0) + '"><div class="vm-muted">+' + esc(f.horizon_hours) + 'h \u00b7 ' + esc(f.target_time_local) + '</div>' +
        '<div style="font-size:22px;font-weight:900;color:' + b.c + '">' + n(f.pm25_forecast_ugm3, 1) + '<span style="font-size:10px" class="vm-muted"> \u00b5g/m\u00b3</span></div><div>' + esc(b.name) + ' \u00b7 ' + (d >= 0 ? '\u25b2 ' : '\u25bc ') + n(Math.abs(d), 1) + ' vs now</div></button>';
    }).join('');
    var det = (r.forecasts || []).map(function (f, i) {
      return '<div class="vm-card vm-pane' + (i === 0 ? ' on' : '') + '" data-vm-view="' + id + ':' + i + '"><div class="vm-b">+' + esc(f.horizon_hours) + 'h detail</div>' +
        '<div class="vm-muted">Strategy: ' + esc(label(f.strategy)) + (f.strategy === 'blend' ? ' (' + Math.round(f.blend_weight * 100) + '% model + ' + Math.round((1 - f.blend_weight) * 100) + '% current)' : '') + ' \u00b7 model alone: ' + n(f.model_only_pm25_ugm3, 1) + ' \u00b5g/m\u00b3 \u00b7 ' + esc(f.model_name || '') + '</div>' +
        ((f.validation_warnings || []).length ? f.validation_warnings.map(function (w) { return '<div>' + badge('Note', 'warn') + ' ' + esc(w) + '</div>'; }).join('') : '<div class="vm-muted">No input-quality warnings for this horizon.</div>') + '</div>';
    }).join('');
    return '<div class="vm-grid" style="margin-bottom:10px">' + cards + '</div>' + det + '<div class="vm-card" style="margin-top:10px">' + forecastChart(r) + '</div>';
  }
  function pollutantsPane(r) {
    var rows = (r.pollutant_snapshot || []).map(function (p) {
      var ratio = p.value != null && p.recent_7d_median > 0 ? p.value / p.recent_7d_median : null;
      return { name: p.name, value: p.value, med: p.recent_7d_median, unit: p.unit, ratio: ratio };
    });
    var body = rows.map(function (p) {
      var kind = p.ratio == null ? '' : (p.ratio >= 1.75 ? 'bad' : (p.ratio >= 1.35 ? 'warn' : 'ok'));
      return '<tr data-name="' + esc(p.name.toLowerCase()) + '" data-ratio="' + (p.ratio == null ? -1 : p.ratio) + '" data-value="' + (p.value == null ? -1 : p.value) + '"><td>' + esc(p.name) + '</td><td class="vm-mono">' + n(p.value, 2) + ' ' + esc(p.unit) + '</td><td class="vm-mono">' + n(p.med, 2) + '</td><td style="min-width:120px">' + (p.ratio == null ? '<span class="vm-muted">n/a</span>' : bar(Math.min(p.ratio, 2.5), 2.5, kind === 'bad' ? 'bad' : '') + '<span class="vm-mono vm-muted">' + n(p.ratio, 2) + '\u00d7 7-day median</span>') + '</td></tr>';
    }).join('');
    var w = r.weather_snapshot || {};
    var wx = '<div class="vm-grid" style="margin-top:10px">' + [['Humidity', w.relative_humidity_pct, '%'], ['Wind speed', w.wind_speed_mps, 'm/s'], ['Wind direction', w.wind_direction_degrees, '\u00b0'], ['Solar radiation', w.solar_radiation_wm2, 'W/m\u00b2']].map(function (x) {
      return '<div class="vm-card"><div class="vm-muted">' + x[0] + '</div><div class="vm-b" style="font-size:16px">' + n(x[1], 1) + ' ' + x[2] + '</div></div>';
    }).join('') + '</div>';
    return '<input class="vm-input" type="search" placeholder="Filter pollutants\u2026" data-vm-filter style="margin-bottom:8px"/><table data-vm-table><thead><tr><th data-vm-sort="name">Pollutant</th><th data-vm-sort="value">Latest</th><th>7-day median</th><th data-vm-sort="ratio">vs median \u21c5</th></tr></thead><tbody>' + body + '</tbody></table>' + wx;
  }
  function screeningPane(r) {
    var s = r.source_screening || {}, wc = s.wind_context || {};
    var cands = (s.candidates || []).map(function (c) {
      return '<details><summary>' + esc(c.name) + ' ' + badge(label(c.status), c.status === 'signals_elevated' ? 'bad' : (c.status === 'some_signal' ? 'warn' : '')) + ' <span class="vm-muted">' + esc(c.confidence) + '</span></summary>' +
        (c.score != null ? '<div class="vm-row"><span class="vm-muted">Screening score</span>' + bar(c.score, 1, c.score > .6 ? 'bad' : '') + '<span class="vm-mono">' + n(c.score, 2) + '</span></div>' : '') +
        '<p>' + esc(c.interpretation) + '</p><div class="vm-b">Evidence</div>' + (c.evidence || []).map(function (e) {
          return '<div class="vm-muted">\u2022 ' + esc(e.name) + ': ' + n(e.value, 2) + ' ' + esc(e.unit || '') + (e.relative_change_pct != null ? ' (' + (e.relative_change_pct >= 0 ? '+' : '') + n(e.relative_change_pct, 0) + '% vs median)' : '') + ' \u00b7 ' + esc(label(e.status)) + '</div>';
        }).join('') + '<p><span class="vm-b">Officer check:</span> ' + esc(c.officer_check) + '</p><div>' + (c.confirm_with || []).map(function (x) { return badge(x); }).join(' ') + '</div></details>';
    }).join('');
    var na = (s.not_assessable_sources || []).map(function (x) { return '<div class="vm-muted">\u2022 <b>' + esc(x.name) + '</b> \u2014 ' + esc(x.status) + '. Needs: ' + esc((x.needed || []).join('; ')) + '</div>'; }).join('');
    var arrow = wc.direction_degrees != null ? '<svg width="44" height="44" viewBox="-22 -22 44 44" aria-hidden="true"><circle r="20" fill="none" stroke="currentColor" opacity=".25"/><g transform="rotate(' + (Number(wc.direction_degrees) + 180) + ')"><path d="M0 -15 L5 6 L0 2 L-5 6 Z" fill="#0f938c"/></g></svg>' : '';
    return '<div class="vm-card" style="display:flex;gap:10px;align-items:center;margin-bottom:8px">' + arrow + '<div><div class="vm-b">Wind: ' + esc(label(wc.status)) + '</div><div class="vm-muted">' + esc(wc.interpretation || '') + '</div></div></div>' + cands +
      '<details><summary>Not assessable from one station</summary>' + na + '</details><p class="vm-muted">' + esc(s.score_meaning || '') + ' ' + esc((s.explicit_limits || [])[0] || '') + '</p>';
  }
  function workflowPane(r) {
    var steps = r.officer_workflow || []; var id = 'w' + (++uid);
    return '<div class="vm-b" data-vm-wfcount="' + id + '">0 of ' + steps.length + ' steps done</div>' + bar(0, steps.length) + steps.map(function (s) {
      return '<label class="vm-card" style="display:flex;gap:8px;margin-top:6px;cursor:pointer"><input type="checkbox" data-vm-wf="' + id + '" data-total="' + steps.length + '"/><span><b>' + esc(s.step) + '. ' + esc(s.title) + '</b> ' + badge(s.priority, s.priority === 'High' ? 'bad' : '') + ' <span class="vm-muted">' + esc(s.owner) + '</span><br><span class="vm-muted">' + esc(s.why) + '</span><br>' + esc(s.action) + '</span></label>';
    }).join('');
  }
  function qualityPane(r) {
    var fresh = r.freshness;
    var warns = (r.warnings || []).map(function (w) { return '<div>' + badge('Warning', 'warn') + ' ' + esc(w) + '</div>'; }).join('') || '<div>' + badge('No data-quality warnings', 'ok') + '</div>';
    return '<div class="vm-grid"><div class="vm-card"><div class="vm-muted">Freshness</div><div class="vm-b">' + badge(label(fresh), statusKind(fresh)) + '</div><div class="vm-muted">Data age ' + n(r.data_age_minutes, 0) + ' min</div></div>' +
      '<div class="vm-card"><div class="vm-muted">PM2.5 coverage</div><div class="vm-b">' + esc(r.pm25_hourly_observations) + ' / ' + esc(r.hourly_slots) + ' h</div>' + bar(r.pm25_hourly_observations, r.hourly_slots) + '</div>' +
      '<div class="vm-card"><div class="vm-muted">Latest reading</div><div class="vm-b" style="font-size:13px">' + esc(r.latest_pm25_observation_hour_local || '\u2014') + '</div></div></div><div style="margin-top:8px">' + warns + '</div>' +
      ((r.missing_training_columns || []).length ? '<details><summary>' + r.missing_training_columns.length + ' training columns missing in CSV</summary><div class="vm-muted">' + esc(r.missing_training_columns.join(', ')) + '</div></details>' : '') +
      '<p class="vm-muted">' + esc(r.important_note || '') + '</p>';
  }
  function dwarkaResult(r) {
    ensureCss(); if (!r || !r.forecasts) return '<p class="vm-muted">No forecast returned.</p>';
    var cur = r.forecasts[0] ? r.forecasts[0].current_pm25_ugm3 : null, b = pmBand(cur);
    var head = '<div class="vm-card" style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:14px;align-items:center"><div><div class="vm-muted">Current PM2.5 \u00b7 ' + esc(r.as_of_hour_local) + '</div><div style="font-size:26px;font-weight:900;color:' + b.c + '">' + n(cur, 1) + ' <span style="font-size:11px" class="vm-muted">\u00b5g/m\u00b3 \u00b7 ' + esc(b.name) + '</span></div></div><div>' + badge(label(r.freshness), statusKind(r.freshness)) + ' ' + badge(r.station_name) + ' ' + badge('Model ' + r.model_version) + '</div></div>';
    return '<div class="vm">' + head + tabs('dw', [
      { key: 'fc', title: 'Forecast', html: forecastPane(r) }, { key: 'pol', title: 'Pollutants', html: pollutantsPane(r) },
      { key: 'src', title: 'Source screening', html: screeningPane(r) }, { key: 'wf', title: 'Officer workflow', html: workflowPane(r) },
      { key: 'dq', title: 'Data quality' + ((r.warnings || []).length ? ' (' + r.warnings.length + ')' : ''), html: qualityPane(r) }]) + '</div>';
  }

  /* ---------- delegated interactivity ---------- */
  document.addEventListener('click', function (e) {
    var t = e.target.closest ? e.target : e.target.parentElement; if (!t) return;
    var tab = t.closest('[data-vm-tab]');
    if (tab) {
      var root = tab.closest('.vm'), key = tab.getAttribute('data-vm-tab');
      root.querySelectorAll('[data-vm-tab]').forEach(function (b) { b.setAttribute('aria-selected', b === tab ? 'true' : 'false'); });
      root.querySelectorAll('[data-vm-pane]').forEach(function (p) { p.classList.toggle('on', p.getAttribute('data-vm-pane') === key); });
      return;
    }
    var pick = t.closest('[data-vm-pick]');
    if (pick) {
      var v = pick.getAttribute('data-vm-pick'), scope = pick.closest('.vm-pane') || pick.closest('.vm');
      scope.querySelectorAll('[data-vm-pick]').forEach(function (b) { b.setAttribute('aria-pressed', b === pick ? 'true' : 'false'); });
      scope.querySelectorAll('[data-vm-view]').forEach(function (p) { p.classList.toggle('on', p.getAttribute('data-vm-view') === v); });
      return;
    }
    var th = t.closest('[data-vm-sort]');
    if (th) {
      var table = th.closest('table'), tb = table.tBodies[0], k = th.getAttribute('data-vm-sort'), asc = th.getAttribute('data-dir') !== 'asc';
      th.setAttribute('data-dir', asc ? 'asc' : 'desc');
      Array.prototype.slice.call(tb.rows).sort(function (a, b) {
        var x = a.getAttribute('data-' + k), y = b.getAttribute('data-' + k);
        var r = k === 'name' ? x.localeCompare(y) : (parseFloat(x) - parseFloat(y)); return asc ? r : -r;
      }).forEach(function (row) { tb.appendChild(row); });
    }
  });
  document.addEventListener('change', function (e) {
    var c = e.target; if (!c || !c.getAttribute || !c.getAttribute('data-vm-wf')) return;
    var id = c.getAttribute('data-vm-wf'), total = Number(c.getAttribute('data-total')) || 1;
    var done = document.querySelectorAll('[data-vm-wf="' + id + '"]:checked').length;
    var pane = c.closest('.vm-pane'), label_ = pane.querySelector('[data-vm-wfcount]');
    label_.textContent = done + ' of ' + total + ' steps done'; pane.querySelector('.vm-bar>i').style.width = pct(done, total) + '%';
  });
  document.addEventListener('input', function (e) {
    var f = e.target; if (!f || !f.hasAttribute || !f.hasAttribute('data-vm-filter')) return;
    var q = f.value.toLowerCase(); f.parentElement.querySelectorAll('tbody tr').forEach(function (r) { r.style.display = r.getAttribute('data-name').indexOf(q) >= 0 ? '' : 'none'; });
  });
  document.addEventListener('mouseover', function (e) {
    var el = e.target; if (!el || !el.getAttribute || !el.getAttribute('data-vm-tip')) return;
    var box = el.closest('div').querySelector('[data-vm-tipbox]'); if (!box) return;
    var wrap = box.parentElement.getBoundingClientRect(), r = el.getBoundingClientRect();
    box.textContent = el.getAttribute('data-vm-tip'); box.style.display = 'block';
    box.style.left = Math.max(0, Math.min(wrap.width - box.offsetWidth, r.left - wrap.left - box.offsetWidth / 2)) + 'px'; box.style.top = Math.max(0, r.top - wrap.top - 30) + 'px';
  });
  document.addEventListener('mouseout', function (e) {
    var el = e.target; if (!el || !el.getAttribute || !el.getAttribute('data-vm-tip')) return;
    var box = el.closest('div').querySelector('[data-vm-tipbox]'); if (box) box.style.display = 'none';
  });

  window.VCModelUI = { aaiState: aaiState, dwarkaStatus: dwarkaStatus, dwarkaResult: dwarkaResult, trainingRow: trainingRow };
})();
