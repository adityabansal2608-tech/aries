/* VayuCommand progress & activity indicator
   - Thin progress bar at the top of the page while anything is loading.
   - Small "What is running" panel (bottom-left) listing live tasks with a label,
     elapsed time and, where the total is known, a real determinate bar.
   - Every fetch() is tracked automatically, so existing code needs no changes.
   - VCProgress.begin()/group()/job() are available for explicit, determinate progress. */
(function () {
  'use strict';
  if (window.VCProgress) return;

  var SHOW_AFTER_MS = 350;      // do not flash the panel for very quick calls
  var SLOW_AFTER_MS = 8000;     // show the "still working" hint after this
  var tasks = new Map();
  var seq = 0;
  var groupDepth = 0;
  var trickle = 0;              // 0..1 for the indeterminate top bar
  var trickleTimer = null;
  var tickTimer = null;
  var hideBarTimer = null;
  var bar = null, panel = null;

  /* ---------- styles ---------- */
  var css = '' +
    '#vc-topbar{position:fixed;left:0;top:0;height:3px;width:100%;z-index:2147483000;pointer-events:none;opacity:0;transition:opacity .25s}' +
    '#vc-topbar.on{opacity:1}' +
    '#vc-topbar i{display:block;height:100%;width:100%;transform-origin:0 50%;transform:scaleX(0);transition:transform .25s ease-out;' +
      'background:linear-gradient(90deg,#0f938c,#34d399,#fbbf24);background-size:200% 100%;animation:vcShimmer 1.2s linear infinite;box-shadow:0 0 8px rgba(15,147,140,.6)}' +
    '#vc-topbar.err i{background:#dc2626;box-shadow:0 0 8px rgba(220,38,38,.7);animation:none}' +
    '@keyframes vcShimmer{to{background-position:-200% 0}}' +
    '#vc-activity{position:fixed;left:14px;bottom:14px;z-index:2147482990;width:min(330px,calc(100vw - 28px));display:none;font:12px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif;' +
      'color:#e8f0fa;background:rgba(11,24,48,.94);border:1px solid rgba(255,255,255,.12);border-radius:14px;box-shadow:0 10px 30px rgba(0,0,0,.35);padding:10px 12px;backdrop-filter:blur(6px)}' +
    '#vc-activity.on{display:block;animation:vcPop .2s ease-out}' +
    '@keyframes vcPop{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}' +
    '#vc-activity .vc-h{display:flex;align-items:center;justify-content:space-between;font-weight:800;font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:#7dd3c8;margin-bottom:6px}' +
    '#vc-activity .vc-row{padding:5px 0;border-top:1px solid rgba(255,255,255,.07)}' +
    '#vc-activity .vc-row:first-of-type{border-top:0}' +
    '#vc-activity .vc-line{display:flex;align-items:center;gap:8px}' +
    '#vc-activity .vc-label{flex:1;min-width:0;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}' +
    '#vc-activity .vc-time{font-variant-numeric:tabular-nums;color:#9fb3c8;font-size:11px}' +
    '#vc-activity .vc-sub{margin:3px 0 0 24px;color:#9fb3c8;font-size:11px}' +
    '#vc-activity .vc-spin{width:14px;height:14px;border-radius:50%;border:2px solid rgba(125,211,200,.25);border-top-color:#34d399;animation:vcSpin .8s linear infinite;flex:none}' +
    '#vc-activity .vc-ok{width:14px;height:14px;flex:none;color:#34d399;text-align:center;font-weight:900}' +
    '#vc-activity .vc-bad{width:14px;height:14px;flex:none;color:#f87171;text-align:center;font-weight:900}' +
    '@keyframes vcSpin{to{transform:rotate(360deg)}}' +
    '#vc-activity .vc-track{height:5px;border-radius:5px;background:rgba(255,255,255,.12);margin:6px 0 0 24px;overflow:hidden}' +
    '#vc-activity .vc-fill{height:100%;border-radius:5px;background:linear-gradient(90deg,#0f938c,#34d399);transition:width .3s ease}' +
    '#vc-activity .vc-ind .vc-fill{width:40%!important;animation:vcSlide 1.1s ease-in-out infinite}' +
    '@keyframes vcSlide{0%{margin-left:-40%}100%{margin-left:100%}}' +
    '/* reusable inline progress bar for panels */' +
    '.vc-bar{height:8px;border-radius:8px;background:rgba(100,116,139,.22);overflow:hidden}' +
    '.vc-bar>span{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#0f938c,#34d399);transition:width .4s ease}' +
    '.vc-bar.ind>span{width:35%!important;animation:vcSlide 1.1s ease-in-out infinite}' +
    '.vc-btn-busy{position:relative;pointer-events:none;opacity:.75}' +
    '.vc-btn-busy::after{content:"";display:inline-block;width:11px;height:11px;margin-left:8px;vertical-align:-2px;border-radius:50%;border:2px solid currentColor;border-right-color:transparent;animation:vcSpin .7s linear infinite}' +
    '@media (prefers-reduced-motion:reduce){#vc-topbar i,#vc-activity .vc-spin,.vc-bar.ind>span,#vc-activity .vc-ind .vc-fill{animation-duration:2.4s}}';

  function ensureDom() {
    if (bar && panel) return;
    if (!document.body) return;
    var st = document.createElement('style');
    st.id = 'vc-progress-style';
    st.textContent = css;
    document.head.appendChild(st);
    bar = document.createElement('div');
    bar.id = 'vc-topbar';
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-label', 'Loading');
    bar.innerHTML = '<i></i>';
    document.body.appendChild(bar);
    panel = document.createElement('div');
    panel.id = 'vc-activity';
    panel.setAttribute('role', 'status');
    panel.setAttribute('aria-live', 'polite');
    document.body.appendChild(panel);
  }

  /* ---------- helpers ---------- */
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function fmt(ms) { var s = Math.floor(ms / 1000); return s < 60 ? s + 's' : Math.floor(s / 60) + 'm ' + ('0' + (s % 60)).slice(-2) + 's'; }
  function now() { return Date.now(); }
  function running() { var out = []; tasks.forEach(function (t) { if (t.state === 'run') out.push(t); }); return out; }

  /* ---------- top bar ---------- */
  function barFraction() {
    var det = running().filter(function (t) { return t.total > 0; });
    if (det.length) {
      var f = det.reduce(function (a, t) { return a + Math.min(1, t.done / t.total); }, 0) / det.length;
      return Math.max(0.06, Math.min(0.97, f));
    }
    return trickle;
  }
  function paintBar() {
    ensureDom(); if (!bar) return;
    var active = running().length > 0;
    var fill = bar.firstChild;
    if (active) {
      clearTimeout(hideBarTimer);
      bar.classList.remove('err');
      bar.classList.add('on');
      fill.style.transform = 'scaleX(' + barFraction() + ')';
      bar.setAttribute('aria-valuenow', Math.round(barFraction() * 100));
      if (!trickleTimer) {
        trickle = Math.max(trickle, 0.08);
        trickleTimer = setInterval(function () {
          trickle += (0.92 - trickle) * 0.07;
          paintBar();
        }, 250);
      }
    } else {
      if (trickleTimer) { clearInterval(trickleTimer); trickleTimer = null; }
      fill.style.transform = 'scaleX(1)';
      hideBarTimer = setTimeout(function () {
        bar.classList.remove('on');
        setTimeout(function () { if (!running().length) { fill.style.transform = 'scaleX(0)'; trickle = 0; bar.classList.remove('err'); } }, 300);
      }, 220);
    }
  }

  /* ---------- activity panel ---------- */
  function render() {
    ensureDom(); if (!panel) return;
    var t0 = now();
    var list = [];
    tasks.forEach(function (t) {
      if (t.hidden && t.state === 'run') return;           // grouped network call: represented by its group row
      if (t.state === 'run' && t.total === 0 && t0 - t.start < SHOW_AFTER_MS) return;
      if (t.state === 'done' && t.quiet) return;
      list.push(t);
    });
    if (!list.length) { panel.classList.remove('on'); return; }
    var runN = list.filter(function (t) { return t.state === 'run'; }).length;
    var shown = list.slice(-5);
    var more = list.length - shown.length;
    var html = '<div class="vc-h"><span>' + (runN ? 'Working · ' + runN + ' running' : 'Finished') + '</span></div>';
    shown.forEach(function (t) {
      var el = t0 - t.start;
      var icon = t.state === 'run' ? '<span class="vc-spin"></span>' : t.state === 'done' ? '<span class="vc-ok">✓</span>' : '<span class="vc-bad">✕</span>';
      var label = t.label + (t.total > 0 && t.state === 'run' ? ' (' + t.done + '/' + t.total + ')' : '');
      html += '<div class="vc-row"><div class="vc-line">' + icon + '<span class="vc-label" title="' + esc(label) + '">' + esc(label) + '</span><span class="vc-time">' + fmt((t.end || t0) - t.start) + '</span></div>';
      if (t.state === 'run') {
        var det = t.total > 0 || t.pct != null;
        var pct = t.pct != null ? t.pct : (t.total > 0 ? Math.round(100 * Math.min(1, t.done / t.total)) : 0);
        html += '<div class="vc-track' + (det ? '' : ' vc-ind') + '"><div class="vc-fill" style="width:' + pct + '%"></div></div>';
        var sub = t.detail || (el > SLOW_AFTER_MS && t.hint ? 'Still working… ' + t.hint : (el > SLOW_AFTER_MS ? 'Still working… the server is taking longer than usual' : ''));
        if (sub) html += '<div class="vc-sub">' + esc(sub) + '</div>';
      } else if (t.msg) {
        html += '<div class="vc-sub">' + esc(t.msg) + '</div>';
      }
      html += '</div>';
    });
    if (more > 0) html += '<div class="vc-sub" style="margin-left:0">+' + more + ' more</div>';
    panel.innerHTML = html;
    panel.classList.add('on');
  }
  function startTick() {
    if (tickTimer) return;
    tickTimer = setInterval(function () {
      render();
      if (!running().length && !Array.from(tasks.values()).length) { clearInterval(tickTimer); tickTimer = null; }
    }, 500);
  }
  function refresh() { paintBar(); render(); startTick(); }

  /* ---------- task API ---------- */
  function begin(label, opts) {
    opts = opts || {};
    var id = ++seq;
    var t = { id: id, label: label, start: now(), end: 0, state: 'run', total: opts.total || 0, done: 0, pct: null, detail: '', hint: opts.hint || '', hidden: !!opts.hidden, quiet: !!opts.quiet, msg: '' };
    tasks.set(id, t);
    setTimeout(render, SHOW_AFTER_MS + 20);
    refresh();
    var finished = false;
    function finish(state, msg, keepMs) {
      if (finished) return; finished = true;
      t.state = state; t.end = now(); t.msg = msg || '';
      refresh();
      setTimeout(function () { tasks.delete(id); refresh(); }, keepMs);
    }
    return {
      tick: function (detail) { t.done++; if (detail) t.detail = detail; refresh(); },
      set: function (done, total, detail) { if (total != null) t.total = total; t.done = done; if (detail != null) t.detail = detail; refresh(); },
      percent: function (p, detail) { t.pct = Math.max(0, Math.min(100, p)); if (detail != null) t.detail = detail; refresh(); },
      detail: function (d) { t.detail = d; render(); },
      label: function (l) { t.label = l; render(); },
      done: function (msg) { finish('done', msg, t.quiet || t.hidden ? 0 : 1200); },
      fail: function (msg) {
        finish('fail', msg, t.hidden ? 0 : 5000);
        ensureDom(); if (bar && !t.hidden) { bar.classList.add('err'); }
      }
    };
  }

  /* A group row for a batch of parallel calls (e.g. loading nine live feeds).
     While open, plain network tasks are folded into this one row. */
  function group(label, total) {
    groupDepth++;
    var h = begin(label, { total: total });
    var closed = false;
    var failed = [];
    return {
      tick: function (detail, ok) { if (ok === false) failed.push(detail); h.tick(detail ? (ok === false ? detail + ' unavailable' : detail) : ''); },
      end: function (msg) {
        if (closed) return; closed = true; groupDepth = Math.max(0, groupDepth - 1);
        if (failed.length) h.done((msg || 'Loaded') + ' · ' + failed.length + ' feed(s) unavailable: ' + failed.join(', '));
        else h.done(msg || 'Loaded');
      }
    };
  }

  /* Poll a backend background job and show real progress until it ends.
     getJob(): Promise<job>; map(job) -> {running,total,done,pct,label,detail,ok,message} */
  var jobs = {};
  function job(key, label, getJob, map, onFinish, everyMs) {
    if (jobs[key]) return jobs[key];
    var h = begin(label, { total: 0 });
    var stopped = false;
    function stop(ok, msg) {
      if (stopped) return; stopped = true; delete jobs[key];
      ok ? h.done(msg) : h.fail(msg);
      if (onFinish) { try { onFinish(ok, msg); } catch (_) {} }
    }
    function poll() {
      if (stopped) return;
      getJob().then(function (j) {
        var m = map(j) || {};
        if (m.label) h.label(m.label);
        if (m.total > 0) h.set(m.done || 0, m.total, m.detail); else if (m.pct != null) h.percent(m.pct, m.detail); else h.detail(m.detail || '');
        if (m.running) setTimeout(poll, everyMs || 2000); else stop(m.ok !== false, m.message || '');
      }).catch(function (e) { stop(false, (e && e.message) || 'Lost contact with the server'); });
    }
    jobs[key] = { stop: stop };
    poll();
    return jobs[key];
  }

  /* Put a spinner on a button while a promise runs. */
  function busy(btn, promise) {
    if (!btn) return promise;
    btn.classList.add('vc-btn-busy'); btn.setAttribute('aria-busy', 'true');
    var off = function () { btn.classList.remove('vc-btn-busy'); btn.removeAttribute('aria-busy'); };
    Promise.resolve(promise).then(off, off);
    return promise;
  }

  /* ---------- automatic fetch tracking ---------- */
  var RULES = [
    [/^\/api\/auth\/login/, 'Signing in'],
    [/^\/api\/auth\/me/, 'Checking your session'],
    [/^\/api\/regional\/airshed/, 'Fetching Delhi-NCR air data (OpenAQ · CAMS · WAQI)', 'live providers can be slow'],
    [/^\/api\/regional\/wind\/history/, 'Loading wind history'],
    [/^\/api\/regional\/wind/, 'Fetching wind & dispersion data'],
    [/^\/api\/regional\/evidence-assessment/, 'Building seven-factor evidence for this point', 'combining satellite, fire, wind and station data'],
    [/^\/api\/regional\/evidence-alert/, 'Sending evidence alert to the officer'],
    [/^\/api\/regional\/sentinel5p/, 'Requesting Sentinel-5P satellite samples', 'satellite queries can take up to a minute'],
    [/^\/api\/regional\/openaq-refresh/, 'Refreshing OpenAQ station readings', 'contacting many stations'],
    [/^\/api\/regional\/openaq-network/, 'Loading OpenAQ station network'],
    [/^\/api\/aai\/collect/, 'Starting AAI history collection'],
    [/^\/api\/aai\/train/, 'Starting AAI model training'],
    [/^\/api\/aai\/forecast/, 'Running AAI forecast'],
    [/^\/api\/aai\/benchmark/, 'Loading AAI benchmark'],
    [/^\/api\/aai\/status/, 'Checking AAI status'],
    [/^\/api\/dwarka-model\/forecast/, 'Running Dwarka forecast model'],
    [/^\/api\/dwarka-model/, 'Checking Dwarka model'],
    [/^\/api\/reports\/[^/]+\/analyse/, 'Analysing complaint evidence', 'the analysis can take a little while'],
    [/^\/api\/reports\/[^/]+\/(verify|assign|resolve|label-source)/, 'Updating complaint'],
    [/^\/api\/reports\/[^/]+\/analysis/, 'Loading complaint analysis'],
    [/^\/api\/reports/, 'Loading citizen reports'],
    [/^\/api\/complaint-intelligence/, 'Loading complaint intelligence'],
    [/^\/api\/tasks\/[^/]+\/submit/, 'Uploading task proof', 'photo uploads depend on your connection'],
    [/^\/api\/tasks\/[^/]+\/(assign|accept|start|verify)/, 'Updating field task'],
    [/^\/api\/team/, 'Loading inspector list'],
    [/^\/api\/tasks/, 'Loading field tasks'],
    [/^\/api\/aeris\/events/, 'Syncing audit log'],
    [/^\/api\/aeris\/config/, 'Loading workspace settings'],
    [/^\/api\/notify\/alert/, 'Sending notification'],
    [/^\/api\/notify|^\/api\/notifications/, 'Checking notification channels'],
    [/^\/api\/(zones|forecast|dashboard|attribution|impact|plans|sensors|connectors|core|audit|meta|world|demo|ingest)/, 'Loading data from server'],
    [/^\/api\//, 'Talking to the server']
  ];
  var EXT = [
    [/osrm|routing\.openstreetmap|valhalla|graphhopper/i, 'Finding routes'],
    [/overpass/i, 'Reading roads, parks & lighting (OpenStreetMap)', 'OpenStreetMap servers can be busy'],
    [/open-meteo/i, 'Fetching live weather & air quality'],
    [/nominatim|photon|geocod/i, 'Searching for the place'],
    [/waqi|aqicn/i, 'Fetching WAQI air quality']
  ];
  function describe(url, method, init) {
    var u;
    try { u = new URL(url, location.href); } catch (_) { return { skip: true }; }
    var path = u.pathname;
    if (/stream|event-stream|\/health$/i.test(path)) return { skip: true };
    if (/^\/api\/media\//.test(path)) return { skip: true };
    if (init && init.headers) {
      var h = init.headers; var get = function (k) { return h.get ? h.get(k) : (h[k] || h[k.toLowerCase()]); };
      if (get('X-VC-Silent') || /event-stream/.test(get('Accept') || '')) return { skip: true };
    }
    if (u.origin === location.origin) {
      if (path.indexOf('/api/') !== 0) return { skip: true };
      for (var i = 0; i < RULES.length; i++) if (RULES[i][0].test(path)) return { label: RULES[i][1], hint: RULES[i][2] || '' };
      return { label: 'Talking to the server' };
    }
    for (var j = 0; j < EXT.length; j++) if (EXT[j][0].test(u.hostname + u.pathname)) return { label: EXT[j][1], hint: EXT[j][2] || '' };
    return { label: 'Loading data from ' + u.hostname };
  }

  var nativeFetch = window.fetch ? window.fetch.bind(window) : null;
  if (nativeFetch) {
    window.fetch = function (input, init) {
      var url = typeof input === 'string' ? input : (input && input.url) || String(input);
      var method = ((init && init.method) || (input && input.method) || 'GET').toUpperCase();
      var d = describe(url, method, init);
      if (d.skip) return nativeFetch(input, init);
      var t = begin(d.label, { hint: d.hint, hidden: groupDepth > 0 });
      var p;
      try { p = nativeFetch(input, init); } catch (e) { t.fail('Request could not start'); throw e; }
      return p.then(function (r) {
        if (r.ok) t.done(); else t.fail(r.status + ' ' + (r.statusText || 'error'));
        return r;
      }, function (e) {
        t.fail(e && e.name === 'AbortError' ? 'Cancelled' : 'Network problem — check your connection');
        throw e;
      });
    };
  }

  window.addEventListener('load', function () { ensureDom(); });
  if (document.readyState !== 'loading') ensureDom(); else document.addEventListener('DOMContentLoaded', ensureDom);

  window.VCProgress = { begin: begin, group: group, job: job, busy: busy, _tasks: tasks };
})();
