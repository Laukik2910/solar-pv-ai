/* Solar PV Monitor - web / Android front end for the Solar PV AI backend.
   Works three ways with the same code:
   1. served by the backend (http://<laptop-ip>:8000/)   -> server = this origin
   2. installed as a PWA from that page                   -> same
   3. inside the Android APK (file:// assets)             -> server address entered in Settings  */
"use strict";

// ------------------------------------------------------------------ config & helpers
const $ = (id) => document.getElementById(id);
const store = {
  get: (k, d = "") => { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
const cfg = {
  get server() {
    const s = store.get("server");
    if (s) return s.replace(/\/+$/, "");
    return location.protocol.startsWith("http") ? location.origin : "";
  },
  get key() { return store.get("apiKey"); },
};
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

async function api(path, opts = {}) {
  if (!cfg.server) throw new Error("no-server");
  const res = await fetch(cfg.server + path, {
    ...opts,
    headers: { "Content-Type": "application/json", ...(cfg.key ? { "X-API-Key": cfg.key } : {}), ...(opts.headers || {}) },
  });
  if (res.status === 401) throw new Error("The app key is wrong or missing. Check Settings.");
  if (!res.ok) throw new Error(`Server replied ${res.status}`);
  return res.json();
}

const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "--" : Number(v).toFixed(d));
const timeOf = (iso, withDate = false) => {
  if (!iso) return "--";
  const t = new Date(iso);
  return withDate ? t.toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" })
                  : t.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
};
const ago = (iso) => {
  if (!iso) return "never";
  const s = Math.max(0, Math.round((Date.now() - new Date(iso)) / 1000));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
};

// ------------------------------------------------------------------ state
const state = { devices: [], device: store.get("device"), ws: null, wsRetry: 0, openAlerts: 0,
                lastWindow: null, range: 60, lastAlertId: Number(store.get("lastAlertId", "0")) };

// ------------------------------------------------------------------ navigation
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
function show(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.view === view));
  if (view === "alerts") loadAlerts();
  if (view === "history") loadHistory();
  if (view === "settings") loadSettings();
  Object.values(charts).forEach((c) => c && c.resize());
  window.scrollTo(0, 0);
}

function setConn(text, cls) { const c = $("conn"); c.textContent = text; c.className = `conn ${cls || ""}`; }

// ------------------------------------------------------------------ dial + status
const BAND_COLOR = { Healthy: "--ok", Warning: "--sun", Degraded: "--warn", Critical: "--fault" };
function setDial(score, band) {
  const arc = $("dialArc"), sun = $("dialSun");
  if (score === null || score === undefined) {
    arc.setAttribute("stroke-dasharray", "0 100");
    $("dialScore").textContent = "--"; $("dialBand").textContent = "waiting for data";
    return;
  }
  const t = Math.max(0, Math.min(100, score)) / 100;
  arc.setAttribute("stroke-dasharray", `${t * 100} 100`);
  arc.setAttribute("stroke", css(BAND_COLOR[band] || "--muted"));
  sun.setAttribute("cx", (160 - 130 * Math.cos(Math.PI * t)).toFixed(1));
  sun.setAttribute("cy", (160 - 130 * Math.sin(Math.PI * t)).toFixed(1));
  $("dialScore").textContent = Math.round(score);
  $("dialBand").textContent = band;
}

function renderWindow(w) {
  state.lastWindow = w;
  const line = $("statusLine"), p = w.prediction;
  const map = { "Normal": ["Running normally", ""], "Fault": [p.label, "fault"],
                "Unknown anomaly": ["Unusual behaviour", "unknown"], "Sensor / data problem": ["Sensor or data problem", "data"] };
  const [text, cls] = map[p.status] || [p.label, "unknown"];
  line.textContent = text; line.className = `status-line ${cls}`;
  const conf = p.status === "Sensor / data problem" ? "" : `AI confidence ${Math.round(p.confidence * 100)}%. `;
  $("statusMeta").textContent = `${conf}Anomaly score ${fmt(p.anomaly_score, 2)}${p.is_anomaly ? " (abnormal)" : " (within normal)"}. Analysed ${ago(w.ts)}.`;
  $("statusMeta").dataset.ts = w.ts;
  $("recommendation").textContent = p.recommendation || "";
  $("issues").innerHTML = (p.issues || []).map((i) => `<li>${escapeHtml(i)}</li>`).join("");
  setDial(w.health.score, w.health.band);
  renderProbs(p.probabilities || {});
  if (w.readings.efficiency != null) $("r-eff").textContent = fmt(w.readings.efficiency * 100, 1);
}

function renderProbs(probs) {
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  $("probBars").innerHTML = entries.length ? entries.map(([k, v], i) =>
    `<div class="prob ${i === 0 ? "lead" : ""}"><span>${escapeHtml(k)}</span><div class="bar"><span style="width:${(v * 100).toFixed(1)}%"></span></div><span class="pct">${Math.round(v * 100)}%</span></div>`).join("")
    : `<p class="hint">Not available for this analysis.</p>`;
}

function renderLive(r) {
  if (!r) return;
  $("r-vpv").textContent = fmt(r.Vpv, 1);  $("r-ipv").textContent = fmt(r.Ipv, 2);  $("r-ppv").textContent = fmt(r.Ppv, 1);
  $("r-vac").textContent = fmt(r.Vabc, 1); $("r-iac").textContent = fmt(r.Iabc, 3); $("r-pac").textContent = fmt(r.Pac, 1);
  $("r-freq").textContent = fmt(r.Vf, 2);  $("r-irr").textContent = fmt(r.Irr, 0);  $("r-temp").textContent = fmt(r.Temp, 1);
  if (r.Ppv && r.Pac != null) $("r-eff").textContent = fmt((r.Pac / r.Ppv) * 100, 1);
}

function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

// ------------------------------------------------------------------ status polling
async function refreshStatus() {
  if (!state.device) return;
  try {
    const s = await api(`/api/v1/devices/${encodeURIComponent(state.device)}/status`);
    renderLive(s.live);
    if (s.latest) renderWindow(s.latest);
    else { $("statusLine").textContent = "Collecting first readings"; $("statusLine").className = "status-line idle"; }
    const pct = s.buffer.window_size ? (s.buffer.buffered / s.buffer.window_size) * 100 : 0;
    $("bufferFill").style.width = `${pct}%`;
    $("bufferText").textContent = `Next analysis: ${s.buffer.buffered} of ${s.buffer.window_size} samples collected`;
    $("s-normal").textContent = s.last_24h.normal_share == null ? "--" : Math.round(s.last_24h.normal_share * 100);
    $("s-windows").textContent = s.last_24h.windows;
    $("s-alerts").textContent = s.open_alerts;
    $("s-seen").textContent = ago(s.device.last_seen);
    setBadge(s.open_alerts);
    if (!state.ws || state.ws.readyState !== 1) setConn(s.device.online ? "Online" : "Device offline", s.device.online ? "live" : "off");
    else setConn(s.device.online ? "Live" : "Device offline", s.device.online ? "live" : "off");
  } catch (e) { handleError(e); }
}

function setBadge(n) { state.openAlerts = n; const b = $("alertBadge"); b.hidden = !n; b.textContent = n > 99 ? "99+" : n; }

function handleError(e) {
  if (e.message === "no-server") {
    setConn("No server", "off");
    const h = $("setupHint"); h.hidden = false;
    h.textContent = "Enter the server address in Settings (for example http://192.168.1.10:8000) to connect.";
    return;
  }
  setConn("Server unreachable", "off");
  const h = $("setupHint"); h.hidden = false;
  h.textContent = e.message.includes("key") ? e.message
    : `Can't reach the server at ${cfg.server}. Check that the backend is running and that this phone is on the same Wi-Fi.`;
}

// ------------------------------------------------------------------ devices
async function loadDevices() {
  try {
    state.devices = await api("/api/v1/devices");
    $("setupHint").hidden = true;
  } catch (e) { handleError(e); return; }
  const sel = $("deviceSelect");
  if (!state.devices.length) {
    sel.innerHTML = `<option>No devices</option>`;
    const h = $("setupHint"); h.hidden = false;
    h.textContent = "Connected. No device has sent data yet: power on the ESP32 or start the simulator.";
    setConn("Waiting for device", "");
    return;
  }
  if (!state.devices.some((d) => d.id === state.device)) state.device = state.devices[0].id;
  sel.innerHTML = state.devices.map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name || d.id)}${d.online ? "" : " (offline)"}</option>`).join("");
  sel.value = state.device;
  store.set("device", state.device);
  connectWs();
  refreshStatus();
}
$("deviceSelect").addEventListener("change", (e) => {
  state.device = e.target.value; store.set("device", state.device);
  resetLiveCharts(); connectWs(); refreshStatus(); seedHealthLive();
  if ($("view-alerts").classList.contains("active")) loadAlerts();
  if ($("view-history").classList.contains("active")) loadHistory();
});

// ------------------------------------------------------------------ websocket
function connectWs() {
  if (state.ws) { state.ws.onclose = null; state.ws.close(); }
  if (!cfg.server || !state.device) return;
  const url = `${cfg.server.replace(/^http/, "ws")}/ws/devices/${encodeURIComponent(state.device)}?api_key=${encodeURIComponent(cfg.key)}`;
  const ws = new WebSocket(url);
  state.ws = ws;
  ws.onopen = () => { state.wsRetry = 0; setConn("Live", "live"); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "reading") { renderLive(m.data); pushLive(m.data); }
    else if (m.type === "window") { renderWindow(m.data); pushHealthLive(m.data); refreshStatus(); }
    else if (m.type === "alert") onNewAlert(m.data);
  };
  ws.onclose = () => {
    setConn("Reconnecting", "off");
    const delay = Math.min(30000, 1000 * 2 ** state.wsRetry++);
    setTimeout(() => { if (state.ws === ws) connectWs(); }, delay);
  };
}

// ------------------------------------------------------------------ alerts
let audioCtx;
function beep() {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.frequency.value = 880; g.gain.value = 0.15; o.connect(g).connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + 0.25);
  } catch { /* audio not allowed yet */ }
}
function onNewAlert(a) {
  if (a.id <= state.lastAlertId) return;
  state.lastAlertId = a.id; store.set("lastAlertId", String(a.id));
  toast(a);
  if (store.get("optVibrate", "1") === "1" && navigator.vibrate) navigator.vibrate([200, 100, 200]);
  if (store.get("optSound", "1") === "1") beep();
  if ("Notification" in window && Notification.permission === "granted") {
    try { new Notification(`Solar PV: ${a.label}`, { body: a.message, icon: "icons/icon-192.png" }); } catch { /* not supported here */ }
  }
  setBadge(state.openAlerts + 1);
  if ($("view-alerts").classList.contains("active")) loadAlerts();
}
function toast(a) {
  const el = document.createElement("div");
  el.className = `toast ${a.severity}`;
  el.innerHTML = `<strong>${escapeHtml(a.label)}</strong>${escapeHtml(a.message)}`;
  el.addEventListener("click", () => { el.remove(); show("alerts"); });
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 8000);
}
async function loadAlerts() {
  if (!state.device) { $("alertList").innerHTML = `<li class="empty">No device selected.</li>`; return; }
  try {
    const only = $("onlyOpen").checked;
    const list = await api(`/api/v1/alerts?device_id=${encodeURIComponent(state.device)}${only ? "&unacknowledged=true" : ""}`);
    if (list.length) state.lastAlertId = Math.max(state.lastAlertId, list[0].id);
    $("alertList").innerHTML = list.length ? list.map((a) => `
      <li class="alert ${a.severity} ${a.acknowledged ? "acked" : ""}">
        <header><strong>${escapeHtml(a.label)}</strong><time>${timeOf(a.ts, true)}</time></header>
        <p>${escapeHtml(a.message)}</p>
        <p><b>What to do:</b> ${escapeHtml(a.recommendation || "")}</p>
        <div class="act"><span>Severity: ${a.severity}${a.health != null ? `. Health ${Math.round(a.health)}` : ""}</span>
        ${a.acknowledged ? "<span>Acknowledged</span>" : `<button class="btn small" data-ack="${a.id}" type="button">Acknowledge</button>`}</div>
      </li>`).join("")
      : `<li class="empty">${only ? "No open alerts. The system has not reported any problem that needs attention." : "No alerts recorded for this device yet."}</li>`;
  } catch (e) { handleError(e); }
}
$("alertList").addEventListener("click", async (e) => {
  const id = e.target.dataset.ack; if (!id) return;
  e.target.disabled = true;
  try { await api(`/api/v1/alerts/${id}/ack`, { method: "POST" }); loadAlerts(); refreshStatus(); } catch (err) { handleError(err); }
});
$("onlyOpen").addEventListener("change", loadAlerts);
$("ackAll").addEventListener("click", async () => {
  try {
    const list = await api(`/api/v1/alerts?device_id=${encodeURIComponent(state.device)}&unacknowledged=true`);
    await Promise.all(list.map((a) => api(`/api/v1/alerts/${a.id}/ack`, { method: "POST" })));
    loadAlerts(); refreshStatus();
  } catch (e) { handleError(e); }
});

// ------------------------------------------------------------------ charts
const charts = {};
function lineChart(id, datasets, opts = {}) {
  const grid = css("--line"), muted = css("--muted");
  Chart.defaults.font.family = "Barlow, system-ui, sans-serif";
  Chart.defaults.color = muted;
  const scales = { x: { ticks: { maxTicksLimit: 6, maxRotation: 0 }, grid: { color: grid } },
                   y: { grid: { color: grid }, ...(opts.y || {}) } };
  if (opts.y2) scales.y2 = { position: "right", grid: { drawOnChartArea: false }, ...opts.y2 };
  return new Chart($(id), {
    type: "line",
    data: { labels: [], datasets: datasets.map((d) => ({ borderWidth: 2, pointRadius: 0, tension: 0.25, fill: false, ...d })) },
    options: { animation: false, responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
               plugins: { legend: { labels: { boxWidth: 12 } } }, scales },
  });
}
function initCharts() {
  const cell = css("--cell"), sun = css("--sun"), ok = css("--ok"), fault = css("--fault"), warn = css("--warn");
  charts.power = lineChart("cPower", [{ label: "PV power (W)", borderColor: sun }, { label: "AC power (W)", borderColor: cell }]);
  charts.pv = lineChart("cPV", [{ label: "Voltage (V)", borderColor: cell, yAxisID: "y" }, { label: "Current (A)", borderColor: sun, yAxisID: "y2" }], { y2: {} });
  charts.env = lineChart("cEnv", [{ label: "Irradiance (W/m²)", borderColor: sun, yAxisID: "y" }, { label: "Panel temp (°C)", borderColor: fault, yAxisID: "y2" }], { y2: {} });
  charts.healthLive = lineChart("cHealthLive", [{ label: "Health", borderColor: ok, pointRadius: 2 }, { label: "Anomaly × 100", borderColor: warn, pointRadius: 2 }], { y: { min: 0, max: 100 } });
  charts.hHealth = lineChart("hHealth", [{ label: "Health", borderColor: ok, fill: true, backgroundColor: ok + "22" }], { y: { min: 0, max: 100 } });
  charts.hPower = lineChart("hPower", [{ label: "PV power (W)", borderColor: sun }, { label: "AC power (W)", borderColor: cell }]);
  charts.hEff = lineChart("hEff", [{ label: "Efficiency (%)", borderColor: cell }]);
  charts.hTrend = new Chart($("hTrend"), { type: "bar", data: { labels: [], datasets: [{ label: "Efficiency (%) on normal windows", backgroundColor: cell }] },
    options: { animation: false, responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } } });
  charts.hStats = new Chart($("hStats"), { type: "doughnut", data: { labels: [], datasets: [{ data: [], borderWidth: 0 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "right", labels: { boxWidth: 12 } } } } });
}
const LIVE_MAX = 240;
function pushLive(r) {
  const t = new Date().toLocaleTimeString([], { minute: "2-digit", second: "2-digit" });
  const add = (c, vals) => { c.data.labels.push(t); vals.forEach((v, i) => c.data.datasets[i].data.push(v ?? null));
    if (c.data.labels.length > LIVE_MAX) { c.data.labels.shift(); c.data.datasets.forEach((d) => d.data.shift()); } };
  add(charts.power, [r.Ppv, r.Pac]); add(charts.pv, [r.Vpv, r.Ipv]); add(charts.env, [r.Irr, r.Temp]);
  if ($("view-live").classList.contains("active")) { charts.power.update(); charts.pv.update(); charts.env.update(); }
}
function pushHealthLive(w) {
  const c = charts.healthLive;
  c.data.labels.push(timeOf(w.ts)); c.data.datasets[0].data.push(w.health.score); c.data.datasets[1].data.push(w.prediction.anomaly_score * 100);
  if (c.data.labels.length > 120) { c.data.labels.shift(); c.data.datasets.forEach((d) => d.data.shift()); }
  c.update();
}
function resetLiveCharts() {
  ["power", "pv", "env", "healthLive"].forEach((k) => { const c = charts[k]; c.data.labels = []; c.data.datasets.forEach((d) => (d.data = [])); c.update(); });
}
async function seedHealthLive() {
  if (!state.device) return;
  try {
    const h = await api(`/api/v1/devices/${encodeURIComponent(state.device)}/history?minutes=30&max_points=120`);
    const c = charts.healthLive;
    c.data.labels = h.map((w) => timeOf(w.ts));
    c.data.datasets[0].data = h.map((w) => w.health.score);
    c.data.datasets[1].data = h.map((w) => w.prediction.anomaly_score * 100);
    c.update();
  } catch { /* shown elsewhere */ }
}

// ------------------------------------------------------------------ history
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("on", x === b));
  state.range = Number(b.dataset.min); loadHistory();
}));
const PALETTE = ["--ok", "--fault", "--warn", "--data", "--sun", "--cell", "--muted", "--horizon", "--ink"];
async function loadHistory() {
  if (!state.device) return;
  const id = encodeURIComponent(state.device), min = state.range, long = min > 1440;
  try {
    const [h, st, tr] = await Promise.all([
      api(`/api/v1/devices/${id}/history?minutes=${min}&max_points=300`),
      api(`/api/v1/devices/${id}/stats?hours=${Math.max(1, Math.round(min / 60))}`),
      api(`/api/v1/devices/${id}/trend?days=${Math.max(1, Math.round(min / 1440))}&bucket=${min <= 1440 ? "hour" : "day"}`),
    ]);
    const labels = h.map((w) => timeOf(w.ts, long));
    const set = (c, arrays) => { c.data.labels = labels; arrays.forEach((a, i) => (c.data.datasets[i].data = a)); c.update(); };
    set(charts.hHealth, [h.map((w) => w.health.score)]);
    set(charts.hPower, [h.map((w) => w.readings.ppv), h.map((w) => w.readings.pac)]);
    set(charts.hEff, [h.map((w) => (w.readings.efficiency == null ? null : w.readings.efficiency * 100))]);
    const entries = Object.entries(st.labels).sort((a, b) => b[1] - a[1]);
    charts.hStats.data.labels = entries.map((e) => e[0]);
    charts.hStats.data.datasets[0].data = entries.map((e) => e[1]);
    charts.hStats.data.datasets[0].backgroundColor = entries.map((e, i) => css(e[0] === "Normal" ? "--ok" : PALETTE[(i % (PALETTE.length - 1)) + 1]));
    charts.hStats.update();
    const v = $("trendVerdict");
    v.textContent = tr.verdict;
    v.className = `trend-verdict ${tr.efficiency_slope_pct_per_period == null ? "" : tr.efficiency_slope_pct_per_period < -0.5 ? "bad" : "good"}`;
    $("trendSlope").textContent = tr.efficiency_slope_pct_per_period == null ? ""
      : `Efficiency changes by ${tr.efficiency_slope_pct_per_period.toFixed(2)} % per ${tr.bucket}, based on normal operation only.`;
    charts.hTrend.data.labels = tr.series.map((s) => s.period.slice(5));
    charts.hTrend.data.datasets[0].data = tr.series.map((s) => (s.efficiency == null ? null : s.efficiency * 100));
    charts.hTrend.update();
  } catch (e) { handleError(e); }
}

// ------------------------------------------------------------------ settings
async function loadSettings() {
  $("serverUrl").value = cfg.server; $("apiKey").value = cfg.key;
  $("optVibrate").checked = store.get("optVibrate", "1") === "1";
  $("optSound").checked = store.get("optSound", "1") === "1";
  $("optNotify").hidden = !("Notification" in window) || Notification.permission === "granted";
  const d = state.devices.find((x) => x.id === state.device);
  $("devName").value = d ? d.name : ""; $("devLoc").value = d ? d.location : "";
  try {
    const m = await api("/api/v1/model");
    const rows = [["Model", `${m.feature_set} sensor set, ${m.classifier.replace("_", " ")}`],
      ["Trained", m.trained_at], ["Analysis window", `${m.window_size} samples`],
      ["Test accuracy", m.test_metrics.accuracy == null ? "--" : `${(m.test_metrics.accuracy * 100).toFixed(1)} %`],
      ["Macro F1", m.test_metrics.macro_f1 == null ? "--" : m.test_metrics.macro_f1.toFixed(3)],
      ["Conditions it knows", m.classes.join(", ")]];
    $("modelInfo").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v ?? "--")}</dd>`).join("");
  } catch { $("modelInfo").innerHTML = `<dt>Status</dt><dd>Not connected</dd>`; }
}
$("serverForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  store.set("server", $("serverUrl").value.trim()); store.set("apiKey", $("apiKey").value.trim());
  $("serverMsg").textContent = "Connecting...";
  try {
    const h = await api("/health");
    $("serverMsg").textContent = h.ok ? "Connected." : "Server answered, but reports a problem.";
    await loadDevices(); seedHealthLive(); loadSettings();
  } catch (err) { $("serverMsg").textContent = err.message === "no-server" ? "Enter a server address." : `Not connected: ${err.message}`; }
});
$("deviceForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.device) return;
  try {
    await api(`/api/v1/devices/${encodeURIComponent(state.device)}`, { method: "PATCH",
      body: JSON.stringify({ name: $("devName").value.trim(), location: $("devLoc").value.trim() }) });
    $("devMsg").textContent = "Saved."; loadDevices();
  } catch (err) { $("devMsg").textContent = err.message; }
});
$("optVibrate").addEventListener("change", (e) => store.set("optVibrate", e.target.checked ? "1" : "0"));
$("optSound").addEventListener("change", (e) => store.set("optSound", e.target.checked ? "1" : "0"));
$("optNotify").addEventListener("click", async () => {
  try { const p = await Notification.requestPermission(); $("optNotify").textContent = p === "granted" ? "Notifications allowed" : "Notifications blocked by the browser"; }
  catch { $("optNotify").textContent = "Notifications are not available here"; }
});

// ------------------------------------------------------------------ start
initCharts();
setInterval(refreshStatus, 5000);                       // backup for the live stream
setInterval(() => { const t = $("statusMeta").dataset.ts; if (t && state.lastWindow) renderWindow(state.lastWindow); }, 15000);
setInterval(() => { if (!state.devices.length) loadDevices(); }, 10000);
loadDevices().then(seedHealthLive);
if (!cfg.server) show("settings");
if ("serviceWorker" in navigator && location.protocol.startsWith("http")) navigator.serviceWorker.register("sw.js").catch(() => {});
