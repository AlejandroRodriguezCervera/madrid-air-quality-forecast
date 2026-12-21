"use strict";
/* Madrid NO2 dashboard: plain JS + SVG charts, Leaflet for the map. Data: docs/data/*.json */

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const f0 = (x) => (x == null || Number.isNaN(x) ? "–" : Math.round(x).toString());
const f1 = (x) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(1));
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const ms = (s) => new Date(s.length === 13 ? s + ":00:00" : s).getTime();
const dayLabel = (t) => { const d = new Date(t); return `${DAYS[d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]}`; };
const hourLabel = (t) => String(new Date(t).getHours()).padStart(2, "0") + ":00";

const S = { fc: null, model: null, recent: null, stations: [], mon: null, station: null, map: null, markers: {} };

/* ------------------------------------------------------------------ data */
async function getJSON(path) {
  try {
    const r = await fetch(path, { cache: "no-store" });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

async function load() {
  [S.fc, S.model, S.recent, S.stations, S.mon] = await Promise.all([
    getJSON("data/latest.json"), getJSON("data/model.json"), getJSON("data/recent.json"),
    getJSON("data/stations.json"), getJSON("data/monitoring.json"),
  ]);
  S.stations = S.stations || [];
  if (!S.fc) { $("meta").textContent = "No forecast published yet."; return; }
  for (const st of S.fc.stations) {
    st.mean = st.hours.reduce((a, h) => a + h.no2, 0) / st.hours.length;
    st.peak = st.hours.reduce((a, h) => (h.no2 > a.no2 ? h : a));
    const info = S.stations.find((x) => x.station === st.station);
    if (info) Object.assign(st, { lat: info.lat, lon: info.lon, type: info.type });
  }
  $("meta").textContent = `Forecast for ${S.fc.target_date} · issued ${S.fc.issued_at.slice(0, 16).replace("T", " ")} UTC with data up to ${S.fc.issue_date} 23:00 · model ${S.fc.model_run_id.slice(0, 8)}`;
  $("target-date").textContent = dayLabel(ms(S.fc.target_date));
  const sel = $("station-select");
  for (const st of [...S.fc.stations].sort((a, b) => a.name.localeCompare(b.name))) {
    const o = document.createElement("option");
    o.value = st.station; o.textContent = `${st.name} (${st.station})`;
    sel.appendChild(o);
  }
  sel.addEventListener("change", () => selectStation(+sel.value, false));
  kpis(); map(); rank(); performance(); monitoring(); trend();
  const start = S.fc.stations.find((s) => s.station === 8) || S.fc.stations[0];
  selectStation(start.station, false);
}

const TH = () => (S.model && S.model.thresholds) || (S.recent && S.recent.thresholds) ||
  { eu_hourly_limit: 200, who_24h_guideline: 25, eu_annual_limit: 40, eu_annual_limit_2030: 20, who_annual_guideline: 10 };

/* ------------------------------------------------------------------ tooltip */
const tip = $("tip");
function showTip(e, title, rows) {
  tip.textContent = "";
  const t = document.createElement("div"); t.className = "t"; t.textContent = title; tip.appendChild(t);
  for (const [label, value, color] of rows) {
    const r = document.createElement("div"); r.className = "r";
    const a = document.createElement("span");
    if (color) { const i = document.createElement("i"); i.style.background = color; a.appendChild(i); }
    a.appendChild(document.createTextNode(label));
    const b = document.createElement("span"); b.textContent = value;
    r.append(a, b); tip.appendChild(r);
  }
  tip.style.display = "block";
  const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(e.clientY + 12, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.display = "none"; };

/* ------------------------------------------------------------------ svg helpers */
function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
function text(parent, x, y, s, attrs = {}) { const t = el("text", { x, y, ...attrs }, parent); t.textContent = s; return t; }
function niceMax(v) {
  const steps = [10, 20, 25, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400];
  return steps.find((s) => s >= v) || Math.ceil(v / 100) * 100;
}
function ticks(max) {
  const step = max <= 20 ? 5 : max <= 50 ? 10 : max <= 120 ? 20 : max <= 250 ? 50 : 100;
  const out = []; for (let t = 0; t <= max + 1e-9; t += step) out.push(t); return out;
}
function legend(id, items) {
  const box = $(id); if (!box) return; box.textContent = "";
  for (const [label, color, kind] of items) {
    const s = document.createElement("span");
    const sw = document.createElement("span"); sw.className = "sw" + (kind ? " " + kind : "");
    sw.style.background = color; if (kind === "dash") { sw.style.background = "none"; sw.style.borderTop = `2px dashed ${color}`; sw.style.height = "0"; }
    s.append(sw, document.createTextNode(label)); box.appendChild(s);
  }
}

/**
 * Line chart. opts: {series:[{name,color,points:[[x,y]],width,dash,dots}], bands:[{color,points:[[x,lo,hi]]}],
 * refs:[{y,label}], xType:'time'|'num', xTicks:[x], xFmt, tipTitle, yUnit, height}
 */
function lineChart(id, opts) {
  const box = $(id); box.textContent = "";
  const W = opts.width || 560, H = opts.height || 250;
  const m = { l: 40, r: (opts.refs || []).length ? 150 : 14, t: 14, b: 28 };
  const all = opts.series.flatMap((s) => s.points);
  const bandPts = (opts.bands || []).flatMap((b) => b.points);
  if (!all.length) { const p = document.createElement("p"); p.className = "note"; p.textContent = opts.empty || "No data yet."; box.appendChild(p); return; }
  const xs = all.map((p) => p[0]).concat(bandPts.map((p) => p[0]));
  const x0 = opts.xMin ?? Math.min(...xs), x1 = opts.xMax ?? Math.max(...xs);
  const vmax = Math.max(...all.map((p) => p[1]).filter((v) => v != null), ...bandPts.map((p) => p[2]),
    ...(opts.refs || []).filter((r) => r.force).map((r) => r.y));
  const ymax = niceMax(vmax * 1.05);
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "" }, box);
  for (const t of ticks(ymax)) {
    el("line", { class: "grid", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, svg);
    text(svg, m.l - 6, Y(t) + 4, t, { "text-anchor": "end" });
  }
  const xt = opts.xTicks || [];
  for (const t of xt) text(svg, X(t), H - 8, opts.xFmt(t), { "text-anchor": "middle" });
  for (const r of opts.refs || []) {
    if (r.y > ymax) continue;
    el("line", { class: "ref", x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y) }, svg);
    text(svg, W - m.r + 6, Y(r.y) + 4, r.label, { class: "ref-t" });
  }
  for (const b of opts.bands || []) {
    const segs = splitGaps(b.points, opts.gap);
    for (const seg of segs) {
      const d = seg.map((p) => `${X(p[0])},${Y(p[2])}`).concat([...seg].reverse().map((p) => `${X(p[0])},${Y(p[1])}`));
      el("polygon", { points: d.join(" "), fill: b.color }, svg);
    }
  }
  for (const s of opts.series) {
    for (const seg of splitGaps(s.points.filter((p) => p[1] != null), opts.gap)) {
      if (seg.length === 1 || s.dots) {
        for (const p of seg) el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 3.5, fill: s.color, stroke: css("--surface"), "stroke-width": 1.5 }, svg);
      }
      if (seg.length > 1) {
        el("polyline", { points: seg.map((p) => `${X(p[0])},${Y(p[1])}`).join(" "), fill: "none", stroke: s.color,
          "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-dasharray": s.dash || "" }, svg);
      }
    }
  }
  // hover layer
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: css("--text2"), "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const dot = el("circle", { r: 4.5, fill: opts.series[0].color, stroke: css("--surface"), "stroke-width": 2, visibility: "hidden" }, svg);
  const keyset = [...new Set(xs)].sort((a, b) => a - b);
  const lookup = opts.series.map((s) => new Map(s.points.map((p) => [p[0], p[1]])));
  const blook = (opts.bands || []).map((b) => new Map(b.points.map((p) => [p[0], p])));
  const hit = el("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, svg);
  hit.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    const px = x0 + (((e.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r) * (x1 - x0);
    let best = keyset[0]; for (const k of keyset) if (Math.abs(k - px) < Math.abs(best - px)) best = k;
    cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("visibility", "visible");
    const v0 = lookup[0].get(best);
    if (v0 != null) { dot.setAttribute("cx", X(best)); dot.setAttribute("cy", Y(v0)); dot.setAttribute("visibility", "visible"); }
    else dot.setAttribute("visibility", "hidden");
    const rows = opts.series.map((s, i) => [s.name, lookup[i].get(best) == null ? "–" : `${f1(lookup[i].get(best))} ${opts.yUnit || ""}`, s.color]);
    (opts.bands || []).forEach((b, i) => { const p = blook[i].get(best); if (p) rows.push([b.name || "80% interval", `${f0(p[1])}–${f0(p[2])}`, null]); });
    showTip(e, opts.tipTitle(best), rows);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
}

function splitGaps(points, gap) {
  if (!gap) return points.length ? [points] : [];
  const out = []; let cur = [];
  for (const p of points) {
    if (cur.length && p[0] - cur[cur.length - 1][0] > gap) { out.push(cur); cur = []; }
    cur.push(p);
  }
  if (cur.length) out.push(cur);
  return out;
}

/**
 * Horizontal bars. rows: [{label, value, color, marks:[{value,color,name}], key}]
 */
function barChart(id, rows, opts = {}) {
  const box = $(id); box.textContent = "";
  if (!rows.length) return;
  const rowH = opts.rowH || 22, W = opts.width || 560, labelW = opts.labelW || 150, m = { t: 6, r: 46, b: opts.axis ? 22 : 4 };
  const H = m.t + rows.length * rowH + m.b;
  const vmax = niceMax(Math.max(...rows.map((r) => Math.max(r.value, ...(r.marks || []).map((k) => k.value))), ...(opts.refs || []).map((r) => r.value)) * 1.02);
  const X = (v) => labelW + (v / vmax) * (W - labelW - m.r);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "" }, box);
  if (opts.axis) for (const t of ticks(vmax)) {
    el("line", { class: "grid", x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }, svg);
    text(svg, X(t), H - 6, opts.fmtAxis ? opts.fmtAxis(t) : t, { "text-anchor": "middle" });
  }
  for (const r of opts.refs || []) {
    el("line", { class: "ref", x1: X(r.value), x2: X(r.value), y1: m.t - 2, y2: H - m.b }, svg);
    text(svg, X(r.value) + 4, m.t + 8, r.label, { class: "ref-t" });
  }
  rows.forEach((r, i) => {
    const y = m.t + i * rowH, bh = Math.min(14, rowH - 7);
    const lbl = text(svg, labelW - 8, y + rowH / 2 + 4, r.label, { "text-anchor": "end", class: r.bold ? "lbl" : "" });
    if (r.bold) lbl.setAttribute("font-weight", "650");
    const w = Math.max(1, X(r.value) - labelW);
    el("rect", { x: labelW, y: y + (rowH - bh) / 2, width: w, height: bh, rx: 3, fill: r.color, opacity: r.dim ? 0.45 : 1 }, svg);
    text(svg, X(r.value) + 5, y + rowH / 2 + 4, opts.fmt ? opts.fmt(r.value) : f1(r.value), { class: "lbl" });
    for (const k of r.marks || []) {
      el("circle", { cx: X(k.value), cy: y + rowH / 2, r: 4.5, fill: k.color, stroke: css("--surface"), "stroke-width": 2 }, svg);
    }
    const hit = el("rect", { class: "bar-hit", x: 0, y, width: W, height: rowH }, svg);
    hit.addEventListener("mousemove", (e) => showTip(e, r.tipTitle || r.label,
      [[opts.valueName || "Value", opts.fmt ? opts.fmt(r.value) : f1(r.value), r.color], ...(r.marks || []).map((k) => [k.name, f1(k.value), k.color])]));
    hit.addEventListener("mouseleave", hideTip);
    if (opts.onClick) hit.addEventListener("click", () => opts.onClick(r));
  });
}

/* ------------------------------------------------------------------ colour scale */
const BINS = [15, 25, 40, 60];
const binOf = (v) => BINS.findIndex((b) => v < b) === -1 ? 4 : BINS.findIndex((b) => v < b);
const seqColor = (v) => css(`--seq-${binOf(v)}`);

/* ------------------------------------------------------------------ sections */
function tile(parent, k, v, n, unit) {
  const d = document.createElement("div"); d.className = "tile";
  const a = document.createElement("div"); a.className = "k"; a.textContent = k;
  const b = document.createElement("div"); b.className = "v"; b.textContent = v;
  if (unit) { const s = document.createElement("small"); s.textContent = " " + unit; b.appendChild(s); }
  const c = document.createElement("div"); c.className = "n"; c.textContent = n;
  d.append(a, b, c); parent.appendChild(d);
}

function kpis() {
  const box = $("kpis"); box.textContent = "";
  const st = S.fc.stations, th = TH();
  const top = st.reduce((a, s) => (s.mean > a.mean ? s : a));
  const peak = st.reduce((a, s) => (s.peak.no2 > a.peak.no2 ? s : a));
  const over = st.filter((s) => s.mean > th.who_24h_guideline).length;
  const cityMean = st.reduce((a, s) => a + s.mean, 0) / st.length;
  tile(box, "City mean, forecast day", f0(cityMean), "daily mean, average of all stations", "µg/m³");
  tile(box, "Highest station", f0(top.mean), top.name, "µg/m³");
  tile(box, "Peak hour", f0(peak.peak.no2), `${peak.name}, ${hourLabel(ms(peak.peak.time))}`, "µg/m³");
  tile(box, "Above WHO 24-h guideline", `${over}/${st.length}`, `stations forecast above ${th.who_24h_guideline} µg/m³`);
  if (S.model) {
    const m = S.model.metrics;
    const best = Math.min(m.persistence_24h_mae, m.seasonal_naive_7d_mae, m.mean_same_hour_7d_mae);
    tile(box, "Model error (back-test)", f1(m.model_mae), `${pct(1 - m.model_mae / best)} lower than the best baseline`, "µg/m³");
  }
}

function map() {
  if (!window.L || !S.fc.stations.some((s) => s.lat)) { $("map").textContent = "Map unavailable."; return; }
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const m = L.map("map", { scrollWheelZoom: false, zoomControl: true }).setView([40.43, -3.69], 11);
  L.tileLayer(`https://{s}.basemaps.cartocdn.com/${dark ? "dark_all" : "light_all"}/{z}/{x}/{y}{r}.png`, {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
    subdomains: "abcd", maxZoom: 18,
  }).addTo(m);
  const pts = [];
  for (const s of S.fc.stations) {
    if (!s.lat) continue;
    const mk = L.circleMarker([s.lat, s.lon], { radius: 9, color: css("--surface"), weight: 2, fillColor: seqColor(s.mean), fillOpacity: 0.95 })
      .addTo(m)
      .bindTooltip(() => `${escapeHtml(s.name)}<br><b>${f0(s.mean)} µg/m³</b> daily mean · peak ${f0(s.peak.no2)} at ${hourLabel(ms(s.peak.time))}`);
    mk.on("click", () => selectStation(s.station, true));
    S.markers[s.station] = mk; pts.push([s.lat, s.lon]);
  }
  m.fitBounds(pts, { padding: [24, 24] });
  S.map = m;
  const lg = $("ramp-legend"); lg.textContent = "Daily mean, µg/m³:";
  const labels = ["< 15", "15–25", "25–40", "40–60", "≥ 60"];
  labels.forEach((l, i) => {
    const s = document.createElement("span"); const sw = document.createElement("span");
    sw.className = "sw"; sw.style.background = css(`--seq-${i}`); s.append(sw, document.createTextNode(" " + l)); lg.appendChild(s);
  });
}

function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]); }

function rank() {
  const th = TH();
  const rows = [...S.fc.stations].sort((a, b) => b.mean - a.mean).map((s) => ({
    label: s.name, value: s.mean, color: seqColor(s.mean), key: s.station, bold: s.station === S.station,
    tipTitle: `${s.name} (${s.type || "station"})`, marks: [],
  }));
  barChart("rank", rows, { rowH: 19, labelW: 170, fmt: f0, valueName: "Daily mean (µg/m³)", refs: [{ value: th.who_24h_guideline, label: `WHO 24 h (${th.who_24h_guideline})` }],
    onClick: (r) => selectStation(r.key, true), label: "Stations ranked by forecast daily mean" });
  $("rank-note").textContent = `The WHO 2021 guideline for the 24-hour mean is ${th.who_24h_guideline} µg/m³; the EU hourly limit is ${th.eu_hourly_limit} µg/m³.`;
}

function selectStation(id, scroll) {
  S.station = id;
  $("station-select").value = id;
  for (const k in S.markers) S.markers[k].setStyle({ weight: +k === id ? 4 : 2, color: +k === id ? css("--text") : css("--surface") });
  rank(); stationDetail();
  if (scroll) $("station").scrollIntoView({ behavior: "smooth", block: "start" });
}

function stationDetail() {
  const st = S.fc.stations.find((s) => s.station === S.station); if (!st) return;
  const th = TH();
  // badges
  const b = $("station-badges"); b.textContent = "";
  const badge = (cls, icon, label, value) => {
    const s = document.createElement("span"); s.className = "badge " + cls;
    const i = document.createElement("span"); i.className = "ic"; i.textContent = icon;
    const v = document.createElement("b"); v.textContent = value;
    s.append(i, document.createTextNode(label + " "), v); b.appendChild(s);
  };
  badge(st.mean > th.who_24h_guideline ? "warn" : "good", st.mean > th.who_24h_guideline ? "!" : "✓", "Daily mean vs WHO 24 h (25):", `${f0(st.mean)} µg/m³`);
  badge(st.peak.no2 > th.eu_hourly_limit ? "bad" : "good", st.peak.no2 > th.eu_hourly_limit ? "✕" : "✓", "Peak vs EU hourly limit (200):", `${f0(st.peak.no2)} at ${hourLabel(ms(st.peak.time))}`);
  if (st.type) badge("", "•", "Type:", st.type);
  if (st.last_observed != null) badge("", "•", "Last measured value:", `${f0(st.last_observed)} µg/m³`);

  // next 24h, with measured values of the issue day (= persistence baseline)
  const H = st.hours.map((h) => [ms(h.time), h.no2, h.low, h.high]);
  const rec = S.recent && S.recent.stations[String(st.station)];
  const prevDay = [];
  if (rec) {
    const obs = new Map(rec.obs.map(([t, v]) => [ms(t), v]));
    for (const [t] of H) { const v = obs.get(t - 864e5); if (v != null) prevDay.push([t, v]); }
  }
  lineChart("chart-next", {
    series: [{ name: "Forecast", color: css("--model"), points: H.map((p) => [p[0], p[1]]) },
      { name: "Measured 24 h earlier", color: css("--pers"), points: prevDay, width: 1.5, dash: "4 3" }],
    bands: [{ color: css("--band"), points: H.map((p) => [p[0], p[2], p[3]]) }],
    xTicks: H.filter((_, i) => i % 3 === 0).map((p) => p[0]), xFmt: hourLabel,
    tipTitle: (t) => `${dayLabel(t)}, ${hourLabel(t)}`, yUnit: "µg/m³", label: "Hourly forecast for the next 24 hours",
  });
  legend("legend-next", [["Forecast", css("--model")], ["80% interval", css("--band"), "band"], ["Same hours, issue day (measured)", css("--pers"), "dash"]]);
  table(st);

  // last 14 days: measured vs forecast
  if (rec) {
    const obs = rec.obs.map(([t, v]) => [ms(t), v]);
    const fc = rec.fc.map(([t, v, lo, hi]) => [ms(t), v, lo, hi]).sort((a, c) => a[0] - c[0]);
    const lo = ms(S.recent.start), hi = Math.max(ms(S.recent.end), ...fc.map((p) => p[0]));
    const xt = []; for (let t = lo; t <= hi; t += 2 * 864e5) xt.push(t);
    lineChart("chart-recent", {
      series: [{ name: "Measured", color: css("--obs"), points: obs, width: 1.4 },
        { name: "Forecast (issued the night before)", color: css("--model"), points: fc.map((p) => [p[0], p[1]]), width: 1.8 }],
      bands: [{ color: css("--band"), points: fc.map((p) => [p[0], p[2], p[3]]) }],
      xTicks: xt, xFmt: (t) => `${new Date(t).getDate()} ${MONTHS[new Date(t).getMonth()]}`, gap: 3 * 3600e3,
      tipTitle: (t) => `${dayLabel(t)}, ${hourLabel(t)}`, yUnit: "µg/m³", label: "Measured vs forecast, last 14 days",
    });
    legend("legend-recent", [["Measured", css("--obs")], ["Published forecast", css("--model")], ["80% interval", css("--band"), "band"]]);
  }

  // back-test daily
  if (S.model) {
    const d = S.model.daily.filter((r) => r.station === st.station);
    const pts = d.map((r) => [ms(r.day), r.obs, r.pred, r.lo, r.hi]);
    const xt = []; const seen = new Set();
    for (const p of pts) { const dd = new Date(p[0]); const k = `${dd.getFullYear()}-${dd.getMonth()}`; if (!seen.has(k)) { seen.add(k); xt.push(p[0]); } }
    lineChart("chart-backtest", {
      width: 1100, height: 240,
      series: [{ name: "Measured", color: css("--obs"), points: pts.map((p) => [p[0], p[1]]), width: 1.4 },
        { name: "Forecast", color: css("--model"), points: pts.map((p) => [p[0], p[2]]), width: 1.8 }],
      bands: [{ color: css("--band"), points: pts.map((p) => [p[0], p[3], p[4]]), name: "Mean of hourly 80% bounds" }],
      refs: [{ y: th.who_24h_guideline, label: `WHO 24-h guideline (${th.who_24h_guideline})` }],
      xTicks: xt.length > 14 ? xt.filter((_, i) => i % 2 === 0) : xt, xFmt: (t) => `${MONTHS[new Date(t).getMonth()]} ${String(new Date(t).getFullYear()).slice(2)}`,
      gap: 2 * 864e5, tipTitle: (t) => dayLabel(t) + " " + new Date(t).getFullYear(), yUnit: "µg/m³",
      label: "Daily mean measured vs forecast over the hold-out period",
    });
    const sm = S.model.by_station.find((r) => r.station === st.station);
    legend("legend-backtest", [["Measured", css("--obs")], ["Forecast (day ahead)", css("--model")], ["80% interval (mean of hourly bounds)", css("--band"), "band"],
      ...(sm ? [[`Hold-out MAE at this station: ${f1(sm.model_mae)} µg/m³ (persistence ${f1(sm.persistence_24h_mae)})`, "transparent"]] : [])]);
  }
}

function table(st) {
  const t = $("table-next"); t.textContent = "";
  const head = document.createElement("tr");
  for (const h of ["Hour", "Forecast", "Low (P10)", "High (P90)"]) { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); }
  t.appendChild(head);
  for (const h of st.hours) {
    const tr = document.createElement("tr");
    for (const v of [h.time.slice(11, 16), f0(h.no2), f0(h.low), f0(h.high)]) { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); }
    t.appendChild(tr);
  }
}

function performance() {
  if (!S.model) { $("perf-note").textContent = "Model report not available yet."; return; }
  const M = S.model, m = M.metrics;
  $("perf-note").textContent = `Hold-out: forecasts issued ${M.test_start} to ${M.test_end} (${m.model_n.toLocaleString("en")} station-hours), never seen in training. R² ${m.model_r2.toFixed(2)}, bias ${m.model_bias > 0 ? "+" : ""}${f1(m.model_bias)} µg/m³, 80% interval coverage ${pct(m.coverage_80)}.`;
  barChart("chart-baselines", [
    { label: "LightGBM (this model)", value: m.model_mae, color: css("--model"), bold: true },
    { label: "7-day mean, same hour", value: m.mean_same_hour_7d_mae, color: css("--mean7") },
    { label: "Persistence (24 h)", value: m.persistence_24h_mae, color: css("--pers") },
    { label: "Same hour last week", value: m.seasonal_naive_7d_mae, color: css("--ref") },
  ], { rowH: 30, labelW: 170, axis: true, valueName: "MAE (µg/m³)", label: "MAE by method" });

  const bh = M.by_horizon;
  lineChart("chart-horizon", {
    series: [{ name: "LightGBM", color: css("--model"), points: bh.map((r) => [r.horizon, r.model_mae]), dots: false },
      { name: "Persistence", color: css("--pers"), points: bh.map((r) => [r.horizon, r.persistence_24h_mae]), width: 1.6 },
      { name: "7-day mean", color: css("--mean7"), points: bh.map((r) => [r.horizon, r.mean_same_hour_7d_mae]), width: 1.6 }],
    xTicks: [1, 4, 8, 12, 16, 20, 24], xFmt: (h) => `${h} h`, xMin: 1, xMax: 24,
    tipTitle: (h) => `Horizon ${h} h (target ${String(h - 1).padStart(2, "0")}:00)`, yUnit: "µg/m³", label: "MAE by forecast horizon",
  });
  legend("legend-horizon", [["LightGBM", css("--model")], ["Persistence", css("--pers")], ["7-day mean", css("--mean7")]]);

  const names = new Map([...S.stations.map((s) => [s.station, s.name]), ...S.fc.stations.map((s) => [s.station, s.name])]);
  const rows = [...M.by_station].sort((a, b) => a.model_mae - b.model_mae).map((r) => ({
    label: names.get(r.station) || String(r.station), value: r.model_mae, color: css("--model"), key: r.station,
    marks: [{ value: r.persistence_24h_mae, color: css("--pers"), name: "Persistence MAE" }],
  }));
  barChart("chart-stations", rows, { rowH: 19, labelW: 170, axis: true, valueName: "Model MAE", onClick: (r) => selectStation(r.key, true), label: "MAE by station" });
  legend("legend-stations", [["Model MAE", css("--model")], ["Persistence MAE", css("--pers"), "dot"]]);

  const pretty = { horizon: "Forecast horizon", wind_speed_10m: "Wind speed", boundary_layer_height: "Boundary-layer height",
    mean_last_7d: "Station level, last 7 days", same_hour_today: "Same hour, issue day", is_weekend_or_holiday: "Weekend / holiday",
    last_obs: "Last observation (23:00)", station: "Station", wind_day_mean: "Daily mean wind", wind_u: "Wind (east–west)",
    wind_v: "Wind (north–south)", blh_day_mean: "Daily mean boundary layer", temperature_2m: "Temperature", hour: "Hour of day",
    dow: "Day of week", shortwave_radiation: "Solar radiation", relative_humidity_2m: "Humidity", same_hour_mean_7d: "Same hour, 7-day mean",
    city_mean_last_24h: "City mean, last 24 h", mean_last_24h: "Station mean, last 24 h", max_last_24h: "Station max, last 24 h",
    surface_pressure: "Pressure", precipitation: "Precipitation", precip_day_sum: "Daily precipitation", doy_sin: "Season (sin)",
    doy_cos: "Season (cos)", month: "Month", city_same_hour_today: "City, same hour today", o3_city_mean_last_24h: "City O₃, last 24 h",
    mean_last_3h: "Station mean, last 3 h", same_hour_last_week: "Same hour last week", is_holiday: "Public holiday", day_after_holiday: "Day after holiday" };
  barChart("chart-importance", M.importance.slice(0, 15).map((r) => ({ label: pretty[r.feature] || r.feature, value: r.share * 100, color: css("--model"), tipTitle: r.feature })),
    { rowH: 19, labelW: 190, fmt: (v) => `${v.toFixed(1)}%`, valueName: "Share of gain", label: "Feature importance" });

  const g = $("gate"); g.textContent = "";
  const labels = { beats_best_baseline: "Beats best baseline by ≥ 5%", interval_coverage_ok: "80% interval covers 70–90%", no_regression_vs_champion: "No regression vs previous model" };
  for (const [k, ok] of Object.entries(M.gate.checks)) {
    const s = document.createElement("span"); s.className = "badge " + (ok ? "good" : "bad");
    const i = document.createElement("span"); i.className = "ic"; i.textContent = ok ? "✓" : "✕";
    s.append(i, document.createTextNode(labels[k] || k)); g.appendChild(s);
  }
  const s = document.createElement("span"); s.className = "badge";
  s.textContent = `Skill vs best baseline: ${pct(M.gate.skill_vs_best_baseline)} · trained ${M.trained_at.slice(0, 10)} · run ${M.run_id.slice(0, 8)}`;
  g.appendChild(s);

  const t = $("table-history"); t.textContent = "";
  const head = document.createElement("tr");
  for (const h of ["Run", "Trained", "Hold-out from", "MAE", "Best baseline", "Coverage", "Promoted"]) { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); }
  t.appendChild(head);
  for (const r of [...M.history].reverse()) {
    const tr = document.createElement("tr");
    for (const v of [r.run_id, String(r.trained_at).slice(0, 10), r.test_start, f1(r.mae), f1(r.best_baseline_mae), pct(r.coverage_80), r.promoted ? "yes" : "no"]) {
      const td = document.createElement("td"); td.textContent = v; tr.appendChild(td);
    }
    t.appendChild(tr);
  }
}

function monitoring() {
  const k = $("mon-kpis"); k.textContent = "";
  const m = S.mon;
  if (!m || !m.days_scored) { tile(k, "Scored forecasts", "0", "the first one is scored the day after it is issued"); return; }
  tile(k, "Scored forecasts", String(m.days_scored), "days since the pipeline went live");
  tile(k, "Live MAE", f1(m.recent_mae), "model, last 14 scored days", "µg/m³");
  tile(k, "Persistence MAE", f1(m.recent_persistence_mae), "same hour, day before", "µg/m³");
  tile(k, "Skill", pct(m.recent_skill_vs_persistence), m.alert ? "below threshold: review" : "error reduction vs persistence");
  tile(k, "Interval coverage", pct(m.recent_coverage_80), "target 80%");
  const d = (m.daily || []).map((r) => ({ t: ms(r.target_date), ...r }));
  lineChart("chart-monitor", {
    width: 1100, height: 220,
    series: [{ name: "Model MAE", color: css("--model"), points: d.map((r) => [r.t, r.mae]), dots: true },
      { name: "Persistence MAE", color: css("--pers"), points: d.map((r) => [r.t, r.persistence_mae]), dots: true, width: 1.6 }],
    xTicks: d.map((r) => r.t).filter((_, i, a) => a.length < 15 || i % Math.ceil(a.length / 12) === 0), xFmt: (t) => `${new Date(t).getDate()} ${MONTHS[new Date(t).getMonth()]}`,
    tipTitle: (t) => dayLabel(t), yUnit: "µg/m³", label: "Daily live error", gap: 3 * 864e5,
    xMin: d.length === 1 ? d[0].t - 864e5 : undefined, xMax: d.length === 1 ? d[0].t + 864e5 : undefined,
  });
  legend("legend-monitor", [["Model MAE", css("--model"), "dot"], ["Persistence MAE", css("--pers"), "dot"]]);
}

function trend() {
  if (!S.model || !S.model.trend) return;
  const th = TH();
  const box = $("chart-trend"); box.textContent = "";
  const rows = S.model.trend;
  const W = 1100, H = 240, m = { l: 40, r: 170, t: 14, b: 28 };
  const ymax = niceMax(Math.max(th.eu_annual_limit, ...rows.map((r) => r.no2_mean)) * 1.08);
  const Y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
  const bw = (W - m.l - m.r) / rows.length;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Annual mean NO2" }, box);
  for (const t of ticks(ymax)) { el("line", { class: "grid", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, svg); text(svg, m.l - 6, Y(t) + 4, t, { "text-anchor": "end" }); }
  const now = new Date().getFullYear();
  rows.forEach((r, i) => {
    const x = m.l + i * bw + bw * 0.2, w = bw * 0.6;
    el("rect", { x, y: Y(r.no2_mean), width: w, height: Y(0) - Y(r.no2_mean), rx: 4, fill: css("--model"), opacity: r.year >= now ? 0.55 : 1 }, svg);
    text(svg, x + w / 2, Y(r.no2_mean) - 6, f1(r.no2_mean), { "text-anchor": "middle", class: "lbl" });
    text(svg, x + w / 2, H - 8, r.year + (r.year >= now ? "*" : ""), { "text-anchor": "middle" });
    const hit = el("rect", { class: "bar-hit", x: m.l + i * bw, y: m.t, width: bw, height: H - m.t - m.b }, svg);
    hit.addEventListener("mousemove", (e) => showTip(e, String(r.year), [["Network annual mean", `${f1(r.no2_mean)} µg/m³`, css("--model")]]));
    hit.addEventListener("mouseleave", hideTip);
  });
  for (const [y, l] of [[th.eu_annual_limit, `EU annual limit (${th.eu_annual_limit})`], [th.eu_annual_limit_2030, `EU limit from 2030 (${th.eu_annual_limit_2030})`], [th.who_annual_guideline, `WHO guideline (${th.who_annual_guideline})`]]) {
    el("line", { class: "ref", x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y) }, svg);
    text(svg, W - m.r + 8, Y(y) + 4, l, { class: "ref-t" });
  }
  const first = rows[0], last = rows[rows.length - 1];
  legend("legend-trend", [[`Annual mean of hourly NO₂ across the network. ${last.year}* is partial (to ${S.model.data_until}). Change ${first.year}→${last.year}: ${Math.round((last.no2_mean / first.no2_mean - 1) * 100)}%.`, "transparent"]]);
}

load();
