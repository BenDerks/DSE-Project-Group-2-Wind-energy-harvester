/* windres front end: Leaflet map + controls. Talks only to the local FastAPI server. */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (typeof v === "number" ? v.toFixed(d) : String(v));
const STATUS_STYLE = {
  pass: { color: "#0d9488", fillColor: "#0d9488", fillOpacity: 0.55, weight: 1 },
  fail_era5: { color: "#e07a2e", fillColor: "#e07a2e", fillOpacity: 0.18, weight: 1 },
  insufficient: { color: "#c9a227", fillColor: "#c9a227", fillOpacity: 0.25, weight: 1, dashArray: "3 3" },
  not_analysed: { color: "#64748b", fillOpacity: 0.05, weight: 1, dashArray: "4 3" },
  era5_failed: { color: "#b42318", fillColor: "#b42318", fillOpacity: 0.25, weight: 1.5 },
  candidate: { color: "#3b6fd8", fillOpacity: 0.04, weight: 1 },
  fails_gwa: { color: "#b8c0cc", fillOpacity: 0.0, weight: 0.6 },
  excluded: { color: "#d4d4d8", fillColor: "#a1a1aa", fillOpacity: 0.12, weight: 0.3 },
  outside_geo: { color: "#cbd5e1", fillOpacity: 0.0, weight: 0.5, dashArray: "2 4" },
};
let META = null, map, overlays = [], cellLayer = null, coverageLayer = null, drawn = null, polygon = null, drawHandler = null, charts = [];

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok && r.status !== 409) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

function gwaCriteria() {
  const v = (id) => { const x = $(id).value; return x === "" ? null : Number(x); };
  return { height: Number($("#gwaHeight").value || 100), min_ws: v("#g_min_ws"), max_ws: v("#g_max_ws"), min_pd: v("#g_min_pd"),
           min_A: v("#g_min_A"), min_k: v("#g_min_k"), logic: $("#g_logic").value };
}
function era5Filters() {
  const f = {};
  $$("[data-f]").forEach((el) => { if (el.value !== "") f[el.dataset.f] = Number(el.value); });
  return f;
}
function commonParams() {
  const p = new URLSearchParams({ analysis_id: $("#analysis").value || "", height: $("#height").value || 100,
    period: $("#period").value || "full", filters: JSON.stringify(era5Filters()), logic: $("#logic").value });
  if ($("#lowThr").value !== "") p.set("low_threshold", $("#lowThr").value);
  if (polygon) p.set("polygon", JSON.stringify(polygon));
  if (!$("#analysis").value) p.delete("analysis_id");
  return p;
}

async function init() {
  map = L.map("map", { preferCanvas: true }).setView([52.2, 5.3], 7);
  // OpenStreetMap standard tiles (tile usage policy: light interactive use only, attribution required)
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors', maxZoom: 14,
    className: "basemap" }).addTo(map);
  drawn = new L.FeatureGroup().addTo(map);
  map.on(L.Draw.Event.CREATED, (e) => { drawn.clearLayers(); drawn.addLayer(e.layer);
    polygon = e.layer.getLatLngs()[0].map((ll) => [ll.lng, ll.lat]); refreshCells(); });
  await loadMeta();
  map.on("moveend", onMapMove);
  bind();
  refreshOverlay();
  refreshCells();
  pollJobs();
}

async function loadMeta() {
  META = await api("/api/meta");
  if (META.synthetic) {
    $("#banner").textContent = "SYNTHETIC ERA5 stand-in data loaded - software demonstration only, not ERA5 and not for design decisions.";
    $("#banner").classList.remove("hidden"); document.body.classList.add("has-banner");
  }
  const hs = new Set(); META.gwa_coverage.forEach((c) => c.heights.forEach((h) => hs.add(h)));
  const gh = $("#gwaHeight"); const prevGh = gh.value; gh.innerHTML = "";
  [...hs].sort((a, b) => a - b).forEach((h) => gh.add(new Option(`${h} m`, h)));
  const ds = META.screening?.crit || META.default_screening;
  gh.value = prevGh || ds.height || 100;
  if (!$("#g_min_ws").dataset.init) { $("#g_min_ws").value = ds.min_ws ?? ""; $("#g_min_ws").dataset.init = 1; }
  const an = $("#analysis"); const prev = an.value; an.innerHTML = "";
  META.analyses.forEach((a) => an.add(new Option(`${a.label} (${a.analysis_id})`, a.analysis_id)));
  if (prev) an.value = prev;
  fillAnalysisOptions();
  if (coverageLayer) coverageLayer.remove();
  // dashed GWA extents only for small regions; for a continent they are clutter
  coverageLayer = L.layerGroup((META.gwa_coverage.length <= 5 ? META.gwa_coverage : []).map((c) => L.rectangle([[c.south, c.west], [c.north, c.east]],
    { color: "#334155", weight: 1, dashArray: "6 4", fill: false, interactive: false }))).addTo(map);
  if (META.gwa_coverage.length && !map._fitted) {  // fit the union of all GWA files (one country or a continent)
    const g = META.gwa_coverage;
    map.fitBounds([[Math.min(...g.map((c) => c.south)), Math.min(...g.map((c) => c.west))],
                   [Math.max(...g.map((c) => c.north)), Math.max(...g.map((c) => c.east))]]);
    map._fitted = true; }
  if (META.population_filter?.min_density != null)
    META.status_labels.excluded = `Excluded - fewer than ${META.population_filter.min_density} people/km² (GHS-POP)`;
}

function fillAnalysisOptions() {
  const a = META.analyses.find((x) => x.analysis_id === $("#analysis").value);
  const h = $("#height"), p = $("#period"); const ph = h.value, pp = p.value;
  h.innerHTML = ""; p.innerHTML = "";
  if (!a) { $("#lowThr").placeholder = ""; return; }
  a.heights.forEach((x) => h.add(new Option(`${x} m${x > 100 ? " (extrap.)" : ""}`, x)));
  const order = ["full", "DJF", "MAM", "JJA", "SON", "deploy_worst"];
  const names = { full: "Full record", DJF: "Dec-Feb", MAM: "Mar-May", JJA: "Jun-Aug", SON: "Sep-Nov", deploy_worst: "Worst deployment window" };
  order.filter((x) => a.periods.includes(x)).forEach((x) => p.add(new Option(names[x], x)));
  h.value = ph || (a.heights.includes(100) ? 100 : a.heights[0]); p.value = pp || "full";
  $("#lowThr").placeholder = `${a.settings.low_wind_threshold_m_s} (stored)`;
}

function bind() {
  ["#gwaHeight", "#overlayMode"].forEach((s) => $(s).addEventListener("change", refreshOverlay));
  $("#analysis").addEventListener("change", () => { fillAnalysisOptions(); refreshCells(); });
  ["#height", "#period"].forEach((s) => $(s).addEventListener("change", refreshCells));
  $("#btnApply").addEventListener("click", refreshCells);
  $("#btnPreview").addEventListener("click", previewScreen);
  $("#btnSaveScreen").addEventListener("click", () => submitJob("screen", { criteria: gwaCriteria() }));
  $("#btnPipeline").addEventListener("click", () => submitJob("pipeline", {}));
  $("#btnDraw").addEventListener("click", () => { drawHandler = new L.Draw.Polygon(map, { shapeOptions: { color: "#0d7f78" } }); drawHandler.enable(); });
  $("#btnClearPoly").addEventListener("click", () => { drawn.clearLayers(); polygon = null; refreshCells(); });
  $("#btnTable").addEventListener("click", showTable);
  $("#btnExport").addEventListener("click", (e) => { e.preventDefault(); window.location = "/api/export.csv?" + commonParams(); });
  $("#closeDetail").addEventListener("click", () => $("#detail").classList.add("hidden"));
  api("/api/estimate").then((e) => { $("#estimateInfo").textContent = e.point_years_to_fetch
      ? `${e.point_years_to_fetch} point-years to fetch for ${e.n_points} points (${e.backend}); est. ${fmt(e.uncompressed_mb, 0)} MB uncompressed.`
      : `All candidate points have ERA5 data for the configured period (${META.era5_period.join(" to ")}).`; });
}

async function refreshOverlay() {
  // One seamless image for all countries (separate per-country images leave gaps along borders).
  const token = (refreshOverlay.token = (refreshOverlay.token || 0) + 1);
  overlays.forEach((o) => o.remove()); overlays = [];
  if ($("#overlayMode").value === "off") return;
  const c = gwaCriteria();
  if (!META.gwa_coverage.some((cov) => cov.heights.includes(c.height))) return;
  const q = new URLSearchParams({ height: c.height, mode: $("#overlayMode").value, logic: c.logic });
  Object.entries(c).forEach(([k, v]) => { if (v !== null && k !== "height" && k !== "logic") q.set(k, v); });
  const r = await fetch("/api/gwa/mosaic.png?" + q);
  if (!r.ok || token !== refreshOverlay.token) return;
  const b = JSON.parse(r.headers.get("X-Bounds"));  // [W, S, E, N] of the server's mosaic grid
  const url = URL.createObjectURL(await r.blob());
  if (token !== refreshOverlay.token) { URL.revokeObjectURL(url); return; }  // superseded by a newer request
  const o = L.imageOverlay(url, [[b[1], b[0]], [b[3], b[2]]], { opacity: 0.85, interactive: false });
  o.addTo(map); overlays.push(o);
}

async function previewScreen() {
  refreshOverlay();
  $("#screenInfo").textContent = "Screening…";
  const r = await api("/api/screen", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ criteria: gwaCriteria() }) });
  $("#screenInfo").innerHTML = `${r.n_candidate_cells} of ${r.n_cells} ERA5 cells contain passing GWA pixels; passing area ${fmt(r.pass_area_km2, 0)} km².` +
    (r.n_excluded_cells ? `<br>${r.n_excluded_cells} cells excluded by the population filter (fewer than ${r.population_filter.min_density} people/km²).` : "") +
    (r.missing?.length ? `<br><span style="color:var(--bad)">Missing: ${r.missing.join("; ")}</span>` : "") +
    `<br><span class="note">Preview only. "Save as candidates" persists it for ERA5.</span>`;
}

// Level of detail: zoomed out -> 0.5 deg blocks for the whole region (one request, reused while panning);
// zoomed in -> 0.25 deg ERA5 cells for the visible area only (re-requested when the view leaves the loaded area).
const BLOCK_MAX_ZOOM = 5, BLOCK_DEG = 0.5;
let cellsLoaded = null;  // { agg, bounds, params }

function onMapMove() {
  clearTimeout(onMapMove.t);
  onMapMove.t = setTimeout(() => {
    const wantAgg = map.getZoom() <= BLOCK_MAX_ZOOM;
    const c = cellsLoaded;
    if (!c || c.params !== commonParams().toString() || (!!c.agg) !== wantAgg || (!wantAgg && !c.bounds.contains(map.getBounds()))) refreshCells();
  }, 250);
}

async function refreshCells() {
  const token = (refreshCells.token = (refreshCells.token || 0) + 1);
  const params = commonParams();
  const q = new URLSearchParams(params); q.set("format", "columns");
  const agg = map.getZoom() <= BLOCK_MAX_ZOOM ? BLOCK_DEG : null;
  let bounds = null;
  if (agg) q.set("agg", agg);
  else { bounds = map.getBounds().pad(0.5);
    q.set("bbox", JSON.stringify([bounds.getWest(), bounds.getSouth(), bounds.getEast(), bounds.getNorth()])); }
  let r;
  try { r = await api("/api/cells?" + q); } catch (e) { console.error(e); return; }
  if (token !== refreshCells.token) return;  // a newer request superseded this one
  const keys = Object.keys(r.props), h = r.half;
  const feats = r.lat.map((la, i) => { const lo = r.lon[i], p = {};
    keys.forEach((k) => { p[k] = r.props[k][i]; });
    return { type: "Feature", properties: p,
      geometry: { type: "Polygon", coordinates: [[[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]] } }; });
  if (cellLayer) cellLayer.remove();
  cellLayer = L.geoJSON({ type: "FeatureCollection", features: feats }, {
    style: (f) => { const st = STATUS_STYLE[f.properties.status] || {};
      return (r.agg && f.properties.status === "pass") ? { ...st, fillOpacity: 0.2 + 0.6 * (f.properties.pass_share ?? 1) } : st; },
    onEachFeature: (f, layer) => {
      const p = f.properties;
      if (r.agg) {
        const parts = ["pass", "fail_era5", "insufficient", "not_analysed", "candidate", "excluded", "fails_gwa"]
          .filter((s) => p[`n_${s}`]).map((s) => `${p[`n_${s}`]} ${META.status_labels[s].split(" - ").pop().toLowerCase()}`);
        layer.bindTooltip(`<b>${r.agg}° block</b> (${p.n_cells} ERA5 cells)<br>${parts.join("<br>")}` +
          (p.best_mean_speed_m_s != null ? `<br>ERA5 mean speed: best ${fmt(p.best_mean_speed_m_s)}, average ${fmt(p.avg_mean_speed_m_s)} m/s` : "") +
          (p.pop_density_per_km2 != null ? `<br>Population ${fmt(p.pop_density_per_km2, 1)} /km²` : "") +
          `<br><i>click to zoom in to 0.25° cells</i>`, { sticky: true });
        layer.on("click", () => map.fitBounds(layer.getBounds(), { maxZoom: BLOCK_MAX_ZOOM + 3 }));
        return;
      }
      layer.bindTooltip(`<b>${p.point_id}</b><br>${META.status_labels[p.status]}` +
        (p.mean_speed_m_s != null ? `<br>ERA5 mean ${fmt(p.mean_speed_m_s)} m/s, PD ${fmt(p.mean_pd_w_m2, 0)} W/m²` : "") +
        (p.gwa_ws_mean_pass != null ? `<br>GWA mean (passing px) ${fmt(p.gwa_ws_mean_pass)} m/s` : "") +
        (p.pop_density_per_km2 != null ? `<br>Population ${fmt(p.pop_density_per_km2, 1)} /km²` : ""), { sticky: true });
      layer.on("click", () => showDetail(p.point_id));
    },
  }).addTo(map);
  cellsLoaded = { agg: r.agg, bounds, params: params.toString() };
  renderLegend(r.counts || {}, r.truncated, r.agg);
}

function renderLegend(counts, truncated, agg) {
  const order = ["pass", "fail_era5", "insufficient", "not_analysed", "era5_failed", "candidate", "fails_gwa", "excluded", "outside_geo"];
  $("#legend").innerHTML = order.map((s) => { const st = STATUS_STYLE[s];
    return `<div class="it"><span class="sw" style="border-color:${st.color};background:${st.fillColor || "transparent"};opacity:${Math.max(st.fillOpacity, .35) + .3}"></span>${META.status_labels[s]}<span class="n">${counts[s] || 0}</span></div>`; }).join("") +
    `<div class="it"><span class="sw" style="border:1px dashed #334155"></span>GWA data extent; outside = not processed (no data), not "unsuitable"</div>` +
    (agg ? `<div class="note">Counts are 0.25° ERA5 cells. Zoomed out, the map shows ${agg}° blocks (2×2 cells) coloured by the best status inside; darker teal = larger share of analysed cells passing. Zoom in or click a block for cells.</div>` : "") +
    (truncated ? `<div class="warn">Too many cells for this view; zoom in.</div>` : "");
}

async function showTable() {
  const r = await api("/api/table?" + commonParams());
  const cols = ["point_id", "location_id", "lat", "lon", "mean_speed_m_s", "mean_pd_w_m2", "weibull_A", "weibull_k", "coverage",
                "frac_below_threshold", "max_low_event_h", "p10_speed", "worst_window_mean_speed_m_s", "interannual_cv_speed", "height_method"];
  $("#tableBody").innerHTML = `<p class="info" style="padding:0 14px">${r.n} passing ERA5 points (showing up to 500), sorted by mean power density.</p>` +
    `<table class="data"><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
    r.rows.map((row) => `<tr data-p="${row.point_id}">${cols.map((c) => `<td>${typeof row[c] === "number" ? fmt(row[c], c.includes("frac") || c.includes("cv") || c === "coverage" ? 3 : 2) : (row[c] ?? "–")}</td>`).join("")}</tr>`).join("") +
    `</tbody></table>`;
  $$("#tableBody tr[data-p]").forEach((tr) => tr.addEventListener("click", () => { tableDlg.close(); showDetail(tr.dataset.p); }));
  tableDlg.showModal();
}

async function showDetail(pid) {
  const p = new URLSearchParams({ height: $("#height").value || 100, period: $("#period").value || "full" });
  if ($("#analysis").value) p.set("analysis_id", $("#analysis").value);
  if ($("#lowThr").value !== "") p.set("low_threshold", $("#lowThr").value);
  $("#detail").classList.remove("hidden");
  $("#detailBody").innerHTML = `<p class="info">Loading ${pid}…</p>`;
  const d = await api(`/api/location/${pid}?` + p);
  charts.forEach((c) => c.destroy()); charts = [];
  const s = d.stats || {};
  const sc = d.screening_cell || {};
  const loc = d.linked_locations?.[0];
  const row = (k, v, u = "") => `<tr><td>${k}</td><td>${v}${u ? " " + u : ""}</td></tr>`;
  const gwa = (d.gwa_values || []).map((g) => row(`${g.layer} @ ${g.height_m} m`, fmt(g.value, g.layer.includes("k") ? 2 : 1))).join("");
  const ok = (d.era5_years || []).filter((y) => y.status !== "failed").length;
  $("#detailBody").innerHTML = `
    <h3>ERA5 cell ${pid}</h3>
    <div><span class="tag">${fmt(d.height_m, 0)} m</span><span class="tag">${d.period}</span><span class="tag">${d.analysis_id || "no analysis"}</span></div>
    ${(d.warnings || []).map((w) => `<div class="warn">${w}</div>`).join("")}
    <h4><span class="tag src-gwa">GWA</span> screening (long-term means, not ERA5)</h4>
    <table class="kv">
      ${row("Passing pixels in cell", `${sc.n_pass ?? "–"} / ${sc.n_gwa_pixels ?? "–"}`)}
      ${row("Passing area", fmt(sc.pass_area_km2, 0), "km²")}
      ${row("Mean speed, passing pixels", fmt(sc.gwa_ws_mean_pass), "m/s")}
      ${loc ? row("Representative pixel", `${fmt(loc.lat, 4)}, ${fmt(loc.lon, 4)} (${fmt(loc.distance_km, 1)} km from ERA5 point)`) : ""}
      ${gwa}
    </table>
    <h4><span class="tag src-era5">ERA5</span> statistics at ${fmt(d.height_m, 0)} m (${s.height_method || "–"})</h4>
    <table class="kv">
      ${row("Mean speed", fmt(s.mean_speed_m_s), "m/s")}
      ${row("Mean power density, mean(½ρV³)", fmt(s.mean_pd_w_m2, 0), "W/m²")}
      ${row("½ρ̄(V̄)³ (shown only for contrast)", fmt(s.cube_of_mean_pd_w_m2, 0), "W/m²")}
      ${row("Weibull A / k (MLE)", `${fmt(s.weibull_A)} / ${fmt(s.weibull_k)}`)}
      ${row("Weibull fit: KS D, mean V³ ratio", `${fmt(s.ks_stat, 3)}, ${fmt(s.cube_ratio_fit_emp, 3)}`)}
      ${row("P10 / P50 / P90 speed", `${fmt(s.p10_speed, 1)} / ${fmt(s.p50_speed, 1)} / ${fmt(s.p90_speed, 1)}`, "m/s")}
      ${row("Max hourly-mean speed (not a gust)", fmt(s.max_hourly_speed_m_s, 1), "m/s")}
      ${row(`Fraction ≥ ${s.high_threshold_m_s} m/s`, fmt(s.frac_above_high_threshold, 4))}
      ${row(`Fraction < ${d.low_threshold_m_s} m/s`, fmt(s.frac_below_threshold, 3))}
      ${row("Longest low-wind event", `${fmt(s.max_low_event_h, 0)} h${s.max_low_event_is_censored ? " (censored)" : ""}`)}
      ${row("Low-wind events ≥24 h / ≥72 h", `${s.n_low_events_ge_24h ?? "–"} / ${s.n_low_events_ge_72h ?? "–"}`)}
      ${s.worst_window_mean_speed_m_s !== undefined ? row("Worst 182-day mean speed", `${fmt(s.worst_window_mean_speed_m_s)} m/s from ${s.worst_window_mean_speed_start}`) : ""}
      ${s.interannual_cv_speed !== undefined ? row("Inter-annual CV of mean speed", fmt(s.interannual_cv_speed, 3), `(${s.n_complete_years} yrs)`) : ""}
      ${s.occurrence_start ? row("Worst deployment window starts", s.occurrence_start, `(of ${s.n_occurrences})`) : ""}
      ${row("Coverage (valid / expected h)", `${fmt(s.coverage, 4)} (${s.n_valid}/${s.n_expected})`)}
      ${s.alpha_median !== undefined ? row("Shear exponent median (P10–P90)", `${fmt(s.alpha_median, 3)} (${fmt(s.alpha_p10, 2)}–${fmt(s.alpha_p90, 2)})`) : ""}
      ${row("Air density", `${fmt(s.mean_rho_kg_m3, 3)} kg/m³ (${s.density_method || "–"})`)}
      ${row("ERA5 years stored", `${ok} / ${(d.era5_years || []).length}`)}
      ${row("Dataset", (d.datasets || []).map((x) => x.name + (x.is_synthetic ? " [SYNTHETIC]" : "")).join(", "))}
    </table>
    <p class="note">The longest low-wind event is a resource statistic. Required storage autonomy depends on the load, storage efficiency, generator output between events and recovery time, and must come from a time-domain dispatch simulation.</p>
    <h4>Speed distribution vs Weibull fit</h4><div class="chart"><canvas id="cHist"></canvas></div>
    <h4>Daily mean speed</h4><div class="chart"><canvas id="cDaily"></canvas></div>
    <h4>Monthly climatology</h4><div class="chart"><canvas id="cMonth"></canvas></div>
    <h4>Longest low-wind events (&lt; ${d.low_threshold_m_s} m/s)</h4>
    <table class="kv">${(d.top_events || []).map((e) => row(`${e.start.slice(0, 13)} → ${e.end.slice(0, 13)}`, `${fmt(e.duration_h, 0)} h${e.censored_start || e.censored_end ? " *" : ""}`)).join("") || row("none", "")}</table>
    <p class="note">* censored by record boundary or data gap (true duration may be longer).</p>`;
  if (!d.histogram) return;
  const base = { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { labels: { boxWidth: 10, font: { size: 11 } } } } };
  charts.push(new Chart($("#cHist"), { data: { labels: d.histogram.centres.map((c) => c.toFixed(1)), datasets: [
    { type: "bar", label: "ERA5 hourly (density)", data: d.histogram.density, backgroundColor: "#0d948866" },
    { type: "line", label: "Weibull pdf", data: d.histogram.weibull_pdf, borderColor: "#e07a2e", pointRadius: 0, borderWidth: 2 }] },
    options: { ...base, scales: { x: { title: { display: true, text: "m/s" }, ticks: { maxTicksLimit: 10 } } } } }));
  charts.push(new Chart($("#cDaily"), { type: "line", data: { labels: d.daily.t, datasets: [{ label: "daily mean (m/s)", data: d.daily.v, borderColor: "#0d7f78", borderWidth: 1, pointRadius: 0 }] },
    options: { ...base, scales: { x: { ticks: { maxTicksLimit: 6 } } } } }));
  const mn = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"];
  charts.push(new Chart($("#cMonth"), { type: "bar", data: { labels: d.monthly.map((m) => mn[m.month - 1]), datasets: [{ label: "mean speed (m/s)", data: d.monthly.map((m) => m.mean_speed_m_s), backgroundColor: "#3b6fd8aa" }] }, options: base }));
}

async function submitJob(kind, params) {
  let r = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, params }) });
  if (r.needs_confirmation) {
    const e = r.estimate;
    if (!confirm(`Large ERA5 job: ${e.n_points} points, ~${fmt(e.uncompressed_mb, 0)} MB uncompressed (estimate). Continue?`)) return;
    r = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, params: { ...params, confirm: true } }) });
  }
  if (r.detail) alert(r.detail);
  pollJobs();
}

let lastRunning = false;
async function pollJobs() {
  try {
    const jobs = await api("/api/jobs");
    $("#jobs").innerHTML = jobs.slice(0, 5).map((j) => `<div class="job ${j.status}"><b>${j.kind}</b> · ${j.status}
      ${j.status === "running" ? `<button class="ghost" style="float:right;padding:1px 6px" onclick="fetch('/api/jobs/${j.job_id}/cancel',{method:'POST'})">Cancel</button>` : ""}
      <div class="bar"><div style="width:${(j.progress || 0) * 100}%"></div></div><div class="msg">${(j.message || "").slice(0, 160)}</div></div>`).join("") || `<div class="info">No jobs yet.</div>`;
    const running = jobs.some((j) => j.status === "running" || j.status === "queued");
    if (lastRunning && !running) { await loadMeta(); refreshCells(); }
    lastRunning = running;
    setTimeout(pollJobs, running ? 1500 : 6000);
  } catch (e) { setTimeout(pollJobs, 6000); }
}

init();
