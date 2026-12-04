/* Offline wind resource map. Data: window.WR_CELLS (data/cells.js), window.WR_LAND (data/land.js).
   Zoom <= BLOCK_MAX_ZOOM shows 0.5 degree blocks (average of the analysed cells inside), deeper zooms show 0.25 degree cells. */
(function () {
  "use strict";
  var D = window.WR_CELLS, LAND = window.WR_LAND;
  var loading = document.getElementById("loading");
  if (!D || !window.L) {
    loading.textContent = "The map data could not be loaded. Unzip the whole folder first, then open the map again.";
    return;
  }
  var BLOCK_MAX_ZOOM = 5;
  var M = D.meta, METRICS = M.metrics;
  var N = D.ilat.length, NA = D.c.length;
  var state = { metric: "ws", h: M.heights.indexOf(M.gwa_level) >= 0 ? M.gwa_level : 100, showOther: true, street: false, sel: -1 };
  var $ = function (id) { return document.getElementById(id); };

  // ------------------------------------------------------------------ helpers
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]; }); }
  function fmt(v, d) { return v == null || !isFinite(v) ? "–" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }); }
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function isDark() {
    var t = document.documentElement.getAttribute("data-theme");
    if (t) return t === "dark";
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function ramp(md) { var r = M.ramps[md.ramp].slice(); return isDark() ? r.reverse() : r; } // low values recede toward the surface
  function binOf(v, bins) { var k = 0; while (k < bins.length && v >= bins[k]) k++; return k; }
  function binLabels(bins) {
    var f = function (x) { return String(x); };
    var out = ["< " + f(bins[0])];
    for (var i = 0; i < bins.length - 1; i++) out.push(f(bins[i]) + "–" + f(bins[i + 1]));
    out.push("≥ " + f(bins[bins.length - 1]));
    return out;
  }
  function latStr(a) { return fmt(Math.abs(a), 2) + "° " + (a >= 0 ? "N" : "S"); }
  function lonStr(o) { return fmt(Math.abs(o), 2) + "° " + (o >= 0 ? "E" : "W"); }
  var t0 = new Date(M.period_start.replace(" ", "T") + "Z");
  function hourDate(h) {
    var d = new Date(t0.getTime() + h * 3600e3);
    return d.toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
  }

  // ------------------------------------------------------------------ values
  function value(metric, h, i) {
    if (i >= NA) return null;
    var x;
    if (metric === "ws") { x = D.ws[h][i]; return x == null ? null : x / 100; }
    if (metric === "pd") { x = D.pd[h][i]; return x == null ? null : x; }
    var c = D.ci[h];
    if (!c) return null;
    if (metric === "share") return c.valid[i] ? 100 * c.ge[i] / c.valid[i] : null;
    if (metric === "longest") return c.l1[i] == null ? null : c.l1[i] / 24;
    return null;
  }
  function valueText(metric, v) {
    if (v == null) return "–";
    if (metric === "ws") return fmt(v, 1) + " m/s";
    if (metric === "pd") return fmt(v, 0) + " W/m²";
    if (metric === "share") return fmt(v, 0) + " % of hours";
    return fmt(v, 1) + " days";
  }

  // ------------------------------------------------------------------ spatial index
  var KEY = function (a, o) { return (a + 2000) * 8000 + (o + 4000); };
  var cellIdx = new Map();
  for (var i = 0; i < N; i++) cellIdx.set(KEY(D.ilat[i], D.ilon[i]), i);
  function buckets(lat4, lon4, n, size) { // items in buckets of `size` index units
    var m = new Map();
    for (var j = 0; j < n; j++) {
      var k = KEY(Math.floor(lat4[j] / size), Math.floor(lon4[j] / size));
      var b = m.get(k); if (!b) { b = []; m.set(k, b); } b.push(j);
    }
    return m;
  }
  var cellBuckets = buckets(D.ilat, D.ilon, N, 8); // 2 degree buckets

  var blockCache = {};
  function blocks() { // 0.5 degree blocks for the current metric and height
    var ck = state.metric + state.h;
    if (blockCache[ck]) return blockCache[ck];
    var map = new Map(), list = [];
    for (var j = 0; j < N; j++) {
      var bl = Math.floor(D.ilat[j] / 2), bo = Math.floor(D.ilon[j] / 2), k = KEY(bl, bo);
      var b = map.get(k);
      if (!b) { b = { bl: bl, bo: bo, sum: 0, n: 0, min: Infinity, max: -Infinity, cells: 0, c1: 0, c2: 0, c5: 0 }; map.set(k, b); list.push(b); }
      b.cells++;
      if (D.st[j] === 0) {
        var v = value(state.metric, state.h, j);
        if (v != null) { b.sum += v; b.n++; if (v < b.min) b.min = v; if (v > b.max) b.max = v; }
      } else if (D.st[j] === 2) b.c2++; else if (D.st[j] === 5) b.c5++; else b.c1++;
    }
    var bl4 = new Int32Array(list.length), bo4 = new Int32Array(list.length);
    list.forEach(function (b, k) { b.v = b.n ? b.sum / b.n : null; bl4[k] = b.bl; bo4[k] = b.bo; });
    var out = { list: list, map: map, buckets: buckets(bl4, bo4, list.length, 4) };
    blockCache[ck] = out;
    return out;
  }

  // ------------------------------------------------------------------ projection (Web Mercator, as Leaflet)
  function mx(lon, W) { return (lon + 180) / 360 * W; }
  function my(lat, W) { var s = Math.sin(Math.max(-85, Math.min(85, lat)) * Math.PI / 180); return (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * W; }
  function unY(y, W) { var n = Math.PI - 2 * Math.PI * y / W; return 180 / Math.PI * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n))); }
  function tileFrame(coords, size) {
    var W = 256 * Math.pow(2, coords.z), x0 = coords.x * size.x, y0 = coords.y * size.y;
    return { W: W, x0: x0, y0: y0, lonW: x0 / W * 360 - 180, lonE: (x0 + size.x) / W * 360 - 180,
             latN: unY(y0, W), latS: unY(y0 + size.y, W) };
  }
  function newCanvas(size) {
    var c = document.createElement("canvas"), r = window.devicePixelRatio || 1;
    c.width = size.x * r; c.height = size.y * r; c.style.width = size.x + "px"; c.style.height = size.y + "px";
    var ctx = c.getContext("2d"); ctx.scale(r, r);
    return { c: c, ctx: ctx };
  }
  function blockStatus(b) { return b.c5 >= b.c1 && b.c5 >= b.c2 && b.c5 > 0 ? 5 : b.c2 >= b.c1 ? 2 : 1; }
  function dotPattern(ctx) {
    var p = document.createElement("canvas"); p.width = p.height = 6;
    var g = p.getContext("2d");
    g.fillStyle = css("--sparse"); g.fillRect(0, 0, 6, 6);
    g.fillStyle = css("--dots"); g.fillRect(2, 2, 1.6, 1.6);
    return ctx.createPattern(p, "repeat");
  }
  function hatchPattern(ctx) {
    var p = document.createElement("canvas"); p.width = p.height = 8;
    var g = p.getContext("2d");
    g.fillStyle = css("--sparse"); g.fillRect(0, 0, 8, 8);
    g.strokeStyle = css("--hatch"); g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(-2, 10); g.lineTo(10, -2); g.moveTo(-2, 2); g.lineTo(2, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.stroke();
    return ctx.createPattern(p, "repeat");
  }

  // ------------------------------------------------------------------ layers
  var CellLayer = L.GridLayer.extend({
    createTile: function (coords) {
      var size = this.getTileSize(), t = newCanvas(size), ctx = t.ctx, f = tileFrame(coords, size);
      var md = METRICS[state.metric], cols = ramp(md), below = css("--below"), hatch = hatchPattern(ctx), dots = dotPattern(ctx);
      var styleOf = function (st) { return st === 2 ? hatch : st === 5 ? dots : below; };
      var useBlocks = coords.z <= BLOCK_MAX_ZOOM;
      function rect(latC, lonC, half, fill) {
        var x1 = Math.floor(mx(lonC - half, f.W) - f.x0), x2 = Math.ceil(mx(lonC + half, f.W) - f.x0);
        var y1 = Math.floor(my(latC + half, f.W) - f.y0), y2 = Math.ceil(my(latC - half, f.W) - f.y0);
        ctx.fillStyle = fill; ctx.fillRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
      }
      var j, b, k, bucket, a, o;
      if (useBlocks) {
        var B = blocks(), bs = 4;
        for (a = Math.floor(f.latS * 2 / bs) - 1; a <= Math.floor(f.latN * 2 / bs) + 1; a++) {
          for (o = Math.floor(f.lonW * 2 / bs) - 1; o <= Math.floor(f.lonE * 2 / bs) + 1; o++) {
            bucket = B.buckets.get(KEY(a, o)); if (!bucket) continue;
            for (k = 0; k < bucket.length; k++) {
              b = B.list[bucket[k]];
              var latC = b.bl / 2 + 0.125, lonC = b.bo / 2 + 0.125;
              if (b.v != null) rect(latC, lonC, 0.25, cols[binOf(b.v, md.bins)]);
              else if (state.showOther && b.n === 0) rect(latC, lonC, 0.25, styleOf(blockStatus(b)));
            }
          }
        }
      } else {
        for (a = Math.floor(f.latS * 4 / 8) - 1; a <= Math.floor(f.latN * 4 / 8) + 1; a++) {
          for (o = Math.floor(f.lonW * 4 / 8) - 1; o <= Math.floor(f.lonE * 4 / 8) + 1; o++) {
            bucket = cellBuckets.get(KEY(a, o)); if (!bucket) continue;
            for (k = 0; k < bucket.length; k++) {
              j = bucket[k];
              var la = D.ilat[j] / 4, lo = D.ilon[j] / 4;
              if (D.st[j] === 0) {
                var v = value(state.metric, state.h, j);
                if (v != null) rect(la, lo, 0.125, cols[binOf(v, md.bins)]);
              } else if (state.showOther) rect(la, lo, 0.125, styleOf(D.st[j]));
            }
          }
        }
      }
      return t.c;
    }
  });

  var rings = []; // decoded land rings: {c: country, xy: Float32Array, w, s, e, n}
  if (LAND) {
    LAND.countries.forEach(function (cr, ci) {
      cr.forEach(function (enc) {
        var n = enc.length / 2, xy = new Float32Array(enc.length), x = enc[0], y = enc[1];
        var w = Infinity, s = Infinity, e = -Infinity, nn = -Infinity;
        for (var p = 0; p < n; p++) {
          if (p > 0) { x += enc[2 * p]; y += enc[2 * p + 1]; }
          var X = x / LAND.scale, Y = y / LAND.scale;
          xy[2 * p] = X; xy[2 * p + 1] = Y;
          if (X < w) w = X; if (X > e) e = X; if (Y < s) s = Y; if (Y > nn) nn = Y;
        }
        rings.push({ c: ci, xy: xy, w: w, s: s, e: e, n: nn });
      });
    });
  }
  function drawRings(ctx, f, fill) {
    var last = -1;
    ctx.beginPath();
    for (var r = 0; r < rings.length; r++) {
      var R = rings[r];
      if (R.e < f.lonW - 0.5 || R.w > f.lonE + 0.5 || R.n < f.latS - 0.5 || R.s > f.latN + 0.5) continue;
      if (fill && R.c !== last && last !== -1) { ctx.fill("evenodd"); ctx.beginPath(); }
      last = R.c;
      var xy = R.xy;
      for (var p = 0; p < xy.length; p += 2) {
        var X = mx(xy[p], f.W) - f.x0, Y = my(xy[p + 1], f.W) - f.y0;
        if (p === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
      }
      ctx.closePath();
    }
    if (fill) ctx.fill("evenodd"); else ctx.stroke();
  }
  var LandLayer = L.GridLayer.extend({
    createTile: function (coords) {
      var size = this.getTileSize(), t = newCanvas(size), f = tileFrame(coords, size);
      t.ctx.fillStyle = css("--land"); drawRings(t.ctx, f, true);
      return t.c;
    }
  });
  var BorderLayer = L.GridLayer.extend({
    createTile: function (coords) {
      var size = this.getTileSize(), t = newCanvas(size), f = tileFrame(coords, size);
      t.ctx.strokeStyle = css("--border"); t.ctx.lineWidth = coords.z >= 6 ? 1 : 0.6; t.ctx.lineJoin = "round";
      drawRings(t.ctx, f, false);
      return t.c;
    }
  });

  // ------------------------------------------------------------------ map
  var map = L.map("map", { minZoom: 2, maxZoom: 11, worldCopyJump: true, zoomSnap: 1, preferCanvas: true });
  map.createPane("land").style.zIndex = 200;
  map.createPane("street").style.zIndex = 210;
  map.createPane("cells").style.zIndex = 400;
  map.createPane("borders").style.zIndex = 450;
  map.createPane("labels").style.zIndex = 460;
  ["cells", "borders", "labels", "land", "street"].forEach(function (p) { map.getPane(p).style.pointerEvents = "none"; });
  var credits = "ERA5: Copernicus Climate Change Service · Wind atlas: GWA 4 (DTU) · Population: GHS (JRC) · Boundaries: Natural Earth";
  map.attributionControl.addAttribution(credits);
  var land = new LandLayer({ pane: "land", updateWhenZooming: false });
  var cells = new CellLayer({ pane: "cells", updateWhenZooming: false, keepBuffer: 1 });
  var borders = new BorderLayer({ pane: "borders", updateWhenZooming: false });
  land.addTo(map); cells.addTo(map); borders.addTo(map);
  var cartoAttr = "© <a href=\"https://www.openstreetmap.org/copyright\" target=\"_blank\" rel=\"noopener\">OpenStreetMap</a> contributors © <a href=\"https://carto.com/attributions\" target=\"_blank\" rel=\"noopener\">CARTO</a>";
  function cartoUrl(kind) { return "https://{s}.basemaps.cartocdn.com/" + (isDark() ? "dark" : "light") + "_" + kind + "/{z}/{x}/{y}{r}.png"; }
  var streetBase = null, streetLabels = null;
  function setStreet(on) {
    state.street = on;
    if (streetBase) { map.removeLayer(streetBase); map.removeLayer(streetLabels); streetBase = streetLabels = null; }
    if (on) {
      streetBase = L.tileLayer(cartoUrl("nolabels"), { pane: "street", subdomains: "abcd", maxZoom: 19, attribution: cartoAttr }).addTo(map);
      streetLabels = L.tileLayer(cartoUrl("only_labels"), { pane: "labels", subdomains: "abcd", maxZoom: 19 }).addTo(map);
      map.removeLayer(land);
    } else if (!map.hasLayer(land)) land.addTo(map);
    map.getPane("cells").style.opacity = on ? 0.78 : 1;
  }
  map.fitBounds([[-45, -110], [55, 175]]);
  loading.hidden = true;

  // ------------------------------------------------------------------ controls
  var mSel = $("metric");
  Object.keys(METRICS).forEach(function (k) {
    var o = document.createElement("option"); o.value = k; o.textContent = METRICS[k].label; mSel.appendChild(o);
  });
  var hBox = $("heights");
  M.heights.forEach(function (h) {
    var b = document.createElement("button");
    b.type = "button"; b.textContent = h + " m"; b.dataset.h = h; b.setAttribute("role", "radio");
    b.addEventListener("click", function () { if (!b.disabled) { state.h = h; refresh(); } });
    hBox.appendChild(b);
  });
  mSel.addEventListener("change", function () {
    state.metric = mSel.value;
    if (METRICS[state.metric].heights.indexOf(state.h) < 0) state.h = METRICS[state.metric].heights[0];
    refresh();
  });
  $("show-other").addEventListener("change", function (e) { state.showOther = e.target.checked; cells.redraw(); renderLegend(); });
  $("street").addEventListener("change", function (e) { setStreet(e.target.checked); });

  function syncControls() {
    mSel.value = state.metric;
    var hs = METRICS[state.metric].heights;
    Array.prototype.forEach.call(hBox.children, function (b) {
      var h = +b.dataset.h, ok = hs.indexOf(h) >= 0;
      b.disabled = !ok;
      b.title = ok ? "" : "Computed for " + hs.join(" m and ") + " m only";
      b.setAttribute("aria-checked", String(h === state.h));
    });
  }
  function refresh() {
    syncControls(); cells.redraw(); renderLegend();
    if (state.sel >= 0) openPanel(state.sel);
  }

  // ------------------------------------------------------------------ legend
  var legend = $("legend");
  function renderLegend() {
    var md = METRICS[state.metric], cols = ramp(md), labels = binLabels(md.bins), z = map.getZoom();
    var html = "<h2>" + esc(md.label) + " · " + state.h + " m</h2><p class=\"unit\">" + esc(md.unit) +
      (state.h > 100 ? " · extrapolated above 100 m" : state.h < 100 ? " · interpolated between 10 m and 100 m" : "") + "</p><ul>";
    for (var k = labels.length - 1; k >= 0; k--) html += "<li><span class=\"sw\" style=\"background:" + cols[k] + "\"></span>" + esc(labels[k]) + "</li>";
    html += "</ul>";
    if (state.showOther) {
      html += "<div class=\"sep\"></div><ul><li><span class=\"sw\" style=\"background:var(--below)\"></span>" + esc(belowLabel()) + "</li><li><span class=\"sw hatched\" style=\"background-color:var(--sparse)\"></span>Not analysed: under " +
        M.min_pop_density + " person/km²</li>" +
        (M.min_era5_speed ? "<li><span class=\"sw dotted\" style=\"background-color:var(--sparse)\"></span>Removed: ERA5 mean at " +
          M.era5_filter_height + " m below " + M.min_era5_speed + " m/s</li>" : "") + "</ul>";
    }
    html += "<p class=\"note\">" + (z <= BLOCK_MAX_ZOOM ? "Zoomed out: 0.5° blocks show the average of their analysed cells. Zoom in for single cells."
      : "0.25° cells (about 28 km). Click a cell for all its numbers.") + "</p><button type=\"button\" class=\"collapse\">" +
      (legend.classList.contains("small") ? "Show legend" : "Hide legend") + "</button>";
    legend.innerHTML = html;
  }
  legend.addEventListener("click", function (e) {
    if (e.target.classList.contains("collapse")) { legend.classList.toggle("small"); renderLegend(); }
  });
  map.on("zoomend", function () { renderLegend(); hideTip(); });

  // ------------------------------------------------------------------ hover and click
  var tip = $("tip");
  function hideTip() { tip.hidden = true; }
  function lookup(latlng) {
    var ll = latlng.wrap(), a = Math.round(ll.lat * 4), o = Math.round(ll.lng * 4);
    if (o >= 720) o -= 1440;
    if (map.getZoom() <= BLOCK_MAX_ZOOM) {
      var b = blocks().map.get(KEY(Math.floor(a / 2), Math.floor(o / 2)));
      return b ? { block: b } : null;
    }
    var j = cellIdx.get(KEY(a, o));
    return j == null ? null : { cell: j };
  }
  var atlasLevel = M.gwa_level + " m" + (M.gwa_level !== M.gwa_file_height ? " (estimated)" : "");
  function belowLabel() {
    return M.min_share ? "Not analysed: under " + Math.round(100 * M.min_share) + " % of the land reaches " + M.gwa_threshold + " m/s at " + M.gwa_level + " m in the wind atlas"
      : "Not analysed: no spot reaches " + M.gwa_threshold + " m/s at " + M.gwa_level + " m in the wind atlas";
  }
  function statusText(st, j) {
    if (st === 2) return "Not analysed: fewer than " + M.min_pop_density + " person per km²";
    if (st === 5) {
      return "Removed: ERA5 mean speed at " + M.era5_filter_height + " m" + (j != null && D.sv[j] != null ? " is " + fmt(D.sv[j] / 100, 1) + " m/s," : "") +
        " below " + M.min_era5_speed + " m/s";
    }
    if (j != null && M.min_share && D.wf[j] != null) {
      return "Not analysed: " + D.wf[j] + " % of the land reaches " + M.gwa_threshold + " m/s at " + atlasLevel + " in the wind atlas (" +
        Math.round(100 * M.min_share) + " % needed)";
    }
    return belowLabel();
  }
  function tipHtml(hit) {
    var md = METRICS[state.metric], lab = esc(md.label) + " at " + state.h + " m";
    if (hit.block) {
      var b = hit.block;
      if (!b.n) return "<span class=\"muted\">" + esc(statusText(blockStatus(b))) + "</span>";
      return lab + "<br><b>" + valueText(state.metric, b.v) + "</b> average of " + b.n + " analysed cell" + (b.n > 1 ? "s" : "") +
        (b.n > 1 ? "<br><span class=\"muted\">range " + valueText(state.metric, b.min) + " to " + valueText(state.metric, b.max) + "</span>" : "") +
        "<br><span class=\"muted\">Click to zoom in</span>";
    }
    var j = hit.cell;
    if (D.st[j] !== 0) return "<span class=\"muted\">" + esc(statusText(D.st[j], j)) + "</span>";
    return "<span class=\"muted\">" + esc(D.countries[D.c[j]]) + "</span><br>" + lab + "<br><b>" +
      valueText(state.metric, value(state.metric, state.h, j)) + "</b><br><span class=\"muted\">Click for details</span>";
  }
  var pending = null;
  map.on("mousemove", function (e) {
    pending = e;
    window.requestAnimationFrame(function () {
      if (!pending) return;
      var ev = pending; pending = null;
      var hit = lookup(ev.latlng);
      if (!hit || (hit.cell != null && D.st[hit.cell] !== 0 && !state.showOther) || (hit.block && !hit.block.n && !state.showOther)) { hideTip(); return; }
      tip.innerHTML = tipHtml(hit); tip.hidden = false;
      var p = ev.containerPoint, box = map.getContainer().getBoundingClientRect();
      var x = p.x + 14, y = p.y + 14;
      if (x + tip.offsetWidth > box.width - 8) x = p.x - tip.offsetWidth - 14;
      if (y + tip.offsetHeight > box.height - 8) y = p.y - tip.offsetHeight - 14;
      tip.style.left = x + "px"; tip.style.top = y + "px";
    });
  });
  map.on("mouseout", hideTip);
  map.on("click", function (e) {
    var hit = lookup(e.latlng);
    if (!hit) return;
    if (hit.block) {
      if (hit.block.n || state.showOther) map.setView([hit.block.bl / 2 + 0.125, hit.block.bo / 2 + 0.125], BLOCK_MAX_ZOOM + 2);
      return;
    }
    if (D.st[hit.cell] === 0) openPanel(hit.cell);
  });

  // ------------------------------------------------------------------ details panel
  var panel = $("panel"), selRect = null;
  function closePanel() {
    panel.hidden = true; state.sel = -1;
    if (selRect) { map.removeLayer(selRect); selRect = null; }
  }
  function spellCell(c, j) {
    if (c.l1[j] == null) return "–";
    if (!c.l1[j]) return "<span class=\"big\">none</span>";
    var s = c.ls[j], e = s + c.l1[j] - 1;
    return "<span class=\"big\">" + fmt(c.l1[j] / 24, 1) + " days</span><span class=\"sm\">" + fmt(c.l1[j], 0) + " h · " +
      esc(hourDate(s)) + " to " + esc(hourDate(e)) + " UTC</span>" +
      (c.lc[j] ? "<span class=\"sm\">Runs into the start or end of the year: may be longer</span>" : "");
  }
  function openPanel(j) {
    state.sel = j;
    var la = D.ilat[j] / 4, lo = D.ilon[j] / 4, cut = M.cutin, hs = M.heights, ch = M.cutin_heights;
    var h = "<header><div><p class=\"eyebrow\">" + esc(D.countries[D.c[j]] || "Location") + "</p><h2>" + latStr(la) + ", " + lonStr(lo) +
      "</h2><p class=\"coords\">0.25° cell, about 28 × " + fmt(27.8 * Math.cos(la * Math.PI / 180), 0) + " km</p></div>" +
      "<button type=\"button\" class=\"close\" aria-label=\"Close details\">×</button></header>";
    h += "<section><h3>Wind by height</h3><table><thead><tr><th>Height</th><th>Mean speed</th><th>Power density</th><th>Weibull A / k</th></tr></thead><tbody>";
    hs.forEach(function (hh) {
      h += "<tr" + (hh === state.h ? " class=\"cur\"" : "") + "><th>" + hh + " m" + (hh > 100 ? "<span class=\"flag\">extrap.</span>" : hh < 100 ? "<span class=\"flag\">interp.</span>" : "") + "</th><td>" +
        fmt(D.ws[hh][j] / 100, 1) + " m/s</td><td>" + fmt(D.pd[hh][j], 0) + " W/m²</td><td>" + fmt(D.wa[hh][j] / 100, 1) + " / " +
        fmt(D.wk[hh][j] / 100, 2) + "</td></tr>";
    });
    h += "</tbody></table><p class=\"note\">Means over " + esc(String(M.year)) + ". 40 m is interpolated and 200–400 m are extrapolated from ERA5's 10 m and 100 m winds.</p></section>";
    h += "<section><h3>Cut-in speed " + cut + " m/s</h3><table><thead><tr><th></th>";
    ch.forEach(function (hh) { h += "<th>" + hh + " m</th>"; });
    h += "</tr></thead><tbody>";
    function row(label, f) { h += "<tr><th>" + label + "</th>"; ch.forEach(function (hh) { h += "<td>" + f(D.ci[hh], j) + "</td>"; }); h += "</tr>"; }
    row("At or above " + cut + " m/s", function (c, j) {
      return c.valid[j] ? "<span class=\"big\">" + fmt(100 * c.ge[j] / c.valid[j], 0) + " %</span><span class=\"sm\">" +
        fmt(c.ge[j], 0) + " of " + fmt(c.valid[j], 0) + " h</span>" : "–";
    });
    row("Longest spell below", spellCell);
    row("2nd and 3rd longest", function (c, j) { return fmt(c.l2[j], 0) + " h<span class=\"sm\">" + fmt(c.l3[j], 0) + " h</span>"; });
    row("Spells ≥ 24 h", function (c, j) { return fmt(c.n24[j], 0); });
    row("Spells ≥ 72 h", function (c, j) { return fmt(c.n72[j], 0); });
    row("Average spell below", function (c, j) { return fmt(c.mean[j] / 10, 0) + " h<span class=\"sm\">" + fmt(c.n[j], 0) + " spells</span>"; });
    h += "</tbody></table><p class=\"note\">A spell is a run of consecutive hours below " + cut + " m/s.</p></section>";
    var seasons = [["DJF", "Dec–Feb"], ["MAM", "Mar–May"], ["JJA", "Jun–Aug"], ["SON", "Sep–Nov"]];
    h += "<section><h3>Mean speed by season</h3><table><thead><tr><th></th>";
    ch.forEach(function (hh) { h += "<th>" + hh + " m</th>"; });
    h += "</tr></thead><tbody>";
    seasons.forEach(function (s) {
      h += "<tr><th>" + s[1] + "</th>";
      ch.forEach(function (hh) { h += "<td>" + fmt(D.season[hh][s[0]][j] / 100, 1) + " m/s</td>"; });
      h += "</tr>";
    });
    h += "</tbody></table></section>";
    h += "<section><h3>Screening</h3><dl>" +
      "<dt>Wind atlas mean at " + atlasLevel + ", windy part</dt><dd>" + fmt(D.gwa[j] / 100, 1) + " m/s</dd>" +
      "<dt>Land with ≥ " + M.gwa_threshold + " m/s in the wind atlas</dt><dd>" + fmt(D.area[j], 0) + " km² (" + fmt(D.wf[j], 0) + " %)</dd>" +
      "<dt>Population density</dt><dd>" + fmt(D.pop[j] / 10, 1) + " per km²</dd>" +
      "<dt>Hours with data</dt><dd>" + fmt(D.cov[j] / 10, 1) + " %</dd></dl>" +
      "<p class=\"note\">The wind atlas (250 m pixels) shows local potential that the 28 km ERA5 cell smooths out.</p></section>";
    panel.innerHTML = h; panel.hidden = false; panel.scrollTop = 0;
    panel.querySelector(".close").addEventListener("click", closePanel);
    if (selRect) map.removeLayer(selRect);
    selRect = L.rectangle([[la - 0.125, lo - 0.125], [la + 0.125, lo + 0.125]],
      { pane: "borders", color: css("--ink"), weight: 2, fill: false, interactive: false }).addTo(map);
  }
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !panel.hidden) closePanel(); });

  // ------------------------------------------------------------------ find
  $("find").addEventListener("submit", function (e) {
    e.preventDefault();
    var m = $("find-input").value.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)$/);
    if (!m) { $("find-input").setCustomValidity("Type latitude, longitude, for example -1.29, 36.82"); $("find-input").reportValidity(); return; }
    $("find-input").setCustomValidity("");
    var lat = +m[1], lon = +m[2];
    map.setView([lat, lon], Math.max(map.getZoom(), 7));
    var j = cellIdx.get(KEY(Math.round(lat * 4), Math.round(lon * 4)));
    if (j != null && D.st[j] === 0) openPanel(j); else closePanel();
  });
  $("find-input").addEventListener("input", function (e) { e.target.setCustomValidity(""); });

  // ------------------------------------------------------------------ header, about, theme
  $("title").textContent = "Wind resource " + M.year;
  document.title = "Wind Resource Map " + M.year;
  $("subtitle").textContent = M.region + " · " + NA.toLocaleString("en-US") + " analysed cells of 0.25° · ERA5 hourly";
  $("about-body").innerHTML =
    "<h2>About this map</h2>" +
    "<p>Hourly wind conditions in " + esc(String(M.year)) + " for " + NA.toLocaleString("en-US") + " grid cells of 0.25° (about 28 km) in " + esc(M.region) + ".</p>" +
    "<h3>What is shown</h3><ul>" +
    Object.keys(METRICS).map(function (k) { return "<li><b>" + esc(METRICS[k].label) + "</b> (" + esc(METRICS[k].unit) + ", " + METRICS[k].heights.join(", ") + " m): " + esc(METRICS[k].note) + "</li>"; }).join("") +
    "</ul><h3>Which cells were analysed</h3><p>The region was screened first. Cells where no land reaches " + M.gwa_threshold +
    " m/s at " + M.gwa_level + " m in the Global Wind Atlas (250 m pixels)" + (M.min_share ? " on at least " + Math.round(100 * M.min_share) + " % of their land" : "") +
    ", and cells with fewer than " + M.min_pop_density +
    " person per km², were not analysed. They are grey and hatched on the map.</p>" +
    (M.gwa_level !== M.gwa_file_height ? "<p>The wind atlas was downloaded at " + M.gwa_file_height + " m. Its " + M.gwa_level +
      " m values are estimated by multiplying each pixel by its cell's ratio of ERA5 mean speed at " + M.gwa_level + " m and " +
      M.gwa_file_height + " m.</p>" : "") +
    (M.min_era5_speed ? "<p>After the analysis, cells whose ERA5 mean speed at " + M.era5_filter_height + " m is below " + M.min_era5_speed +
      " m/s were removed (dotted).</p>" : "") +
    "<p>An analysed cell has at least one windy spot in the wind atlas, but its colour is the ERA5 average over the whole 28 km cell. " +
    "That average is usually lower: it includes the less windy parts of the cell, and ERA5 smooths out hills and ridges. " +
    "So many analysed cells show less than " + M.gwa_threshold + " m/s.</p>" +
    "<h3>Method</h3><p>Wind data: ERA5 reanalysis (ECMWF), hourly. 100 m is ERA5's own level; 40 m is interpolated between 10 m and 100 m (logarithmic profile); 200, 300 and 400 m are extrapolated with a power law " +
    "whose exponent is computed every hour from the 10 m and 100 m winds. Air density from surface pressure and temperature. " +
    "Spells below the cut-in speed are runs of consecutive hours; missing hours split them, and a spell that reaches the start or end of the year is marked as possibly longer.</p>" +
    "<h3>Limitations</h3><p>A 28 km cell smooths hills, ridges and coasts, so ERA5 usually underestimates the best local sites; compare with the wind atlas value in each cell. " +
    "One year only. Heights above 100 m are estimates. This is a resource screening, not an energy yield assessment.</p>" +
    "<h3>Sources</h3><p>" + esc(M.credits) + " Map: Leaflet. Optional street map: © OpenStreetMap contributors, © CARTO.</p>" +
    "<p>Generated " + esc(M.generated) + " (analysis " + esc(M.analysis_id) + ").</p>";
  $("about-btn").addEventListener("click", function () { var d = $("about"); if (d.showModal) d.showModal(); else d.setAttribute("open", ""); });

  function retheme() {
    land.redraw(); borders.redraw(); cells.redraw(); renderLegend();
    if (state.street) setStreet(true);
    if (selRect) selRect.setStyle({ color: css("--ink") });
  }
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) mq.addEventListener("change", retheme); else if (mq.addListener) mq.addListener(retheme);
  }
  new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  syncControls(); renderLegend();
  // a link like index.html#-1.29,36.82 opens that location
  function fromHash() {
    var h = decodeURIComponent(location.hash.slice(1));
    if (/^-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?$/.test(h)) { $("find-input").value = h; $("find").requestSubmit ? $("find").requestSubmit() : $("find").dispatchEvent(new Event("submit")); }
  }
  window.addEventListener("hashchange", fromHash);
  fromHash();
})();
