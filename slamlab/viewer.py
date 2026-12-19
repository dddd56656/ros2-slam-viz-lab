"""Zero-CDN self-contained interactive HTML5/SVG Playback Theater generator.

Security guarantees:
- Zero external CSS/JS/font/image fetches (100% offline single-file HTML).
- Strict HTML escaping and JSON script-context escaping (<, >, &, U+2028, U+2029).
- Client-side DOM updates use textContent / DOM APIs (no unsafe innerHTML sinks).
"""

from __future__ import annotations

import datetime as _dt
import html
import json
from pathlib import Path
from typing import Dict


def _safe_json_for_script(payload: Dict[str, object]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #080d1a;
    --panel: #10182b;
    --panel-2: #162038;
    --border: #243252;
    --text: #e6eefc;
    --muted: #8ea0c0;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
    --blue: #60a5fa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: radial-gradient(circle at 20% 0%, #12203e 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 14px 22px;
    background: rgba(16, 24, 43, 0.92);
    border-bottom: 1px solid var(--border);
  }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .brand .sub { margin-top: 2px; font-size: 12px; color: var(--muted); }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    font-family: var(--mono); font-size: 11px; padding: 4px 10px;
    border: 1px solid var(--border); border-radius: 999px;
    background: var(--panel-2); color: var(--cyan);
  }
  .tabs {
    display: flex; flex-wrap: wrap; gap: 8px;
    padding: 12px 22px 0 22px;
    border-bottom: 1px solid var(--border);
    background: rgba(11, 17, 32, 0.65);
  }
  .tab-btn {
    border: 1px solid var(--border); border-bottom: none;
    background: var(--panel); color: var(--muted);
    padding: 10px 16px; border-radius: 10px 10px 0 0;
    cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { color: var(--text); background: var(--panel-2); }
  .tab-btn.active {
    color: var(--bg);
    background: linear-gradient(135deg, var(--cyan), var(--emerald));
    border-color: transparent;
  }
  main { padding: 16px 22px 26px 22px; max-width: 1440px; margin: 0 auto; }
  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 14px; margin-bottom: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
  }
  .btn {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .btn:hover { border-color: var(--cyan); color: var(--cyan); }
  .btn.primary {
    background: var(--cyan); color: var(--bg); border-color: var(--cyan); min-width: 78px;
  }
  .scrubber-wrap { flex: 1; min-width: 220px; display: flex; align-items: center; gap: 10px; }
  input[type="range"] { flex: 1; accent-color: var(--cyan); cursor: pointer; }
  .mono { font-family: var(--mono); }
  .frame-lbl { font-family: var(--mono); font-size: 12px; color: var(--muted); min-width: 96px; text-align: right; }
  select {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 8px; font-family: var(--mono); font-size: 12px;
  }
  .grid-layout {
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(300px, 1fr); gap: 14px;
  }
  @media (max-width: 980px) {
    .grid-layout { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px; box-shadow: 0 12px 32px rgba(0,0,0,0.28);
  }
  .card h2 {
    margin: 0 0 10px 0; font-size: 14px; color: var(--text);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .stage-box {
    position: relative; width: 100%; aspect-ratio: 5 / 4;
    background: #060a14; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }
  .stage-box canvas, .stage-box svg {
    position: absolute; inset: 0; width: 100%; height: 100%; display: block;
  }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    margin-bottom: 10px; font-size: 12px; color: var(--muted);
  }
  .toolbar label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
  .pill {
    padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--muted); cursor: pointer; font-size: 11px; font-weight: 600;
  }
  .pill.active { color: var(--bg); background: var(--amber); border-color: var(--amber); }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px;
  }
  .kpi {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); }
  .kpi .k-val { font-family: var(--mono); font-size: 18px; font-weight: 700; margin-top: 2px; }
  .chart-box {
    background: #090f1e; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px; margin-bottom: 12px;
  }
  .chart-box svg { width: 100%; height: 132px; display: block; }
  table {
    width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono);
  }
  th, td {
    padding: 7px 6px; border-bottom: 1px solid var(--border); text-align: right;
  }
  th:first-child, td:first-child { text-align: left; font-family: var(--sans); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; }
  tr.highlight-row { background: rgba(52, 211, 153, 0.08); }
  .alert-banner {
    position: absolute; top: 10px; left: 12px; padding: 5px 12px; border-radius: 8px;
    font-size: 12px; font-weight: 700; background: rgba(251, 113, 133, 0.92); color: #fff;
    display: none; pointer-events: none; z-index: 4;
  }
  .alert-banner.show { display: block; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; font-size: 11px; color: var(--muted);
  }
  .swatch {
    display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: -1px;
  }
  .note { font-size: 11px; color: var(--muted); line-height: 1.5; margin-top: 8px; }
  footer {
    text-align: center; padding: 14px; font-size: 11px; color: var(--muted);
    border-top: 1px solid var(--border);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>__HEADER__</h1>
    <div class="sub">零 Gazebo 纯 Python 3.10+ 机器人 SLAM / 定位 / 规划 / 跟踪算法可视化实验室（100% 离线零 CDN）</div>
  </div>
  <div class="badges" id="header-badges"></div>
</header>

<nav class="tabs" role="tablist">
  <button class="tab-btn active" data-tab="slam">1. Log-Odds SLAM 建图</button>
  <button class="tab-btn" data-tab="mcl">2. 粒子滤波 MCL 定位</button>
  <button class="tab-btn" data-tab="plan">3. 5 大路径规划擂台</button>
  <button class="tab-btn" data-tab="track">4. PID / Pure Pursuit / DWA 跟踪</button>
</nav>

<main>
  <section class="controls-bar">
    <button class="btn primary" id="btn-play">播放</button>
    <button class="btn" id="btn-prev" title="上一步 (Left)">◀ 上一步</button>
    <button class="btn" id="btn-next" title="下一步 (Right)">下一步 ▶</button>
    <button class="btn" id="btn-reset">重置</button>
    <div class="scrubber-wrap">
      <input type="range" id="scrubber" min="0" max="0" value="0">
      <span class="frame-lbl" id="frame-label">0 / 0</span>
    </div>
    <label class="mono" style="font-size:12px;color:var(--muted);">速度
      <select id="speed-select">
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="2">2×</option>
        <option value="4">4×</option>
      </select>
    </label>
  </section>

  <section class="grid-layout">
    <div class="card">
      <h2>
        <span id="stage-title">Log-Odds Occupancy Grid Mapping</span>
        <span class="mono" style="font-size:11px;color:var(--muted);" id="stage-subtitle"></span>
      </h2>
      <div class="toolbar" id="stage-toolbar"></div>
      <div class="stage-box" id="stage-box">
        <canvas id="bg-canvas"></canvas>
        <svg id="overlay-svg" viewBox="0 0 1000 800" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="alert-banner" id="alert-banner"></div>
      </div>
      <div class="legend" id="stage-legend"></div>
    </div>

    <div class="card">
      <h2 id="side-title">实时指标与曲线</h2>
      <div class="kpi-grid" id="kpi-grid"></div>
      <div class="chart-box">
        <div style="font-size:11px;color:var(--muted);margin-bottom:4px;" id="chart-title">指标变化趋势</div>
        <svg id="chart-svg" viewBox="0 0 420 130"></svg>
      </div>
      <div style="overflow-x:auto;">
        <table id="metrics-table"></table>
      </div>
      <div class="note" id="side-note"></div>
    </div>
  </section>
</main>

<footer>
  ros2-slam-viz-lab · MIT License © 2026 苏炜炜 · 生成时间：__TIMESTAMP__ · 快捷键：Space 播放/暂停，← / → 单步调试
</footer>

<script id="slam-data" type="application/json">__DATA_JSON__</script>
<script>
(function () {
  "use strict";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const DATA = JSON.parse(document.getElementById("slam-data").textContent);
  const WORLD = DATA.world;

  const state = {
    tab: "slam",
    frame: 0,
    playing: true,
    speed: 1,
    lastTick: 0,
    slamShowGt: false,
    slamShowRays: true,
    mclShowField: true,
    planAlgo: "overlay",
    planShowCostmap: true,
    planShowRaw: true,
    trackShowArcs: true,
    trackShowHalo: true,
  };

  const els = {
    badges: document.getElementById("header-badges"),
    playBtn: document.getElementById("btn-play"),
    prevBtn: document.getElementById("btn-prev"),
    nextBtn: document.getElementById("btn-next"),
    resetBtn: document.getElementById("btn-reset"),
    scrubber: document.getElementById("scrubber"),
    frameLbl: document.getElementById("frame-label"),
    speedSel: document.getElementById("speed-select"),
    stageTitle: document.getElementById("stage-title"),
    stageSub: document.getElementById("stage-subtitle"),
    toolbar: document.getElementById("stage-toolbar"),
    legend: document.getElementById("stage-legend"),
    stageBox: document.getElementById("stage-box"),
    canvas: document.getElementById("bg-canvas"),
    svg: document.getElementById("overlay-svg"),
    banner: document.getElementById("alert-banner"),
    sideTitle: document.getElementById("side-title"),
    kpis: document.getElementById("kpi-grid"),
    chartTitle: document.getElementById("chart-title"),
    chartSvg: document.getElementById("chart-svg"),
    table: document.getElementById("metrics-table"),
    note: document.getElementById("side-note"),
  };
  const ctx = els.canvas.getContext("2d");

  const VIEW_W = 1000;
  const VIEW_H = Math.round(1000 * (WORLD.height / WORLD.width));
  els.svg.setAttribute("viewBox", "0 0 " + VIEW_W + " " + VIEW_H);
  els.stageBox.style.aspectRatio = WORLD.width + " / " + WORLD.height;
  els.canvas.width = VIEW_W;
  els.canvas.height = VIEW_H;

  function wx(x) { return ((x - WORLD.min_x) / WORLD.width) * VIEW_W; }
  function wy(y) { return VIEW_H - ((y - WORLD.min_y) / WORLD.height) * VIEW_H; }
  function wlen(m) { return (m / WORLD.width) * VIEW_W; }

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) el.setAttribute(k, String(attrs[k]));
    }
    if (parent) parent.appendChild(el);
    return el;
  }
  function clearEl(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }
  function rleDecode(rle) {
    const out = [];
    for (let i = 0; i < rle.length; i += 2) {
      const val = rle[i];
      const cnt = rle[i + 1];
      for (let j = 0; j < cnt; j++) out.push(val);
    }
    return out;
  }

  function addBadge(txt) {
    const span = document.createElement("span");
    span.className = "badge";
    span.textContent = txt;
    els.badges.appendChild(span);
  }
  addBadge("world: " + WORLD.name + " (" + WORLD.width + "x" + WORLD.height + "m)");
  addBadge("res: " + DATA.slam.grid_meta.resolution.toFixed(2) + "m");
  addBadge("r_robot: " + WORLD.robot_radius.toFixed(2) + "m");
  addBadge("seed: " + DATA.seed);

  const PLAN_COLORS = {
    bfs: "#60a5fa",
    dijkstra: "#a78bfa",
    astar_octile: "#fbbf24",
    inflation_astar_los: "#34d399",
    rrt: "#fb7185",
  };
  const CTRL_COLORS = {
    pid: "#fbbf24",
    pure_pursuit: "#60a5fa",
    dwa: "#34d399",
  };

  // Precompute max frames per tab
  const PLAN_FRAMES = 60;
  function maxFramesForTab(tab) {
    if (tab === "slam") return DATA.slam.frames.length;
    if (tab === "mcl") return DATA.mcl.frames.length;
    if (tab === "plan") return PLAN_FRAMES;
    if (tab === "track") {
      return Math.max.apply(null, DATA.track.results.map(function (r) { return r.frames.length; }));
    }
    return 1;
  }

  function renderKpis(items) {
    clearEl(els.kpis);
    items.forEach(function (it) {
      const div = document.createElement("div");
      div.className = "kpi";
      const lbl = document.createElement("div");
      lbl.className = "k-label";
      lbl.textContent = it.label;
      const val = document.createElement("div");
      val.className = "k-val";
      val.style.color = it.color || "#e6eefc";
      val.textContent = it.value;
      div.appendChild(lbl);
      div.appendChild(val);
      els.kpis.appendChild(div);
    });
  }

  function renderTable(headers, rows, highlightIdx) {
    clearEl(els.table);
    const thead = document.createElement("thead");
    const trH = document.createElement("tr");
    headers.forEach(function (h) {
      const th = document.createElement("th");
      th.textContent = h;
      trH.appendChild(th);
    });
    thead.appendChild(trH);
    els.table.appendChild(thead);
    const tbody = document.createElement("tbody");
    rows.forEach(function (row, idx) {
      const tr = document.createElement("tr");
      if (idx === highlightIdx) tr.className = "highlight-row";
      row.forEach(function (cell) {
        const td = document.createElement("td");
        td.textContent = String(cell);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    els.table.appendChild(tbody);
  }

  function renderLegend(items) {
    clearEl(els.legend);
    items.forEach(function (it) {
      const span = document.createElement("span");
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = it.color;
      span.appendChild(sw);
      span.appendChild(document.createTextNode(it.text));
      els.legend.appendChild(span);
    });
  }

  function drawWorldGeometry(parent, strokeOnly) {
    WORLD.boxes.forEach(function (b) {
      svgEl("rect", {
        x: wx(b.cx - b.sx / 2),
        y: wy(b.cy + b.sy / 2),
        width: wlen(b.sx),
        height: (b.sy / WORLD.height) * VIEW_H,
        fill: strokeOnly ? "none" : (b.is_wall ? "#334155" : "#475569"),
        stroke: strokeOnly ? "rgba(251, 191, 36, 0.7)" : "#64748b",
        "stroke-width": strokeOnly ? 2 : 1,
        "stroke-dasharray": strokeOnly ? "5 4" : "none",
      }, parent);
    });
    WORLD.cylinders.forEach(function (c) {
      svgEl("circle", {
        cx: wx(c.cx), cy: wy(c.cy), r: wlen(c.radius),
        fill: strokeOnly ? "none" : "#475569",
        stroke: strokeOnly ? "rgba(251, 191, 36, 0.7)" : "#94a3b8",
        "stroke-width": strokeOnly ? 2 : 1,
      }, parent);
    });
    WORLD.beacons.forEach(function (b) {
      svgEl("circle", {
        cx: wx(b.cx), cy: wy(b.cy), r: wlen(b.radius),
        fill: strokeOnly ? "none" : (b.color_hex || "#22d3ee"),
        stroke: strokeOnly ? "rgba(251, 191, 36, 0.7)" : "#f8fafc",
        "stroke-width": strokeOnly ? 2 : 1.2,
        opacity: strokeOnly ? 0.9 : 0.85,
      }, parent);
    });
  }

  function drawRobot(parent, x, y, yaw, color, radiusM) {
    const r = wlen(radiusM || WORLD.robot_radius);
    const cx = wx(x), cy = wy(y);
    svgEl("circle", { cx: cx, cy: cy, r: r, fill: color, stroke: "#080d1a", "stroke-width": 2, opacity: 0.95 }, parent);
    svgEl("line", {
      x1: cx, y1: cy,
      x2: cx + Math.cos(-yaw) * r * 1.45,
      y2: cy + Math.sin(-yaw) * r * 1.45,
      stroke: "#ffffff", "stroke-width": 2.4, "stroke-linecap": "round",
    }, parent);
  }

  function drawOccupancyCanvas(dataArr, meta, heatArr, heatMode) {
    const gw = meta.width, gh = meta.height;
    const off = document.createElement("canvas");
    off.width = gw; off.height = gh;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gw, gh);
    const px = img.data;
    for (let gy = 0; gy < gh; gy++) {
      const dstY = gh - 1 - gy;
      for (let gx = 0; gx < gw; gx++) {
        const idx = gy * gw + gx;
        const pIdx = (dstY * gw + gx) * 4;
        const val = dataArr[idx];
        let r = 20, g = 29, b = 49;
        if (val >= 50) {
          r = 226; g = 232; b = 240; // occupied wall bright crisp
        } else if (val === 0) {
          r = 12; g = 22; b = 40; // known free dark navy
        } else {
          r = 35; g = 46; b = 70; // unknown slate
        }
        if (heatArr && val < 50) {
          const h = heatArr[idx] || 0;
          if (heatMode === "likelihood") {
            r = Math.min(255, Math.round(r + h * 34));
            g = Math.min(255, Math.round(g + h * 165));
            b = Math.min(255, Math.round(b + h * 210));
          } else if (heatMode === "costmap" && h > 0) {
            if (h >= 0.99) { r = 190; g = 42; b = 76; }
            else {
              r = Math.min(255, Math.round(r + h * 220));
              g = Math.min(255, Math.round(g + h * 95));
              b = Math.min(255, Math.round(b + h * 20));
            }
          }
        }
        px[pIdx] = r; px[pIdx + 1] = g; px[pIdx + 2] = b; px[pIdx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, VIEW_W, VIEW_H);
    ctx.drawImage(off, 0, 0, VIEW_W, VIEW_H);
  }

  function drawLineChart(seriesList, currentX, yMaxOpt, markerX, markerLabel) {
    const svg = els.chartSvg;
    clearEl(svg);
    const W = 420, H = 130, padL = 34, padR = 10, padT = 12, padB = 22;
    const pw = W - padL - padR, ph = H - padT - padB;
    const nPts = Math.max(2, Math.max.apply(null, seriesList.map(function (s) { return s.values.length; })));
    let yMax = yMaxOpt || Math.max.apply(null, seriesList.reduce(function (a, s) { return a.concat(s.values); }, [0.01]));
    if (yMax <= 0) yMax = 1;

    // Grid lines
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#1e2a45", "stroke-width": 1 }, svg);
      const t = svgEl("text", { x: padL - 5, y: y + 3, fill: "#8ea0c0", "font-size": 9, "text-anchor": "end" }, svg);
      t.textContent = (yMax * (1 - i / 4)).toFixed(yMax <= 1.2 ? 2 : 1);
    }
    function sx(idx) { return padL + (pw * idx) / (nPts - 1); }
    function sy(v) { return padT + ph * (1 - Math.max(0, Math.min(1, v / yMax))); }

    if (markerX !== null && markerX !== undefined) {
      const mx = sx(markerX);
      svgEl("line", { x1: mx, y1: padT, x2: mx, y2: H - padB, stroke: "#fb7185", "stroke-dasharray": "4 3", "stroke-width": 1.5 }, svg);
      const lbl = svgEl("text", { x: mx + 4, y: padT + 9, fill: "#fb7185", "font-size": 9 }, svg);
      lbl.textContent = markerLabel || "EVENT";
    }
    seriesList.forEach(function (s) {
      if (!s.values.length) return;
      const d = s.values.map(function (v, idx) { return (idx === 0 ? "M" : "L") + sx(idx).toFixed(1) + "," + sy(v).toFixed(1); }).join(" ");
      svgEl("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2 }, svg);
    });
    if (currentX !== null && currentX !== undefined) {
      const cx = sx(Math.min(nPts - 1, currentX));
      svgEl("line", { x1: cx, y1: padT, x2: cx, y2: H - padB, stroke: "#ffffff", opacity: 0.45, "stroke-width": 1 }, svg);
    }
  }

  function makeCheck(labelText, checked, onChange) {
    const lbl = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = checked;
    cb.addEventListener("change", function () { onChange(cb.checked); renderFrame(); });
    lbl.appendChild(cb);
    lbl.appendChild(document.createTextNode(labelText));
    return lbl;
  }

  function rebuildToolbar() {
    clearEl(els.toolbar);
    els.banner.classList.remove("show");
    if (state.tab === "slam") {
      els.stageTitle.textContent = "Log-Odds 占用栅格建图（Bresenham 光线投射）";
      els.stageSub.textContent = "无真实地图透视 · 仅用位姿 + 含噪 LiDAR";
      els.toolbar.appendChild(makeCheck("显示 LiDAR 射线", state.slamShowRays, function (v) { state.slamShowRays = v; }));
      els.toolbar.appendChild(makeCheck("叠加真实墙体轮廓", state.slamShowGt, function (v) { state.slamShowGt = v; }));
      renderLegend([
        { color: "#e2e8f0", text: "占用(≥0.65)" },
        { color: "#0c1628", text: "空闲(≤0.25)" },
        { color: "#232e46", text: "未知" },
        { color: "#22d3ee", text: "LiDAR 射线" },
        { color: "#fbbf24", text: "真值轮廓" },
      ]);
    } else if (state.tab === "mcl") {
      els.stageTitle.textContent = "蒙特卡洛定位 MCL（AMCL-lite + 绑架恢复）";
      els.stageSub.textContent = "N=" + DATA.mcl.metrics.num_particles + " 粒子 · 系统重采样";
      els.toolbar.appendChild(makeCheck("显示似然场热力图", state.mclShowField, function (v) { state.mclShowField = v; }));
      renderLegend([
        { color: "#34d399", text: "真实位姿" },
        { color: "#fbbf24", text: "MCL 估计位姿" },
        { color: "#a78bfa", text: "粒子云" },
        { color: "#fb7185", text: "激光命中/绑架" },
      ]);
    } else if (state.tab === "plan") {
      els.stageTitle.textContent = "5 大路径规划算法擂台（探索前沿动画）";
      els.stageSub.textContent = "起点 (" + DATA.plan.start.join(", ") + ") → 终点 (" + DATA.plan.goal.join(", ") + ")";
      const opts = [["overlay", "全部叠加对比"]].concat(
        DATA.plan.results.map(function (r) { return [r.algorithm, r.display_name]; })
      );
      opts.forEach(function (pair) {
        const b = document.createElement("button");
        b.className = "pill" + (state.planAlgo === pair[0] ? " active" : "");
        b.textContent = pair[1];
        b.addEventListener("click", function () {
          state.planAlgo = pair[0];
          rebuildToolbar();
          renderFrame();
        });
        els.toolbar.appendChild(b);
      });
      els.toolbar.appendChild(makeCheck("膨胀代价图", state.planShowCostmap, function (v) { state.planShowCostmap = v; }));
      els.toolbar.appendChild(makeCheck("平滑前虚线", state.planShowRaw, function (v) { state.planShowRaw = v; }));
      renderLegend([
        { color: PLAN_COLORS.bfs, text: "BFS" },
        { color: PLAN_COLORS.dijkstra, text: "Dijkstra" },
        { color: PLAN_COLORS.astar_octile, text: "A* (octile)" },
        { color: PLAN_COLORS.inflation_astar_los, text: "Inflation-A*+LOS" },
        { color: PLAN_COLORS.rrt, text: "RRT" },
      ]);
    } else {
      els.stageTitle.textContent = "PID vs Pure Pursuit vs DWA-lite 跟踪对比";
      els.stageSub.textContent = DATA.track.enable_dynamic_obstacle ? "含未知动态障碍物突然横穿" : "无动态障碍物纯跟踪";
      els.toolbar.appendChild(makeCheck("显示 DWA 候选速度弧", state.trackShowArcs, function (v) { state.trackShowArcs = v; }));
      els.toolbar.appendChild(makeCheck("显示动态障碍安全圈", state.trackShowHalo, function (v) { state.trackShowHalo = v; }));
      renderLegend([
        { color: "#94a3b8", text: "全局参考路径" },
        { color: CTRL_COLORS.pid, text: "PID" },
        { color: CTRL_COLORS.pure_pursuit, text: "Pure Pursuit" },
        { color: CTRL_COLORS.dwa, text: "DWA-lite" },
        { color: "#fb7185", text: "动态障碍物" },
      ]);
    }
  }

  function renderSlam() {
    const frames = DATA.slam.frames;
    const f = frames[Math.min(state.frame, frames.length - 1)];
    const gridData = rleDecode(f.grid_rle);
    drawOccupancyCanvas(gridData, DATA.slam.grid_meta, null, null);
    clearEl(els.svg);

    if (state.slamShowGt) drawWorldGeometry(els.svg, true);
    if (f.trail && f.trail.length > 1) {
      const d = f.trail.map(function (pt, i) { return (i === 0 ? "M" : "L") + wx(pt[0]).toFixed(1) + "," + wy(pt[1]).toFixed(1); }).join(" ");
      svgEl("path", { d: d, fill: "none", stroke: "#34d399", "stroke-width": 2, opacity: 0.85 }, els.svg);
    }
    if (state.slamShowRays && f.rays) {
      const px = wx(f.pose[0]), py = wy(f.pose[1]);
      f.rays.forEach(function (ep) {
        svgEl("line", { x1: px, y1: py, x2: wx(ep[0]), y2: wy(ep[1]), stroke: "#22d3ee", "stroke-width": 1, opacity: 0.42 }, els.svg);
        svgEl("circle", { cx: wx(ep[0]), cy: wy(ep[1]), r: 2.2, fill: "#fb7185", opacity: 0.85 }, els.svg);
      });
    }
    drawRobot(els.svg, f.pose[0], f.pose[1], f.pose[2], "#22d3ee");

    els.sideTitle.textContent = "SLAM 建图实时指标";
    renderKpis([
      { label: "Occupied IoU (精确)", value: (f.occ_iou * 100).toFixed(1) + "%", color: "#34d399" },
      { label: "1-cell 容差 IoU", value: (f.tol_iou * 100).toFixed(1) + "%", color: "#22d3ee" },
      { label: "Precision / Recall", value: (f.occ_precision * 100).toFixed(0) + "% / " + (f.occ_recall * 100).toFixed(0) + "%", color: "#fbbf24" },
      { label: "室内覆盖率", value: (f.coverage * 100).toFixed(1) + "%", color: "#a78bfa" },
    ]);
    els.chartTitle.textContent = "青=精确IoU · 绿=1-cell容差IoU · 紫=覆盖率";
    drawLineChart([
      { color: "#22d3ee", values: frames.map(function (it) { return it.occ_iou; }) },
      { color: "#34d399", values: frames.map(function (it) { return it.tol_iou; }) },
      { color: "#a78bfa", values: frames.map(function (it) { return it.coverage; }) },
    ], state.frame, 1.0, null, null);

    const fm = DATA.slam.metrics;
    renderTable(["指标", "最终值"], [
      ["Exact Occupied IoU", (fm.occ_iou * 100).toFixed(2) + "%"],
      ["Exact Precision", (fm.occ_precision * 100).toFixed(2) + "%"],
      ["Exact Recall", (fm.occ_recall * 100).toFixed(2) + "%"],
      ["1-Cell Tolerance IoU", (fm.tol_iou * 100).toFixed(2) + "%"],
      ["Free-Space IoU", (fm.free_iou * 100).toFixed(2) + "%"],
      ["总发射激光射线", DATA.slam.rays_cast],
      ["导出格式", "Nav2 .pgm (P5/P2) + .yaml"],
    ], 0);
    els.note.textContent = "说明：建图过程严禁读取真值栅格，仅根据里程计位姿和含噪/丢包/离群点 LiDAR 射线执行 Bresenham Log-Odds 更新；真值仅用于后验评估。";
  }

  function renderMcl() {
    const frames = DATA.mcl.frames;
    const f = frames[Math.min(state.frame, frames.length - 1)];
    drawOccupancyCanvas(DATA.mcl.occ_data, DATA.mcl.grid_meta, state.mclShowField ? DATA.mcl.likelihood_field : null, "likelihood");
    clearEl(els.svg);

    if (f.kidnapped) {
      els.banner.textContent = "⚠ 机器人被绑架！触发 Augmented MCL 全局粒子重注入";
      els.banner.classList.add("show");
    } else if (f.injected > 10) {
      els.banner.textContent = "↻ 正在注入随机恢复粒子: +" + f.injected;
      els.banner.classList.add("show");
    } else {
      els.banner.classList.remove("show");
    }

    // Hits
    (f.hits || []).forEach(function (h) {
      svgEl("circle", { cx: wx(h[0]), cy: wy(h[1]), r: 2.3, fill: "#fb7185", opacity: 0.7 }, els.svg);
    });
    // Particles
    (f.particles || []).forEach(function (p) {
      const px = wx(p[0]), py = wy(p[1]);
      svgEl("circle", { cx: px, cy: py, r: 2.6, fill: "#a78bfa", opacity: 0.65 }, els.svg);
      svgEl("line", {
        x1: px, y1: py,
        x2: px + Math.cos(-p[2]) * 7,
        y2: py + Math.sin(-p[2]) * 7,
        stroke: "#c4b5fd", "stroke-width": 1, opacity: 0.55,
      }, els.svg);
    });
    // Error line
    svgEl("line", {
      x1: wx(f.true_pose[0]), y1: wy(f.true_pose[1]),
      x2: wx(f.est_pose[0]), y2: wy(f.est_pose[1]),
      stroke: "#fb7185", "stroke-width": 2, "stroke-dasharray": "4 3",
    }, els.svg);
    drawRobot(els.svg, f.est_pose[0], f.est_pose[1], f.est_pose[2], "#fbbf24");
    drawRobot(els.svg, f.true_pose[0], f.true_pose[1], f.true_pose[2], "#34d399");

    const mm = DATA.mcl.metrics;
    els.sideTitle.textContent = "MCL 定位收敛与绑架恢复";
    renderKpis([
      { label: "当前位置误差", value: f.pos_err.toFixed(3) + " m", color: f.pos_err < 0.4 ? "#34d399" : "#fb7185" },
      { label: "当前航向误差", value: f.heading_err_deg.toFixed(1) + "°", color: "#fbbf24" },
      { label: "有效粒子数 N_eff", value: f.neff.toFixed(1), color: "#a78bfa" },
      { label: "本步恢复注入", value: "+" + f.injected, color: "#22d3ee" },
    ]);
    const errs = frames.map(function (it) { return it.pos_err; });
    els.chartTitle.textContent = "位置误差 (m) — 红虚线为绑架时刻";
    drawLineChart([{ color: "#22d3ee", values: errs }], state.frame, null, mm.kidnap_step, "KIDNAP");

    renderTable(["指标", "数值"], [
      ["首次收敛步数", mm.convergence_step === null ? "N/A" : ("step " + mm.convergence_step)],
      ["绑架触发步数", mm.kidnap_step === null ? "禁用" : ("step " + mm.kidnap_step)],
      ["绑架后重定位步数", mm.recovery_steps === null ? "N/A" : (mm.recovery_steps + " steps")],
      ["稳态位置 RMSE", mm.steady_pos_rmse_m.toFixed(4) + " m"],
      ["稳态航向 RMSE", mm.steady_heading_rmse_deg.toFixed(2) + "°"],
      ["全局总 RMSE", mm.overall_pos_rmse_m.toFixed(4) + " m"],
      ["累计恢复注入粒子", mm.total_injected],
    ], 2);
    els.note.textContent = "说明：采用全局均匀初始化 + 差分里程计噪声模型 + 似然场评分 + 低方差系统重采样 + w_slow/w_fast 绑架恢复注入。";
  }

  function renderPlan() {
    drawOccupancyCanvas(
      DATA.plan.occ_data,
      DATA.plan.grid_meta,
      state.planShowCostmap ? DATA.plan.costmap : null,
      "costmap"
    );
    clearEl(els.svg);
    drawWorldGeometry(els.svg, true);
    els.banner.classList.remove("show");

    const frac = (PLAN_FRAMES <= 1) ? 1 : (state.frame / (PLAN_FRAMES - 1));
    const algos = DATA.plan.results;
    const selected = state.planAlgo === "overlay"
      ? algos
      : algos.filter(function (a) { return a.algorithm === state.planAlgo; });

    // Draw explored frontier / RRT tree only for single-algo mode (keeps overlay crisp)
    if (selected.length === 1) {
      const r = selected[0];
      const col = PLAN_COLORS[r.algorithm] || "#22d3ee";
      if (r.algorithm === "rrt" && r.tree_edges) {
        const lim = Math.floor(r.tree_edges.length * frac);
        for (let i = 0; i < lim; i++) {
          const e = r.tree_edges[i];
          svgEl("line", { x1: wx(e[0]), y1: wy(e[1]), x2: wx(e[2]), y2: wy(e[3]), stroke: col, "stroke-width": 1.1, opacity: 0.48 }, els.svg);
        }
      } else if (r.explored) {
        const lim = Math.floor(r.explored.length * frac);
        const res = DATA.plan.grid_meta.resolution;
        const cellW = wlen(res);
        const cellH = (res / WORLD.height) * VIEW_H;
        for (let i = 0; i < lim; i++) {
          const c = r.explored[i];
          const cx = DATA.plan.grid_meta.origin_x + c[0] * res;
          const cy = DATA.plan.grid_meta.origin_y + (c[1] + 1) * res;
          const age = i / Math.max(1, lim);
          svgEl("rect", {
            x: wx(cx), y: wy(cy), width: cellW, height: cellH,
            fill: col, opacity: (0.14 + 0.34 * age).toFixed(2),
          }, els.svg);
        }
      }
    }

    // Draw paths progressively as frontier nears completion (or full in overlay)
    const pathFrac = selected.length === 1 ? Math.max(0, (frac - 0.55) / 0.45) : Math.max(0.05, frac);
    selected.forEach(function (r) {
      const col = PLAN_COLORS[r.algorithm] || "#22d3ee";
      if (state.planShowRaw && r.raw_path && r.raw_path.length > 1 && r.algorithm === "inflation_astar_los") {
        const dRaw = r.raw_path.map(function (p, i) { return (i === 0 ? "M" : "L") + wx(p[0]).toFixed(1) + "," + wy(p[1]).toFixed(1); }).join(" ");
        svgEl("path", { d: dRaw, fill: "none", stroke: "#ffffff", "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.55 }, els.svg);
      }
      if (!r.path || r.path.length < 2) return;
      const take = Math.max(2, Math.round(r.path.length * Math.min(1, pathFrac)));
      const slice = pathFrac <= 0.01 ? [] : r.path.slice(0, take);
      if (slice.length >= 2) {
        const d = slice.map(function (p, i) { return (i === 0 ? "M" : "L") + wx(p[0]).toFixed(1) + "," + wy(p[1]).toFixed(1); }).join(" ");
        svgEl("path", { d: d, fill: "none", stroke: col, "stroke-width": r.algorithm === "inflation_astar_los" ? 4 : 2.6, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.92 }, els.svg);
      }
    });

    // Start & goal markers
    svgEl("circle", { cx: wx(DATA.plan.start[0]), cy: wy(DATA.plan.start[1]), r: 8, fill: "#34d399", stroke: "#fff", "stroke-width": 2 }, els.svg);
    svgEl("circle", { cx: wx(DATA.plan.goal[0]), cy: wy(DATA.plan.goal[1]), r: 8, fill: "#fb7185", stroke: "#fff", "stroke-width": 2 }, els.svg);

    const active = selected.length === 1 ? selected[0] : algos[3];
    els.sideTitle.textContent = "5 大规划器性能擂台";
    renderKpis([
      { label: active.display_name + " 扩展节点", value: String(active.nodes_expanded), color: PLAN_COLORS[active.algorithm] || "#22d3ee" },
      { label: "路径长度", value: active.path_length_m.toFixed(2) + " m", color: "#34d399" },
      { label: "最小障碍间隙", value: active.min_clearance_m.toFixed(3) + " m", color: active.min_clearance_m >= WORLD.robot_radius ? "#34d399" : "#fb7185" },
      { label: "耗时", value: active.runtime_ms.toFixed(2) + " ms", color: "#fbbf24" },
    ]);
    // Bar chart of expanded nodes
    const svg = els.chartSvg;
    clearEl(svg);
    const maxN = Math.max.apply(null, algos.map(function (a) { return a.nodes_expanded; }).concat([1]));
    algos.forEach(function (a, i) {
      const y = 14 + i * 22;
      const bw = Math.max(4, (a.nodes_expanded / maxN) * 260);
      const lbl = svgEl("text", { x: 4, y: y + 12, fill: "#e6eefc", "font-size": 10 }, svg);
      lbl.textContent = a.algorithm === "inflation_astar_los" ? "Infl-A*+LOS" : (a.algorithm === "astar_octile" ? "A* octile" : a.display_name.split(" ")[0]);
      svgEl("rect", { x: 92, y: y + 1, width: bw, height: 14, rx: 3, fill: PLAN_COLORS[a.algorithm] || "#22d3ee", opacity: 0.85 }, svg);
      const vt = svgEl("text", { x: 98 + bw, y: y + 12, fill: "#8ea0c0", "font-size": 10 }, svg);
      vt.textContent = a.nodes_expanded + " nodes";
    });
    els.chartTitle.textContent = "节点扩展数量对比（越少越高效）";

    renderTable(
      ["算法", "节点", "长度(m)", "最小间隙(m)", "耗时(ms)"],
      algos.map(function (a) {
        return [a.display_name, a.nodes_expanded, a.path_length_m.toFixed(2), a.min_clearance_m.toFixed(3), a.runtime_ms.toFixed(2)];
      }),
      3
    );
    els.note.textContent = "Inflation-A* + LOS 显式修复课程 Ch7.4 Astar.py：每次重置 open/closed、改用 heapq、append+reverse、安全返回失败对象、加入膨胀安全边界与 LOS 视线拉直平滑。";
  }

  function renderTrack() {
    drawOccupancyCanvas(DATA.plan.occ_data, DATA.plan.grid_meta, null, null);
    clearEl(els.svg);
    drawWorldGeometry(els.svg, true);

    const results = DATA.track.results;
    const ref = DATA.track.reference_path;
    if (ref && ref.length > 1) {
      const dRef = ref.map(function (p, i) { return (i === 0 ? "M" : "L") + wx(p[0]).toFixed(1) + "," + wy(p[1]).toFixed(1); }).join(" ");
      svgEl("path", { d: dRef, fill: "none", stroke: "#94a3b8", "stroke-width": 2, "stroke-dasharray": "6 5", opacity: 0.7 }, els.svg);
    }

    // Dynamic obstacle at current time (sampled from DWA timeline)
    const refRes = results[2];
    const refF = refRes.frames[Math.min(state.frame, refRes.frames.length - 1)];
    if (DATA.track.enable_dynamic_obstacle && refF.dyn) {
      const dx = wx(refF.dyn[0]), dy = wy(refF.dyn[1]);
      if (state.trackShowHalo) {
        svgEl("circle", {
          cx: dx, cy: dy,
          r: wlen(DATA.track.dynamic_obstacle_radius + WORLD.robot_radius + 0.05),
          fill: "rgba(251, 113, 133, 0.16)", stroke: "#fb7185", "stroke-dasharray": "4 3", "stroke-width": 1.4,
        }, els.svg);
      }
      svgEl("circle", {
        cx: dx, cy: dy, r: wlen(DATA.track.dynamic_obstacle_radius),
        fill: "#fb7185", stroke: "#fff", "stroke-width": 2,
      }, els.svg);
    }

    let anyCollisionNow = false;
    results.forEach(function (r) {
      const col = CTRL_COLORS[r.controller] || "#22d3ee";
      const lim = Math.min(state.frame, r.frames.length - 1);
      const pts = r.frames.slice(0, lim + 1);
      if (pts.length > 1) {
        const d = pts.map(function (p, i) { return (i === 0 ? "M" : "L") + wx(p.x).toFixed(1) + "," + wy(p.y).toFixed(1); }).join(" ");
        svgEl("path", { d: d, fill: "none", stroke: col, "stroke-width": 2.8, opacity: 0.85 }, els.svg);
      }
      const f = r.frames[lim];
      if (r.controller === "dwa" && state.trackShowArcs && f.arcs) {
        f.arcs.forEach(function (arc) {
          if (arc.length < 2) return;
          const da = arc.map(function (p, i) { return (i === 0 ? "M" : "L") + wx(p[0]).toFixed(1) + "," + wy(p[1]).toFixed(1); }).join(" ");
          svgEl("path", { d: da, fill: "none", stroke: "#34d399", "stroke-width": 1.1, opacity: 0.35 }, els.svg);
        });
      }
      if (f.collision) anyCollisionNow = true;
      drawRobot(els.svg, f.x, f.y, f.yaw, f.collision ? "#fb7185" : col);
    });

    if (anyCollisionNow) {
      els.banner.textContent = "💥 检测到盲目跟踪控制器碰撞动态障碍物！对比 DWA-lite 主动绕行";
      els.banner.classList.add("show");
    } else {
      els.banner.classList.remove("show");
    }

    svgEl("circle", { cx: wx(DATA.track.goal[0]), cy: wy(DATA.track.goal[1]), r: 8, fill: "#34d399", stroke: "#fff", "stroke-width": 2 }, els.svg);

    els.sideTitle.textContent = "控制器跟踪与避障对比";
    const pidR = results[0], ppR = results[1], dwaR = results[2];
    renderKpis([
      { label: "DWA-lite 碰撞次数", value: String(dwaR.collisions), color: dwaR.collisions === 0 ? "#34d399" : "#fb7185" },
      { label: "DWA 最小表面间隙", value: dwaR.min_clearance_m.toFixed(3) + " m", color: "#34d399" },
      { label: "PID / PP 碰撞次数", value: pidR.collisions + " / " + ppR.collisions, color: (pidR.collisions + ppR.collisions) > 0 ? "#fb7185" : "#34d399" },
      { label: "当前仿真时间", value: refF.t.toFixed(1) + " s", color: "#22d3ee" },
    ]);
    els.chartTitle.textContent = "横向误差 CTE (m) — 黄=PID · 蓝=Pure Pursuit · 绿=DWA";
    drawLineChart(
      results.map(function (r) {
        return { color: CTRL_COLORS[r.controller], values: r.frames.map(function (it) { return it.cte; }) };
      }),
      state.frame,
      null,
      null,
      null
    );
    renderTable(
      ["控制器", "到达", "CTE RMSE", "碰撞", "最小间隙", "耗时(s)"],
      results.map(function (r) {
        return [
          r.display_name,
          r.reached_goal ? "是" : "否",
          r.cte_rmse_m.toFixed(3) + "m",
          r.collisions,
          r.min_clearance_m.toFixed(3) + "m",
          r.completion_time_s.toFixed(1),
        ];
      }),
      2
    );
    els.note.textContent = "说明：PID 与 Pure Pursuit 仅跟踪全局参考路径；DWA-lite 在速度空间 (v, w) 动态窗口中前向模拟 1.45s 弧线，实时评估动态障碍间隙与制动距离实现零碰撞绕行。";
  }

  function renderFrame() {
    const total = maxFramesForTab(state.tab);
    state.frame = Math.max(0, Math.min(total - 1, state.frame));
    els.scrubber.max = String(Math.max(0, total - 1));
    els.scrubber.value = String(state.frame);
    els.frameLbl.textContent = (state.frame + 1) + " / " + total;
    els.playBtn.textContent = state.playing ? "暂停" : "播放";

    if (state.tab === "slam") renderSlam();
    else if (state.tab === "mcl") renderMcl();
    else if (state.tab === "plan") renderPlan();
    else renderTrack();
  }

  // Controls
  document.querySelectorAll(".tab-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll(".tab-btn").forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      state.tab = btn.getAttribute("data-tab");
      state.frame = 0;
      rebuildToolbar();
      renderFrame();
    });
  });
  els.playBtn.addEventListener("click", function () {
    state.playing = !state.playing;
    if (state.playing && state.frame >= maxFramesForTab(state.tab) - 1) state.frame = 0;
    renderFrame();
  });
  els.prevBtn.addEventListener("click", function () { state.playing = false; state.frame -= 1; renderFrame(); });
  els.nextBtn.addEventListener("click", function () { state.playing = false; state.frame += 1; renderFrame(); });
  els.resetBtn.addEventListener("click", function () { state.frame = 0; renderFrame(); });
  els.scrubber.addEventListener("input", function () { state.playing = false; state.frame = parseInt(els.scrubber.value, 10) || 0; renderFrame(); });
  els.speedSel.addEventListener("change", function () { state.speed = parseFloat(els.speedSel.value) || 1; });
  window.addEventListener("keydown", function (ev) {
    if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
    if (ev.code === "Space") { ev.preventDefault(); els.playBtn.click(); }
    else if (ev.code === "ArrowLeft") { ev.preventDefault(); els.prevBtn.click(); }
    else if (ev.code === "ArrowRight") { ev.preventDefault(); els.nextBtn.click(); }
  });

  function baseIntervalMs() {
    if (state.tab === "slam") return 180;
    if (state.tab === "mcl") return 150;
    if (state.tab === "plan") return 90;
    return 70;
  }

  function loop(ts) {
    if (state.playing) {
      const interval = baseIntervalMs() / state.speed;
      if (ts - state.lastTick >= interval) {
        state.lastTick = ts;
        const total = maxFramesForTab(state.tab);
        if (state.frame < total - 1) {
          state.frame += 1;
        } else {
          state.frame = 0;
        }
        renderFrame();
      }
    }
    window.requestAnimationFrame(loop);
  }

  rebuildToolbar();
  renderFrame();
  window.requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def build_theater_html(
    world_dict: Dict[str, object],
    slam_payload: Dict[str, object],
    mcl_payload: Dict[str, object],
    plan_payload: Dict[str, object],
    track_payload: Dict[str, object],
    seed: int = 42,
    title: str = "ros2-slam-viz-lab — 交互式回放剧场",
) -> str:
    """Render a self-contained, zero-CDN, XSS-safe interactive HTML5/SVG theater."""
    bundle: Dict[str, object] = {
        "seed": seed,
        "world": world_dict,
        "slam": {
            "grid_meta": slam_payload["grid_meta"],
            "metrics": slam_payload["metrics"].to_dict()
            if hasattr(slam_payload["metrics"], "to_dict")
            else slam_payload["metrics"],
            "rays_cast": slam_payload["rays_cast"],
            "frames": slam_payload["frames"],
        },
        "mcl": {
            "grid_meta": mcl_payload["grid_meta"],
            "occ_data": mcl_payload["occ_data"],
            "likelihood_field": mcl_payload["likelihood_field"],
            "metrics": mcl_payload["metrics"].to_dict()
            if hasattr(mcl_payload["metrics"], "to_dict")
            else mcl_payload["metrics"],
            "frames": mcl_payload["frames"],
        },
        "plan": {
            "start": plan_payload["start"],
            "goal": plan_payload["goal"],
            "grid_meta": plan_payload["grid_meta"],
            "occ_data": plan_payload["occ_data"],
            "costmap": plan_payload["costmap"],
            "results": plan_payload["viewer_results"],
        },
        "track": {
            "enable_dynamic_obstacle": track_payload["enable_dynamic_obstacle"],
            "dynamic_obstacle_radius": track_payload["dynamic_obstacle_radius"],
            "reference_path": track_payload["reference_path"],
            "goal": track_payload["goal"],
            "results": track_payload["viewer_results"],
        },
    }
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    esc_title = html.escape(title, quote=True)
    esc_header = html.escape(title, quote=True)
    return (
        _HTML_TEMPLATE.replace("__TITLE__", esc_title)
        .replace("__HEADER__", esc_header)
        .replace("__TIMESTAMP__", html.escape(ts, quote=True))
        .replace("__DATA_JSON__", _safe_json_for_script(bundle))
    )


def write_theater_html(path: str | Path, html_content: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_content, encoding="utf-8")
    return out
