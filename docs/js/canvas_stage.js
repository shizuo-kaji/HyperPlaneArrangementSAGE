// Unified 2D interactive canvas stage with GeoGebra-inspired dynamic geometry tools,
// adaptive 1-2-5 grid & arrowed axes, hover halos, right-angle markers, live coordinate
// probe, double-click editing, right-click context hooks, and Fields pin authoring.

import { Frac } from './rational.js';
import {
  formatFracClean,
  formatLineEq,
  getLineMultiplicity,
  isLineActive,
  lineThroughPoints,
  makeLine,
  nearestPrimitiveNormal,
  pointInPoly,
} from './planar.js';
import {
  formatPointCoords,
  getPerpFoot,
  makePoint,
  nextLineLabel,
  nextPointLabel,
  projectPointOntoLineExact,
  resolveConstruction,
  snapPointOnLine,
  toSuperscript,
} from './construction.js';
import {
  advectAreaParcel2D,
  clampPointToComplex,
  createAreaParcel2D,
  defaultParcelSeed2D,
  findCellsContaining,
  segmentWallExit2D,
} from './field_fit.js';
import { evalZieglerConic, zieglerEllipsePoints } from './presets.js';
import { LINE_PALETTE } from './coning_view.js';
import { escapeColor, hideCanvasTooltip, pivSpeedColor, prepCanvas, showCanvasTooltip } from './ui.js';

function halton(index, base) {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

function heatColorDiverging(v, vmax) {
  const t = Math.max(-1, Math.min(1, v / (vmax || 1)));
  if (t >= 0) {
    return [
      Math.round(255 + (206 - 255) * t),
      Math.round(255 + (88 - 255) * t),
      Math.round(255 + (42 - 255) * t),
      Math.round(45 + 150 * Math.abs(t)),
    ];
  }
  const s = -t;
  return [
    Math.round(255 + (0 - 255) * s),
    Math.round(255 + (109 - 255) * s),
    Math.round(255 + (102 - 255) * s),
    Math.round(45 + 150 * s),
  ];
}

function heatColorSequential(v, vmax) {
  const t = Math.max(0, Math.min(1, v / (vmax || 1)));
  return [
    Math.round(240 + (0 - 240) * t),
    Math.round(249 + (109 - 249) * t),
    Math.round(247 + (102 - 247) * t),
    Math.round(35 + 165 * t),
  ];
}

// Adaptive GeoGebra-style 1-2-5 * 10^k major step for ~85px spacing.
function niceGridStep(pxPerUnit) {
  const targetWorld = 85 / Math.max(pxPerUnit, 1e-6);
  const exp = Math.floor(Math.log10(targetWorld));
  const base = 10 ** exp;
  const f = targetWorld / base;
  if (f <= 1.4) return base;
  if (f <= 3.2) return 2 * base;
  if (f <= 7.0) return 5 * base;
  return 10 * base;
}

function formatAxisTick(v, step) {
  if (Math.abs(v) < 1e-9) return '0';
  if (step >= 1) return String(Math.round(v));
  const dec = Math.max(0, Math.min(4, Math.ceil(-Math.log10(step))));
  return v.toFixed(dec).replace(/\.?0+$/, '');
}

export function createCanvasStage(canvas, store, callbacks) {
  const {
    baseCanvas = null,
    areaChartCanvas = null,
    getContext,
    onLiveChange,
    onCommitChange,
    onSelectLine,
    onSelectPoint,
    onToggleChamber,
    onSetChamberSelected,
    onHoverChange,
    onContextMenu,
    onDoubleClickEdit,
    onInspectPin,
    onProbeChange,
    onHeatmapScaleChange,
  } = callbacks;

  let width = 640;
  let height = 460;
  let drag = null;
  let pendingStep = null; // { tool, pointId?, pointSnap?, lineId? }
  let cursorWorld = null;
  let hoverInfo = null;
  let snapGuide = null; // { x, y, label? }
  let lastHudText = '';
  let offscreen = null;
  let offscreenBase = null;
  let particles = [];
  let baseParticles = [];
  let parcelProp = null;
  let parcelBase = null;
  let parcelCycle = 0;
  let areaHistory = [];
  let lastEscBase = 0;
  let lastEscProp = 0;
  let seamFlashUntil = 0;
  let highlightMult = null;
  let lastParcelFitVer = -1;
  let lastParticleComplexKey = '';
  let cachedFieldKey = '';
  let cachedHeatmap = null;
  let cachedBaseFieldKey = '';
  let cachedBaseHeatmap = null;
  let sharedHeatScale = { layer: 'none', symmetric: false, vmax: 1, clipped: false };
  let multBadgeRects = []; // [{ lineId, x, y, w, h, mult }]
  const touchMap = new Map();
  let pinchState = null;

  function baseScale() {
    return Math.min(width, height) / 6.2;
  }

  function pxPerUnit() {
    return baseScale() * store.state.viewport.zoom;
  }

  function worldToPx(x, y) {
    const vp = store.state.viewport;
    const sc = baseScale() * vp.zoom;
    return [width / 2 + (x - vp.panX) * sc, height / 2 - (y - vp.panY) * sc];
  }

  function pxToWorld(px, py) {
    const vp = store.state.viewport;
    const sc = baseScale() * vp.zoom;
    return [vp.panX + (px - width / 2) / sc, vp.panY + (height / 2 - py) / sc];
  }

  function fitView(analysis, complex = null) {
    if (typeof canvas.getBoundingClientRect === 'function') {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 100 && rect.height > 100) {
        width = Math.round(rect.width);
        height = Math.round(rect.height);
      }
    }
    const vp = store.state.viewport;
    let minX = -1.5, maxX = 2.5, minY = -1.5, maxY = 2.5;
    if (store.state.mode === 'fields' && complex && complex.cells.length > 0) {
      [minX, maxX, minY, maxY] = complex.bbox;
      const pad = Math.max(0.45, 0.25 * Math.max(maxX - minX, maxY - minY));
      minX -= pad; maxX += pad; minY -= pad; maxY += pad;
    } else if (analysis) {
      const bds = analysis.chambers.filter((c) => c.bounded);
      if (analysis.points.length > 0) {
        minX = Infinity; maxX = -Infinity; minY = Infinity; maxY = -Infinity;
        for (const pt of analysis.points) {
          if (Math.abs(pt.xf) > 12 || Math.abs(pt.yf) > 12) continue;
          minX = Math.min(minX, pt.xf); maxX = Math.max(maxX, pt.xf);
          minY = Math.min(minY, pt.yf); maxY = Math.max(maxY, pt.yf);
        }
        if (!Number.isFinite(minX)) { minX = -2; maxX = 2; minY = -2; maxY = 2; }
      }
      for (const ch of bds) {
        for (const [vx, vy] of ch.poly) {
          if (Math.abs(vx) > 12 || Math.abs(vy) > 12) continue;
          minX = Math.min(minX, vx); maxX = Math.max(maxX, vx);
          minY = Math.min(minY, vy); maxY = Math.max(maxY, vy);
        }
      }
      for (const pt of store.state.points) {
        if (!pt.active || pt.defined === false) continue;
        const px = pt.x.toFloat(), py = pt.y.toFloat();
        if (Math.abs(px) > 12 || Math.abs(py) > 12) continue;
        minX = Math.min(minX, px); maxX = Math.max(maxX, px);
        minY = Math.min(minY, py); maxY = Math.max(maxY, py);
      }
      const span = Math.max(maxX - minX, maxY - minY, 2.0);
      const pad = span * 0.28;
      minX -= pad; maxX += pad; minY -= pad; maxY += pad;
    }
    vp.panX = 0.5 * (minX + maxX);
    vp.panY = 0.5 * (minY + maxY);
    const spanX = Math.max(maxX - minX, 1);
    const spanY = Math.max(maxY - minY, 1);
    const scFit = Math.min(width / spanX, height / spanY) * 0.92;
    vp.zoom = Math.max(0.25, Math.min(4.0, scFit / baseScale()));
  }

  function colorForLine(lineId) {
    const idx = store.state.lines.findIndex((l) => l.id === lineId);
    return LINE_PALETTE[(idx >= 0 ? idx : 0) % LINE_PALETTE.length];
  }

  function distToLinePx(px, py, line) {
    const [wx, wy] = pxToWorld(px, py);
    const distWorld = Math.abs(line.a * wx + line.b * wy - line.c.toFloat()) / Math.hypot(line.a, line.b);
    return distWorld * pxPerUnit();
  }

  function getLineHandles(line, analysis) {
    if (!isLineActive(line) || (line.kind && line.kind !== 'eq')) return null;
    const len = Math.hypot(line.a, line.b) || 1;
    const tx = -line.b / len;
    const ty = line.a / len;
    const vp = store.state.viewport;

    let pivot = null;
    let pivotFrac = null;
    let bestD = Infinity;
    const crossings = analysis?.crossingsByLineId?.get(line.id) || [];
    for (const pt of crossings) {
      const d = Math.hypot(pt.xf - vp.panX, pt.yf - vp.panY);
      if (d < bestD) { bestD = d; pivot = [pt.xf, pt.yf]; pivotFrac = [pt.x, pt.y]; }
    }
    const maxSpan = (Math.min(width, height) / pxPerUnit()) * 0.45;
    if (!pivot || bestD > maxSpan * 1.2) {
      const cf = line.c.toFloat();
      const t = (line.a * vp.panX + line.b * vp.panY - cf) / (len * len);
      pivot = [vp.panX - t * line.a, vp.panY - t * line.b];
      pivotFrac = null;
    }
    const rWorld = Math.min(maxSpan * 0.58, 1.35 / vp.zoom);
    return {
      pivot,
      pivotFrac,
      h1: [pivot[0] + tx * rWorld, pivot[1] + ty * rWorld],
      h2: [pivot[0] - tx * rWorld, pivot[1] - ty * rWorld],
    };
  }

  function findConstructionPointAt(px, py, radius = 16) {
    let best = null;
    let bestD = radius;
    for (const pt of store.state.points) {
      if (!pt.active || pt.defined === false) continue;
      const [sx, sy] = worldToPx(pt.x.toFloat(), pt.y.toFloat());
      const d = Math.hypot(px - sx, py - sy);
      if (d < bestD) { bestD = d; best = pt; }
    }
    return best;
  }

  function findActiveLineAt(px, py, tol = 11) {
    let best = null;
    let bestD = tol;
    for (const l of store.state.lines) {
      if (!isLineActive(l)) continue;
      const d = distToLinePx(px, py, l);
      if (d < bestD) { bestD = d; best = l; }
    }
    return best;
  }

  function findCrossingAt(px, py, analysis, radius = 12) {
    let best = null;
    let bestD = radius;
    for (const pt of analysis.points) {
      const [sx, sy] = worldToPx(pt.xf, pt.yf);
      const d = Math.hypot(px - sx, py - sy);
      if (d < bestD) { bestD = d; best = pt; }
    }
    return best;
  }

  function snapPoint(wx, wy, analysis, excludeLineId = null, opts = {}) {
    const { snapLines = false, disableSnap = false } = (opts && typeof opts === 'object') ? opts : {};
    const sc = pxPerUnit();
    // 1. Existing construction points
    if (!disableSnap) {
      let best = null;
      let bestD = 14;
      for (const pt of store.state.points) {
        if (!pt.active || pt.defined === false) continue;
        const xf = pt.x.toFloat(), yf = pt.y.toFloat();
        const d = Math.hypot(xf - wx, yf - wy) * sc;
        if (d < bestD) {
          bestD = d;
          best = { x: xf, y: yf, fx: pt.x, fy: pt.y, kind: 'point', ptObj: pt };
        }
      }
      if (best) return best;
    }
    // 2. Finite crossings
    if (analysis && !disableSnap) {
      let best = null;
      let bestD = 13;
      for (const pt of analysis.points) {
        if (excludeLineId !== null && pt.lineIds.length === 1 && pt.lineIds[0] === excludeLineId) continue;
        const d = Math.hypot(pt.xf - wx, pt.yf - wy) * sc;
        if (d < bestD) {
          bestD = d;
          best = { x: pt.xf, y: pt.yf, fx: pt.x, fy: pt.y, kind: 'crossing', pt };
        }
      }
      if (best) return best;
    }
    // 3. Snap onto an active line (optional, e.g. dragging free point)
    if (snapLines && !disableSnap) {
      let bestLn = null;
      let bestD = 9;
      for (const l of store.state.lines) {
        if (!isLineActive(l) || l.id === excludeLineId) continue;
        const d = (Math.abs(l.a * wx + l.b * wy - l.c.toFloat()) / Math.hypot(l.a, l.b)) * sc;
        if (d < bestD) { bestD = d; bestLn = l; }
      }
      if (bestLn) {
        const res = snapPointOnLine(wx, wy, bestLn, analysis, {
          showZieglerConic: store.state.showZieglerConic,
          disableSnap: false,
          scalePx: sc,
        });
        if (res) return { x: res.xf, y: res.yf, fx: res.x, fy: res.y, kind: 'line', line: bestLn };
      }
    }
    // 4. Half-integer grid snap
    if (store.state.snapGrid && !disableSnap) {
      const gx = Math.round(wx * 2) / 2;
      const gy = Math.round(wy * 2) / 2;
      return {
        x: gx, y: gy,
        fx: new Frac(BigInt(Math.round(gx * 2)), 2n),
        fy: new Frac(BigInt(Math.round(gy * 2)), 2n),
        kind: 'grid',
      };
    }
    const fx = Math.round(wx * 20) / 20;
    const fy = Math.round(wy * 20) / 20;
    return {
      x: fx, y: fy,
      fx: new Frac(BigInt(Math.round(fx * 20)), 20n),
      fy: new Frac(BigInt(Math.round(fy * 20)), 20n),
      kind: 'free',
    };
  }

  function ensurePointFromSnap(s, sp, analysis) {
    if (sp.kind === 'point' && sp.ptObj) return sp.ptObj;
    // Reuse existing construction point at identical exact coordinates
    const reuse = s.points.find((p) => p.defined !== false && p.x.eq(sp.fx) && p.y.eq(sp.fy));
    if (reuse) return reuse;
    if (sp.kind === 'crossing' && sp.pt && sp.pt.lineIds.length >= 2) {
      const pt = makePoint(sp.fx, sp.fy, {
        id: s.nextPointId++,
        label: nextPointLabel(s.points),
        kind: 'intersection',
        line1Id: sp.pt.lineIds[0],
        line2Id: sp.pt.lineIds[1],
      });
      s.points.push(pt);
      return pt;
    }
    if (sp.kind === 'line' && sp.line) {
      const pt = makePoint(sp.fx, sp.fy, {
        id: s.nextPointId++,
        label: nextPointLabel(s.points),
        kind: 'on-line',
        hostLineId: sp.line.id,
      });
      s.points.push(pt);
      return pt;
    }
    const pt = makePoint(sp.fx, sp.fy, {
      id: s.nextPointId++,
      label: nextPointLabel(s.points),
      kind: 'free',
    });
    s.points.push(pt);
    return pt;
  }

  function distToSegmentPx(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const l2 = dx * dx + dy * dy;
    if (l2 < 1e-6) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function pinVectorEnd(pin) {
    return worldToPx(pin.x + pin.u * 0.42, pin.y + pin.v * 0.42);
  }

  function vortexHandlePos(pin) {
    const [cx, cy] = worldToPx(pin.x, pin.y);
    const r = 24;
    const ang = (pin.omega / 15) * Math.PI * 0.85 - Math.PI / 2;
    return [cx + Math.cos(ang) * r, cy + Math.sin(ang) * r, r];
  }

  function seedParticles(complex) {
    particles = [];
    baseParticles = [];
    lastParticleComplexKey = complex?.key || '';
    if (!complex || !complex.cells.length) return;
    const [x0, x1, y0, y1] = complex.bbox;
    const seeds = [];
    // Include near-wall shell seeds so baseline wall departures show immediately
    for (const cell of complex.cells) {
      for (const e of cell.edges) {
        if (!e.isExterior) continue;
        for (const t of [0.22, 0.5, 0.78]) {
          const mx = e.p0[0] + t * (e.p1[0] - e.p0[0]);
          const my = e.p0[1] + t * (e.p1[1] - e.p0[1]);
          const px = mx - e.normal[0] * 0.06 * Math.min(cell.half[0], cell.half[1]);
          const py = my - e.normal[1] * 0.06 * Math.min(cell.half[0], cell.half[1]);
          if (complex.cells.some((c) => pointInPoly(c.verts, px, py, 1e-4))) {
            seeds.push([px, py]);
          }
        }
      }
    }
    for (let i = 1; i <= 160 && seeds.length < 130; i++) {
      const rx = halton(i, 2);
      const ry = halton(i, 3);
      const x = x0 + rx * (x1 - x0);
      const y = y0 + ry * (y1 - y0);
      if (complex.cells.some((c) => pointInPoly(c.verts, x, y, 1e-3))) {
        seeds.push([x, y]);
      }
    }
    const mk = () => seeds.map((s, idx) => ({
      seed: s.slice(),
      x: s[0],
      y: s[1],
      trail: [s.slice()],
      age: idx % 35,
      outAge: 0,
      escaped: false,
      escapePt: null,
      cellIdx: -1,
      speed: 0,
    }));
    particles = mk();
    baseParticles = mk();
  }

  function resetParcels(complex) {
    if (!complex || !complex.cells.length) {
      parcelProp = null;
      parcelBase = null;
      parcelCycle = 0;
      return;
    }
    const s = store.state;
    const custom = s.fieldSettings.parcelCenter;
    let cx, cy, radius;
    if (custom && complex.cells.some((c) => pointInPoly(c.verts, custom[0], custom[1], 1e-4))) {
      const def = defaultParcelSeed2D(complex, s.velPins.length ? [] : s.vortexPins, s.velPins);
      cx = custom[0];
      cy = custom[1];
      let minWall = Infinity;
      for (const cell of complex.cells) {
        for (const e of cell.edges) {
          if (!e.isExterior) continue;
          const ex = e.p1[0] - e.p0[0], ey = e.p1[1] - e.p0[1];
          const l2 = ex * ex + ey * ey || 1;
          const t = Math.max(0, Math.min(1, ((cx - e.p0[0]) * ex + (cy - e.p0[1]) * ey) / l2));
          minWall = Math.min(minWall, Math.hypot(cx - (e.p0[0] + t * ex), cy - (e.p0[1] + t * ey)));
        }
      }
      radius = Math.max(0.01, Math.min(def.radius * 0.9, Number.isFinite(minWall) ? 0.85 * minWall : def.radius * 0.9));
    } else {
      const def = defaultParcelSeed2D(complex, s.vortexPins, s.velPins);
      cx = def.center[0];
      cy = def.center[1];
      radius = def.radius;
    }
    parcelProp = createAreaParcel2D(cx, cy, radius, 128, complex);
    parcelBase = createAreaParcel2D(cx, cy, radius, 128, complex);
    parcelCycle = 0;
    lastEscBase = 0;
    lastEscProp = 0;
    areaHistory = [{ step: 0, prop: 1, base: 1, escBase: false, escProp: false }];
  }

  function estimateFieldSpeed(fit, complex) {
    if (!fit || !complex?.cells.length) return 1;
    let sum = 0, cnt = 0;
    for (const c of complex.cells) {
      const v = fit.evalVelocity(c.centroid[0], c.centroid[1]);
      if (v) { sum += v[0] * v[0] + v[1] * v[1]; cnt++; }
      const v2 = fit.evalVelocity(c.mid[0] + 0.35 * c.half[0], c.mid[1]);
      if (v2) { sum += v2[0] * v2[0] + v2[1] * v2[1]; cnt++; }
    }
    return cnt ? Math.max(0.35, Math.sqrt(sum / cnt)) : 1;
  }

  function stepParticles() {
    const ctxData = getContext();
    const fit = ctxData?.fieldFit;
    const uncFit = ctxData?.uncFit;
    const complex = ctxData?.complex;
    if (!complex || !complex.cells.length) {
      particles = [];
      baseParticles = [];
      lastParticleComplexKey = '';
      ctxData.escapeStats2D = null;
      return;
    }
    if (!fit) return;
    const cKey = complex.key || '';
    if (!particles.length || lastParticleComplexKey !== cKey) seedParticles(complex);
    if (!parcelProp || lastParcelFitVer !== ctxData.fitVersion) {
      resetParcels(complex);
      lastParcelFitVer = ctxData.fitVersion;
    }

    const [x0, x1, y0, y1] = complex.bbox;
    const span = Math.max(x1 - x0, y1 - y0, 0.5);
    const rms = estimateFieldSpeed(fit, complex);
    const dt = (0.024 * span) / rms;

    const advanceList = (plist, model) => {
      if (!model) return;
      for (const p of plist) {
        p.age++;
        const r1 = model.evalVelocityExtended(p.x, p.y, p.cellIdx);
        if (!r1 || (!p.escaped && p.age > 95) || (p.escaped && p.outAge > 24)) {
          p.x = p.seed[0];
          p.y = p.seed[1];
          p.trail = [[p.x, p.y]];
          p.age = 0;
          p.outAge = 0;
          p.escaped = false;
          p.escapePt = null;
          p.cellIdx = -1;
          p.speed = 0;
          continue;
        }
        const v1 = r1.vel;
        const mag1 = Math.hypot(v1[0], v1[1]);
        if (!p.escaped && mag1 < 1e-4) {
          p.age += 6;
          continue;
        }
        const r2 = model.evalVelocityExtended(p.x + 0.5 * dt * v1[0], p.y + 0.5 * dt * v1[1], r1.cellIdx);
        const v2 = r2 ? r2.vel : v1;
        const nx = p.x + dt * v2[0];
        const ny = p.y + dt * v2[1];
        const wasIn = !p.escaped;
        const nowIn = complex.cells.some((c) => pointInPoly(c.verts, nx, ny, 2e-4));
        if (wasIn && !nowIn) {
          p.escaped = true;
          p.escapePt = segmentWallExit2D(complex, p.x, p.y, nx, ny).point;
        }
        if (p.escaped) p.outAge++;
        p.x = nx;
        p.y = ny;
        p.cellIdx = r2 ? r2.cellIdx : r1.cellIdx;
        p.speed = mag1;
        p.trail.push([p.x, p.y]);
        if (p.trail.length > 14) p.trail.shift();
      }
    };

    const fs = store.state.fieldSettings;
    if (fs.showParticles) {
      advanceList(particles, fit);
      if (fs.compareUnconstrained && uncFit) advanceList(baseParticles, uncFit);
    }

    if (fs.showParcel) {
      if (parcelCycle < 165) {
        const dtP = (0.009 * span) / rms;
        advectAreaParcel2D(parcelProp, fit, complex, dtP);
        if (fs.compareUnconstrained && uncFit) advectAreaParcel2D(parcelBase, uncFit, complex, dtP);
        const curEscProp = particles.filter((p) => p.escaped).length;
        const curEscBase = baseParticles.filter((p) => p.escaped).length;
        areaHistory.push({
          step: parcelCycle + 1,
          prop: parcelProp?.areaRatio ?? 1,
          base: parcelBase?.areaRatio ?? 1,
          escProp: curEscProp > lastEscProp,
          escBase: curEscBase > lastEscBase,
        });
        lastEscProp = curEscProp;
        lastEscBase = curEscBase;
      }
      parcelCycle++;
      if (parcelCycle >= 200) resetParcels(complex);
    }

    ctxData.escapeStats2D = {
      propEscapes: particles.filter((p) => p.escaped).length,
      baseEscapes: baseParticles.filter((p) => p.escaped).length,
      total: particles.length,
      propAreaRatio: parcelProp?.areaRatio ?? 1,
      baseAreaRatio: parcelBase?.areaRatio ?? 1,
      propBreached: Boolean(parcelProp?.breached),
      baseBreached: Boolean(parcelBase?.breached),
    };
  }

  // Adaptive GeoGebra-style major/minor grid + arrowed axes + edge-clamped tick labels.
  function drawGridAndAxes(ctx, w = width, h = height) {
    const prefs = store.state.viewPrefs;
    const vp = store.state.viewport;
    const sc = (Math.min(w, h) / 6.2) * vp.zoom;
    const w2p = (x, y) => [w / 2 + (x - vp.panX) * sc, h / 2 - (y - vp.panY) * sc];
    const p2w = (px, py) => [vp.panX + (px - w / 2) / sc, vp.panY + (h / 2 - py) / sc];
    const [wx0, wy1] = p2w(0, 0);
    const [wx1, wy0] = p2w(w, h);
    const step = niceGridStep(sc);
    const minorStep = step / 2;

    if (prefs.showGrid) {
      // Minor grid
      ctx.lineWidth = 0.7;
      ctx.strokeStyle = '#f1f5f4';
      ctx.beginPath();
      for (let x = Math.floor(wx0 / minorStep) * minorStep; x <= wx1 + minorStep; x += minorStep) {
        const [px] = w2p(x, 0);
        ctx.moveTo(px, 0); ctx.lineTo(px, h);
      }
      for (let y = Math.floor(wy0 / minorStep) * minorStep; y <= wy1 + minorStep; y += minorStep) {
        const [, py] = w2p(0, y);
        ctx.moveTo(0, py); ctx.lineTo(w, py);
      }
      ctx.stroke();

      // Major grid
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#e3ebe8';
      ctx.beginPath();
      for (let x = Math.floor(wx0 / step) * step; x <= wx1 + step; x += step) {
        const [px] = w2p(x, 0);
        ctx.moveTo(px, 0); ctx.lineTo(px, h);
      }
      for (let y = Math.floor(wy0 / step) * step; y <= wy1 + step; y += step) {
        const [, py] = w2p(0, y);
        ctx.moveTo(0, py); ctx.lineTo(w, py);
      }
      ctx.stroke();
    }

    if (prefs.showAxes) {
      const [axX, axY] = w2p(0, 0);
      const xAxisVis = axY >= 0 && axY <= h;
      const yAxisVis = axX >= 0 && axX <= w;
      ctx.save();
      ctx.strokeStyle = '#9aaeb0';
      ctx.fillStyle = '#6f858a';
      ctx.lineWidth = 1.4;

      // X axis with positive arrowhead
      if (xAxisVis) {
        ctx.beginPath(); ctx.moveTo(0, axY); ctx.lineTo(w - 4, axY); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(w - 1, axY);
        ctx.lineTo(w - 9, axY - 4);
        ctx.lineTo(w - 9, axY + 4);
        ctx.closePath(); ctx.fill();
        ctx.font = 'italic 600 12px Georgia, serif';
        ctx.fillText('x', w - 16, axY - 7);
      }
      // Y axis with positive arrowhead
      if (yAxisVis) {
        ctx.beginPath(); ctx.moveTo(axX, h); ctx.lineTo(axX, 4); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(axX, 1);
        ctx.lineTo(axX - 4, 9);
        ctx.lineTo(axX + 4, 9);
        ctx.closePath(); ctx.fill();
        ctx.font = 'italic 600 12px Georgia, serif';
        ctx.fillText('y', axX + 7, 13);
      }

      // Tick marks & edge-clamped labels
      ctx.font = '500 10px ui-monospace, Consolas, monospace';
      ctx.fillStyle = '#73878c';
      const txY = Math.max(12, Math.min(h - 5, axY + 13));
      const tickXBase = Math.max(0, Math.min(h, axY));
      ctx.textAlign = 'center';
      for (let x = Math.floor(wx0 / step) * step; x <= wx1 + step * 0.1; x += step) {
        if (Math.abs(x) < 1e-9) continue;
        const [px] = w2p(x, 0);
        if (px < 18 || px > w - 22) continue;
        if (xAxisVis) {
          ctx.beginPath(); ctx.moveTo(px, tickXBase - 3); ctx.lineTo(px, tickXBase + 3); ctx.stroke();
        }
        ctx.fillText(formatAxisTick(x, step), px, txY);
      }

      const tyX = Math.max(24, Math.min(w - 6, axX - 6));
      const tickYBase = Math.max(0, Math.min(w, axX));
      ctx.textAlign = 'right';
      for (let y = Math.floor(wy0 / step) * step; y <= wy1 + step * 0.1; y += step) {
        if (Math.abs(y) < 1e-9) continue;
        const [, py] = w2p(0, y);
        if (py < 18 || py > h - 22) continue;
        if (yAxisVis) {
          ctx.beginPath(); ctx.moveTo(tickYBase - 3, py); ctx.lineTo(tickYBase + 3, py); ctx.stroke();
        }
        ctx.fillText(formatAxisTick(y, step), tyX, py + 3);
      }
      ctx.textAlign = 'left';
      ctx.restore();
    }
  }

  function drawGeneratorFlow(ctx, ctxData) {
    const { gens } = ctxData;
    const idx = store.state.selectedGenIdx;
    if (idx < 0 || !gens || idx >= gens.length) return;
    const gen = gens[idx];
    if (!gen) return;

    if (gen.isEuler) {
      ctx.save();
      ctx.fillStyle = 'rgba(255,255,255,0.92)';
      ctx.strokeStyle = '#d8e0de';
      ctx.lineWidth = 1;
      const bw = Math.min(340, width - 24);
      const bx = (width - bw) / 2;
      const by = height - 68;
      ctx.fillRect(bx, by, bw, 28);
      ctx.strokeRect(bx, by, bw, 28);
      ctx.fillStyle = '#50656e';
      ctx.font = '600 11px "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Euler field θ₁ is radial — projects to 0 on z = 1. Pick θ₂…', width / 2, by + 18);
      ctx.textAlign = 'left';
      ctx.restore();
      return;
    }

    const terms = gen.polys.map((poly) => [...poly].map(([key, c]) => {
      const [i, j] = key.split(',').map(Number);
      return [i, j, c.toFloat()];
    }));
    const evalSlice = (x, y) => {
      let tx = 0, ty = 0, tz = 0;
      for (const [i, j, c] of terms[0]) tx += c * (x ** i) * (y ** j);
      for (const [i, j, c] of terms[1]) ty += c * (x ** i) * (y ** j);
      for (const [i, j, c] of terms[2]) tz += c * (x ** i) * (y ** j);
      return [tx - x * tz, ty - y * tz];
    };

    const [wx0, wy1] = pxToWorld(0, 0);
    const [wx1, wy0] = pxToWorld(width, height);
    const nx = 9, ny = 8;
    const dx = (wx1 - wx0) / nx, dy = (wy1 - wy0) / ny;

    ctx.save();
    ctx.strokeStyle = 'rgba(0, 109, 102, 0.30)';
    ctx.lineWidth = 1.2;
    for (let i = 0; i <= nx; i++) {
      for (let j = 0; j <= ny; j++) {
        let px = wx0 + (i + 0.5) * dx, py = wy0 + (j + 0.5) * dy;
        const [s0x, s0y] = worldToPx(px, py);
        ctx.beginPath(); ctx.moveTo(s0x, s0y);
        const dsBase = Math.min(dx, dy) * 0.14;
        for (let step = 0; step < 22; step++) {
          const [vx, vy] = evalSlice(px, py);
          const mag = Math.hypot(vx, vy);
          if (mag < 1e-6) break;
          px += (vx / mag) * dsBase; py += (vy / mag) * dsBase;
          if (px < wx0 - 0.5 || px > wx1 + 0.5 || py < wy0 - 0.5 || py > wy1 + 0.5) break;
          const [sx, sy] = worldToPx(px, py);
          ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }
    }

    ctx.strokeStyle = 'rgba(0, 109, 102, 0.80)';
    ctx.fillStyle = 'rgba(0, 109, 102, 0.80)';
    ctx.lineWidth = 1.15;
    const arrWorld = Math.min(dx, dy) * 0.32;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const gx = wx0 + (i + 0.5) * dx, gy = wy0 + (j + 0.5) * dy;
        const [vx, vy] = evalSlice(gx, gy);
        const mag = Math.hypot(vx, vy);
        if (mag < 1e-6) continue;
        const [x1, y1] = worldToPx(gx, gy);
        const [x2, y2] = worldToPx(gx + (vx / mag) * arrWorld, gy + (vy / mag) * arrWorld);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        const ang = Math.atan2(y2 - y1, x2 - x1);
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - 5 * Math.cos(ang - 0.48), y2 - 5 * Math.sin(ang - 0.48));
        ctx.lineTo(x2 - 5 * Math.cos(ang + 0.48), y2 - 5 * Math.sin(ang + 0.48));
        ctx.closePath(); ctx.fill();
      }
    }
    ctx.restore();
  }

  function drawChambersLayer(ctx, analysis) {
    for (const ch of analysis.chambers) {
      if (!ch.bounded) continue;
      ctx.beginPath();
      ch.poly.forEach(([x, y], i) => {
        const [px, py] = worldToPx(x, y);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = ch.sides === 3
        ? 'rgba(206, 88, 42, 0.20)'
        : ch.sides === 4
          ? 'rgba(0, 109, 102, 0.14)'
          : 'rgba(24, 86, 108, 0.13)';
      ctx.fill();

      const [cx, cy] = worldToPx(ch.centroid[0], ch.centroid[1]);
      ctx.font = '700 10.5px ui-monospace, Consolas, monospace';
      ctx.fillStyle = ch.sides === 3 ? '#a9441d' : '#18566c';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(ch.sides), cx, cy);
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }

  function render2DFieldScene(ctx, w, h, ctxData, { fit, tracerList, parcel, isBaseline }) {
    const { analysis, complex } = ctxData;
    const settings = store.state.fieldSettings;
    const vp = store.state.viewport;
    const sc = (Math.min(w, h) / 6.2) * vp.zoom;
    const w2p = (x, y) => [w / 2 + (x - vp.panX) * sc, h / 2 - (y - vp.panY) * sc];
    const p2w = (px, py) => [vp.panX + (px - w / 2) / sc, vp.panY + (h / 2 - py) / sc];

    const selectedSet = new Set(ctxData.selectedChamberIndices || []);
    analysis.chambers.forEach((ch, idx) => {
      if (!ch.bounded || selectedSet.has(idx)) return;
      ctx.save();
      ctx.beginPath();
      ch.poly.forEach(([x, y], i) => {
        const [px, py] = w2p(x, y);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      const isHover = !isBaseline && hoverInfo?.kind === 'chamber' && hoverInfo.chamberIdx === idx && store.currentTool() === 'toggle-cells';
      ctx.fillStyle = isHover ? 'rgba(0, 109, 102, 0.14)' : 'rgba(148, 163, 184, 0.08)';
      ctx.fill();
      ctx.strokeStyle = isHover ? '#006d66' : 'rgba(148, 163, 184, 0.45)';
      ctx.lineWidth = isHover ? 1.8 : 1;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    });

    if (!complex || !complex.cells.length) return;

    const layer = settings.scalarLayer;
    if (fit && layer !== 'none') {
      const compareActive = Boolean(settings.compareUnconstrained && ctxData.uncFit);
      const sharedKey = `${ctxData.fitVersion}|${layer}|${compareActive ? 1 : 0}|${w}x${h}|${vp.panX.toFixed(3)},${vp.panY.toFixed(3)},${vp.zoom.toFixed(3)}`;
      if (sharedKey !== cachedFieldKey || !cachedHeatmap || (compareActive && !cachedBaseHeatmap)) {
        const step = 4;
        const gw = Math.ceil(w / step), gh = Math.ceil(h / step);
        const sampleModel = (model) => {
          const vals = new Float32Array(gw * gh);
          const mask = new Uint8Array(gw * gh);
          const mags = [];
          for (let gy = 0; gy < gh; gy++) {
            const py = (gy + 0.5) * step;
            for (let gx = 0; gx < gw; gx++) {
              const [wx, wy] = p2w((gx + 0.5) * step, py);
              let v = null;
              if (layer === 'vorticity') v = model.evalVorticity(wx, wy);
              else if (layer === 'speed') {
                const vel = model.evalVelocity(wx, wy);
                v = vel ? Math.hypot(vel[0], vel[1]) : null;
              } else if (layer === 'divergence') {
                const dv = model.evalDivergence(wx, wy);
                v = dv === null ? null : Math.abs(dv);
              }
              if (v !== null && Number.isFinite(v)) {
                const idx = gy * gw + gx;
                mask[idx] = 1;
                vals[idx] = v;
                mags.push(Math.abs(v));
              }
            }
          }
          return { vals, mask, mags };
        };

        const propData = sampleModel(ctxData.fieldFit);
        const baseData = compareActive ? sampleModel(ctxData.uncFit) : null;
        const allMags = baseData ? propData.mags.concat(baseData.mags) : propData.mags;
        allMags.sort((a, b) => a - b);
        const rawPeak = allMags.length ? allMags[allMags.length - 1] : 0;
        const p99 = allMags.length ? allMags[Math.min(allMags.length - 1, Math.floor(allMags.length * 0.99))] : 0;
        const floor = layer === 'vorticity' ? 1.5 : layer === 'divergence' ? 0.25 : 0.5;
        const vmax = Math.max(floor, p99, 0.65 * rawPeak);
        const clipped = rawPeak > vmax * 1.02;

        const paintOffscreen = (data, offRef) => {
          let cOff = offRef || (typeof document !== 'undefined' ? document.createElement('canvas') : null);
          if (!cOff) return null;
          cOff.width = gw;
          cOff.height = gh;
          const octx = cOff.getContext('2d');
          const img = octx.createImageData(gw, gh);
          for (let i = 0; i < gw * gh; i++) {
            if (!data.mask[i]) continue;
            const [r, g, b, a] = layer === 'vorticity'
              ? heatColorDiverging(data.vals[i], vmax)
              : heatColorSequential(data.vals[i], vmax);
            const p = i * 4;
            img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = a;
          }
          octx.putImageData(img, 0, 0);
          return cOff;
        };

        offscreen = paintOffscreen(propData, offscreen);
        cachedHeatmap = offscreen;
        cachedFieldKey = sharedKey;
        if (baseData) {
          offscreenBase = paintOffscreen(baseData, offscreenBase);
          cachedBaseHeatmap = offscreenBase;
          cachedBaseFieldKey = sharedKey;
        } else {
          cachedBaseHeatmap = null;
          cachedBaseFieldKey = '';
        }
        sharedHeatScale = { layer, symmetric: layer === 'vorticity', vmax, clipped };
        onHeatmapScaleChange?.(sharedHeatScale);
      }
      const curMap = isBaseline ? cachedBaseHeatmap : cachedHeatmap;
      if (curMap) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(curMap, 0, 0, w, h);
        ctx.restore();
      }
    } else {
      if (layer === 'none' && sharedHeatScale.layer !== 'none') {
        sharedHeatScale = { layer: 'none', symmetric: false, vmax: 0, clipped: false };
        onHeatmapScaleChange?.(sharedHeatScale);
      }
      for (const cell of complex.cells) {
        ctx.beginPath();
        cell.verts.forEach(([x, y], i) => {
          const [px, py] = w2p(x, y);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fillStyle = isBaseline ? 'rgba(210, 32, 39, 0.04)' : 'rgba(0, 109, 102, 0.07)';
        ctx.fill();
      }
    }

    // Subtle background streamlines
    if (fit) {
      const [x0, x1, y0, y1] = complex.bbox;
      const span = Math.max(x1 - x0, y1 - y0, 0.5);
      const nSeeds = Math.min(18, Math.max(8, Math.round(6 + complex.cells.length * 1.4)));
      ctx.save();
      ctx.strokeStyle = 'rgba(23, 47, 57, 0.20)';
      ctx.lineWidth = 1.05;
      for (let i = 0; i < nSeeds; i++) {
        for (let j = 0; j < nSeeds; j++) {
          let px = x0 + ((i + 0.5) / nSeeds) * (x1 - x0);
          let py = y0 + ((j + 0.5) / nSeeds) * (y1 - y0);
          if (!fit.evalVelocity(px, py)) continue;
          ctx.beginPath();
          const [p0x, p0y] = w2p(px, py);
          ctx.moveTo(p0x, p0y);
          const dsBase = span * 0.016;
          for (let step = 0; step < 24; step++) {
            const v1 = fit.evalVelocity(px, py);
            if (!v1) break;
            const mag1 = Math.hypot(v1[0], v1[1]);
            if (mag1 < 1e-4) break;
            const v2 = fit.evalVelocity(px + 0.5 * (v1[0] / mag1) * dsBase, py + 0.5 * (v1[1] / mag1) * dsBase) || v1;
            const mag2 = Math.hypot(v2[0], v2[1]);
            if (mag2 < 1e-4) break;
            px += (v2[0] / mag2) * dsBase; py += (v2[1] / mag2) * dsBase;
            if (!fit.evalVelocity(px, py)) break;
            const [qx, qy] = w2p(px, py);
            ctx.lineTo(qx, qy);
          }
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // PIV Interrogation-Grid Quiver Arrows
    const rmsSpd = estimateFieldSpeed(fit, complex);
    if (fit && settings.showPivGrid) {
      const [x0, x1, y0, y1] = complex.bbox;
      const nx = 14, ny = 11;
      const dx = (x1 - x0) / nx, dy = (y1 - y0) / ny;
      const vRef = Math.max(0.35, rmsSpd * 1.45);
      const maxLenPx = Math.min(28, Math.max(13, Math.min(dx, dy) * sc * 0.85));
      ctx.save();
      for (let i = 0; i < nx; i++) {
        const gx = x0 + (i + 0.5) * dx;
        for (let j = 0; j < ny; j++) {
          const gy = y0 + (j + 0.5) * dy;
          const v = fit.evalVelocity(gx, gy);
          if (!v) continue;
          const spd = Math.hypot(v[0], v[1]);
          if (spd < 1e-4) continue;
          const normSpd = Math.min(1, spd / vRef);
          const lenPx = maxLenPx * (0.28 + 0.72 * normSpd);
          const [sx, sy] = w2p(gx, gy);
          const ux = v[0] / spd, uy = -v[1] / spd;
          const tx = sx + ux * lenPx, ty = sy + uy * lenPx;
          const col = pivSpeedColor(normSpd, 0.88);
          ctx.strokeStyle = col;
          ctx.fillStyle = col;
          ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(tx, ty); ctx.stroke();
          const ang = Math.atan2(ty - sy, tx - sx);
          const hs = Math.min(6.0, 2.4 + 0.24 * lenPx);
          ctx.beginPath();
          ctx.moveTo(tx, ty);
          ctx.lineTo(tx - hs * Math.cos(ang - 0.5), ty - hs * Math.sin(ang - 0.5));
          ctx.lineTo(tx - hs * Math.cos(ang + 0.5), ty - hs * Math.sin(ang + 0.5));
          ctx.closePath(); ctx.fill();
        }
      }
      ctx.restore();
    }

    // Interior seams: show only when failing continuity, hovered, editing cells, or briefly flashed after C^r change
    const nowMs = Date.now();
    const showAllSeams = store.currentTool() === 'toggle-cells' || nowMs < seamFlashUntil;
    const ifaceJumps = fit?.interfaceJumps || [];
    complex.interfaces.forEach((iface, iIdx) => {
      if (iface.type !== 'edge') return;
      const jInfo = ifaceJumps.find((x) => x.c1 === iface.c1 && x.c2 === iface.c2 && Math.hypot(x.p0[0] - iface.p0[0], x.p0[1] - iface.p0[1]) < 1e-5);
      const jumps = jInfo?.jumps || [0, 0, 0];
      const reqOrd = settings.smoothness;
      const brokenReq = reqOrd >= 0 && jumps.slice(0, reqOrd + 1).some((v) => v > 1e-4);
      const brokenC0 = reqOrd < 0 && jumps[0] > 1e-4;
      const isHovSeam = !isBaseline && hoverInfo?.kind === 'seam' && hoverInfo.idx === iIdx;
      if (!showAllSeams && !brokenReq && !brokenC0 && !isHovSeam) return;
      const [x1, y1] = w2p(iface.p0[0], iface.p0[1]);
      const [x2, y2] = w2p(iface.p1[0], iface.p1[1]);
      ctx.save();
      if (brokenC0 || brokenReq) {
        ctx.strokeStyle = '#ce582a';
        ctx.lineWidth = isHovSeam ? 3.2 : 2.3;
        ctx.setLineDash([5, 4]);
      } else {
        ctx.strokeStyle = isHovSeam ? '#006d66' : 'rgba(23, 47, 57, 0.45)';
        ctx.lineWidth = isHovSeam ? 2.4 : 1.4;
        ctx.setLineDash([4, 4]);
      }
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.restore();
    });

    // Exterior walls colored by local normal leakage |ξ·n|
    const wallScaleMax = Math.max(0.15, fit?.maxLeak ?? 0, ctxData.uncFit?.maxLeak ?? 0);
    for (let cIdx = 0; cIdx < complex.cells.length; cIdx++) {
      const cell = complex.cells[cIdx];
      const edgeLeaks = fit?.cellEdgeLeaks?.[cIdx];
      for (let eIdx = 0; eIdx < cell.edges.length; eIdx++) {
        const e = cell.edges[eIdx];
        if (!e.isExterior) continue;
        const [x1, y1] = w2p(e.p0[0], e.p0[1]);
        const [x2, y2] = w2p(e.p1[0], e.p1[1]);
        const leak = edgeLeaks ? edgeLeaks[eIdx] : 0;
        const frac = leak > 1e-5 ? Math.min(1, leak / wallScaleMax) : 0;
        ctx.save();
        if (frac > 0.02) {
          ctx.strokeStyle = escapeColor(false, 0.22 + 0.30 * frac);
          ctx.lineWidth = 4.6 + 3.2 * frac;
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          ctx.strokeStyle = escapeColor(false, 0.85);
          ctx.lineWidth = 2.6 + 1.2 * frac;
        } else {
          ctx.strokeStyle = '#172f39';
          ctx.lineWidth = 2.6;
        }
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.restore();
      }
    }

    // Deforming 2D Lagrangian Area Parcel (no floating centroid text pill to avoid overlap with pins)
    if (settings.showParcel && parcel && parcel.verts.length) {
      ctx.save();
      ctx.beginPath();
      parcel.verts.forEach(([x, y], i) => {
        const [px, py] = w2p(x, y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath();
      const drift = Math.abs(parcel.areaRatio - 1);
      if (isBaseline) {
        ctx.fillStyle = 'rgba(210, 32, 39, 0.16)';
        ctx.strokeStyle = escapeColor(false, 0.92);
        ctx.lineWidth = 2.1;
        ctx.setLineDash([5, 3]);
        ctx.fill();
        ctx.stroke();
      } else {
        const ok = !parcel.breached && drift < 0.02;
        ctx.fillStyle = ok ? 'rgba(0, 109, 102, 0.22)' : 'rgba(206, 88, 42, 0.22)';
        ctx.strokeStyle = ok ? '#006d66' : '#ce582a';
        ctx.lineWidth = 2.3;
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Comet-streak tracer particles (each panel shows its OWN fit's tracers!)
    if (settings.showParticles && tracerList && tracerList.length) {
      const vRef = Math.max(0.35, rmsSpd * 1.45);
      for (const p of tracerList) {
        const len = p.trail.length;
        if (len >= 2) {
          for (let s = 0; s < len - 1; s++) {
            const frac = (s + 1) / len;
            const [ax, ay] = w2p(p.trail[s][0], p.trail[s][1]);
            const [bx, by] = w2p(p.trail[s + 1][0], p.trail[s + 1][1]);
            ctx.strokeStyle = p.escaped
              ? escapeColor(false, 0.25 + 0.72 * frac)
              : pivSpeedColor(p.speed / vRef, 0.16 + 0.72 * frac);
            ctx.lineWidth = p.escaped ? 1.0 + 1.4 * frac : 0.8 + 1.35 * frac;
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
          }
        }
        const [hx, hy] = w2p(p.x, p.y);
        ctx.fillStyle = p.escaped ? escapeColor(false, 1) : pivSpeedColor(p.speed / vRef, 1);
        ctx.beginPath(); ctx.arc(hx, hy, p.escaped ? 2.8 : 2.3, 0, Math.PI * 2); ctx.fill();
        if (p.escapePt) {
          const [ex, ey] = w2p(p.escapePt[0], p.escapePt[1]);
          ctx.fillStyle = escapeColor(false, 1);
          ctx.beginPath(); ctx.arc(ex, ey, 4.1, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2; ctx.stroke();
        }
      }
    }

    // Wall-leak whiskers ONLY for this panel's own fit
    if (fit && fit.leakSamples?.length && fit.maxLeak > 1e-4) {
      const col = escapeColor(false, 0.88);
      const maxVal = Math.max(fit.maxLeak, 0.05);
      ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.9;
      for (const s of fit.leakSamples) {
        if (Math.abs(s.val) < 1e-4) continue;
        const [px, py] = w2p(s.x, s.y);
        const lenPx = Math.min(26, (Math.abs(s.val) / maxVal) * 24);
        const sgn = s.val >= 0 ? 1 : -1;
        const qx = px + s.nx * sgn * lenPx, qy = py - s.ny * sgn * lenPx;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(qx, qy); ctx.stroke();
        ctx.beginPath(); ctx.arc(qx, qy, 2, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    // Velocity & vortex pins (interactive on Proposed; subtle read-only on Baseline; muted hollow grey if outside Σ)
    ctx.save();
    if (isBaseline) ctx.globalAlpha = 0.55;
    for (const pin of store.state.velPins) {
      const isOut = findCellsContaining(complex, pin.x, pin.y, 1e-5).length === 0;
      const isSel = !isBaseline && store.state.selectedPin?.kind === 'vel' && store.state.selectedPin.id === pin.id;
      const isHovBody = !isBaseline && hoverInfo?.kind === 'pin' && hoverInfo.pinKind === 'vel' && hoverInfo.pinId === pin.id && hoverInfo.part === 'body';
      const isHovTip = !isBaseline && hoverInfo?.kind === 'pin' && hoverInfo.pinKind === 'vel' && hoverInfo.pinId === pin.id && hoverInfo.part === 'tip';
      const [px, py] = w2p(pin.x, pin.y);
      const [tx, ty] = w2p(pin.x + pin.u * 0.42, pin.y + pin.v * 0.42);
      const strokeCol = isOut ? '#94a3b8' : (isSel ? '#172f39' : '#006d66');
      ctx.save();
      if (isOut) ctx.setLineDash([4, 3]);
      if (isSel || isHovBody) {
        ctx.fillStyle = isHovBody ? 'rgba(0, 109, 102, 0.22)' : 'rgba(0, 109, 102, 0.14)';
        ctx.beginPath(); ctx.arc(px, py, 14, 0, Math.PI * 2); ctx.fill();
      }
      if (!isBaseline && !isOut) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
        ctx.lineWidth = isSel ? 6.0 : 5.0;
        ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(tx, ty); ctx.stroke();
        ctx.lineCap = 'butt';
      }
      ctx.strokeStyle = strokeCol;
      ctx.fillStyle = strokeCol;
      ctx.lineWidth = isSel ? 3.1 : 2.4;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.setLineDash([]);
      const ang = Math.atan2(ty - py, tx - px);
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(tx - 9.5 * Math.cos(ang - 0.45), ty - 9.5 * Math.sin(ang - 0.45));
      ctx.lineTo(tx - 9.5 * Math.cos(ang + 0.45), ty - 9.5 * Math.sin(ang + 0.45));
      ctx.closePath(); ctx.fill();
      if (!isBaseline) {
        if (isHovTip || isSel) {
          ctx.fillStyle = isHovTip ? 'rgba(206, 88, 42, 0.22)' : 'rgba(0, 109, 102, 0.14)';
          ctx.beginPath(); ctx.arc(tx, ty, 12, 0, Math.PI * 2); ctx.fill();
        }
        ctx.fillStyle = isOut ? '#94a3b8' : (isHovTip ? '#ce582a' : (isSel ? '#172f39' : '#006d66'));
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(tx, ty, 4.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      ctx.fillStyle = '#fff';
      ctx.strokeStyle = isOut ? '#94a3b8' : (isSel ? '#ce582a' : '#006d66');
      ctx.lineWidth = isSel ? 2.8 : 2.2;
      ctx.beginPath(); ctx.arc(px, py, isSel || isHovBody ? 7.2 : 6.8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      if (!isBaseline && !isOut) {
        ctx.fillStyle = isSel ? '#ce582a' : '#006d66';
        ctx.beginPath(); ctx.arc(px, py, 2.1, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    for (const pin of store.state.vortexPins) {
      const isOut = findCellsContaining(complex, pin.x, pin.y, 1e-5).length === 0;
      const isSel = !isBaseline && store.state.selectedPin?.kind === 'vortex' && store.state.selectedPin.id === pin.id;
      const isHovBody = !isBaseline && hoverInfo?.kind === 'pin' && hoverInfo.pinKind === 'vortex' && hoverInfo.pinId === pin.id && hoverInfo.part === 'body';
      const isHovSpin = !isBaseline && hoverInfo?.kind === 'pin' && hoverInfo.pinKind === 'vortex' && hoverInfo.pinId === pin.id && hoverInfo.part === 'spin';
      const [cx, cy] = w2p(pin.x, pin.y);
      const r = 24;
      const ang = (pin.omega / 15) * Math.PI * 0.85 - Math.PI / 2;
      const hx = cx + Math.cos(ang) * r, hy = cy + Math.sin(ang) * r;
      const col = isOut ? '#94a3b8' : (pin.omega >= 0 ? '#ce582a' : '#18566c');
      ctx.save();
      if (isSel || isHovBody) {
        ctx.fillStyle = isOut ? 'rgba(148, 163, 184, 0.2)' : (pin.omega >= 0 ? 'rgba(206, 88, 42, 0.16)' : 'rgba(24, 86, 108, 0.16)');
        ctx.beginPath(); ctx.arc(cx, cy, 14, 0, Math.PI * 2); ctx.fill();
      }
      if (isHovSpin) {
        ctx.strokeStyle = pin.omega >= 0 ? 'rgba(206, 88, 42, 0.24)' : 'rgba(24, 86, 108, 0.24)';
        ctx.lineWidth = 10;
        ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.strokeStyle = col; ctx.lineWidth = isSel || isHovSpin ? 2.5 : 1.8; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(cx, cy, 12.5, 0.2, Math.PI * 1.45, false);
      ctx.strokeStyle = col; ctx.lineWidth = 2.0; ctx.stroke();
      const tipAng = pin.omega >= 0 ? Math.PI * 1.45 : 0.2;
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(cx + 12.5 * Math.cos(tipAng), cy + 12.5 * Math.sin(tipAng), 2.8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fff'; ctx.strokeStyle = isSel ? '#172f39' : col; ctx.lineWidth = isSel ? 2.8 : 2.1;
      ctx.beginPath(); ctx.arc(cx, cy, isSel || isHovBody ? 6.8 : 6.4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      if (!isBaseline) {
        if (!isOut) {
          ctx.fillStyle = isSel ? '#172f39' : col;
          ctx.beginPath(); ctx.arc(cx, cy, 2.0, 0, Math.PI * 2); ctx.fill();
        }
        if (isHovSpin) {
          ctx.fillStyle = pin.omega >= 0 ? 'rgba(206, 88, 42, 0.25)' : 'rgba(24, 86, 108, 0.25)';
          ctx.beginPath(); ctx.arc(hx, hy, 12, 0, Math.PI * 2); ctx.fill();
        }
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(hx, hy, isHovSpin ? 6.8 : 6.0, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
        const wLabel = isOut ? `ω=${pin.omega.toFixed(1)} (out)` : `ω=${pin.omega.toFixed(1)}`;
        ctx.font = '700 10px ui-monospace, Consolas, monospace';
        const lw = ctx.measureText(wLabel).width;
        const lx = cx - lw / 2 - 4, ly = cy - r - 17;
        ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
        ctx.beginPath(); ctx.roundRect(lx, ly, lw + 8, 14, 4); ctx.fill();
        ctx.fillStyle = col; ctx.textAlign = 'center'; ctx.fillText(wLabel, cx, ly + 10.5);
        ctx.textAlign = 'left';
      }
      ctx.restore();
    }
    ctx.restore();
  }

  function drawFieldsLayer(ctx, ctxData) {
    if (ctxData.complex?.cells.length) {
      const cKey = ctxData.complex.key || '';
      if (!particles.length || lastParticleComplexKey !== cKey) {
        seedParticles(ctxData.complex);
        ctxData.escapeStats2D = {
          propEscapes: 0,
          baseEscapes: 0,
          total: particles.length,
          propAreaRatio: 1,
          baseAreaRatio: 1,
          propBreached: false,
          baseBreached: false,
        };
      }
      if (!parcelProp || lastParcelFitVer !== ctxData.fitVersion) {
        resetParcels(ctxData.complex);
        lastParcelFitVer = ctxData.fitVersion;
        if (ctxData.escapeStats2D) {
          ctxData.escapeStats2D.propAreaRatio = parcelProp?.areaRatio ?? 1;
          ctxData.escapeStats2D.baseAreaRatio = parcelBase?.areaRatio ?? 1;
          ctxData.escapeStats2D.propBreached = Boolean(parcelProp?.breached);
          ctxData.escapeStats2D.baseBreached = Boolean(parcelBase?.breached);
        }
      }
    } else if (lastParticleComplexKey) {
      particles = [];
      baseParticles = [];
      parcelProp = null;
      parcelBase = null;
      lastParticleComplexKey = '';
      ctxData.escapeStats2D = null;
    }
    render2DFieldScene(ctx, width, height, ctxData, {
      fit: ctxData.fieldFit,
      tracerList: particles,
      parcel: parcelProp,
      isBaseline: false,
    });
  }

  function drawAreaChart(ctxData) {
    if (!areaChartCanvas || store.state.mode !== 'fields' || store.state.fieldDim !== '2d') return;
    if (areaChartCanvas.closest('#fld-area-chart-wrap')?.hidden) return;
    const rect = areaChartCanvas.getBoundingClientRect?.();
    const dpr = Math.min((typeof window !== 'undefined' ? window.devicePixelRatio : 1) || 1, 2);
    const w = Math.max(220, Math.round(rect?.width || areaChartCanvas.clientWidth || 640));
    const h = Math.max(48, Math.round(rect?.height || areaChartCanvas.clientHeight || 58));
    if (areaChartCanvas.width !== Math.round(w * dpr) || areaChartCanvas.height !== Math.round(h * dpr)) {
      areaChartCanvas.width = Math.round(w * dpr);
      areaChartCanvas.height = Math.round(h * dpr);
    }
    const ctx = areaChartCanvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const compare = Boolean(store.state.fieldSettings.compareUnconstrained && ctxData?.uncFit);
    let minV = 0.85, maxV = 1.15;
    for (const pt of areaHistory) {
      minV = Math.min(minV, pt.prop, compare ? pt.base : 1);
      maxV = Math.max(maxV, pt.prop, compare ? pt.base : 1);
    }
    const padV = Math.max(0.04, 0.12 * (maxV - minV));
    minV -= padV; maxV += padV;

    const ml = 42, mr = 12, mt = 8, mb = 14;
    const pw = Math.max(10, w - ml - mr);
    const ph = Math.max(10, h - mt - mb);
    const xOf = (step) => ml + (step / 165) * pw;
    const yOf = (val) => mt + (1 - (val - minV) / Math.max(1e-6, maxV - minV)) * ph;

    // 1.000 reference line
    ctx.save();
    ctx.strokeStyle = '#cbd5d3';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    const y1 = yOf(1);
    ctx.beginPath(); ctx.moveTo(ml, y1); ctx.lineTo(w - mr, y1); ctx.stroke();
    ctx.restore();

    // Y ticks
    ctx.font = '600 9.5px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#50656e';
    ctx.textAlign = 'right';
    ctx.fillText(maxV.toFixed(2), ml - 5, mt + 7);
    ctx.fillText('1.00', ml - 5, y1 + 3);
    ctx.fillText(minV.toFixed(2), ml - 5, h - mb + 2);
    ctx.textAlign = 'left';

    if (compare && areaHistory.length >= 2) {
      ctx.save();
      ctx.strokeStyle = escapeColor(false, 0.9);
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      areaHistory.forEach((pt, idx) => {
        const x = xOf(pt.step), y = yOf(pt.base);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
      // Escape event markers
      ctx.fillStyle = escapeColor(false, 0.9);
      for (const pt of areaHistory) {
        if (!pt.escBase) continue;
        ctx.beginPath(); ctx.arc(xOf(pt.step), h - 6, 2.5, 0, Math.PI * 2); ctx.fill();
      }
    }

    if (areaHistory.length >= 2) {
      ctx.save();
      ctx.strokeStyle = '#006d66';
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      areaHistory.forEach((pt, idx) => {
        const x = xOf(pt.step), y = yOf(pt.prop);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawBaseline2D(ctxData) {
    if (!baseCanvas || !ctxData?.analysis || !ctxData.uncFit) return;
    if (baseCanvas.closest('#fld-base-slot')?.hidden) return;
    const prep = prepCanvas(baseCanvas);
    const bctx = prep.ctx;
    const bw = prep.w;
    const bh = prep.h;
    bctx.clearRect(0, 0, bw, bh);
    drawGridAndAxes(bctx, bw, bh);
    render2DFieldScene(bctx, bw, bh, ctxData, {
      fit: ctxData.uncFit,
      tracerList: baseParticles,
      parcel: parcelBase,
      isBaseline: true,
    });
  }

  function drawRightAngleMarker(ctx, fx, fy, refLine, line, sizePx = 10) {
    const [sx, sy] = worldToPx(fx, fy);
    const l1 = Math.hypot(refLine.a, refLine.b) || 1;
    const l2 = Math.hypot(line.a, line.b) || 1;
    // Unit screen tangent vectors (y flipped)
    const u1x = -refLine.b / l1, u1y = -refLine.a / l1;
    const u2x = -line.b / l2, u2y = -line.a / l2;
    ctx.save();
    ctx.strokeStyle = '#006d66';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx + u1x * sizePx, sy + u1y * sizePx);
    ctx.lineTo(sx + (u1x + u2x) * sizePx, sy + (u1y + u2y) * sizePx);
    ctx.lineTo(sx + u2x * sizePx, sy + u2y * sizePx);
    ctx.stroke();
    ctx.restore();
  }

  function strokeWeightedLine(ctx, x1, y1, x2, y2, mult, color, baseWidth) {
    const m = Math.max(1, Math.trunc(mult || 1));
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const drawOff = (off) => {
      ctx.beginPath();
      ctx.moveTo(x1 + nx * off, y1 + ny * off);
      ctx.lineTo(x2 + nx * off, y2 + ny * off);
      ctx.stroke();
    };

    if (m <= 1) {
      ctx.strokeStyle = color;
      ctx.lineWidth = baseWidth;
      drawOff(0);
      return;
    }

    const baseAlpha = ctx.globalAlpha;
    if (m === 2) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = baseAlpha * 0.16;
      ctx.lineWidth = 6.5;
      drawOff(0);
      ctx.globalAlpha = baseAlpha;
      ctx.lineWidth = Math.max(1.25, baseWidth * 0.72);
      drawOff(-2.1);
      drawOff(2.1);
      ctx.restore();
      return;
    }
    if (m === 3) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = baseAlpha * 0.16;
      ctx.lineWidth = 9.5;
      drawOff(0);
      ctx.globalAlpha = baseAlpha;
      ctx.lineWidth = Math.max(1.15, baseWidth * 0.65);
      drawOff(-3.2);
      drawOff(0);
      drawOff(3.2);
      ctx.restore();
      return;
    }
    // m >= 4: shaded ribbon + outer rails + dashed centerline
    const ribbonW = Math.min(16, 4 + 2.3 * m);
    const railOff = Math.min(6.4, ribbonW * 0.36);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = baseAlpha * 0.22;
    ctx.lineWidth = ribbonW;
    drawOff(0);
    ctx.globalAlpha = baseAlpha;
    ctx.lineWidth = Math.max(1.25, baseWidth * 0.72);
    drawOff(-railOff);
    drawOff(railOff);
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.1;
    drawOff(0);
    ctx.restore();
  }

  function drawLineLabel(ctx, line, pA, pB, color) {
    if (!store.state.viewPrefs.showLabels || !line.label) return;
    const [wx0, wy1] = pxToWorld(28, 36);
    const [wx1, wy0] = pxToWorld(width - 48, height - 36);
    // Intersect line with inset box [wx0,wx1] x [wy0,wy1]
    const hits = [];
    const add = (x, y) => {
      if (x >= wx0 - 1e-6 && x <= wx1 + 1e-6 && y >= wy0 - 1e-6 && y <= wy1 + 1e-6) {
        if (!hits.some((h) => Math.hypot(h[0] - x, h[1] - y) < 1e-3)) hits.push([x, y]);
      }
    };
    const cf = line.c.toFloat();
    if (Math.abs(line.b) > 1e-8) {
      add(wx0, (cf - line.a * wx0) / line.b);
      add(wx1, (cf - line.a * wx1) / line.b);
    }
    if (Math.abs(line.a) > 1e-8) {
      add((cf - line.b * wy0) / line.a, wy0);
      add((cf - line.b * wy1) / line.a, wy1);
    }
    if (!hits.length) return;
    // Pick rightmost or topmost intersection
    hits.sort((u, v) => (v[0] - u[0]) || (v[1] - u[1]));
    const [lx, ly] = worldToPx(hits[0][0], hits[0][1]);
    const mult = getLineMultiplicity(line);
    const displayLabel = mult >= 2 ? `${line.label}${toSuperscript(mult)}` : line.label;
    const tx = Math.max(18, Math.min(width - (mult >= 2 ? 64 : 34), lx));
    let ty = Math.max(22, Math.min(height - 34, ly));
    if (tx < 235 && ty < 48) ty = 50;
    ctx.save();
    ctx.font = 'italic 700 11.5px Georgia, serif';
    const tw = ctx.measureText(displayLabel).width;
    ctx.fillStyle = mult >= 2 ? 'rgba(255,252,245,0.96)' : 'rgba(255,255,255,0.88)';
    ctx.beginPath(); ctx.roundRect(tx - 3, ty - 11, tw + 6, 15, 4); ctx.fill();
    if (mult >= 2) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.05;
      ctx.stroke();
    }
    ctx.fillStyle = color;
    ctx.fillText(displayLabel, tx, ty + 1);

    // Clickable on-canvas ×m pill when m >= 2
    if (mult >= 2) {
      const pillTxt = `×${mult}`;
      ctx.font = '700 9.5px ui-monospace, Consolas, monospace';
      const pw = ctx.measureText(pillTxt).width + 8;
      const px = tx + tw + 6;
      const py = ty - 11;
      const ph = 15;
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.roundRect(px, py, pw, ph, 7.5); ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.fillText(pillTxt, px + 4, py + 10.7);
      multBadgeRects.push({ lineId: line.id, x: px, y: py, w: pw, h: ph, mult });
    }
    ctx.restore();
  }

  function clipWorldLineSegment(a, b, cFloat, wx0, wy0, wx1, wy1) {
    if (Math.abs(b) >= Math.abs(a)) {
      return [[wx0, (cFloat - a * wx0) / b], [wx1, (cFloat - a * wx1) / b]];
    }
    return [[(cFloat - b * wy0) / a, wy0], [(cFloat - b * wy1) / a, wy1]];
  }

  function drawParallelArrows(ctx, line, color) {
    const [wx0, wy1] = pxToWorld(0, 0);
    const [wx1, wy0] = pxToWorld(width, height);
    const mx = 0.5 * (wx0 + wx1), my = 0.5 * (wy0 + wy1);
    const len = Math.hypot(line.a, line.b) || 1;
    const t = (line.a * mx + line.b * my - line.c.toFloat()) / (len * len);
    const fx = mx - t * line.a, fy = my - t * line.b;
    const [cx, cy] = worldToPx(fx, fy);
    const ux = -line.b / len, uy = -line.a / len; // screen tangent
    const nx = -uy, ny = ux;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    for (const off of [-3, 3]) {
      const px = cx + ux * off, py = cy + uy * off;
      ctx.beginPath();
      ctx.moveTo(px - ux * 5 + nx * 5, py - uy * 5 + ny * 5);
      ctx.lineTo(px + ux * 2, py + uy * 2);
      ctx.lineTo(px - ux * 5 - nx * 5, py - uy * 5 - ny * 5);
      ctx.stroke();
    }
    ctx.restore();
  }

  function draw() {
    const ctxData = getContext();
    const analysis = ctxData?.analysis;
    if (!analysis) return;
    const prep = prepCanvas(canvas);
    const ctx = prep.ctx;
    width = prep.w;
    height = prep.h;
    multBadgeRects = [];
    ctx.clearRect(0, 0, width, height);

    drawGridAndAxes(ctx);

    const mode = store.state.mode;
    if (mode === 'chambers') drawChambersLayer(ctx, analysis);
    else if (mode === 'fields') drawFieldsLayer(ctx, ctxData);
    else if (mode === 'arrangements') drawGeneratorFlow(ctx, ctxData);

    // Optional Ziegler conic ellipse overlay
    if (mode !== 'fields' && store.state.showZieglerConic) {
      const pts = zieglerEllipsePoints(140);
      ctx.save();
      ctx.strokeStyle = 'rgba(0, 109, 102, 0.55)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        const [px, py] = worldToPx(x, y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath(); ctx.stroke();
      ctx.restore();
    }

    const fid = store.state.hoverFlatId !== null ? store.state.hoverFlatId : store.state.pinnedFlatId;
    const activeFlat = fid !== null && ctxData.lattice ? ctxData.lattice.flats.find((f) => f.id === fid) : null;
    const hlLineIds = new Set();
    if (activeFlat && ctxData.planeMap) {
      for (const pIdx of activeFlat.planes) {
        const meta = ctxData.planeMap[pIdx];
        if (meta && !meta.isInfinity) meta.lineIds.forEach((id) => hlLineIds.add(id));
      }
    }

    const hov = store.state.hoveredObject;
    const [wx0, wy1] = pxToWorld(-40, -40);
    const [wx1, wy0] = pxToWorld(width + 40, height + 40);

    // Draw lines
    for (const l of store.state.lines) {
      if (l.defined === false) continue;
      if (!l.active && l.id !== store.state.selectedLineId) continue;
      const isSelected = l.id === store.state.selectedLineId;
      const isHl = hlLineIds.has(l.id);
      const isHover = (hov?.type === 'line' && hov.id === l.id) || (hoverInfo?.kind === 'line' && hoverInfo.lineId === l.id);
      const col = colorForLine(l.id);
      const [pA, pB] = clipWorldLineSegment(l.a, l.b, l.c.toFloat(), wx0, wy0, wx1, wy1);
      const [x1, y1] = worldToPx(pA[0], pA[1]);
      const [x2, y2] = worldToPx(pB[0], pB[1]);

      ctx.save();
      const mult = getLineMultiplicity(l);
      if (!l.active) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.72)';
        ctx.lineWidth = isSelected ? 2.4 : 1.3;
        ctx.setLineDash([7, 5]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      } else if (mode === 'fields') {
        ctx.strokeStyle = isSelected ? 'rgba(206, 88, 42, 0.55)' : 'rgba(100, 116, 139, 0.25)';
        ctx.lineWidth = isSelected ? 1.8 : 1.0;
        ctx.setLineDash([3, 4]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      } else {
        // Tactile GeoGebra hover/selection halo
        if (isHover || isSelected) {
          ctx.save();
          ctx.strokeStyle = isHl ? 'rgba(206, 88, 42, 0.28)' : isSelected ? 'rgba(245, 158, 11, 0.28)' : 'rgba(0, 109, 102, 0.20)';
          ctx.lineWidth = Math.max(8.5, 6 + mult * 2.5);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          ctx.restore();
        }
        const strokeColor = isHl ? '#ce582a' : col;
        const baseWidth = isSelected ? 2.9 : (isHl ? 3.1 : (isHover ? 2.7 : 1.85));
        strokeWeightedLine(ctx, x1, y1, x2, y2, mult, strokeColor, baseWidth);
      }
      ctx.restore();

      if (mode !== 'fields' && l.active) {
        drawLineLabel(ctx, l, pA, pB, isHl ? '#ce582a' : col);
        if (l.kind === 'perp') {
          const foot = getPerpFoot(l, store.state.lines);
          if (foot) drawRightAngleMarker(ctx, foot.x, foot.y, foot.ref, l);
        } else if (l.kind === 'parallel' && (isSelected || isHover)) {
          const ref = store.state.lines.find((r) => r.id === l.refLineId);
          drawParallelArrows(ctx, l, col);
          if (ref && isLineActive(ref)) drawParallelArrows(ctx, ref, colorForLine(ref.id));
        }
      }
    }

    // Preview Free Addition line on hover
    if (store.state.previewAdditionLine && mode === 'arrangements') {
      const pl = store.state.previewAdditionLine.line;
      const [pA, pB] = clipWorldLineSegment(pl.a, pl.b, pl.c.toFloat(), wx0, wy0, wx1, wy1);
      const [x1, y1] = worldToPx(pA[0], pA[1]);
      const [x2, y2] = worldToPx(pB[0], pB[1]);
      ctx.save(); ctx.strokeStyle = '#0f766e'; ctx.lineWidth = 2.6; ctx.setLineDash([8, 4]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.restore();
    }

    // Pending Parallel / Perp / Two-Point Line ghost preview
    if (pendingStep && cursorWorld && mode !== 'fields') {
      const sp = snapPoint(cursorWorld[0], cursorWorld[1], analysis, null, {});
      if (pendingStep.tool === 'add-line' && pendingStep.pointSnap) {
        const nl = lineThroughPoints([pendingStep.pointSnap.fx, pendingStep.pointSnap.fy], [sp.fx, sp.fy]);
        if (nl) {
          const [pA, pB] = clipWorldLineSegment(nl.a, nl.b, nl.c.toFloat(), wx0, wy0, wx1, wy1);
          const [x1, y1] = worldToPx(pA[0], pA[1]);
          const [x2, y2] = worldToPx(pB[0], pB[1]);
          ctx.save(); ctx.strokeStyle = '#006d66'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          ctx.restore();
        }
      } else if ((pendingStep.tool === 'parallel' || pendingStep.tool === 'perp') && pendingStep.lineId) {
        const ref = store.state.lines.find((l) => l.id === pendingStep.lineId);
        if (ref && isLineActive(ref)) {
          const a = pendingStep.tool === 'parallel' ? ref.a : -ref.b;
          const b = pendingStep.tool === 'parallel' ? ref.b : ref.a;
          const c = new Frac(BigInt(a), 1n).mul(sp.fx).add(new Frac(BigInt(b), 1n).mul(sp.fy));
          const gl = makeLine(a, b, c);
          if (gl) {
            const [pA, pB] = clipWorldLineSegment(gl.a, gl.b, gl.c.toFloat(), wx0, wy0, wx1, wy1);
            const [x1, y1] = worldToPx(pA[0], pA[1]);
            const [x2, y2] = worldToPx(pB[0], pB[1]);
            ctx.save(); ctx.strokeStyle = '#006d66'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
            ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
            ctx.restore();
            if (pendingStep.tool === 'perp') {
              const foot = getPerpFoot({ ...gl, kind: 'perp', refLineId: ref.id }, store.state.lines);
              if (foot) drawRightAngleMarker(ctx, foot.x, foot.y, ref, gl);
            }
          }
        }
      }
    }

    // Finite crossing points with multiplicity badges (Arrangements & Chambers)
    if (mode !== 'fields') {
      const selectedLineId = store.state.selectedLineId;
      for (const pt of analysis.points) {
        const [px, py] = worldToPx(pt.xf, pt.yf);
        if (px < -18 || px > width + 18 || py < -18 || py > height + 18) continue;
        const k = pt.multiplicity;
        const onSelected = selectedLineId !== null && pt.lineIds.includes(selectedLineId);
        // Concentric outer dashed ring when Σm > k (weighted crossing)
        if (pt.hasHighWeight) {
          ctx.save();
          ctx.strokeStyle = '#6f377f';
          ctx.lineWidth = 1.6;
          ctx.setLineDash([3, 2.5]);
          ctx.beginPath(); ctx.arc(px, py, k >= 3 ? 13.5 : 9.2, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();
        }
        if (onSelected && mode === 'arrangements') {
          ctx.strokeStyle = '#d97706'; ctx.lineWidth = 2.0;
          ctx.beginPath(); ctx.arc(px, py, k >= 3 ? 11.2 : 7.0, 0, Math.PI * 2); ctx.stroke();
        }
        if (mode === 'chambers' && highlightMult !== null && k === highlightMult) {
          ctx.save();
          ctx.strokeStyle = '#006d66'; ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.arc(px, py, k >= 3 ? 13.5 : 9.0, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();
        }
        if (k >= 3) {
          ctx.fillStyle = k >= 4 ? '#b91c1c' : '#ce582a';
          ctx.beginPath(); ctx.arc(px, py, 8.2, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
          ctx.fillStyle = '#fff'; ctx.font = '700 10px ui-monospace, Consolas, monospace';
          ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText(String(k), px, py + 0.5);
        } else {
          ctx.fillStyle = '#172f39';
          ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2); ctx.fill();
        }
      }

      // Ziegler multirestriction tags mᴴ=w along selected line H in Arrangements mode
      if (mode === 'arrangements' && ctxData.adr?.finiteRestrictionPoints?.length) {
        ctx.font = '700 9.5px ui-monospace, Consolas, monospace';
        for (const rp of ctxData.adr.finiteRestrictionPoints) {
          if (!rp.zieglerWeight || rp.zieglerWeight < 2) continue;
          const [rx, ry] = worldToPx(rp.xf, rp.yf);
          if (rx < -18 || rx > width + 18 || ry < -18 || ry > height + 18) continue;
          const tag = `mᴴ=${rp.zieglerWeight}`;
          const tw = ctx.measureText(tag).width + 6;
          const tx = rx + 11;
          const ty = ry + 6;
          ctx.save();
          ctx.fillStyle = 'rgba(255, 251, 235, 0.94)';
          ctx.strokeStyle = '#d97706';
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.roundRect(tx, ty, tw, 13.5, 4); ctx.fill(); ctx.stroke();
          ctx.fillStyle = '#92400e';
          ctx.fillText(tag, tx + 3, ty + 10);
          ctx.restore();
        }
      }
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    }

    // Dynamic Construction Points (GeoGebra style!)
    if (mode !== 'fields') {
      for (const pt of store.state.points) {
        if (!pt.active || pt.defined === false) continue;
        const [px, py] = worldToPx(pt.x.toFloat(), pt.y.toFloat());
        const isSel = pt.id === store.state.selectedPointId;
        const isHov = (hov?.type === 'point' && hov.id === pt.id) || (hoverInfo?.kind === 'point' && hoverInfo.pointId === pt.id);
        const isPending = pendingStep?.pointId === pt.id;
        const isMovable = !pt.locked && (pt.kind === 'free' || pt.kind === 'on-line');
        const onConic = store.state.showZieglerConic && Math.abs(evalZieglerConic(pt.x.toFloat(), pt.y.toFloat())) < 1e-6;
        const col = pt.kind === 'intersection' ? '#475569' : pt.locked ? '#334155' : onConic ? '#006d66' : '#1d4ed8';

        ctx.save();
        if (isHov || isSel || isPending) {
          ctx.fillStyle = onConic ? 'rgba(0, 109, 102, 0.22)' : 'rgba(29, 78, 216, 0.20)';
          ctx.beginPath(); ctx.arc(px, py, 13, 0, Math.PI * 2); ctx.fill();
        }
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(px, py, isMovable ? 6.4 : 4.6, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.7; ctx.stroke();

        if (store.state.viewPrefs.showLabels && pt.label) {
          ctx.font = '700 11.5px "Segoe UI", sans-serif';
          const tw = ctx.measureText(pt.label).width;
          const lx = px + 8, ly = py - 18;
          ctx.fillStyle = 'rgba(255,255,255,0.9)';
          ctx.beginPath(); ctx.roundRect(lx - 2, ly, tw + 5, 15, 3); ctx.fill();
          ctx.fillStyle = col;
          ctx.fillText(pt.label, lx, ly + 11.5);
        }
        ctx.restore();
      }
    }

    // Active Hasse rank-2 flat highlight
    if (activeFlat && activeFlat.rank === 2 && activeFlat.rrefRows.length === 2) {
      const r0 = activeFlat.rrefRows[0].map((v) => v.toFloat());
      const r1 = activeFlat.rrefRows[1].map((v) => v.toFloat());
      const fx = r0[1] * r1[2] - r0[2] * r1[1];
      const fy = r0[2] * r1[0] - r0[0] * r1[2];
      const fz = r0[0] * r1[1] - r0[1] * r1[0];
      if (Math.abs(fz) > 1e-8) {
        const [hx, hy] = worldToPx(fx / fz, fy / fz);
        ctx.strokeStyle = '#ce582a'; ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.arc(hx, hy, 14, 0, Math.PI * 2); ctx.stroke();
      }
    }

    // Rotation handles on selected FREE ('eq') line
    if (mode !== 'fields' && store.currentTool() === 'select' && store.state.selectedLineId !== null) {
      const selLine = store.state.lines.find((l) => l.id === store.state.selectedLineId);
      const handles = getLineHandles(selLine, analysis);
      if (handles) {
        const [pvx, pvy] = worldToPx(handles.pivot[0], handles.pivot[1]);
        ctx.fillStyle = '#fff'; ctx.strokeStyle = '#d97706'; ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(pvx, pvy, 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        for (const [hIdx, hPt] of [handles.h1, handles.h2].entries()) {
          const [hx, hy] = worldToPx(hPt[0], hPt[1]);
          const isHovRot = hoverInfo?.kind === 'rot-handle' && hoverInfo.idx === hIdx;
          if (isHovRot) {
            ctx.fillStyle = 'rgba(0, 109, 102, 0.22)';
            ctx.beginPath(); ctx.arc(hx, hy, 13, 0, Math.PI * 2); ctx.fill();
          }
          ctx.fillStyle = '#fff'; ctx.strokeStyle = '#006d66'; ctx.lineWidth = isHovRot ? 2.8 : 2.2;
          ctx.beginPath(); ctx.arc(hx, hy, isHovRot ? 7.2 : 6.4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }
      }
    }

    // Dragged two-point line preview
    if (mode !== 'fields' && drag?.kind === 'add-line') {
      const [p1x, p1y] = worldToPx(drag.p1.x, drag.p1.y);
      const [p2x, p2y] = worldToPx(drag.p2.x, drag.p2.y);
      ctx.save(); ctx.strokeStyle = '#006d66'; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(p1x, p1y); ctx.lineTo(p2x, p2y); ctx.stroke();
      ctx.fillStyle = '#1d4ed8';
      ctx.beginPath(); ctx.arc(p1x, p1y, 5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(p2x, p2y, 5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }

    // Snap guide ring
    if (snapGuide) {
      const [sx, sy] = worldToPx(snapGuide.x, snapGuide.y);
      ctx.save(); ctx.strokeStyle = '#d97706'; ctx.lineWidth = 1.8; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(sx, sy, 15, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }

    if (drag?.kind === 'add-vel') {
      const [x1, y1] = worldToPx(drag.x, drag.y);
      const [x2, y2] = worldToPx(drag.x + drag.u * 0.42, drag.y + drag.v * 0.42);
      ctx.strokeStyle = '#006d66'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.fillStyle = '#006d66'; ctx.beginPath(); ctx.arc(x1, y1, 5, 0, Math.PI * 2); ctx.fill();
    }

    // Top-left live HUD pill during gestures / pending tool steps
    const hud = lastHudText || (
      mode !== 'fields' && store.state.coned
        ? 'z = 1 slice · H∞ included'
        : (mode !== 'fields' ? 'Affine slice (H∞ excluded)' : '')
    );
    if (hud) {
      ctx.save();
      ctx.font = '600 11px ui-monospace, Consolas, monospace';
      const tw = ctx.measureText(hud).width;
      ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.strokeStyle = '#d8e0de';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(10, 10, tw + 16, 23, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = lastHudText ? '#a9441d' : '#50656e';
      ctx.fillText(hud, 18, 25.5);
      ctx.restore();
    }

    if (mode === 'fields' && store.state.fieldDim === '2d') {
      drawBaseline2D(ctxData);
      drawAreaChart(ctxData);
    }
  }

  function pointerCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  }

  function hitTestFields(px, py) {
    const sel = store.state.selectedPin;
    const candidates = [];
    const add = (kind, part, pin, dist, priority) => {
      const selBonus = sel && ((sel.kind === 'vortex') === kind.startsWith('vortex')) && sel.id === pin.id ? -2 : 0;
      candidates.push({ kind, part, pin, score: dist + selBonus, priority });
    };

    for (const pin of store.state.vortexPins) {
      const [hx, hy, r] = vortexHandlePos(pin);
      const [cx, cy] = worldToPx(pin.x, pin.y);
      const dKnob = Math.hypot(px - hx, py - hy);
      if (dKnob <= 17) add('vortex-spin', 'spin', pin, dKnob, 0);
      const dBody = Math.hypot(px - cx, py - cy);
      if (dBody <= 16) add('vortex-body', 'body', pin, dBody, 1);
      const dRing = Math.abs(dBody - r);
      if (dRing <= 7.5) add('vortex-spin', 'spin', pin, dRing + 6, 3);
    }

    for (const pin of store.state.velPins) {
      const [cx, cy] = worldToPx(pin.x, pin.y);
      const [tx, ty] = pinVectorEnd(pin);
      const vecLen = Math.hypot(tx - cx, ty - cy);
      const dTip = Math.hypot(px - tx, py - ty);
      const dBody = Math.hypot(px - cx, py - cy);
      if (vecLen < 12 && dBody > 9 && dBody <= 19) {
        add('vel-tip', 'tip', pin, dBody, 0);
      } else if (dTip <= 17) {
        add('vel-tip', 'tip', pin, dTip, 0);
      }
      if (dBody <= 17) add('vel-body', 'body', pin, dBody, 1);
      const dShaft = distToSegmentPx(px, py, cx, cy, tx, ty);
      if (dShaft <= 9) add('vel-body', 'body', pin, dShaft + 5, 2);
    }

    if (!candidates.length) return null;
    candidates.sort((a, b) => (a.score - b.score) || (a.priority - b.priority));
    const best = candidates[0];
    return { kind: best.kind, part: best.part, pin: best.pin };
  }

  function findBoundedChamberAt(wx, wy, analysis) {
    for (let i = 0; i < analysis.chambers.length; i++) {
      const ch = analysis.chambers[i];
      if (ch.bounded && pointInPoly(ch.poly, wx, wy, 1e-6)) return i;
    }
    return -1;
  }

  function handlePointerDown(e) {
    if (e.button === 2) return; // right-click handled by contextmenu
    if (
      typeof document !== 'undefined' &&
      document.activeElement &&
      document.activeElement !== document.body &&
      document.activeElement !== canvas &&
      typeof document.activeElement.blur === 'function'
    ) {
      document.activeElement.blur();
    }
    const ctxData = getContext();
    const analysis = ctxData?.analysis;
    if (!analysis) return;
    const [px, py] = pointerCoords(e);
    const [wx, wy] = pxToWorld(px, py);
    const mode = store.state.mode;
    const tool = store.currentTool();

    canvas.setPointerCapture(e.pointerId);

    if (e.button === 1) {
      drag = { kind: 'pan', startPx: px, startPy: py, panX0: store.state.viewport.panX, panY0: store.state.viewport.panY };
      return;
    }

    if (e.pointerType === 'touch') {
      touchMap.set(e.pointerId, [px, py]);
      if (touchMap.size === 2) {
        if (drag) {
          const prev = drag;
          drag = null;
          snapGuide = null;
          lastHudText = '';
          const gestureKinds = new Set([
            'paint-cells', 'move-point', 'move-line', 'rotate-line',
            'vel-body', 'vel-tip', 'vortex-body', 'vortex-spin',
          ]);
          if (gestureKinds.has(prev.kind)) {
            store.endGesture();
            onCommitChange();
          }
        }
        const pts = [...touchMap.values()];
        const mx = 0.5 * (pts[0][0] + pts[1][0]);
        const my = 0.5 * (pts[0][1] + pts[1][1]);
        const dist = Math.max(12, Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]));
        const [wx0, wy0] = pxToWorld(mx, my);
        pinchState = { dist0: dist, zoom0: store.state.viewport.zoom, wx0, wy0 };
        return;
      }
    }

    if (mode === 'fields') {
      if (e.altKey || tool === 'toggle-cells') {
        const chIdx = findBoundedChamberAt(wx, wy, analysis);
        if (chIdx >= 0) {
          const isAlready = (ctxData.selectedChamberIndices || []).includes(chIdx);
          const shouldSelect = !isAlready;
          store.beginGesture();
          if (onSetChamberSelected) onSetChamberSelected(chIdx, shouldSelect, { deferCommit: true });
          else onToggleChamber(chIdx);
          drag = { kind: 'paint-cells', shouldSelect, seen: new Set([chIdx]) };
        } else {
          drag = { kind: 'pan', startPx: px, startPy: py, panX0: store.state.viewport.panX, panY0: store.state.viewport.panY, movedPx: 0 };
        }
        return;
      }
      // Allow grabbing existing anchors, shafts, tips, and vortex rings in ANY pin tool
      // (hold Shift with Velocity/Vortex tool to force placing a new pin nearby).
      const hit = !(e.shiftKey && (tool === 'add-vel' || tool === 'add-vortex')) ? hitTestFields(px, py) : null;
      if (hit) {
        store.beginGesture();
        if (hit.kind === 'vortex-spin') {
          store.state.selectedPin = { kind: 'vortex', id: hit.pin.id };
          drag = { kind: 'vortex-spin', pinId: hit.pin.id };
        } else if (hit.kind === 'vortex-body') {
          store.state.selectedPin = { kind: 'vortex', id: hit.pin.id };
          drag = { kind: 'vortex-body', pinId: hit.pin.id, offX: hit.pin.x - wx, offY: hit.pin.y - wy };
        } else if (hit.kind === 'vel-tip') {
          store.state.selectedPin = { kind: 'vel', id: hit.pin.id };
          drag = { kind: 'vel-tip', pinId: hit.pin.id };
        } else if (hit.kind === 'vel-body') {
          store.state.selectedPin = { kind: 'vel', id: hit.pin.id };
          drag = { kind: 'vel-body', pinId: hit.pin.id, offX: hit.pin.x - wx, offY: hit.pin.y - wy };
        }
        onLiveChange();
        return;
      }
      if (tool === 'add-vel') {
        const [sx, sy] = clampPointToComplex(ctxData.complex, wx, wy);
        drag = { kind: 'add-vel', x: sx, y: sy, u: 0.6, v: 0 };
        return;
      }
      if (tool === 'add-vortex') {
        if (!ctxData.complex?.cells.length) return;
        const [sx, sy] = clampPointToComplex(ctxData.complex, wx, wy);
        store.commit((s) => {
          const id = s.nextPinId++;
          s.vortexPins.push({ id, x: sx, y: sy, omega: e.shiftKey ? -4.0 : 4.0 });
          s.selectedPin = { kind: 'vortex', id };
        });
        onCommitChange();
        return;
      }
      drag = { kind: 'pan', startPx: px, startPy: py, panX0: store.state.viewport.panX, panY0: store.state.viewport.panY, movedPx: 0 };
      return;
    }

    // --- Arrangements & Chambers GeoGebra Tools ---

    // 0. Clickable on-canvas ×m pill (any tool in Arrangements/Chambers)
    const pillHit = multBadgeRects.find((r) => px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h);
    if (pillHit) {
      store.commit((s) => {
        const ln = s.lines.find((x) => x.id === pillHit.lineId);
        if (!ln) return;
        const cur = getLineMultiplicity(ln);
        ln.multiplicity = e.shiftKey ? Math.max(1, cur - 1) : (cur >= 9 ? 1 : cur + 1);
        s.selectedLineId = ln.id;
      });
      onCommitChange();
      return;
    }

    if (tool === 'point') {
      const crossing = findCrossingAt(px, py, analysis, 13);
      if (crossing && crossing.lineIds.length >= 2) {
        store.commit((s) => {
          const pt = makePoint(crossing.x, crossing.y, {
            id: s.nextPointId++,
            label: nextPointLabel(s.points),
            kind: 'intersection',
            line1Id: crossing.lineIds[0],
            line2Id: crossing.lineIds[1],
          });
          s.points.push(pt);
          s.selectedPointId = pt.id;
        });
        onCommitChange();
        return;
      }
      const lineHit = findActiveLineAt(px, py, 10);
      if (lineHit) {
        const res = snapPointOnLine(wx, wy, lineHit, analysis, {
          showZieglerConic: store.state.showZieglerConic,
          disableSnap: e.shiftKey,
          scalePx: pxPerUnit(),
        });
        store.commit((s) => {
          const pt = makePoint(res.x, res.y, {
            id: s.nextPointId++,
            label: nextPointLabel(s.points),
            kind: 'on-line',
            hostLineId: lineHit.id,
          });
          s.points.push(pt);
          s.selectedPointId = pt.id;
        });
        onCommitChange();
        return;
      }
      const sp = snapPoint(wx, wy, analysis, null, { disableSnap: e.shiftKey });
      store.commit((s) => {
        const pt = makePoint(sp.fx, sp.fy, {
          id: s.nextPointId++,
          label: nextPointLabel(s.points),
          kind: 'free',
        });
        s.points.push(pt);
        s.selectedPointId = pt.id;
      });
      onCommitChange();
      return;
    }

    if (tool === 'parallel' || tool === 'perp') {
      const ptHit = findConstructionPointAt(px, py, 13);
      const lnHit = findActiveLineAt(px, py, 11);

      if (!pendingStep || pendingStep.tool !== tool) {
        if (lnHit && !ptHit) {
          pendingStep = { tool, lineId: lnHit.id };
          lastHudText = `${tool === 'parallel' ? 'Parallel' : 'Perp'} to ${lnHit.label}: click a point`;
          draw();
          return;
        }
        const sp = ptHit
          ? { x: ptHit.x.toFloat(), y: ptHit.y.toFloat(), fx: ptHit.x, fy: ptHit.y, kind: 'point', ptObj: ptHit }
          : snapPoint(wx, wy, analysis, null, { snapLines: false, disableSnap: e.shiftKey });
        pendingStep = { tool, pointSnap: sp, pointId: ptHit?.id ?? null };
        lastHudText = `${tool === 'parallel' ? 'Parallel' : 'Perp'} through ${ptHit ? ptHit.label : formatPointCoords({ x: sp.fx, y: sp.fy })}: click a line`;
        draw();
        return;
      }

      // Second click finishes Parallel / Perp construction
      let refLineId = pendingStep.lineId ?? null;
      let pSnap = pendingStep.pointSnap ?? null;
      if (!refLineId && lnHit) refLineId = lnHit.id;
      if (!pSnap) {
        pSnap = ptHit
          ? { x: ptHit.x.toFloat(), y: ptHit.y.toFloat(), fx: ptHit.x, fy: ptHit.y, kind: 'point', ptObj: ptHit }
          : snapPoint(wx, wy, analysis, refLineId, { snapLines: true, disableSnap: e.shiftKey });
      }
      if (refLineId && pSnap) {
        store.commit((s) => {
          const p = ensurePointFromSnap(s, pSnap, analysis);
          const id = s.nextLineId++;
          s.lines.push({
            id,
            label: nextLineLabel(s.lines),
            kind: tool,
            pointId: p.id,
            refLineId,
            a: 1, b: 0, c: Frac.ZERO,
            active: true,
            defined: true,
          });
          s.selectedLineId = id;
        });
        pendingStep = null;
        lastHudText = '';
        onCommitChange();
      }
      return;
    }

    if (tool === 'add-line') {
      const sp = snapPoint(wx, wy, analysis, null, { snapLines: true, disableSnap: e.shiftKey });
      if (pendingStep?.tool === 'add-line' && pendingStep.pointSnap) {
        const p1 = pendingStep.pointSnap;
        if (!p1.fx.eq(sp.fx) || !p1.fy.eq(sp.fy)) {
          store.commit((s) => {
            const pt1 = ensurePointFromSnap(s, p1, analysis);
            const pt2 = ensurePointFromSnap(s, sp, analysis);
            if (pt1.id !== pt2.id) {
              const id = s.nextLineId++;
              s.lines.push({
                id,
                label: nextLineLabel(s.lines),
                kind: 'two-point',
                p1Id: pt1.id,
                p2Id: pt2.id,
                a: 1, b: 0, c: Frac.ZERO,
                active: true,
                defined: true,
              });
              s.selectedLineId = id;
            }
          });
          pendingStep = null;
          lastHudText = '';
          onCommitChange();
          return;
        }
      }
      drag = { kind: 'add-line', p1: sp, p2: sp };
      return;
    }

    // --- Select / Move tool ---
    // 1. Dynamic construction points (highest priority)
    const ptHit = findConstructionPointAt(px, py, 16);
    if (ptHit) {
      store.state.selectedPointId = ptHit.id;
      store.state.selectedLineId = null;
      if (!ptHit.locked && (ptHit.kind === 'free' || ptHit.kind === 'on-line')) {
        store.beginGesture();
        drag = { kind: 'move-point', pointId: ptHit.id };
      }
      onSelectPoint(ptHit.id);
      return;
    }

    // 2. Rotation handles on selected free 'eq' line
    const selLine = store.state.lines.find((l) => l.id === store.state.selectedLineId);
    if (selLine) {
      const handles = getLineHandles(selLine, analysis);
      if (handles) {
        for (const hPt of [handles.h1, handles.h2]) {
          const [hx, hy] = worldToPx(hPt[0], hPt[1]);
          if (Math.hypot(px - hx, py - hy) <= 16) {
            store.beginGesture();
            drag = { kind: 'rotate-line', lineId: selLine.id, pivot: handles.pivot, pivotFrac: handles.pivotFrac };
            return;
          }
        }
      }
    }

    // 3. Active lines (translate eq / two-point / parallel / perp)
    const lineHit = findActiveLineAt(px, py, 12);
    if (lineHit) {
      store.beginGesture();
      store.state.selectedLineId = lineHit.id;
      store.state.selectedPointId = null;
      const startPt = snapPoint(wx, wy, analysis, lineHit.id, { disableSnap: true });
      drag = {
        kind: 'move-line',
        lineId: lineHit.id,
        a: lineHit.a,
        b: lineHit.b,
        lineKind: lineHit.kind || 'eq',
        startWx: wx,
        startWy: wy,
        origPts: (lineHit.kind === 'two-point'
          ? [lineHit.p1Id, lineHit.p2Id]
          : (lineHit.kind === 'parallel' || lineHit.kind === 'perp')
            ? [lineHit.pointId]
            : []).map((pid) => {
              const p = store.state.points.find((x) => x.id === pid);
              return p ? { id: p.id, x: new Frac(p.x.num, p.x.den), y: new Frac(p.y.num, p.y.den), locked: p.locked, kind: p.kind } : null;
            }).filter(Boolean),
        startSnap: startPt,
      };
      onSelectLine(lineHit.id);
      return;
    }

    // 4. Empty background -> pan
    drag = { kind: 'pan', startPx: px, startPy: py, panX0: store.state.viewport.panX, panY0: store.state.viewport.panY };
  }

  function handlePointerMove(e) {
    const ctxData = getContext();
    const analysis = ctxData?.analysis;
    if (!analysis) return;
    const [px, py] = pointerCoords(e);
    const [wx, wy] = pxToWorld(px, py);
    cursorWorld = [wx, wy];

    // Live bottom-left coordinate / field probe readout
    if (onProbeChange) {
      if (store.state.mode === 'fields' && ctxData.fieldFit) {
        const vel = ctxData.fieldFit.evalVelocity(wx, wy);
        if (vel) {
          const om = ctxData.fieldFit.evalVorticity(wx, wy) ?? 0;
          onProbeChange(`(${wx.toFixed(2)}, ${wy.toFixed(2)}) · ξ=(${vel[0].toFixed(2)}, ${vel[1].toFixed(2)}) · ω=${om.toFixed(2)}`);
        } else {
          onProbeChange(`(${wx.toFixed(2)}, ${wy.toFixed(2)})`);
        }
      } else {
        onProbeChange(`(${wx.toFixed(2)}, ${wy.toFixed(2)})`);
      }
    }

    if (e.pointerType === 'touch' && touchMap.has(e.pointerId)) {
      touchMap.set(e.pointerId, [px, py]);
      if (pinchState && touchMap.size === 2) {
        const pts = [...touchMap.values()];
        const mx = 0.5 * (pts[0][0] + pts[1][0]);
        const my = 0.5 * (pts[0][1] + pts[1][1]);
        const dist = Math.max(12, Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]));
        const vp = store.state.viewport;
        vp.zoom = Math.max(0.22, Math.min(8.0, pinchState.zoom0 * (dist / pinchState.dist0)));
        const sc = pxPerUnit();
        vp.panX = pinchState.wx0 - (mx - width / 2) / sc;
        vp.panY = pinchState.wy0 - (height / 2 - my) / sc;
        draw();
        return;
      }
    }

    if (!drag) {
      updateHoverTooltip(e.clientX, e.clientY, px, py, wx, wy, ctxData);
      if (pendingStep) draw();
      return;
    }

    hideCanvasTooltip();

    if (drag.kind === 'pan') {
      const sc = pxPerUnit();
      drag.movedPx = Math.max(drag.movedPx || 0, Math.hypot(px - drag.startPx, py - drag.startPy));
      store.state.viewport.panX = drag.panX0 - (px - drag.startPx) / sc;
      store.state.viewport.panY = drag.panY0 + (py - drag.startPy) / sc;
      draw();
      return;
    }

    if (drag.kind === 'paint-cells') {
      const chIdx = findBoundedChamberAt(wx, wy, analysis);
      if (chIdx >= 0 && !drag.seen.has(chIdx)) {
        drag.seen.add(chIdx);
        if (onSetChamberSelected) onSetChamberSelected(chIdx, drag.shouldSelect, { deferCommit: true });
        else onToggleChamber(chIdx);
      }
      return;
    }

    if (drag.kind === 'add-vel') {
      drag.u = Math.max(-3, Math.min(3, (wx - drag.x) / 0.42));
      drag.v = Math.max(-3, Math.min(3, (wy - drag.y) / 0.42));
      lastHudText = `v = (${drag.u.toFixed(2)}, ${drag.v.toFixed(2)})`;
      draw();
      return;
    }

    if (drag.kind === 'vel-body') {
      const pin = store.state.velPins.find((p) => p.id === drag.pinId);
      if (pin) {
        const [cx, cy] = clampPointToComplex(ctxData.complex, wx + (drag.offX || 0), wy + (drag.offY || 0));
        pin.x = cx; pin.y = cy;
        lastHudText = `vel @ (${cx.toFixed(2)}, ${cy.toFixed(2)})`;
        onLiveChange();
      }
      return;
    }

    if (drag.kind === 'vel-tip') {
      const pin = store.state.velPins.find((p) => p.id === drag.pinId);
      if (pin) {
        pin.u = Math.max(-4, Math.min(4, (wx - pin.x) / 0.42));
        pin.v = Math.max(-4, Math.min(4, (wy - pin.y) / 0.42));
        lastHudText = `v = (${pin.u.toFixed(2)}, ${pin.v.toFixed(2)})`;
        onLiveChange();
      }
      return;
    }

    if (drag.kind === 'vortex-body') {
      const pin = store.state.vortexPins.find((p) => p.id === drag.pinId);
      if (pin) {
        const [cx, cy] = clampPointToComplex(ctxData.complex, wx + (drag.offX || 0), wy + (drag.offY || 0));
        pin.x = cx; pin.y = cy;
        lastHudText = `vortex @ (${cx.toFixed(2)}, ${cy.toFixed(2)})`;
        onLiveChange();
      }
      return;
    }

    if (drag.kind === 'vortex-spin') {
      const pin = store.state.vortexPins.find((p) => p.id === drag.pinId);
      if (pin) {
        const [cx, cy] = worldToPx(pin.x, pin.y);
        let ang = Math.atan2(py - cy, px - cx) + Math.PI / 2;
        while (ang > Math.PI) ang -= 2 * Math.PI;
        while (ang < -Math.PI) ang += 2 * Math.PI;
        pin.omega = Math.max(-15, Math.min(15, Math.round((ang / (Math.PI * 0.85)) * 15 * 4) / 4));
        lastHudText = `ω = ${pin.omega.toFixed(2)}`;
        onLiveChange();
      }
      return;
    }

    if (drag.kind === 'move-point') {
      const pt = store.state.points.find((p) => p.id === drag.pointId);
      if (!pt) return;
      snapGuide = null;

      if (pt.kind === 'on-line') {
        const host = store.state.lines.find((l) => l.id === pt.hostLineId);
        if (!host) return;
        const res = snapPointOnLine(wx, wy, host, analysis, {
          showZieglerConic: store.state.showZieglerConic,
          disableSnap: e.shiftKey,
          scalePx: pxPerUnit(),
        });
        if (!res) return;
        if (!pt.x.eq(res.x) || !pt.y.eq(res.y)) {
          pt.x = res.x; pt.y = res.y;
          resolveConstruction(store.state.points, store.state.lines);
          if (res.snapKind === 'crossing' || res.snapKind === 'conic') snapGuide = { x: res.xf, y: res.yf };
          const onConic = store.state.showZieglerConic && Math.abs(evalZieglerConic(res.xf, res.yf)) < 1e-6;
          lastHudText = `${pt.label} = ${formatPointCoords(pt)}${onConic ? ' · on conic!' : res.snapLabel ? ` · ${res.snapLabel}` : ''}`;
          onLiveChange({ deferAlgebra: true });
        } else {
          draw();
        }
        return;
      }

      // Free point drag
      const sp = snapPoint(wx, wy, analysis, null, { snapLines: true, disableSnap: e.shiftKey });
      if (!pt.x.eq(sp.fx) || !pt.y.eq(sp.fy)) {
        pt.x = sp.fx; pt.y = sp.fy;
        resolveConstruction(store.state.points, store.state.lines);
        if (sp.kind === 'crossing' || sp.kind === 'point') snapGuide = { x: sp.x, y: sp.y };
        lastHudText = `${pt.label} = ${formatPointCoords(pt)}`;
        onLiveChange({ deferAlgebra: true });
      }
      return;
    }

    if (drag.kind === 'add-line') {
      const sp = snapPoint(wx, wy, analysis, null, { snapLines: true, disableSnap: e.shiftKey });
      drag.p2 = sp;
      snapGuide = sp.kind === 'crossing' || sp.kind === 'point' ? { x: sp.x, y: sp.y } : null;
      const preview = lineThroughPoints([drag.p1.fx, drag.p1.fy], [sp.fx, sp.fy]);
      lastHudText = preview ? `Line: ${formatLineEq(preview)}` : 'Drag to second point';
      draw();
      return;
    }

    if (drag.kind === 'move-line') {
      const line = store.state.lines.find((l) => l.id === drag.lineId);
      if (!line) return;
      snapGuide = null;

      if (drag.lineKind === 'two-point' || drag.lineKind === 'parallel' || drag.lineKind === 'perp') {
        const dx = wx - drag.startWx;
        const dy = wy - drag.startWy;
        const step = store.state.snapGrid && !e.shiftKey ? 2 : 20;
        const dxF = new Frac(BigInt(Math.round(dx * step)), BigInt(step));
        const dyF = new Frac(BigInt(Math.round(dy * step)), BigInt(step));
        let moved = false;
        for (const orig of drag.origPts) {
          if (orig.locked || orig.kind !== 'free') continue;
          const p = store.state.points.find((x) => x.id === orig.id);
          if (!p) continue;
          const nx = orig.x.add(dxF), ny = orig.y.add(dyF);
          if (!p.x.eq(nx) || !p.y.eq(ny)) { p.x = nx; p.y = ny; moved = true; }
        }
        if (moved) {
          resolveConstruction(store.state.points, store.state.lines);
          lastHudText = `${line.label}: ${formatLineEq(line)}`;
          onLiveChange({ deferAlgebra: true });
        }
        return;
      }

      const rawC = drag.a * wx + drag.b * wy;
      let chosenC = null;
      if (!e.shiftKey) {
        const sc = pxPerUnit();
        const normAB = Math.hypot(drag.a, drag.b);
        let bestD = 12;
        for (const pt of analysis.points) {
          if (pt.lineIds.filter((id) => id !== line.id).length < 2) continue;
          const cPt = drag.a * pt.xf + drag.b * pt.yf;
          const pxDist = (Math.abs(cPt - rawC) / normAB) * sc;
          if (pxDist < bestD) {
            bestD = pxDist;
            chosenC = pt.x.mul(new Frac(BigInt(drag.a), 1n)).add(pt.y.mul(new Frac(BigInt(drag.b), 1n)));
            snapGuide = { x: pt.xf, y: pt.yf };
          }
        }
      }
      if (!chosenC) {
        const denom = store.state.snapGrid && !e.shiftKey ? 2 : 20;
        chosenC = new Frac(BigInt(Math.round(rawC * denom)), BigInt(denom));
      }
      if (!line.c.eq(chosenC)) {
        line.c = chosenC;
        resolveConstruction(store.state.points, store.state.lines);
        lastHudText = `${line.label}: ${formatLineEq(line)}${snapGuide ? ' · snapped' : ''}`;
        onLiveChange({ deferAlgebra: true });
      } else {
        draw();
      }
      return;
    }

    if (drag.kind === 'rotate-line') {
      const line = store.state.lines.find((l) => l.id === drag.lineId);
      if (!line) return;
      const pv = drag.pivot;
      const sp = snapPoint(wx, wy, analysis, line.id, { disableSnap: e.shiftKey });
      snapGuide = sp.kind === 'crossing' || sp.kind === 'point' ? { x: sp.x, y: sp.y } : null;

      let nl = null;
      if ((sp.kind === 'crossing' || sp.kind === 'point') && drag.pivotFrac) {
        nl = lineThroughPoints(drag.pivotFrac, [sp.fx, sp.fy], { id: line.id, active: true });
      }
      if (!nl) {
        const dx = wx - pv[0], dy = wy - pv[1];
        if (Math.hypot(dx, dy) < 1e-4) return;
        const [a, b] = nearestPrimitiveNormal(dx, dy, 5);
        const c = drag.pivotFrac
          ? drag.pivotFrac[0].mul(new Frac(BigInt(a), 1n)).add(drag.pivotFrac[1].mul(new Frac(BigInt(b), 1n)))
          : new Frac(BigInt(Math.round((a * pv[0] + b * pv[1]) * 2)), 2n);
        nl = makeLine(a, b, c, { id: line.id, active: true });
      }
      if (nl && (nl.a !== line.a || nl.b !== line.b || !nl.c.eq(line.c))) {
        line.a = nl.a; line.b = nl.b; line.c = nl.c;
        resolveConstruction(store.state.points, store.state.lines);
        lastHudText = `${line.label}: ${formatLineEq(line)}${snapGuide ? ' · snapped' : ''}`;
        onLiveChange({ deferAlgebra: true });
      }
    }
  }

  function handlePointerUp(e) {
    if (e && e.pointerType === 'touch') {
      touchMap.delete(e.pointerId);
      if (touchMap.size < 2) pinchState = null;
    }
    if (!drag) return;
    const finished = drag;
    drag = null;
    snapGuide = null;

    if (finished.kind === 'paint-cells') {
      store.endGesture();
      onCommitChange();
      return;
    }

    if (finished.kind === 'add-vel') {
      lastHudText = '';
      store.commit((s) => {
        const id = s.nextPinId++;
        s.velPins.push({ id, x: finished.x, y: finished.y, u: finished.u, v: finished.v });
        s.selectedPin = { kind: 'vel', id };
      });
      onCommitChange();
      return;
    }

    if (finished.kind === 'add-line') {
      const ctxData = getContext();
      if (!finished.p1.fx.eq(finished.p2.fx) || !finished.p1.fy.eq(finished.p2.fy)) {
        pendingStep = null;
        lastHudText = '';
        store.commit((s) => {
          const pt1 = ensurePointFromSnap(s, finished.p1, ctxData.analysis);
          const pt2 = ensurePointFromSnap(s, finished.p2, ctxData.analysis);
          if (pt1.id !== pt2.id) {
            const id = s.nextLineId++;
            s.lines.push({
              id, label: nextLineLabel(s.lines),
              kind: 'two-point', p1Id: pt1.id, p2Id: pt2.id,
              a: 1, b: 0, c: Frac.ZERO, active: true, defined: true,
            });
            s.selectedLineId = id;
          }
        });
        onCommitChange();
      } else {
        // Stationary click = first step of two-click Line(A, B)
        pendingStep = { tool: 'add-line', pointSnap: finished.p1, pointId: finished.p1.ptObj?.id ?? null };
        lastHudText = 'Line: click second point (Esc to cancel)';
        draw();
      }
      return;
    }

    if (finished.kind === 'pan' && (finished.movedPx || 0) < 4 && store.state.mode === 'fields' && store.state.selectedPin !== null) {
      store.state.selectedPin = null;
      onLiveChange();
      return;
    }

    if (finished.kind === 'move-point' || finished.kind === 'move-line' || finished.kind === 'rotate-line' ||
        finished.kind === 'vel-body' || finished.kind === 'vel-tip' ||
        finished.kind === 'vortex-body' || finished.kind === 'vortex-spin') {
      lastHudText = '';
      store.endGesture();
      onCommitChange();
      return;
    }

    draw();
  }

  function updateHoverTooltip(clientX, clientY, px, py, wx, wy, ctxData) {
    const { analysis } = ctxData;
    const mode = store.state.mode;
    const prev = hoverInfo;
    const prevObjKey = store.state.hoveredObject ? `${store.state.hoveredObject.type}:${store.state.hoveredObject.id}` : '';
    hoverInfo = null;
    store.state.hoveredObject = null;

    if (mode === 'fields') {
      const hit = hitTestFields(px, py);
      if (hit) {
        const pinKind = hit.kind.startsWith('vortex') ? 'vortex' : 'vel';
        hoverInfo = { kind: 'pin', pinKind, pinId: hit.pin.id, part: hit.part };
        const p = hit.pin;
        const isOut = ctxData.complex && findCellsContaining(ctxData.complex, p.x, p.y, 1e-5).length === 0;
        const outTag = isOut ? ' (outside Σ — ignored by fit)' : '';
        if (pinKind === 'vel') {
          showCanvasTooltip(
            clientX, clientY,
            `Velocity pin (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) → (${p.u.toFixed(2)}, ${p.v.toFixed(2)})${outTag}. Drag anchor/shaft to move, tip dot to resize, double-click to edit.`,
          );
        } else {
          showCanvasTooltip(
            clientX, clientY,
            `Vortex pin (${p.x.toFixed(2)}, ${p.y.toFixed(2)}) · ω = ∂v/∂x − ∂u/∂y = ${p.omega.toFixed(2)}${outTag}. Drag center to move, ring to spin, double-click to edit.`,
          );
        }
        canvas.style.cursor = hit.part === 'body' ? 'move' : 'grab';
        if (prev?.kind !== 'pin' || prev.pinKind !== pinKind || prev.pinId !== p.id || prev.part !== hit.part) draw();
        return;
      }
      // Hover interior seam to reveal C^0 / C^1 / C^2 jump values
      if (ctxData.complex?.interfaces?.length && ctxData.fieldFit?.interfaceJumps?.length) {
        let bestIdx = -1, bestD = 12;
        ctxData.complex.interfaces.forEach((iface, iIdx) => {
          if (iface.type !== 'edge') return;
          const [x1, y1] = worldToPx(iface.p0[0], iface.p0[1]);
          const [x2, y2] = worldToPx(iface.p1[0], iface.p1[1]);
          const d = distToSegmentPx(px, py, x1, y1, x2, y2);
          if (d < bestD) { bestD = d; bestIdx = iIdx; }
        });
        if (bestIdx >= 0) {
          const iface = ctxData.complex.interfaces[bestIdx];
          const jRec = ctxData.fieldFit.interfaceJumps.find((x) => x.c1 === iface.c1 && x.c2 === iface.c2 && Math.hypot(x.p0[0] - iface.p0[0], x.p0[1] - iface.p0[1]) < 1e-5);
          const js = (jRec?.jumps || [0, 0, 0]).map((v) => (v < 1e-10 ? '<1e-10' : v.toExponential(1)));
          hoverInfo = { kind: 'seam', idx: bestIdx };
          showCanvasTooltip(clientX, clientY, `Interior seam · C⁰: ${js[0]} · C¹: ${js[1]} · C²: ${js[2]}`);
          canvas.style.cursor = 'help';
          if (prev?.kind !== 'seam' || prev.idx !== bestIdx) draw();
          return;
        }
      }
      const chIdx = findBoundedChamberAt(wx, wy, analysis);
      if (chIdx >= 0 && store.currentTool() === 'toggle-cells') {
        hoverInfo = { kind: 'chamber', chamberIdx: chIdx };
        showCanvasTooltip(clientX, clientY, `Click to toggle this ${analysis.chambers[chIdx].sides}-gon chamber in/out of Σ.`);
        canvas.style.cursor = 'pointer';
        if (prev?.chamberIdx !== chIdx) draw();
        return;
      }
      hideCanvasTooltip();
      canvas.style.cursor = store.currentTool() === 'add-vel' || store.currentTool() === 'add-vortex' ? 'crosshair' : 'default';
      if (prev) draw();
      return;
    }

    // 1. Clickable ×m pills on lines
    const pillHit = multBadgeRects.find((r) => px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h);
    if (pillHit) {
      showCanvasTooltip(clientX, clientY, `Multiplicity ×${pillHit.mult} · Click: +1 (wraps 9→1) · Shift+Click: −1`);
      canvas.style.cursor = 'pointer';
      return;
    }

    // 2. Dynamic construction points
    const ptHit = findConstructionPointAt(px, py, 13);
    if (ptHit) {
      hoverInfo = { kind: 'point', pointId: ptHit.id };
      store.state.hoveredObject = { type: 'point', id: ptHit.id };
      const role = ptHit.locked ? 'locked' : ptHit.kind === 'on-line' ? 'drag along line' : ptHit.kind === 'intersection' ? 'intersection' : 'drag to move';
      showCanvasTooltip(clientX, clientY, `${ptHit.label} = ${formatPointCoords(ptHit)} · ${role}`);
      canvas.style.cursor = ptHit.locked || ptHit.kind === 'intersection' ? 'pointer' : 'move';
      if (prevObjKey !== `point:${ptHit.id}`) { onHoverChange?.(); draw(); }
      return;
    }

    // 3. Finite crossings
    const cross = findCrossingAt(px, py, analysis, 11);
    if (cross) {
      const k = cross.multiplicity;
      const wNote = cross.hasHighWeight ? ` · Σm = ${cross.totalWeight}` : '';
      showCanvasTooltip(clientX, clientY, `(${formatFracClean(cross.x)}, ${formatFracClean(cross.y)}) · k = ${k} lines${wNote} · μ = +${cross.mu} · saves ${cross.saving}`);
      canvas.style.cursor = 'pointer';
      hoverInfo = { kind: 'crossing', key: cross.key };
      if (prevObjKey) { onHoverChange?.(); draw(); }
      return;
    }

    // 4. Rotation handles
    const selLine = store.state.lines.find((l) => l.id === store.state.selectedLineId);
    if (selLine && store.currentTool() === 'select') {
      const handles = getLineHandles(selLine, analysis);
      if (handles) {
        const hIdx = [handles.h1, handles.h2].findIndex((hp) => {
          const [hx, hy] = worldToPx(hp[0], hp[1]);
          return Math.hypot(px - hx, py - hy) <= 16;
        });
        if (hIdx >= 0) {
          hoverInfo = { kind: 'rot-handle', idx: hIdx };
          showCanvasTooltip(clientX, clientY, 'Drag to rotate (snaps to crossings & integer slopes).');
          canvas.style.cursor = 'alias';
          if (prev?.kind !== 'rot-handle' || prev.idx !== hIdx) draw();
          return;
        }
      }
    }

    // 5. Lines
    const lineHit = findActiveLineAt(px, py, 9);
    if (lineHit) {
      hoverInfo = { kind: 'line', lineId: lineHit.id };
      store.state.hoveredObject = { type: 'line', id: lineHit.id };
      const nPts = analysis.crossingsByLineId.get(lineHit.id)?.length ?? 0;
      const mult = getLineMultiplicity(lineHit);
      const mNote = mult >= 2 ? ` · ×${mult}` : '';
      showCanvasTooltip(clientX, clientY, `${lineHit.label}${mNote}: ${formatLineEq(lineHit)} · ${nPts} crossings · double-click or keys 1–6`);
      canvas.style.cursor = store.currentTool() === 'select' ? 'move' : 'crosshair';
      if (prevObjKey !== `line:${lineHit.id}`) { onHoverChange?.(); draw(); }
      return;
    }

    hideCanvasTooltip();
    canvas.style.cursor = store.currentTool() === 'select' ? 'grab' : 'crosshair';
    if (prev || prevObjKey) { onHoverChange?.(); draw(); }
  }

  function handleDoubleClick(e) {
    const [px, py] = pointerCoords(e);
    if (store.state.mode === 'fields') {
      const hit = hitTestFields(px, py);
      if (hit && onInspectPin) {
        onInspectPin({ kind: hit.kind.startsWith('vortex') ? 'vortex' : 'vel', id: hit.pin.id });
      }
      return;
    }
    if (!onDoubleClickEdit) return;
    const pt = findConstructionPointAt(px, py, 16);
    if (pt && pt.kind === 'free') { onDoubleClickEdit({ type: 'point', id: pt.id, clientX: e.clientX, clientY: e.clientY }); return; }
    const ln = findActiveLineAt(px, py, 11);
    if (ln) onDoubleClickEdit({ type: 'line', id: ln.id, clientX: e.clientX, clientY: e.clientY });
  }

  function handleContextMenu(e) {
    if (!onContextMenu) return;
    e.preventDefault();
    const ctxData = getContext();
    const [px, py] = pointerCoords(e);
    const [wx, wy] = pxToWorld(px, py);
    if (store.state.mode === 'fields') {
      const chIdx = findBoundedChamberAt(wx, wy, ctxData.analysis);
      onContextMenu({ clientX: e.clientX, clientY: e.clientY, mode: 'fields', chamberIdx: chIdx, wx, wy });
      return;
    }
    const pt = findConstructionPointAt(px, py, 13);
    if (pt) { onContextMenu({ clientX: e.clientX, clientY: e.clientY, type: 'point', point: pt, wx, wy }); return; }
    const cross = findCrossingAt(px, py, ctxData.analysis, 12);
    if (cross) { onContextMenu({ clientX: e.clientX, clientY: e.clientY, type: 'crossing', crossing: cross, wx, wy }); return; }
    const ln = findActiveLineAt(px, py, 11);
    if (ln) { onContextMenu({ clientX: e.clientX, clientY: e.clientY, type: 'line', line: ln, wx, wy }); return; }
    onContextMenu({ clientX: e.clientX, clientY: e.clientY, type: 'canvas', wx, wy });
  }

  function handleWheel(e) {
    e.preventDefault();
    const [px, py] = pointerCoords(e);
    const [wxBefore, wyBefore] = pxToWorld(px, py);
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    store.state.viewport.zoom = Math.max(0.22, Math.min(8.0, store.state.viewport.zoom * factor));
    const [wxAfter, wyAfter] = pxToWorld(px, py);
    store.state.viewport.panX += wxBefore - wxAfter;
    store.state.viewport.panY += wyBefore - wyAfter;
    draw();
  }

  canvas.style.touchAction = 'none';
  canvas.addEventListener('pointerdown', handlePointerDown);
  canvas.addEventListener('pointermove', handlePointerMove);
  canvas.addEventListener('pointerup', handlePointerUp);
  canvas.addEventListener('lostpointercapture', handlePointerUp);
  canvas.addEventListener('dblclick', handleDoubleClick);
  canvas.addEventListener('contextmenu', handleContextMenu);
  canvas.addEventListener('pointerleave', () => {
    hideCanvasTooltip();
    cursorWorld = null;
    if (hoverInfo || store.state.hoveredObject) {
      hoverInfo = null;
      store.state.hoveredObject = null;
      onHoverChange?.();
      draw();
    }
  });
  canvas.addEventListener('wheel', handleWheel, { passive: false });

  // Synchronized pan & zoom on the 2D Baseline companion canvas
  if (baseCanvas) {
    let baseDrag = null;
    baseCanvas.style.cursor = 'grab';
    baseCanvas.addEventListener('pointerdown', (e) => {
      if (e.button === 2) return;
      if (e.pointerType === 'touch' && typeof window !== 'undefined' && window.innerWidth <= 900) return;
      baseCanvas.setPointerCapture(e.pointerId);
      const rect = baseCanvas.getBoundingClientRect();
      baseDrag = {
        px0: e.clientX - rect.left,
        py0: e.clientY - rect.top,
        panX0: store.state.viewport.panX,
        panY0: store.state.viewport.panY,
      };
      baseCanvas.style.cursor = 'grabbing';
    });
    baseCanvas.addEventListener('pointermove', (e) => {
      if (!baseDrag) return;
      const rect = baseCanvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const sc = (Math.min(rect.width, rect.height) / 6.2) * store.state.viewport.zoom;
      store.state.viewport.panX = baseDrag.panX0 - (px - baseDrag.px0) / sc;
      store.state.viewport.panY = baseDrag.panY0 + (py - baseDrag.py0) / sc;
      draw();
    });
    const endBase = () => { baseDrag = null; baseCanvas.style.cursor = 'grab'; };
    baseCanvas.addEventListener('pointerup', endBase);
    baseCanvas.addEventListener('lostpointercapture', endBase);
    baseCanvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = baseCanvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const vp = store.state.viewport;
      const scBefore = (Math.min(rect.width, rect.height) / 6.2) * vp.zoom;
      const wxB = vp.panX + (px - rect.width / 2) / scBefore;
      const wyB = vp.panY + (rect.height / 2 - py) / scBefore;
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      vp.zoom = Math.max(0.22, Math.min(8.0, vp.zoom * factor));
      const scAfter = (Math.min(rect.width, rect.height) / 6.2) * vp.zoom;
      vp.panX += wxB - (vp.panX + (px - rect.width / 2) / scAfter);
      vp.panY += wyB - (vp.panY + (rect.height / 2 - py) / scAfter);
      draw();
    }, { passive: false });
  }

  return {
    draw,
    fitView,
    stepParticles,
    resetParticles: (complex) => {
      seedParticles(complex);
      resetParcels(complex);
      const ctxData = getContext();
      if (ctxData) {
        ctxData.escapeStats2D = {
          propEscapes: 0,
          baseEscapes: 0,
          total: particles.length,
          propAreaRatio: parcelProp?.areaRatio ?? 1,
          baseAreaRatio: parcelBase?.areaRatio ?? 1,
          propBreached: Boolean(parcelProp?.breached),
          baseBreached: Boolean(parcelBase?.breached),
        };
      }
    },
    resetParcel: (complex) => resetParcels(complex),
    getFieldTelemetry: () => ({
      propEscapes: particles.filter((p) => p.escaped).length,
      baseEscapes: baseParticles.filter((p) => p.escaped).length,
      total: particles.length,
      propAreaRatio: parcelProp?.areaRatio ?? 1,
      baseAreaRatio: parcelBase?.areaRatio ?? 1,
      propBreached: Boolean(parcelProp?.breached),
      baseBreached: Boolean(parcelBase?.breached),
    }),
    clearPendingStep: () => { pendingStep = null; lastHudText = ''; },
    invalidateHeatmap: () => { cachedFieldKey = ''; cachedBaseFieldKey = ''; },
    getHeatmapScale: () => sharedHeatScale,
    flashSeams: (ms = 1600) => { seamFlashUntil = Date.now() + ms; },
    setHighlightMultiplicity: (k) => { highlightMult = k; draw(); },
    zoomBy: (factor) => {
      store.state.viewport.zoom = Math.max(0.22, Math.min(8.0, store.state.viewport.zoom * factor));
      draw();
    },
    exportPNG: () => {
      const a = document.createElement('a');
      a.download = `arrangement-lab-${store.state.presetId}.png`;
      a.href = canvas.toDataURL('image/png');
      a.click();
    },
  };
}
