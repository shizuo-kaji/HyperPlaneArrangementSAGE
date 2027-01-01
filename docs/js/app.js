// Main application controller unifying Arrangements (GeoGebra Algebra View + Input Bar
// + Dynamic Constructions), Chambers, and Fields around one shared line arrangement stage.

import {
  Frac,
  computeIntersectionLattice3D,
  computeMinimalGenerators3D,
  formatChiPolynomial,
  polyToString,
  saitoDiagnostic3D,
} from './rational.js';
import {
  addParallelTranslate,
  analyzeAdditionDeletion,
  analyzeArrangement2D,
  coneNormals,
  formatFracClean,
  formatLineEq,
  getLineMultiplicity,
  isLineActive,
  reduceLineOffsets,
  removeParallelTranslate,
  searchFreeAdditions2D,
  separateLineOffsets,
} from './planar.js';
import {
  formatLineDefinition,
  formatPointCoords,
  formatPointDefinition,
  makePoint,
  nextLineLabel,
  nextPointLabel,
  parseAlgebraInput,
  parseEquationWithMultiplicity,
  parseLinearEquation,
  resolveConstruction,
  toSuperscript,
} from './construction.js';
import {
  FEATURED_PRESETS_BY_MODE,
  MODE_PRESET_IDS,
  PRESETS,
  PRESET_CATEGORIES,
  buildPresetThumbSVG,
  getPresetById,
  getPresetGuide,
  getPresetGuideAction,
  getPresetGuideMore,
  hasPresetId,
} from './presets.js';
import {
  autoSelectDegreeLoo,
  buildComplexFromPolys,
  buildFieldSpace2D,
  clampPointToComplex,
  findCellsContaining,
  solveFieldFit2D,
} from './field_fit.js';
import {
  POLYHEDRA_3D,
  buildFieldSpace3D,
  buildPolyhedronThumbSVG,
  getPolyhedron3D,
  sampleObservations3D,
  solveFieldFit3D,
} from './field_3d.js';
import { createField3DView } from './field_3d_view.js';
import { DEFAULT_SEED_3D, createStore } from './store.js';
import { createConingView, LINE_PALETTE } from './coning_view.js';
import { createCanvasStage } from './canvas_stage.js';
import { initTooltips, makeRng, normalRand, prefersReducedMotion } from './ui.js';

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

initTooltips();

// Crisp 15x15 inline geometric SVG icons for the GeoGebra-style tool strip.
const TOOL_ICONS = {
  select: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 2l9.5 6.2-4.1.9-1.8 4L3 2z"/></svg>',
  point: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="3.4" fill="currentColor"/></svg>',
  'add-line': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2 14L14 2"/><circle cx="5" cy="11" r="1.9" fill="currentColor"/><circle cx="11" cy="5" r="1.9" fill="currentColor"/></svg>',
  parallel: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M2 11.5L11.5 2M4.5 14L14 4.5"/></svg>',
  perp: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M2 12.5h12M8 12.5V2.5M8 9.2h3.2v3.3"/></svg>',
  'edit-pins': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 2l9.5 6.2-4.1.9-1.8 4L3 2z"/></svg>',
  'add-vel': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M2.5 12.5L13 3M9 3h4v4"/><circle cx="3" cy="12" r="1.8" fill="currentColor"/></svg>',
  'add-vortex': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12.5 8A4.5 4.5 0 1 1 8 3.5"/><path d="M8 1.5l2.5 2L8 5.5"/></svg>',
  'toggle-cells': '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2.5 2.5h5v5h-5zM8.5 8.5h5v5h-5zM2.5 8.5h5v5h-5z"/></svg>',
};

const TOOL_HINTS = {
  select: '',
  point: 'Click empty, line, or crossing (Esc → Move)',
  'add-line': 'Click or drag two points (Esc → Move)',
  parallel: 'Click a line & point in either order',
  perp: 'Click a line & point in either order',
  'edit-pins': '',
  'add-vel': 'Drag inside Σ to place velocity vector',
  'add-vortex': 'Click inside Σ (Shift for −ω)',
  'toggle-cells': 'Click bounded chambers to toggle Σ',
};

function parseInitialHash() {
  const [rawName, rawQuery] = location.hash.slice(1).split('?');
  const query = new URLSearchParams(rawQuery);
  let mode = 'fields';
  let fieldDim = '2d';
  if (rawName === 'arrangements') mode = 'arrangements';
  else if (rawName === 'chambers') mode = 'chambers';
  else if (rawName === 'fields3d' || rawName === 'recon3d') { mode = 'fields'; fieldDim = '3d'; }
  else if (rawName === 'fields' || rawName === 'recon2d' || rawName === '') mode = 'fields';
  let presetId = query.get('preset') || '';
  let unknownPreset = null;
  if (presetId && !hasPresetId(presetId)) {
    unknownPreset = presetId;
    presetId = '';
  }
  if (!presetId) {
    presetId = mode === 'chambers' ? 'b2_2222' : mode === 'fields' ? 'pentagon_domain' : 'braid_a3';
  }
  const polyId = query.get('poly');
  return { mode, fieldDim, presetId, polyId, unknownPreset };
}

const MODE_QUESTIONS = {
  arrangements: 'What is tangent?',
  chambers: 'How many regions?',
  fields: 'What flow fits?',
};

const initial = parseInitialHash();
const store = createStore(initial.presetId);
store.state.mode = initial.mode;
store.state.fieldDim = initial.fieldDim;
if (initial.polyId) {
  const poly = getPolyhedron3D(initial.polyId);
  store.state.field3d.polyId = poly.id;
  store.state.field3d.degree = poly.defaultDegree;
}
if (initial.mode === 'chambers' || initial.mode === 'fields') {
  store.state.showConingPanel = false;
}

let ctxData = {
  analysis: null,
  lattice: null,
  planeMap: null,
  gens: [],
  saito: null,
  adr: null,
  selectedChamberIndices: [],
  lostChamberCount: 0,
  complex: null,
  fieldFit: null,
  uncFit: null,
  fitVersion: 0,
  escapeStats2D: null,
  data3d: null,
  telemetry3d: null,
};

let particleFrame = 0;
let lastParticleTick = 0;
let lastStatsTick = 0;
let presetCatalogKind = null; // null | '2d' | '3d'
let presetCatalogCat = 'recommended';
let viewMenuOpen = false;
let guideMoreOpen = false;
let explicitPlayOverride = false;
let presetNoticeText = initial.unknownPreset
  ? `Unknown preset "${initial.unknownPreset}" — opened ${getPresetById(initial.presetId).label}.`
  : '';

function syncUrl() {
  const s = store.state;
  const hash = s.mode === 'fields' && s.fieldDim === '3d'
    ? `#fields3d?poly=${encodeURIComponent(s.field3d.polyId)}&preset=${encodeURIComponent(s.presetId)}`
    : `#${s.mode}?preset=${encodeURIComponent(s.presetId)}`;
  if (typeof history !== 'undefined' && history.replaceState) {
    history.replaceState(null, '', hash);
  }
}

function chamberSignature(ch, lines) {
  const [cx, cy] = ch.centroid;
  const sig = [];
  for (const l of lines) {
    if (!isLineActive(l)) continue;
    const v = l.a * cx + l.b * cy - l.c.toFloat();
    sig.push([l.id, v > 1e-7 ? 1 : v < -1e-7 ? -1 : 0]);
  }
  return sig;
}

function matchSelectedChamberIndices(analysis, centroids, sigs = []) {
  const chosen = [];
  const used = new Set();
  let lost = 0;
  const count = Math.max(centroids.length, sigs.length);
  for (let i = 0; i < count; i++) {
    let matched = -1;
    const sig = sigs[i];
    if (Array.isArray(sig) && sig.length > 0) {
      const idx = analysis.chambers.findIndex((ch, ci) => {
        if (!ch.bounded || used.has(ci)) return false;
        const cSig = chamberSignature(ch, store.state.lines);
        if (cSig.length !== sig.length) return false;
        for (let j = 0; j < sig.length; j++) {
          if (cSig[j][0] !== sig[j][0] || cSig[j][1] !== sig[j][1]) return false;
        }
        return true;
      });
      if (idx >= 0) matched = idx;
    }
    if (matched < 0 && i < centroids.length) {
      const [cx, cy] = centroids[i];
      let bestIdx = -1, bestD = Infinity;
      analysis.chambers.forEach((ch, idx) => {
        if (!ch.bounded || used.has(idx)) return;
        const d = Math.hypot(ch.centroid[0] - cx, ch.centroid[1] - cy);
        if (d < bestD) { bestD = d; bestIdx = idx; }
      });
      if (bestIdx >= 0 && bestD < 0.75) matched = bestIdx;
    }
    if (matched >= 0) {
      used.add(matched);
      chosen.push(matched);
    } else {
      lost++;
    }
  }
  return { indices: chosen, lost };
}

function recomputeAlgebra() {
  const s = store.state;
  const { normals, multiplicities, planeMap, totalWeight, isWeighted } = coneNormals(s.lines, s.coned, s.infMultiplicity);
  ctxData.planeMap = planeMap;
  ctxData.multiplicities = multiplicities;
  ctxData.totalWeight = totalWeight;
  ctxData.isWeighted = isWeighted;
  ctxData.lattice = computeIntersectionLattice3D(normals);
  const maxDeg = Math.min(8, Math.max(s.presetId === 'desargues' ? 7 : 6, Math.ceil(totalWeight * 0.55) + 1));
  ctxData.gens = computeMinimalGenerators3D(normals, maxDeg, multiplicities);
  ctxData.saito = saitoDiagnostic3D(normals, ctxData.gens, multiplicities);
  if (s.selectedGenIdx >= ctxData.gens.length) {
    s.selectedGenIdx = (ctxData.gens.length > 1 && ctxData.gens[0]?.isEuler) ? 1 : 0;
  }
  ctxData.adr = s.selectedLineId !== null
    ? analyzeAdditionDeletion(s.lines, s.selectedLineId, { coned: s.coned, infMultiplicity: s.infMultiplicity, maxDegree: 6 })
    : null;
}

function recomputeFields() {
  const s = store.state;
  const analysis = ctxData.analysis;
  const { indices, lost } = matchSelectedChamberIndices(analysis, s.selectedChamberCentroids, s.selectedChamberSigs);
  ctxData.selectedChamberIndices = indices;
  ctxData.lostChamberCount = lost;
  if (indices.length > 0 && !(s.selectedChamberSigs?.length)) {
    s.selectedChamberCentroids = indices.map((i) => analysis.chambers[i].centroid.slice());
    s.selectedChamberSigs = indices.map((i) => chamberSignature(analysis.chambers[i], s.lines));
  }
  const complex = buildComplexFromPolys(indices.map((i) => analysis.chambers[i].poly));
  ctxData.complex = complex;

  if (!complex.cells.length) {
    ctxData.fieldFit = null;
    ctxData.uncFit = null;
    ctxData.fitVersion++;
    return;
  }

  const fs = s.fieldSettings;
  const space = buildFieldSpace2D(complex, fs.degree, {
    tangential: fs.tangential, divFree: fs.divFree, smoothness: fs.smoothness,
  });
  ctxData.fieldFit = solveFieldFit2D(complex, space, {
    velPins: s.velPins,
    vortexPins: s.vortexPins,
    kernelMode: fs.kernelMode,
    kernelAmp: fs.kernelAmp,
    freeWeights: fs.freeWeights,
    isolateNullMode: fs.isolateNullMode,
  });

  if (fs.compareUnconstrained && (fs.tangential || fs.divFree)) {
    const uncSpace = buildFieldSpace2D(complex, fs.degree, {
      tangential: false, divFree: false, smoothness: fs.smoothness,
    });
    ctxData.uncFit = solveFieldFit2D(complex, uncSpace, {
      velPins: s.velPins,
      vortexPins: s.vortexPins,
      kernelMode: 0,
      kernelAmp: 0,
      computeNullModes: false,
    });
  } else {
    ctxData.uncFit = null;
  }
  ctxData.fitVersion++;
}

function recomputeFields3D() {
  const f3 = store.state.field3d;
  const poly = getPolyhedron3D(f3.polyId);
  const obs = sampleObservations3D(poly, {
    nObs: f3.nObs, noise: f3.noise, seed: f3.seed, slabOnly: f3.slabOnly,
  });
  const baseSpace = buildFieldSpace3D(poly, f3.degree, {
    tangential: f3.baselineMode === 'tangential',
    divFree: false,
  });
  const propSpace = buildFieldSpace3D(poly, f3.degree, {
    tangential: true,
    divFree: true,
  });
  const tanSpace = f3.baselineMode === 'tangential'
    ? baseSpace
    : buildFieldSpace3D(poly, f3.degree, { tangential: true, divFree: false });

  const baseFit = solveFieldFit3D(poly, baseSpace, obs, { noise: f3.noise });
  const propFit = solveFieldFit3D(poly, propSpace, obs, { noise: f3.noise });
  const leakNormMax = Math.max(0.05, baseFit.maxLeak, propFit.maxLeak, 0.2 * obs.rmsSpeed);

  ctxData.data3d = { poly, obs, baseFit, propFit, tanDim: tanSpace.dim, leakNormMax };
  field3dView.resetSimulation();
  renderFields3DPanels();
  field3dView.draw();
}

function recompute({ deferAlgebra = false, fit = false } = {}) {
  const s = store.state;
  resolveConstruction(s.points, s.lines);
  ctxData.analysis = analyzeArrangement2D(s.lines, { coned: s.coned, infMultiplicity: s.infMultiplicity });
  s.reachedChamberCounts.add(ctxData.analysis.chamberCount);
  if (s.selectedChamberCentroids.length > 0 && !(s.selectedChamberSigs?.length)) {
    const { indices } = matchSelectedChamberIndices(ctxData.analysis, s.selectedChamberCentroids, s.selectedChamberSigs);
    if (indices.length > 0) {
      s.selectedChamberCentroids = indices.map((i) => ctxData.analysis.chambers[i].centroid.slice());
      s.selectedChamberSigs = indices.map((i) => chamberSignature(ctxData.analysis.chambers[i], s.lines));
    }
  }

  if (s.mode === 'arrangements' && !deferAlgebra) recomputeAlgebra();
  if (s.mode === 'fields' && s.fieldDim === '2d') {
    if (!s.selectedChamberCentroids.length && !fit && ctxData.analysis.boundedCount > 0 && !s.userClearedDomain) {
      s.selectedChamberCentroids = ctxData.analysis.chambers.filter((c) => c.bounded).slice(0, 12).map((c) => c.centroid.slice());
    }
    recomputeFields();
  }
  if (s.mode === 'fields' && s.fieldDim === '3d') {
    recomputeFields3D();
  }
  if (fit && !(s.mode === 'fields' && s.fieldDim === '3d')) {
    renderToolbar();
    stage.fitView(ctxData.analysis, ctxData.complex);
  }
  stage.invalidateHeatmap();
  renderAll({ skipAlgebraUI: deferAlgebra });
}

// --- Inline Double-Click Editor & Right-Click Context Menu ---
const ctxMenuEl = document.getElementById('context-menu');
const inlineEditorEl = document.getElementById('inline-editor');
const inlineInputEl = document.getElementById('inline-editor-input');
const inlineMultWrapEl = document.getElementById('inline-editor-mult-wrap');
const inlineMultEl = document.getElementById('inline-editor-mult');
let inlineEditTarget = null;

function hideContextMenu() { ctxMenuEl.hidden = true; ctxMenuEl.innerHTML = ''; }
function hideInlineEditor() { inlineEditorEl.hidden = true; inlineEditTarget = null; }

function openInlineEditor({ type, id, clientX, clientY }) {
  hideContextMenu();
  const s = store.state;
  let initialText = '';
  if (type === 'line') {
    const ln = s.lines.find((l) => l.id === id);
    if (!ln) return;
    initialText = formatLineEq(ln).replace(/−/g, '-');
    inlineMultWrapEl.hidden = false;
    inlineMultEl.value = String(getLineMultiplicity(ln));
  } else if (type === 'point') {
    const pt = s.points.find((p) => p.id === id);
    if (!pt) return;
    initialText = `(${formatFracClean(pt.x)}, ${formatFracClean(pt.y)})`.replace(/−/g, '-');
    inlineMultWrapEl.hidden = true;
  }
  inlineEditTarget = { type, id };
  inlineInputEl.value = initialText;
  inlineEditorEl.hidden = false;
  inlineEditorEl.style.left = `${Math.max(12, Math.min(window.innerWidth - 280, clientX))}px`;
  inlineEditorEl.style.top = `${Math.max(12, Math.min(window.innerHeight - 55, clientY))}px`;
  inlineInputEl.focus();
  inlineInputEl.select();
}

document.getElementById('inline-editor-form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (!inlineEditTarget) return;
  const val = inlineInputEl.value.trim();
  const tgt = inlineEditTarget;
  if (tgt.type === 'line') {
    const eqRes = parseEquationWithMultiplicity(val);
    if (!eqRes.ok) return;
    const parsed = eqRes.line;
    const fallbackMult = Math.max(1, Math.min(9, Math.trunc(Number(inlineMultEl.value) || 1)));
    const parsedMult = eqRes.multiplicity !== null ? eqRes.multiplicity : fallbackMult;
    store.commit((s) => {
      const ln = s.lines.find((l) => l.id === tgt.id);
      if (ln) {
        const sameEq = ln.a === parsed.a && ln.b === parsed.b && ln.c.eq(parsed.c);
        ln.a = parsed.a; ln.b = parsed.b; ln.c = parsed.c;
        ln.multiplicity = parsedMult;
        if (!sameEq) {
          ln.kind = 'eq'; ln.p1Id = null; ln.p2Id = null; ln.pointId = null; ln.refLineId = null;
        }
        ln.defined = true; ln.active = true;
      }
    });
    hideInlineEditor();
    recompute();
  } else if (tgt.type === 'point') {
    const ptObj = store.state.points.find((p) => p.id === tgt.id);
    if (ptObj) {
      const res = parseAlgebraInput(`${ptObj.label} = ${val}`, store.state);
      if (res.ok) {
        store.commit(res.mutate);
        hideInlineEditor();
        recompute();
      }
    }
  }
});

function showContextMenu(info) {
  hideInlineEditor();
  const items = [];
  const addItem = (label, fn, cls = '') => items.push({ label, fn, cls });
  const addSep = () => items.push({ sep: true });

  if (info.mode === 'fields') {
    if (info.chamberIdx >= 0) {
      addItem('Drop fluid parcel here', () => {
        store.state.fieldSettings.parcelCenter = [info.wx, info.wy];
        stage.resetParcel(ctxData.complex);
        stage.draw();
        renderFieldsStatsOnly();
      });
      addItem('Toggle chamber in Σ', () => {
        const ch = ctxData.analysis.chambers[info.chamberIdx];
        if (!ch || !ch.bounded) return;
        toggleChamberByIndex(info.chamberIdx);
      });
    }
    addItem('Fit view', () => { stage.fitView(ctxData.analysis, ctxData.complex); stage.draw(); });
    addItem('Export PNG', () => stage.exportPNG());
  } else if (info.type === 'point') {
    const pt = info.point;
    if (pt.kind === 'free') {
      addItem('Edit coordinates…', () => openInlineEditor({ type: 'point', id: pt.id, clientX: info.clientX, clientY: info.clientY }));
    }
    addItem(pt.locked ? 'Unlock point' : 'Lock point', () => {
      store.commit((s) => {
        const p = s.points.find((x) => x.id === pt.id);
        if (p) p.locked = !p.locked;
      });
      recompute();
    });
    if (pt.kind !== 'free') {
      addItem('Detach constraint (make free)', () => {
        store.commit((s) => {
          const p = s.points.find((x) => x.id === pt.id);
          if (p) { p.kind = 'free'; p.hostLineId = null; p.line1Id = null; p.line2Id = null; }
        });
        recompute();
      });
    }
    addSep();
    addItem(`Delete ${pt.label}`, () => {
      store.commit((s) => {
        s.points = s.points.filter((p) => p.id !== pt.id);
        if (s.selectedPointId === pt.id) s.selectedPointId = null;
      });
      recompute();
    }, 'danger');
  } else if (info.type === 'crossing') {
    const cr = info.crossing;
    addItem('Pin crossing as Point', () => {
      store.commit((s) => {
        const p = makePoint(cr.x, cr.y, {
          id: s.nextPointId++,
          label: nextPointLabel(s.points),
          kind: 'intersection',
          line1Id: cr.lineIds[0],
          line2Id: cr.lineIds[1],
        });
        s.points.push(p);
        s.selectedPointId = p.id;
      });
      recompute();
    });
  } else if (info.type === 'line') {
    const ln = info.line;
    const curMult = getLineMultiplicity(ln);
    const multStrip = document.createElement('div');
    multStrip.className = 'ctx-mult-strip';
    const lblSpan = document.createElement('span');
    lblSpan.textContent = 'm:';
    multStrip.appendChild(lblSpan);
    for (let m = 1; m <= 5; m++) {
      const mb = document.createElement('button');
      mb.type = 'button';
      mb.textContent = `×${m}`;
      if (m === curMult) mb.className = 'active';
      mb.addEventListener('click', () => {
        hideContextMenu();
        store.commit((s) => {
          const target = s.lines.find((x) => x.id === ln.id);
          if (target) target.multiplicity = m;
        });
        recompute();
      });
      multStrip.appendChild(mb);
    }
    items.push({ custom: multStrip });
    addSep();
    addItem('Edit equation…', () => openInlineEditor({ type: 'line', id: ln.id, clientX: info.clientX, clientY: info.clientY }));
    addItem(`Parallel line to ${ln.label}`, () => {
      store.commit((s) => {
        const pt = makePoint(Math.round(info.wx * 2) / 2, Math.round(info.wy * 2) / 2 + 1, {
          id: s.nextPointId++, label: nextPointLabel(s.points), kind: 'free',
        });
        s.points.push(pt);
        const id = s.nextLineId++;
        s.lines.push({ id, label: nextLineLabel(s.lines), kind: 'parallel', pointId: pt.id, refLineId: ln.id, a: ln.a, b: ln.b, c: ln.c, active: true, defined: true });
        s.selectedLineId = id;
      });
      recompute();
    });
    addItem(`Perpendicular to ${ln.label}`, () => {
      store.commit((s) => {
        const pt = makePoint(Math.round(info.wx * 2) / 2, Math.round(info.wy * 2) / 2, {
          id: s.nextPointId++, label: nextPointLabel(s.points), kind: 'free',
        });
        s.points.push(pt);
        const id = s.nextLineId++;
        s.lines.push({ id, label: nextLineLabel(s.lines), kind: 'perp', pointId: pt.id, refLineId: ln.id, a: 1, b: 0, c: Frac.ZERO, active: true, defined: true });
        s.selectedLineId = id;
      });
      recompute();
    });
    if (ln.kind && ln.kind !== 'eq') {
      addItem('Detach constraint (free eq)', () => {
        store.commit((s) => {
          const l = s.lines.find((x) => x.id === ln.id);
          if (l) { l.kind = 'eq'; l.p1Id = null; l.p2Id = null; l.pointId = null; l.refLineId = null; }
        });
        recompute();
      });
    }
    addItem(ln.active ? `Hide ${ln.label}` : `Show ${ln.label}`, () => {
      store.commit((s) => {
        const l = s.lines.find((x) => x.id === ln.id);
        if (l) l.active = !l.active;
      });
      recompute();
    });
    addSep();
    addItem(`Delete ${ln.label}`, () => {
      store.commit((s) => {
        s.lines = s.lines.filter((x) => x.id !== ln.id);
        if (s.selectedLineId === ln.id) s.selectedLineId = s.lines[0]?.id ?? null;
      });
      recompute();
    }, 'danger');
  } else {
    addItem('Fit view', () => { stage.fitView(ctxData.analysis, ctxData.complex); stage.draw(); });
    addItem('Export PNG', () => stage.exportPNG());
  }

  ctxMenuEl.innerHTML = '';
  for (const it of items) {
    if (it.sep) { ctxMenuEl.appendChild(document.createElement('hr')); continue; }
    if (it.custom) { ctxMenuEl.appendChild(it.custom); continue; }
    const b = document.createElement('button');
    b.type = 'button';
    b.setAttribute('role', 'menuitem');
    b.textContent = it.label;
    if (it.cls) b.className = it.cls;
    b.addEventListener('click', () => { hideContextMenu(); it.fn(); });
    ctxMenuEl.appendChild(b);
  }
  ctxMenuEl.hidden = false;
  ctxMenuEl.style.left = `${Math.max(8, Math.min(window.innerWidth - 210, info.clientX))}px`;
  ctxMenuEl.style.top = `${Math.max(8, Math.min(window.innerHeight - ctxMenuEl.offsetHeight - 8, info.clientY))}px`;
  ctxMenuEl.querySelector('button[role="menuitem"]')?.focus?.();
}

ctxMenuEl.addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  const btns = [...ctxMenuEl.querySelectorAll('button[role="menuitem"]')];
  if (!btns.length) return;
  e.preventDefault();
  const idx = Math.max(0, btns.indexOf(document.activeElement));
  const next = btns[(idx + (e.key === 'ArrowDown' ? 1 : -1) + btns.length) % btns.length];
  next.focus();
});

document.addEventListener('pointerdown', (e) => {
  if (!ctxMenuEl.hidden && !ctxMenuEl.contains(e.target)) hideContextMenu();
  if (!inlineEditorEl.hidden && !inlineEditorEl.contains(e.target)) hideInlineEditor();
});

// --- Canvas Stage & Coning View ---
const mainCanvas = document.getElementById('main-canvas');
const coneCanvas = document.getElementById('cone-canvas');
const probePill = document.getElementById('probe-pill');

const coningView = createConingView(coneCanvas, {
  getState: () => store.state,
  getContext: () => ctxData,
});

function resetFreeModes(fs) {
  fs.freeWeights = [0, 0, 0];
  fs.isolateNullMode = false;
  fs.kernelAmp = 0;
}

function setInputValIfUnfocused(el, str) {
  if (el && document.activeElement !== el) el.value = str;
}

function syncSelectionFromIndices(s, indices) {
  s.selectedChamberCentroids = indices.map((i) => ctxData.analysis.chambers[i].centroid.slice());
  s.selectedChamberSigs = indices.map((i) => chamberSignature(ctxData.analysis.chambers[i], s.lines));
  s.userClearedDomain = indices.length === 0;
  resetFreeModes(s.fieldSettings);
}

function setChamberSelectedByIndex(chIdx, shouldSelect, { deferCommit = false } = {}) {
  const ch = ctxData.analysis.chambers[chIdx];
  if (!ch || !ch.bounded) return;
  const matched = ctxData.selectedChamberIndices || [];
  const has = matched.includes(chIdx);
  if (Boolean(shouldSelect) === has) return;
  const next = shouldSelect ? [...matched, chIdx] : matched.filter((i) => i !== chIdx);
  if (deferCommit) {
    syncSelectionFromIndices(store.state, next);
    recompute();
  } else {
    store.commit((s) => syncSelectionFromIndices(s, next));
    recompute();
  }
}

function toggleChamberByIndex(chIdx) {
  const has = (ctxData.selectedChamberIndices || []).includes(chIdx);
  setChamberSelectedByIndex(chIdx, !has, { deferCommit: false });
}

function renderColorbar(scale) {
  const wrap = document.getElementById('fld-colorbar-wrap');
  if (!wrap) return;
  const show = store.state.mode === 'fields' && store.state.fieldDim === '2d' && Boolean(ctxData.fieldFit) && scale?.layer && scale.layer !== 'none';
  wrap.hidden = !show;
  if (!show) return;
  const labelMap = { vorticity: 'Vorticity ω', speed: 'Speed |ξ|', divergence: '|∇·ξ|' };
  document.getElementById('fld-cb-label').textContent = labelMap[scale.layer] || scale.layer;
  const bar = document.getElementById('fld-cb-bar');
  bar.classList.toggle('diverging', Boolean(scale.symmetric));
  bar.classList.toggle('sequential', !scale.symmetric);
  document.getElementById('fld-cb-min').textContent = scale.symmetric ? `−${scale.vmax.toFixed(1)}` : '0';
  document.getElementById('fld-cb-max').textContent = scale.symmetric ? `+${scale.vmax.toFixed(1)}` : scale.vmax.toFixed(2);
  document.getElementById('fld-cb-clip').hidden = !scale.clipped;
}

const stage = createCanvasStage(mainCanvas, store, {
  baseCanvas: document.getElementById('fld-base-canvas'),
  areaChartCanvas: document.getElementById('fld-area-chart'),
  getContext: () => ctxData,
  onLiveChange: (opts = {}) => recompute({ deferAlgebra: Boolean(opts.deferAlgebra) }),
  onCommitChange: () => {
    document.getElementById('free-hits').innerHTML = '';
    recompute({ deferAlgebra: false });
  },
  onSelectLine: (lineId) => {
    store.state.selectedLineId = lineId;
    if (store.state.mode === 'arrangements') {
      ctxData.adr = analyzeAdditionDeletion(store.state.lines, lineId, { coned: store.state.coned, infMultiplicity: store.state.infMultiplicity, maxDegree: 6 });
    }
    renderAll();
  },
  onSelectPoint: () => renderAll(),
  onHoverChange: () => syncAlgebraHoverClasses(),
  onContextMenu: showContextMenu,
  onDoubleClickEdit: openInlineEditor,
  onInspectPin: (pinRef) => {
    store.state.selectedPin = pinRef;
    store.state.fieldSettings.showPinInspector = true;
    renderToolbar();
    renderFieldsPanels();
    stage.draw();
    const inp = document.getElementById(pinRef.kind === 'vel' ? 'pin-insp-u' : 'pin-insp-omega');
    if (inp) { inp.focus(); inp.select(); }
  },
  onProbeChange: (text) => { probePill.textContent = text; },
  onHeatmapScaleChange: renderColorbar,
  onToggleChamber: (chIdx) => toggleChamberByIndex(chIdx),
  onSetChamberSelected: setChamberSelectedByIndex,
});

function syncAlgebraHoverClasses() {
  const hov = store.state.hoveredObject;
  for (const el of document.querySelectorAll('#arr-algebra-list [data-obj-type]')) {
    const match = Boolean(hov && el.dataset.objType === hov.type && Number(el.dataset.objId) === hov.id);
    el.classList.toggle('hovered', match);
  }
}

const field3dView = createField3DView(
  document.getElementById('f3d-base-canvas'),
  document.getElementById('f3d-prop-canvas'),
  {
    getState: () => store.state,
    getData: () => ctxData.data3d,
    onTelemetry: (t) => {
      ctxData.telemetry3d = t;
      renderFields3DTableOnly();
    },
  },
);

function syncParticleLoop() {
  cancelAnimationFrame(particleFrame);
  if (store.state.mode !== 'fields' || !store.state.fieldSettings.playing) return;
  if (prefersReducedMotion() && !explicitPlayOverride) return;
  const fs = store.state.fieldSettings;
  const f3 = store.state.field3d;
  if (store.state.fieldDim === '2d' && !fs.showParticles && !fs.showParcel) return;
  if (store.state.fieldDim === '3d' && !f3.showStreaks && !f3.showParcel) return;

  const tick = (now) => {
    if (now - lastParticleTick >= 45) {
      lastParticleTick = now;
      if (store.state.fieldDim === '3d') {
        field3dView.step();
        field3dView.draw();
      } else {
        stage.stepParticles();
        stage.draw();
        if (now - lastStatsTick >= 220) {
          lastStatsTick = now;
          updateFieldsLiveTelemetry();
        }
      }
    }
    particleFrame = requestAnimationFrame(tick);
  };
  particleFrame = requestAnimationFrame(tick);
}

// --- Rendering Helpers ---

function select2DPreset(presetId) {
  togglePresetCatalog(null);
  presetNoticeText = '';
  guideMoreOpen = false;
  if (store.state.mode === 'fields') store.state.fieldDim = '2d';
  store.loadPreset(presetId, { recordUndo: true, preserveMode: true });
  syncUrl();
  document.getElementById('free-hits').innerHTML = '';
  document.getElementById('algebra-input-msg').textContent = '';
  recompute({ fit: true });
  syncParticleLoop();
}

function select3DPoly(polyId) {
  const poly = getPolyhedron3D(polyId);
  togglePresetCatalog(null);
  presetNoticeText = '';
  guideMoreOpen = false;
  store.state.mode = 'fields';
  store.state.fieldDim = '3d';
  store.state.field3d.polyId = poly.id;
  store.state.field3d.degree = poly.defaultDegree;
  syncUrl();
  renderPresetsUI();
  renderToolbar();
  recomputeFields3D();
  syncParticleLoop();
}

function getSteppableIdsForMode() {
  const s = store.state;
  const list = MODE_PRESET_IDS[s.mode] || PRESETS.map((p) => p.id);
  return list.includes(s.presetId) ? list : [...list, s.presetId];
}

function stepPreset(delta) {
  const s = store.state;
  const is3d = s.mode === 'fields' && s.fieldDim === '3d';
  if (is3d) {
    const idx = Math.max(0, POLYHEDRA_3D.findIndex((p) => p.id === s.field3d.polyId));
    const next = POLYHEDRA_3D[(idx + delta + POLYHEDRA_3D.length) % POLYHEDRA_3D.length];
    select3DPoly(next.id);
  } else {
    const ids = getSteppableIdsForMode();
    const idx = Math.max(0, ids.indexOf(s.presetId));
    const nextId = ids[(idx + delta + ids.length) % ids.length];
    select2DPreset(nextId);
  }
}

function toggleViewMenu(open = !viewMenuOpen) {
  viewMenuOpen = Boolean(open);
  const menu = document.getElementById('tb-view-menu');
  const btn = document.getElementById('tb-view-btn');
  if (menu) menu.hidden = !viewMenuOpen;
  if (btn) btn.setAttribute('aria-expanded', String(viewMenuOpen));
}

function togglePresetCatalog(kind = null) {
  if (kind === false || kind === null || presetCatalogKind === kind) {
    presetCatalogKind = null;
  } else {
    presetCatalogKind = kind;
    toggleViewMenu(false);
  }
  const drawer = document.getElementById('preset-catalog');
  const btn2d = document.getElementById('btn-browse-2d');
  const btn3d = document.getElementById('btn-browse-3d');
  if (drawer) drawer.hidden = presetCatalogKind === null;
  if (btn2d) btn2d.setAttribute('aria-expanded', String(presetCatalogKind === '2d'));
  if (btn3d) btn3d.setAttribute('aria-expanded', String(presetCatalogKind === '3d'));
  if (presetCatalogKind !== null) renderPresetCatalog();
}

function renderPresetCatalog() {
  const s = store.state;
  const show3d = presetCatalogKind === '3d';
  const drawer = document.getElementById('preset-catalog');
  drawer.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'catalog-head';
  const filters = document.createElement('div');
  filters.className = 'catalog-filters';

  const recIds = MODE_PRESET_IDS[s.mode] || FEATURED_PRESETS_BY_MODE.arrangements;

  if (show3d) {
    const title = document.createElement('strong');
    title.style.fontSize = '0.84rem';
    title.textContent = `3D Polyhedra (${POLYHEDRA_3D.length})`;
    filters.appendChild(title);
  } else {
    const recBtn = document.createElement('button');
    recBtn.type = 'button';
    recBtn.className = `preset-btn${presetCatalogCat === 'recommended' ? ' active' : ''}`;
    recBtn.textContent = `★ Recommended (${recIds.length})`;
    recBtn.addEventListener('click', () => { presetCatalogCat = 'recommended'; renderPresetCatalog(); });
    filters.appendChild(recBtn);

    const allBtn = document.createElement('button');
    allBtn.type = 'button';
    allBtn.className = `preset-btn${presetCatalogCat === 'all' ? ' active' : ''}`;
    allBtn.textContent = `All (${PRESETS.length})`;
    allBtn.addEventListener('click', () => { presetCatalogCat = 'all'; renderPresetCatalog(); });
    filters.appendChild(allBtn);
    for (const cat of PRESET_CATEGORIES) {
      const count = PRESETS.filter((p) => p.category === cat).length;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `preset-btn${presetCatalogCat === cat ? ' active' : ''}`;
      b.textContent = `${cat} (${count})`;
      b.addEventListener('click', () => { presetCatalogCat = cat; renderPresetCatalog(); });
      filters.appendChild(b);
    }
  }

  const headRight = document.createElement('div');
  headRight.className = 'head-actions';
  if (!show3d && s.mode === 'fields' && s.fieldDim === '3d') {
    const curP = getPresetById(s.presetId);
    const resumeBtn = document.createElement('button');
    resumeBtn.type = 'button';
    resumeBtn.className = 'btn secondary small';
    resumeBtn.textContent = `Resume current 2D (${curP.shortLabel || curP.label}) →`;
    resumeBtn.addEventListener('click', () => {
      togglePresetCatalog(null);
      s.fieldDim = '2d';
      syncUrl();
      recompute({ fit: true });
      syncParticleLoop();
    });
    headRight.appendChild(resumeBtn);
  }
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'btn ghost small';
  closeBtn.textContent = 'Close ✕';
  closeBtn.addEventListener('click', () => togglePresetCatalog(null));
  headRight.appendChild(closeBtn);
  head.append(filters, headRight);
  drawer.appendChild(head);

  if (show3d) {
    const grid = document.createElement('div');
    grid.className = 'catalog-grid';
    grid.style.marginTop = '10px';
    const is3dActive = s.mode === 'fields' && s.fieldDim === '3d';
    for (const poly of POLYHEDRA_3D) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `catalog-card${is3dActive && s.field3d.polyId === poly.id ? ' active' : ''}`;
      card.setAttribute('data-tip', poly.guide || poly.tip);
      card.innerHTML = `
        <span class="catalog-thumb">${buildPolyhedronThumbSVG(poly)}</span>
        <span class="catalog-card-body">
          <span class="catalog-card-head">
            <span class="catalog-card-title">${poly.label}</span>
            <span class="catalog-card-badge">${poly.badge}</span>
          </span>
          <span class="catalog-card-tip">${poly.tip}</span>
        </span>
      `;
      card.addEventListener('click', () => select3DPoly(poly.id));
      grid.appendChild(card);
    }
    drawer.appendChild(grid);
    return;
  }

  const is2dActive = !(s.mode === 'fields' && s.fieldDim === '3d');
  const buildCard = (p) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `catalog-card${is2dActive && s.presetId === p.id ? ' active' : ''}`;
    card.setAttribute('data-tip', getPresetGuide(p, s.mode));
    card.innerHTML = `
      <span class="catalog-thumb">${buildPresetThumbSVG(p)}</span>
      <span class="catalog-card-body">
        <span class="catalog-card-head">
          <span class="catalog-card-title">${p.label}</span>
          <span class="catalog-card-badge">${p.badge}</span>
        </span>
        <span class="catalog-card-tip">${p.tip}</span>
      </span>
    `;
    card.addEventListener('click', () => select2DPreset(p.id));
    return card;
  };

  if (presetCatalogCat === 'recommended') {
    const grid = document.createElement('div');
    grid.className = 'catalog-grid';
    grid.style.marginTop = '10px';
    for (const id of recIds) {
      grid.appendChild(buildCard(getPresetById(id)));
    }
    drawer.appendChild(grid);
    return;
  }

  const cats = presetCatalogCat === 'all' ? PRESET_CATEGORIES : [presetCatalogCat];
  for (const cat of cats) {
    const items = PRESETS.filter((p) => p.category === cat);
    if (!items.length) continue;
    const h = document.createElement('div');
    h.className = 'catalog-section-title';
    h.innerHTML = `<span>${cat}</span><span class="badge-pill">${items.length}</span>`;
    drawer.appendChild(h);

    const grid = document.createElement('div');
    grid.className = 'catalog-grid';
    for (const p of items) grid.appendChild(buildCard(p));
    drawer.appendChild(grid);
  }
}

function isZieglerP6OnConic() {
  const p6 = store.state.points.find((p) => p.label === 'P₆');
  if (!p6) return false;
  return p6.x.num === 3n && p6.x.den === 4n && p6.y.num === -1n && p6.y.den === 4n;
}

function runGuideAction(actionId) {
  const s = store.state;
  if (actionId === 'toggle-ziegler-conic-pt') {
    const onConic = isZieglerP6OnConic();
    store.commit((st) => {
      const p6 = st.points.find((p) => p.label === 'P₆');
      if (!p6) return;
      if (onConic) {
        p6.x = new Frac(5n, 4n);
        p6.y = new Frac(-3n, 4n);
      } else {
        p6.x = new Frac(3n, 4n);
        p6.y = new Frac(-1n, 4n);
      }
    });
    recompute();
  } else if (actionId === 'compare-shi-ish') {
    s.showConingPanel = true;
    s.coningSubmode = 'shi-ish';
    renderToolbar();
    coningView.draw();
  } else if (actionId === 'open-cone-3d') {
    s.showConingPanel = true;
    s.coningSubmode = '3d';
    renderToolbar();
    coningView.draw();
  } else if (actionId === 'open-cone-rp2') {
    s.showConingPanel = true;
    s.coningSubmode = 'rp2';
    renderToolbar();
    coningView.draw();
  } else if (actionId === 'toggle-hide-line') {
    const id = s.selectedLineId;
    if (id !== null) {
      store.commit((st) => { const l = st.lines.find((x) => x.id === id); if (l) l.active = !l.active; });
      recompute();
    }
  } else if (actionId === 'find-free-add') {
    document.getElementById('btn-find-free')?.click();
  } else if (actionId === 'reset-mult') {
    document.getElementById('btn-reset-m1')?.click();
  } else if (actionId === 'separate-lines') {
    document.getElementById('ch-separate-btn')?.click();
  } else if (actionId === 'reduce-lines') {
    document.getElementById('ch-reduce-btn')?.click();
  } else if (actionId === 'toggle-c-minus1') {
    const pDef = getPresetById(s.presetId).fieldSettings?.smoothness ?? 1;
    const target = s.fieldSettings.smoothness < 0 ? pDef : -1;
    store.commit((st) => { st.fieldSettings.smoothness = target; resetFreeModes(st.fieldSettings); });
    stage.flashSeams();
    recompute();
  } else if (actionId === 'isolate-free-mode') {
    document.getElementById('fld-advanced-fold').open = true;
    s.fieldSettings.isolateNullMode = !s.fieldSettings.isolateNullMode;
    recomputeFields();
    stage.invalidateHeatmap();
    stage.resetParticles(ctxData.complex);
    renderToolbar();
    renderPresetsUI();
    renderFieldsPanels();
    stage.draw();
  } else if (actionId === 'sample-noisy-pins') {
    document.getElementById('fld-advanced-fold').open = true;
    document.getElementById('fld-sample-btn')?.click();
  }
}

function renderPresetsUI() {
  const s = store.state;
  const isFields = s.mode === 'fields';
  const is3d = isFields && s.fieldDim === '3d';

  const indexPill = document.getElementById('preset-index-pill');
  const qTag = document.getElementById('mode-question-tag');
  const activeLabel = document.getElementById('preset-active-label');
  const activeBadge = document.getElementById('preset-active-badge');
  const activeTip = document.getElementById('preset-active-tip');
  const moreBtn = document.getElementById('preset-more-toggle');
  const moreText = document.getElementById('preset-more-text');
  const actionBtn = document.getElementById('preset-guide-action');
  const noticeEl = document.getElementById('preset-notice');
  const btn2d = document.getElementById('btn-browse-2d');
  const btn3d = document.getElementById('btn-browse-3d');
  const label2d = document.getElementById('browse-2d-label');
  const label3d = document.getElementById('browse-3d-label');
  document.getElementById('btn-reset-preset').hidden = false;

  label2d.textContent = isFields ? `2D Planar (${PRESETS.length})` : `Presets (${PRESETS.length})`;
  label3d.textContent = `3D Polyhedra (${POLYHEDRA_3D.length})`;
  btn3d.hidden = !isFields;
  btn2d.classList.toggle('is-current', !is3d);
  btn3d.classList.toggle('is-current', is3d);
  qTag.textContent = MODE_QUESTIONS[s.mode] || 'What to observe';

  if (presetNoticeText) {
    noticeEl.textContent = presetNoticeText;
    noticeEl.hidden = false;
  } else {
    noticeEl.hidden = true;
  }

  if (is3d) {
    const idx = Math.max(0, POLYHEDRA_3D.findIndex((x) => x.id === s.field3d.polyId));
    const poly = POLYHEDRA_3D[idx];
    indexPill.textContent = `${idx + 1} / ${POLYHEDRA_3D.length}`;
    activeLabel.textContent = poly.label;
    activeBadge.textContent = poly.badge;
    activeTip.textContent = poly.guide || poly.tip;
    moreBtn.hidden = true;
    moreText.hidden = true;
    actionBtn.hidden = true;
  } else {
    const ids = getSteppableIdsForMode();
    const idx = Math.max(0, ids.indexOf(s.presetId));
    const p = getPresetById(s.presetId);
    indexPill.textContent = `${idx + 1} / ${ids.length}`;
    activeLabel.textContent = p.label;
    activeBadge.textContent = p.badge;
    activeTip.textContent = getPresetGuide(p, s.mode);
    const more = getPresetGuideMore(p, s.mode);
    moreBtn.hidden = !more;
    moreBtn.setAttribute('aria-expanded', String(guideMoreOpen && Boolean(more)));
    moreBtn.textContent = guideMoreOpen ? 'Less' : 'More';
    moreText.textContent = more;
    moreText.hidden = !more || !guideMoreOpen;

    const act = getPresetGuideAction(p, s.mode);
    if (act) {
      let lbl = act.label;
      let dis = false;
      if (act.id === 'toggle-ziegler-conic-pt') {
        lbl = isZieglerP6OnConic() ? 'Move P₆ off conic (mdr 5 → 6)' : 'Snap P₆ to conic (mdr 6 → 5)';
      } else if (act.id === 'toggle-hide-line') {
        const sel = s.lines.find((l) => l.id === s.selectedLineId);
        if (!sel) dis = true;
        else if (!sel.active) lbl = 'Show H (restore A)';
      } else if (act.id === 'toggle-c-minus1') {
        lbl = s.fieldSettings.smoothness < 0 ? 'Restore smooth gluing' : act.label;
      } else if (act.id === 'isolate-free-mode') {
        lbl = s.fieldSettings.isolateNullMode ? 'Show full flow' : act.label;
      }
      actionBtn.textContent = lbl;
      actionBtn.dataset.actionId = act.id;
      actionBtn.disabled = dis;
      actionBtn.hidden = false;
    } else {
      actionBtn.hidden = true;
    }
  }

  if (presetCatalogKind !== null) renderPresetCatalog();
}

function renderToolbar() {
  const s = store.state;
  const mode = s.mode;
  const isFields = mode === 'fields';
  const is3d = isFields && s.fieldDim === '3d';
  const tool = store.currentTool();

  for (const a of document.querySelectorAll('.tab-bar a')) {
    if (a.dataset.mode === mode) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }

  document.getElementById('btn-undo').disabled = is3d || !store.canUndo();
  document.getElementById('btn-redo').disabled = is3d || !store.canRedo();

  for (const m of ['arrangements', 'chambers', 'fields']) {
    document.getElementById(`side-${m}`).classList.toggle('active', m === mode);
    document.getElementById(`bottom-${m}`).classList.toggle('active', m === mode);
  }
  document.getElementById('side-fields-2d').classList.toggle('active', !is3d);
  document.getElementById('side-fields-3d').classList.toggle('active', is3d);
  document.getElementById('bottom-fields-2d').classList.toggle('active', !is3d);
  document.getElementById('bottom-fields-3d').classList.toggle('active', is3d);

  const pillsWrap = document.getElementById('tool-pills');
  const prevToolFocus = pillsWrap.contains(document.activeElement) ? document.activeElement.dataset.toolId : null;
  pillsWrap.hidden = is3d;
  if (is3d) {
    document.getElementById('tool-hint').textContent = 'Drag either 3D viewport to orbit in sync · Scroll to zoom';
  } else {
    const tools = isFields
      ? [
          ['edit-pins', 'Move', 'Drag velocity anchors/tips or vortex centers/rim dots (V).'],
          ['add-vel', 'Velocity', 'Drag inside Σ to place a velocity pin (A).'],
          ['add-vortex', 'Vortex', 'Click inside Σ to place a vortex pin ω = ∂v/∂x − ∂u/∂y (Shift for −ω) (W).'],
          ['toggle-cells', 'Cells', 'Drag across bounded chambers to add or remove them in one stroke (D).'],
        ]
      : [
          ['select', 'Move', 'Drag points, translate lines, or rotate free lines (V / Esc).'],
          ['point', 'Point', 'Place a free point, point-on-line, or crossing intersection (P).'],
          ['add-line', 'Line', 'Click or drag two points to create a dynamic Line(A, B) (L).'],
          ['parallel', 'Parallel', 'Select a line and a point in either order to construct Parallel(P, l) (G).'],
          ['perp', 'Perp', 'Select a line and a point in either order to construct Perp(P, l) (T).'],
        ];
    pillsWrap.innerHTML = '';
    for (const [id, label, tip] of tools) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tool-pill';
      btn.dataset.toolId = id;
      btn.innerHTML = `${TOOL_ICONS[id] || ''}<span>${label}</span>`;
      btn.setAttribute('aria-pressed', String(tool === id));
      btn.setAttribute('data-tip', tip);
      btn.addEventListener('click', () => {
        store.setTool(id);
        stage.clearPendingStep();
        renderToolbar();
        stage.draw();
      });
      pillsWrap.appendChild(btn);
    }
    if (prevToolFocus) pillsWrap.querySelector(`button[data-tool-id="${prevToolFocus}"]`)?.focus?.();
    document.getElementById('tool-hint').textContent = TOOL_HINTS[tool] || '';
  }

  const snapApplies = !is3d && !(isFields && (tool === 'edit-pins' || tool === 'add-vel' || tool === 'add-vortex' || tool === 'toggle-cells'));
  document.getElementById('tb-snap-wrap').hidden = !snapApplies;
  document.getElementById('tb-snap').checked = s.snapGrid;
  document.getElementById('tb-coned').checked = s.coned;
  document.getElementById('tb-coned-wrap').hidden = mode !== 'arrangements';
  document.getElementById('tb-conic').checked = s.showZieglerConic;
  document.getElementById('tb-conic-wrap').hidden = !(
    mode === 'arrangements' && (s.presetId === 'ziegler_pair' || s.showZieglerConic)
  );
  document.getElementById('tb-gen-wrap').hidden = mode !== 'arrangements';
  const pinInspBtn = document.getElementById('tb-pin-inspector');
  pinInspBtn.hidden = !isFields || is3d;
  pinInspBtn.setAttribute('aria-pressed', String(isFields && !is3d && Boolean(s.fieldSettings.showPinInspector && s.selectedPin)));
  document.getElementById('tb-view-wrap').hidden = is3d;
  document.getElementById('tb-view-fields-sec').hidden = !isFields || is3d;
  document.getElementById('tb-layer-select').value = s.fieldSettings.scalarLayer;
  document.getElementById('view-grid').checked = s.viewPrefs.showGrid;
  document.getElementById('view-axes').checked = s.viewPrefs.showAxes;
  document.getElementById('view-labels').checked = s.viewPrefs.showLabels;

  const tbPlay = document.getElementById('tb-fld-play');
  const tbReplay = document.getElementById('tb-fld-replay');
  tbPlay.hidden = !isFields;
  tbReplay.hidden = !isFields;
  tbPlay.textContent = s.fieldSettings.playing ? 'Pause' : 'Play';
  tbPlay.setAttribute('aria-pressed', String(s.fieldSettings.playing));
  document.getElementById('tb-f3d-cam-reset').hidden = !is3d;

  if (mode === 'arrangements') {
    const gSel = document.getElementById('tb-gen-select');
    gSel.innerHTML = '<option value="-1">Off</option>';
    ctxData.gens.forEach((g, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = g.isEuler ? `θ₁ (deg 1, Euler)` : `θ${idx + 1} (deg ${g.degree})`;
      gSel.appendChild(opt);
    });
    gSel.value = String(s.selectedGenIdx);
  }

  document.getElementById('canvas-deck').hidden = is3d;
  document.getElementById('fields-3d-deck').hidden = !is3d;

  const hasConstraint = s.fieldSettings.tangential || s.fieldSettings.divFree;
  const showDual2D = isFields && !is3d && hasConstraint && s.fieldSettings.compareUnconstrained && Boolean(ctxData.uncFit);
  const showCone = s.showConingPanel && !isFields;
  document.getElementById('tb-toggle-cone-view').hidden = isFields;
  document.getElementById('tb-toggle-cone-view').setAttribute('aria-pressed', String(showCone));
  document.getElementById('fld-prop-head').hidden = !showDual2D;
  document.getElementById('fld-base-slot').hidden = !showDual2D;
  document.getElementById('cone-slot').hidden = !showCone;
  const deckEl = document.getElementById('canvas-deck');
  deckEl.classList.toggle('dual-2d', showDual2D);
  deckEl.classList.toggle('single', !showCone && !showDual2D);
  if (showDual2D) {
    const parts = [];
    if (s.fieldSettings.tangential) parts.push('Tangent');
    if (s.fieldSettings.divFree) parts.push('Div-Free');
    document.getElementById('fld-prop-title').textContent = `Proposed: ${parts.join(' + ') || 'Base'}`;
    document.getElementById('fld-prop-subbadge').textContent = `dim = ${ctxData.fieldFit?.dim ?? 0}`;
    document.getElementById('fld-base-subbadge').textContent = `dim = ${ctxData.uncFit?.dim ?? 0}`;
  }
  const storyBanner = document.getElementById('fld-story-banner');
  const totPins = s.velPins.length + s.vortexPins.length;
  const showStory = showDual2D && totPins > 0 && !s.fieldSettings.isolateNullMode;
  storyBanner.hidden = !showStory;
  if (showStory) {
    const pDim = ctxData.fieldFit?.dim ?? 0;
    const bDim = ctxData.uncFit?.dim ?? 0;
    const { tangential, divFree } = s.fieldSettings;
    const claim = (tangential && divFree)
      ? 'Proposed respects the walls and preserves area; Baseline does not.'
      : tangential
        ? 'Proposed respects the walls (∇·ξ unconstrained); Baseline does not.'
        : 'Proposed preserves area (wall flux unconstrained); Baseline does not.';
    document.getElementById('fld-story-lead').textContent =
      `Same ${totPins} measurement${totPins === 1 ? '' : 's'}. ${claim}`;
    document.getElementById('fld-story-meta').textContent = `${pDim} params vs ${bDim} · Drag a pin`;
  }
  document.getElementById('fld-area-chart-wrap').hidden = !(isFields && !is3d && s.fieldSettings.showParcel && Boolean(ctxData.fieldFit));
  document.getElementById('fld-area-base-leg').hidden = !showDual2D;
  renderColorbar(stage.getHeatmapScale());

  if (s.coningSubmode === 'shi-ish' && s.presetId !== 'shi_3' && s.presetId !== 'ish_3') {
    s.coningSubmode = '3d';
  }
  const showShiIshBtn = mode === 'arrangements' && (s.presetId === 'shi_3' || s.presetId === 'ish_3');
  document.getElementById('cone-mode-shi-ish').hidden = !showShiIshBtn;
  document.getElementById('cone-mode-3d').setAttribute('aria-pressed', String(s.coningSubmode === '3d'));
  document.getElementById('cone-mode-rp2').setAttribute('aria-pressed', String(s.coningSubmode === 'rp2'));
  document.getElementById('cone-mode-shi-ish').setAttribute('aria-pressed', String(s.coningSubmode === 'shi-ish'));
}

function renderArrangementsPanels() {
  const s = store.state;
  const { analysis, lattice, gens, saito, adr } = ctxData;

  const activeCount = s.lines.filter(isLineActive).length;
  const isWeighted = Boolean(analysis.isWeighted);
  const wTotal = analysis.totalWeight ?? (activeCount + (s.coned ? 1 : 0));
  document.getElementById('arr-line-count').textContent = isWeighted
    ? `${activeCount} lines · Σm=${wTotal}`
    : `${activeCount} lines${s.points.length ? ` · ${s.points.length} pts` : ''}${s.coned ? ' + H∞' : ''}`;
  document.getElementById('btn-all-m2').hidden = isWeighted;
  document.getElementById('btn-reset-m1').hidden = !isWeighted;

  // GeoGebra Algebra View (Points + Lines with visibility marbles, definitions, live values, hover sync)
  const listEl = document.getElementById('arr-algebra-list');
  listEl.innerHTML = '';

  for (const pt of s.points) {
    const row = document.createElement('div');
    row.className = `point-row${pt.id === s.selectedPointId ? ' selected' : ''}${pt.active && pt.defined !== false ? '' : ' inactive'}`;
    row.dataset.objType = 'point';
    row.dataset.objId = String(pt.id);

    const left = document.createElement('div');
    left.className = 'line-row-left';

    const marble = document.createElement('button');
    marble.type = 'button';
    marble.className = `marble-btn${pt.active ? '' : ' hidden'}`;
    marble.style.color = pt.kind === 'intersection' ? '#475569' : pt.locked ? '#334155' : '#1d4ed8';
    marble.setAttribute('aria-label', `Toggle visibility of ${pt.label}`);
    marble.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => {
        const p = st.points.find((x) => x.id === pt.id);
        if (p) p.active = !p.active;
      });
      recompute();
    });

    const lbl = document.createElement('span');
    lbl.className = 'obj-label';
    lbl.textContent = pt.label;

    const eq = document.createElement('span');
    eq.className = 'line-row-eq';
    const def = formatPointDefinition(pt, s.lines);
    eq.textContent = def ? `${def} = ${formatPointCoords(pt)}` : `= ${formatPointCoords(pt)}`;

    left.append(marble, lbl, eq);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'btn ghost small';
    del.style.padding = '1px 5px';
    del.textContent = '×';
    del.setAttribute('aria-label', `Delete ${pt.label}`);
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => {
        st.points = st.points.filter((x) => x.id !== pt.id);
        if (st.selectedPointId === pt.id) st.selectedPointId = null;
      });
      recompute();
    });

    row.append(left, del);
    row.setAttribute('role', 'button');
    row.tabIndex = 0;
    row.addEventListener('mouseenter', () => { s.hoveredObject = { type: 'point', id: pt.id }; stage.draw(); coningView.draw(); });
    row.addEventListener('mouseleave', () => { s.hoveredObject = null; stage.draw(); coningView.draw(); });
    row.addEventListener('click', () => { s.selectedPointId = pt.id; s.selectedLineId = null; renderAll(); });
    row.addEventListener('keydown', (e) => {
      if (e.target !== row) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        s.selectedPointId = pt.id;
        s.selectedLineId = null;
        renderAll();
      }
    });
    row.addEventListener('dblclick', (e) => {
      if (pt.kind === 'free') openInlineEditor({ type: 'point', id: pt.id, clientX: e.clientX, clientY: e.clientY });
    });
    listEl.appendChild(row);
  }

  s.lines.forEach((l, idx) => {
    const row = document.createElement('div');
    row.className = `line-row${l.id === s.selectedLineId ? ' selected' : ''}${isLineActive(l) ? '' : ' inactive'}`;
    row.dataset.objType = 'line';
    row.dataset.objId = String(l.id);

    const left = document.createElement('div');
    left.className = 'line-row-left';

    const marble = document.createElement('button');
    marble.type = 'button';
    marble.className = `marble-btn${l.active ? '' : ' hidden'}`;
    marble.style.color = LINE_PALETTE[idx % LINE_PALETTE.length];
    marble.setAttribute('aria-label', `Toggle ${l.label}`);
    marble.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => {
        const target = st.lines.find((x) => x.id === l.id);
        if (target) target.active = !target.active;
      });
      recompute();
    });

    const mult = getLineMultiplicity(l);
    const lbl = document.createElement('span');
    lbl.className = 'obj-label';
    lbl.textContent = mult >= 2 ? `${l.label}${toSuperscript(mult)}:` : `${l.label}:`;

    const eq = document.createElement('span');
    eq.className = 'line-row-eq';
    const def = formatLineDefinition(l, s.points, s.lines);
    eq.textContent = l.defined === false ? 'undefined' : (def ? `${def} · ${formatLineEq(l)}` : formatLineEq(l));

    left.append(marble, lbl, eq);

    const multBtn = document.createElement('button');
    multBtn.type = 'button';
    multBtn.className = `mult-pill${mult >= 2 ? ' weighted' : ''}`;
    multBtn.textContent = `×${mult}`;
    multBtn.setAttribute('data-tip', `Multiplicity m(${l.label}) = ${mult}. Click: +1 (wraps 9→1), Shift+Click: −1.`);
    multBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => {
        const target = st.lines.find((x) => x.id === l.id);
        if (!target) return;
        const cur = getLineMultiplicity(target);
        target.multiplicity = e.shiftKey ? Math.max(1, cur - 1) : (cur >= 9 ? 1 : cur + 1);
      });
      recompute();
    });

    const nPts = analysis.crossingsByLineId.get(l.id)?.length ?? 0;
    const badge = document.createElement('span');
    badge.className = 'line-r-badge';
    badge.textContent = isLineActive(l) ? `${nPts + (s.coned ? 1 : 0)}` : 'off';
    badge.setAttribute('data-tip', `Restriction size |Aᴴ| (${nPts} finite${s.coned ? ' + 1 on H∞' : ''}).`);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'btn ghost small';
    del.style.padding = '1px 5px';
    del.textContent = '×';
    del.setAttribute('aria-label', `Delete ${l.label}`);
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => {
        st.lines = st.lines.filter((x) => x.id !== l.id);
        if (st.selectedLineId === l.id) st.selectedLineId = st.lines[0]?.id ?? null;
      });
      recompute();
    });

    row.append(left, multBtn, badge, del);
    row.setAttribute('role', 'button');
    row.tabIndex = 0;
    const selectThisLine = () => {
      s.selectedLineId = l.id;
      s.selectedPointId = null;
      ctxData.adr = analyzeAdditionDeletion(s.lines, l.id, { coned: s.coned, infMultiplicity: s.infMultiplicity, maxDegree: 6 });
      renderAll();
    };
    row.addEventListener('mouseenter', () => { s.hoveredObject = { type: 'line', id: l.id }; stage.draw(); coningView.draw(); });
    row.addEventListener('mouseleave', () => { s.hoveredObject = null; stage.draw(); coningView.draw(); });
    row.addEventListener('click', selectThisLine);
    row.addEventListener('keydown', (e) => {
      if (e.target !== row) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectThisLine();
      }
    });
    row.addEventListener('dblclick', (e) => openInlineEditor({ type: 'line', id: l.id, clientX: e.clientX, clientY: e.clientY }));
    listEl.appendChild(row);
  });

  // Explicit H∞: z = 0 row at bottom of Algebra View
  const infMult = Math.max(1, Math.min(9, Math.trunc(s.infMultiplicity ?? 1)));
  const hinfRow = document.createElement('div');
  hinfRow.className = `line-row hinf-row${s.coned ? '' : ' inactive'}`;
  const hinfLeft = document.createElement('div');
  hinfLeft.className = 'line-row-left';
  const hinfMarble = document.createElement('button');
  hinfMarble.type = 'button';
  hinfMarble.className = `marble-btn${s.coned ? '' : ' hidden'}`;
  hinfMarble.style.color = '#006d66';
  hinfMarble.setAttribute('aria-label', 'Toggle H∞ (coning)');
  hinfMarble.addEventListener('click', (e) => {
    e.stopPropagation();
    store.commit((st) => { st.coned = !st.coned; });
    recompute();
  });
  const hinfLbl = document.createElement('span');
  hinfLbl.className = 'obj-label';
  hinfLbl.textContent = infMult >= 2 ? `H∞${toSuperscript(infMult)}:` : 'H∞:';
  const hinfEq = document.createElement('span');
  hinfEq.className = 'line-row-eq';
  hinfEq.textContent = 'z = 0 (at infinity)';
  hinfLeft.append(hinfMarble, hinfLbl, hinfEq);

  const hinfMultBtn = document.createElement('button');
  hinfMultBtn.type = 'button';
  hinfMultBtn.className = `mult-pill${s.coned && infMult >= 2 ? ' weighted' : ''}`;
  hinfMultBtn.textContent = `×${infMult}`;
  hinfMultBtn.setAttribute('data-tip', 'Multiplicity of the hyperplane at infinity H∞: z = 0. Click: +1 (enables coning), Shift+Click: −1.');
  hinfMultBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    store.commit((st) => {
      const cur = Math.max(1, Math.min(9, Math.trunc(st.infMultiplicity ?? 1)));
      st.infMultiplicity = e.shiftKey ? Math.max(1, cur - 1) : (cur >= 9 ? 1 : cur + 1);
      if (!e.shiftKey) st.coned = true;
    });
    recompute();
  });
  hinfRow.append(hinfLeft, hinfMultBtn);
  listEl.appendChild(hinfRow);

  syncAlgebraHoverClasses();

  // Addition–Deletion–Restriction Panel
  const adrEl = document.getElementById('adr-panel');
  if (!adr) {
    adrEl.innerHTML = '<div class="adr-chi">Select a line on the canvas or Algebra view to inspect (A′, A, Aᴴ).</div>';
  } else {
    const tMult = getLineMultiplicity(adr.targetLine);
    const verdictCls = (adr.terao.freeAddition || adr.terao.freeDeletion || adr.abeDivision.divides)
      ? 'free' : (adr.terao.spogFromFree ? 'spog' : '');
    let verdictText = '';
    if (adr.isMultStep) {
      verdictText = `Multiplicity step ${adr.stepLabel}: (A, m−δ_H) is ${adr.saitoAprime.classification} (${adr.saitoAprime.degrees.join(',')}) · (A, m) is ${adr.saitoA.classification} (${adr.saitoA.degrees.join(',')}).`;
    } else if (adr.abeDivision.divides) {
      verdictText = `Abe's Division: (t − ${adr.abeDivision.root}) | χ(A, t) certifies A is Free.`;
    } else if (adr.terao.freeAddition) {
      verdictText = `Terao Free Addition: |Aᴴ|−1 = ${adr.kRestr} ∈ exp(A′) = (${adr.saitoAprime.degrees.slice(1).join(', ')}).`;
    } else if (adr.terao.freeDeletion) {
      verdictText = `Terao Free Deletion: |Aᴴ|−1 = ${adr.kRestr} ∈ exp(A) = (${adr.saitoA.degrees.slice(1).join(', ')}).`;
    } else if (adr.terao.spogFromFree) {
      verdictText = `A′ is Free (${adr.saitoAprime.degrees.join(',')}), but |Aᴴ|−1 = ${adr.kRestr} misses exp(A′) → A becomes SPOG!`;
    } else {
      verdictText = `A′: ${adr.saitoAprime.classification} (${adr.saitoAprime.degrees.join(',')}) · A: ${adr.saitoA.classification} (${adr.saitoA.degrees.join(',')}).`;
    }
    document.getElementById('btn-toggle-selected-line').textContent = adr.isTargetActive ? 'Hide H' : 'Show H';

    const zExp = adr.ziegler?.exponents || [0, 0];
    const yoshNote = adr.yoshinagaDefect !== null
      ? ` · Yoshinaga defect = ${adr.yoshinagaDefect}${adr.yoshinagaDefect === 0 ? ' (Free!)' : ''}`
      : '';
    const tLabel = escapeHtml(tMult >= 2 ? `${adr.targetLine.label}${toSuperscript(tMult)}` : adr.targetLine.label);
    const tEq = escapeHtml(formatLineEq(adr.targetLine));
    const chiLine = adr.isMultStep
      ? 'Multiplicity step preserves underlying lattice: χ(A, t) = χ(A′, t)'
      : `χ(A)=χ(A′)−χ(Aᴴ) ${adr.chiIdentityHolds ? '✓' : '✗'}${yoshNote}`;
    adrEl.innerHTML = `
      <div class="adr-line-title">H: ${tLabel} (${tEq}) ${adr.isTargetActive ? `· ${adr.stepLabel}` : '(inactive)'}</div>
      <div class="adr-grid">
        <div class="adr-box" data-tip="Total flats in restriction Aᴴ = A ∩ H.">
          <div class="k">|Aᴴ| (${adr.hasInfinityPoint ? 'incl. ∞' : 'finite'})</div>
          <div class="v">${adr.restrictionSize} (${adr.finiteRestrictionPoints.length}${adr.hasInfinityPoint ? '+∞' : ''})</div>
        </div>
        <div class="adr-box" data-tip="Exponents of the rank-2 Ziegler multirestriction (Aᴴ, mᴴ) on H.">
          <div class="k">exp(Aᴴ, mᴴ)</div>
          <div class="v">(${zExp.join(', ')})</div>
        </div>
        <div class="adr-box" data-tip="${adr.isMultStep ? 'Multiplicity step keeps affine chambers unchanged.' : 'Affine chambers gained by adding H: ΔC = 1 + |Aᴴ_fin|.'}">
          <div class="k">${adr.isMultStep ? 'Σm step' : 'ΔC_aff'}</div>
          <div class="v">${adr.isMultStep ? `${adr.totalWeightAprime}→${adr.totalWeightA}` : `+${adr.affDelta}`}</div>
        </div>
      </div>
      <div class="adr-verdict ${verdictCls}">${escapeHtml(verdictText)}</div>
      <div class="adr-chi" data-tip="Ziegler multirestriction exponents and Deletion–Restriction identity check over Q.">
        ${chiLine}
      </div>
    `;
  }

  // Bottom Derivations & Saito
  if (lattice && saito) {
    const badge = document.getElementById('arr-status-badge');
    badge.className = `status-badge ${saito.classification}`;
    badge.textContent = saito.isFree
      ? (saito.isWeighted ? 'Free (weighted)' : 'Free')
      : saito.isSpog
        ? 'SPOG (pd = 1)'
        : saito.classification === 'undetermined'
          ? 'Undetermined'
          : 'Non-free';
    const mdr = gens.find((g) => !g.isEuler)?.degree ?? '> 6';
    const supportCount = ctxData.planeMap ? ctxData.planeMap.length : (s.lines.filter(isLineActive).length + (s.coned ? 1 : 0));
    const planeLabel = saito.isWeighted ? `|A|=${supportCount}, Σm=${saito.totalWeight}` : `${ctxData.planeMap ? ctxData.planeMap.filter((p) => !p.isInfinity).length : s.lines.filter(isLineActive).length}${s.coned ? ' + H∞' : ''}`;
    const clsLabel = saito.isFree ? (saito.isWeighted ? 'Free (weighted)' : 'Free') : saito.isSpog ? 'SPOG (pd = 1)' : saito.classification === 'undetermined' ? 'Undetermined' : 'Non-free';
    document.getElementById('arr-verdict-headline').textContent =
      `${clsLabel} · degrees (${saito.degrees.join(', ')}) · mdr = ${mdr} · ${planeLabel}`;
    document.getElementById('arr-cert-summary').textContent =
      `Generators (${gens.length}) & Saito certificate`;
    document.getElementById('arr-stats').innerHTML = [
      [saito.isWeighted ? 'Planes / Σm' : '|Planes|', planeLabel, 'Active central hyperplanes in Q³ and total divisor weight Σm(H).'],
      ['Chambers C_aff', `${analysis.chamberCount} (${analysis.boundedCount} bdd)`, 'Exact affine chamber count and bounded count |χ_aff(1)|.'],
      ['χ(A, t)', formatChiPolynomial(lattice.chi), 'Characteristic polynomial of the central arrangement in Q³.'],
      ['mdr(A)', String(mdr), 'Least degree of a non-Euler logarithmic derivation (Ziegler conic jump: 5 ↔ 6).'],
    ].map(([k, v, tip]) => `<div class="stat-box" data-tip="${tip}"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

    const genListEl = document.getElementById('arr-gens-list');
    genListEl.innerHTML = '';
    gens.forEach((g, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `gen-item${idx === s.selectedGenIdx ? ' selected' : ''}`;
      btn.textContent = `θ${idx + 1} [d=${g.degree}${g.isEuler ? ', Euler' : ''}]: (${g.polys.map((p) => polyToString(p)).join(', ')})`;
      btn.addEventListener('click', () => { s.selectedGenIdx = idx; renderToolbar(); renderArrangementsPanels(); stage.draw(); });
      genListEl.appendChild(btn);
    });

    const saitoBox = document.getElementById('arr-saito-box');
    const qLbl = saito.isWeighted ? `Q_m` : `Q(A)`;
    const wLbl = saito.isWeighted ? `|m|` : `|A|`;
    if (saito.isFree) saitoBox.textContent = `Saito certified: Σdᵢ = ${saito.sumDeg} = ${wLbl}, det M / ${qLbl} = ${saito.detQuotient} ∈ Q×`;
    else if (saito.scaledMinors) saitoBox.textContent = `Signed cofactors / ${qLbl} = [${saito.scaledMinors.join(', ')}]`;
    else saitoBox.textContent = `${gens.length} minimal generators through degree ${gens.at(-1)?.degree ?? 6}.`;

    renderHasseSVG();
  }
}

function renderHasseSVG() {
  const wrap = document.getElementById('arr-hasse-wrap');
  const lattice = ctxData.lattice;
  const planeMap = ctxData.planeMap;
  if (!lattice) return;

  const flats = lattice.flats;
  const byRank = [[], [], [], []];
  for (const f of flats) byRank[f.rank]?.push(f);
  const staggerR2 = byRank[2].length > 10;
  const H = staggerR2 ? 248 : 214;
  const maxRow = staggerR2 ? Math.ceil(byRank[2].length / 2) : Math.max(byRank[1].length, byRank[2].length, 1);
  const W = Math.max(360, 32 + 34 * (maxRow + 1));
  const yLevels = staggerR2 ? [218, 166, 94, 24] : [186, 132, 76, 24];
  const pos = new Map();
  for (let r = 0; r <= 3; r++) {
    const row = byRank[r];
    row.forEach((f, idx) => {
      if (r === 2 && staggerR2) {
        const half = Math.ceil(row.length / 2);
        const subIdx = idx < half ? idx : idx - half;
        const subLen = idx < half ? half : row.length - half;
        pos.set(f.id, { x: ((subIdx + 1) / (subLen + 1)) * (W - 28) + 14, y: idx < half ? yLevels[2] + 18 : yLevels[2] - 18 });
      } else {
        pos.set(f.id, { x: ((idx + 1) / (row.length + 1)) * (W - 28) + 14, y: yLevels[r] });
      }
    });
  }

  const labelForPlane = (pIdx) => {
    const meta = planeMap?.[pIdx];
    if (!meta) return String(pIdx + 1);
    if (meta.isInfinity) return '∞';
    const ln = store.state.lines.find((l) => l.id === meta.lineId);
    return ln?.label || String(pIdx + 1);
  };

  let edgesSvg = '';
  for (const f of flats) {
    const p1 = pos.get(f.id);
    for (const cid of f.children) {
      const p2 = pos.get(cid);
      edgesSvg += `<line class="hasse-edge" data-from="${f.id}" data-to="${cid}" x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="#cbd5d3" stroke-width="1"/>`;
    }
  }

  const colors = ['#50656e', '#006d66', '#18566c', '#a9441d'];
  let nodesSvg = '';
  for (const f of flats) {
    const p = pos.get(f.id);
    const lbl = f.rank === 0 ? '0̂' : f.planes.map(labelForPlane).join(',');
    const rawTip = f.rank === 0 ? 'Ambient space R³ (μ = 1)' : `Flat {${lbl}} · rank ${f.rank} · μ = ${f.mu}`;
    const tip = escapeHtml(rawTip);
    nodesSvg += `<g class="hasse-node" data-fid="${f.id}" tabindex="0" role="button" aria-label="${tip}" data-tip="${tip}" style="cursor:pointer">
      <circle cx="${p.x}" cy="${p.y}" r="9.5" fill="#fff" stroke="${colors[f.rank]}" stroke-width="1.6"/>
      <text x="${p.x}" y="${p.y + 3}" text-anchor="middle" font-size="8" font-weight="700" fill="#172f39">${f.mu}</text>
    </g>`;
  }

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="min-width:${Math.min(W, 560)}px">${edgesSvg}${nodesSvg}</svg>`;
  const updateHl = () => {
    const fid = store.state.hoverFlatId !== null ? store.state.hoverFlatId : store.state.pinnedFlatId;
    for (const n of wrap.querySelectorAll('.hasse-node')) n.classList.toggle('is-active', Number(n.dataset.fid) === fid);
    for (const e of wrap.querySelectorAll('.hasse-edge')) e.classList.toggle('is-active', fid !== null && (Number(e.dataset.from) === fid || Number(e.dataset.to) === fid));
  };
  for (const n of wrap.querySelectorAll('.hasse-node')) {
    const fid = Number(n.dataset.fid);
    n.addEventListener('mouseenter', () => { store.state.hoverFlatId = fid; updateHl(); stage.draw(); coningView.draw(); });
    n.addEventListener('mouseleave', () => { store.state.hoverFlatId = null; updateHl(); stage.draw(); coningView.draw(); });
    const pin = () => { store.state.pinnedFlatId = store.state.pinnedFlatId === fid ? null : fid; updateHl(); stage.draw(); coningView.draw(); };
    n.addEventListener('click', pin);
    n.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pin(); } });
  }
  updateHl();
}

let activeChamberSliderGesture = false;

function renderChambersStatsAndStrip(a) {
  const s = store.state;
  const boundLabel = a.isExactMinimum ? 'Exact min' : 'Certified lower bound';
  const boundNote = a.isExactMinimum
    ? `Exact minimum certified (${a.fourDoubleExact !== null ? 'B₂/non-B₂ theorem' : a.n3Exact !== null ? '3-direction formula' : 'bound matches current count'}).`
    : `Subarrangement ≥ ${a.subBound}, Ceiling (q=${a.qBound}) ≥ ${a.ceilBound}.`;
  document.getElementById('ch-verdict-headline').textContent =
    `${a.maxChambers} max − ${a.omega} saved = ${a.chamberCount} chambers (${a.boundedCount} bounded) · ${boundLabel}: ${a.certifiedLower}`;
  document.getElementById('ch-stats').innerHTML = [
    ['Chambers C', `${a.chamberCount} (${a.boundedCount} bdd)`, 'Total affine chambers and bounded polygons inside R².'],
    [boundLabel, `${a.certifiedLower}`, boundNote],
    ['Generic max', `${a.maxChambers}`, 'Maximum chambers when all crossings are simple (k = 2).'],
    ['Reduction ω', `${a.omega}`, 'ω = C_max − C = Σ C(k−1, 2) p_k saved by triple+ crossings.'],
  ].map(([k, v, tip]) => `<div class="stat-box" data-tip="${tip}"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

  const pChips = document.getElementById('ch-profile-chips');
  pChips.innerHTML = '';
  for (const [k, v] of [...a.profile.entries()].sort((x, y) => x[0] - y[0])) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'profile-chip';
    chip.textContent = `p${k} = ${v}`;
    chip.setAttribute('data-tip', `Hover to highlight all ${v} multiplicity-${k} crossing${v === 1 ? '' : 's'} on the canvas.`);
    chip.addEventListener('mouseenter', () => stage.setHighlightMultiplicity(k));
    chip.addEventListener('mouseleave', () => stage.setHighlightMultiplicity(null));
    chip.addEventListener('focus', () => stage.setHighlightMultiplicity(k));
    chip.addEventListener('blur', () => stage.setHighlightMultiplicity(null));
    pChips.appendChild(chip);
  }

  const strip = document.getElementById('ch-count-strip');
  const reachedLabel = document.getElementById('ch-reached-label');
  const showImp25 = a.fourDoubleExact === 26;
  const lo = showImp25 ? 25 : a.certifiedLower;
  const hi = a.maxChambers;
  if (hi - lo <= 18) {
    let html = '', valid = 0, hit = 0;
    for (let c = lo; c <= hi; c++) {
      const isImp = showImp25 && c === 25;
      if (!isImp) { valid++; if (s.reachedChamberCounts.has(c)) hit++; }
      const cls = isImp ? 'impossible' : c === a.chamberCount ? 'current' : s.reachedChamberCounts.has(c) ? 'reached' : '';
      html += `<span class="count-pill ${cls}" data-tip="${isImp ? 'Certified impossible for non-B₂ directions' : s.reachedChamberCounts.has(c) ? 'Reached!' : 'Drag lines to try reaching this count'}">${c}</span>`;
    }
    strip.innerHTML = html;
    reachedLabel.textContent = `${hit} / ${valid} reached`;
  } else {
    strip.innerHTML = '';
    reachedLabel.textContent = `${s.reachedChamberCounts.size} tried`;
  }
}

function renderChambersPanels() {
  const s = store.state;
  const a = ctxData.analysis;
  const badge = document.getElementById('ch-b2-badge');
  if (a.fourDoubleExact !== null) {
    badge.className = `status-badge ${a.b2 ? 'free' : 'spog'}`;
    badge.textContent = a.b2 ? 'B₂ · Min 25' : 'Non-B₂ · Min 26';
  } else {
    badge.className = 'status-badge';
    badge.textContent = `${a.families.length} dirs`;
  }
  document.getElementById('ch-m-vec').textContent = `m = (${a.m.join(',')})`;

  // Preserve the active range slider DOM node while dragging or stepping via keyboard.
  if (!activeChamberSliderGesture) {
    const listEl = document.getElementById('ch-offset-list');
    const prevFocusedLineId = listEl.contains(document.activeElement) ? document.activeElement.dataset.lineId : null;
    listEl.innerHTML = '';
    a.families.forEach((fam, fIdx) => {
      const box = document.createElement('div');
      box.className = 'offset-group';
      const col = LINE_PALETTE[fIdx % LINE_PALETTE.length];
      const head = document.createElement('div');
      head.className = 'offset-group-head';
      const famLabel = document.createElement('span');
      famLabel.style.color = col;
      famLabel.textContent = `(${fam.a}, ${fam.b})·x = c`;

      const multCtrls = document.createElement('span');
      multCtrls.className = 'fam-mult-controls';
      const minusBtn = document.createElement('button');
      minusBtn.type = 'button';
      minusBtn.className = 'fam-mult-btn';
      minusBtn.textContent = '−';
      minusBtn.setAttribute('aria-label', `Remove parallel line from direction (${fam.a}, ${fam.b})`);
      minusBtn.setAttribute('data-tip', 'Remove one parallel translate from this direction family.');
      minusBtn.addEventListener('click', () => {
        store.commit((st) => {
          st.lines = removeParallelTranslate(st.lines, fam.a, fam.b);
          if (st.selectedLineId !== null && !st.lines.some((l) => l.id === st.selectedLineId)) {
            st.selectedLineId = st.lines[0]?.id ?? null;
          }
        });
        recompute();
      });
      const mTxt = document.createElement('span');
      mTxt.textContent = `m=${fam.lines.length}`;
      const plusBtn = document.createElement('button');
      plusBtn.type = 'button';
      plusBtn.className = 'fam-mult-btn';
      plusBtn.textContent = '+';
      plusBtn.setAttribute('aria-label', `Add parallel line to direction (${fam.a}, ${fam.b})`);
      plusBtn.setAttribute('data-tip', 'Add a new parallel translate to this direction family.');
      plusBtn.addEventListener('click', () => {
        store.commit((st) => {
          const id = st.nextLineId++;
          const lbl = nextLineLabel(st.lines);
          st.lines = addParallelTranslate(st.lines, fam.a, fam.b, id);
          const added = st.lines.find((l) => l.id === id);
          if (added) added.label = lbl;
        });
        recompute();
      });
      multCtrls.append(minusBtn, mTxt, plusBtn);
      head.append(famLabel, multCtrls);
      box.appendChild(head);
      fam.lines.forEach((fl, lIdx) => {
        const row = document.createElement('div');
        row.className = 'offset-slider-item';
        const lbl = document.createElement('span'); lbl.textContent = `c${fIdx + 1},${lIdx + 1}`;
        const sl = document.createElement('input');
        sl.type = 'range';
        const maxBound = Math.max(3.5, Math.ceil(Math.abs(fl.cf) + 0.5));
        const offHalfGrid = Math.abs(fl.cf * 2 - Math.round(fl.cf * 2)) > 1e-9;
        const stepNum = (!s.snapGrid || offHalfGrid) ? 0.05 : 0.5;
        sl.min = String(-maxBound);
        sl.max = String(maxBound);
        sl.step = String(stepNum);
        sl.value = String(fl.cf);
        sl.dataset.lineId = String(fl.id);
        sl.setAttribute('aria-label', `Offset c${fIdx + 1},${lIdx + 1} for direction (${fam.a}, ${fam.b})`);
        const val = document.createElement('span'); val.textContent = formatFracClean(fl.c);
        sl.addEventListener('input', () => {
          if (!activeChamberSliderGesture) {
            activeChamberSliderGesture = true;
            store.beginGesture();
          }
          const line = s.lines.find((x) => x.id === fl.id);
          if (!line) return;
          line.kind = 'eq';
          const denom = stepNum === 0.5 ? 2 : 20;
          line.c = new Frac(BigInt(Math.round(Number(sl.value) * denom)), BigInt(denom));
          val.textContent = formatFracClean(line.c);
          recompute({ deferAlgebra: true });
        });
        const finishGesture = () => {
          if (!activeChamberSliderGesture) return;
          activeChamberSliderGesture = false;
          store.endGesture();
          recompute();
        };
        sl.addEventListener('change', finishGesture);
        sl.addEventListener('pointercancel', finishGesture);
        sl.addEventListener('blur', finishGesture);
        row.append(lbl, sl, val);
        box.appendChild(row);
      });
      listEl.appendChild(box);
    });
    if (prevFocusedLineId) {
      const target = listEl.querySelector(`input[data-line-id="${prevFocusedLineId}"]`);
      if (target) target.focus();
    }
  }

  renderChambersStatsAndStrip(a);
}

function renderFieldsPanels() {
  const s = store.state;
  const fs = s.fieldSettings;
  const complex = ctxData.complex;
  const fit = ctxData.fieldFit;

  document.getElementById('fld-tangential').checked = fs.tangential;
  document.getElementById('fld-divfree').checked = fs.divFree;
  const hasConstraint = fs.tangential || fs.divFree;
  const cmpChk = document.getElementById('fld-compare-unc');
  cmpChk.checked = fs.compareUnconstrained;
  cmpChk.disabled = !hasConstraint;
  document.getElementById('fld-compare-wrap').style.opacity = hasConstraint ? '1' : '0.52';
  document.getElementById('fld-show-piv').checked = fs.showPivGrid;
  document.getElementById('fld-show-particles').checked = fs.showParticles;
  document.getElementById('fld-show-parcel').checked = fs.showParcel;
  document.getElementById('fld-degree').value = String(fs.degree);
  document.getElementById('fld-deg-val').textContent = String(fs.degree);

  const hasSeams = Boolean(complex?.interiorEdgeCount > 0);
  document.getElementById('fld-smooth-hint').textContent = hasSeams ? '' : '(no seams)';
  for (const btn of document.querySelectorAll('#fld-smooth-group button')) {
    btn.disabled = !hasSeams;
    btn.setAttribute('aria-pressed', String(Number(btn.dataset.smooth) === fs.smoothness));
  }
  const lostNote = ctxData.lostChamberCount > 0 ? ` · ${ctxData.lostChamberCount} dropped` : '';
  document.getElementById('fld-cell-summary').textContent = complex?.cells.length
    ? `${complex.cells.length} cell${complex.cells.length === 1 ? '' : 's'} · ${complex.interiorEdgeCount} seam${complex.interiorEdgeCount === 1 ? '' : 's'}${lostNote}`
    : 'Empty Σ';
  document.getElementById('fld-dim-badge').textContent = fit ? `dim = ${fit.dim}` : 'dim = 0';

  const totalPins = s.velPins.length + s.vortexPins.length;
  const activePins = fit ? (fit.activeVelCount + fit.activeVortCount) : totalPins;
  const outPins = Math.max(0, totalPins - activePins);
  const outNote = outPins > 0 ? ` · ${outPins} outside Σ` : '';
  document.getElementById('fld-pin-summary').textContent = totalPins
    ? `${s.velPins.length} vel · ${s.vortexPins.length} vortex${outNote}`
    : 'No pins';
  document.getElementById('fld-pin-count-inline').textContent = totalPins
    ? `${totalPins} pin${totalPins === 1 ? '' : 's'}${outNote}`
    : '0 pins';
  document.getElementById('fld-clear-pins').disabled = totalPins === 0;
  document.getElementById('fld-adv-badge').textContent = fit && fit.nullity > 0 ? `${fit.nullity} free` : 'unique';

  // Toggleable Selected Pin numeric editor
  let selObj = null;
  let selIdx = -1;
  if (s.selectedPin) {
    const list = s.selectedPin.kind === 'vel' ? s.velPins : s.vortexPins;
    selIdx = list.findIndex((p) => p.id === s.selectedPin.id);
    if (selIdx >= 0) selObj = list[selIdx];
    else s.selectedPin = null;
  }
  const showInsp = Boolean(fs.showPinInspector && selObj);
  document.getElementById('fld-pin-inspector').hidden = !showInsp;
  document.getElementById('tb-pin-inspector').setAttribute('aria-pressed', String(showInsp));
  if (showInsp) {
    setInputValIfUnfocused(document.getElementById('pin-insp-x'), selObj.x.toFixed(2));
    setInputValIfUnfocused(document.getElementById('pin-insp-y'), selObj.y.toFixed(2));
    const velFields = document.getElementById('pin-insp-vel-fields');
    const vortFields = document.getElementById('pin-insp-vort-fields');
    if (s.selectedPin.kind === 'vel') {
      document.getElementById('pin-insp-title').textContent = `Velocity pin #${selIdx + 1}`;
      velFields.hidden = false;
      vortFields.hidden = true;
      setInputValIfUnfocused(document.getElementById('pin-insp-u'), selObj.u.toFixed(2));
      setInputValIfUnfocused(document.getElementById('pin-insp-v'), selObj.v.toFixed(2));
      const spd = Math.hypot(selObj.u, selObj.v);
      const deg = Math.round((Math.atan2(selObj.v, selObj.u) * 180) / Math.PI);
      document.getElementById('pin-insp-polar').textContent = `|v| = ${spd.toFixed(2)} · ${deg}°`;
    } else {
      document.getElementById('pin-insp-title').textContent = `Vortex pin #${selIdx + 1}`;
      velFields.hidden = true;
      vortFields.hidden = false;
      setInputValIfUnfocused(document.getElementById('pin-insp-omega'), selObj.omega.toFixed(2));
      setInputValIfUnfocused(document.getElementById('pin-insp-omega-range'), String(Math.max(-15, Math.min(15, selObj.omega))));
    }
  }

  // Unpinned flow modes card (smooth, RMS-normalized nullspace eddies)
  const kerCard = document.getElementById('fld-kernel-card');
  if (fit && fit.nullity > 0) {
    kerCard.hidden = false;
    document.getElementById('fld-nullity-badge').textContent = `${fit.nullity} free DOF${fit.nullity === 1 ? '' : 's'}`;
    document.getElementById('fld-dof-note').textContent =
      `Pins fix ${fit.rank} of ${fit.dim} DOFs — vary remaining flow without altering pins${fit.truncatedNullspace ? ' (from first 32 modes)' : ''}:`;
    const labels = fit.nullity === 1
      ? ['Mode 1 (free swirl)']
      : ['Mode 1 (smoothest)', 'Mode 2 (smoothest)', 'Mode 3 (smoothest)'];
    const weights = Array.isArray(fs.freeWeights) ? fs.freeWeights : [0, 0, 0];
    const modeCount = fit.freeModeCount ?? Math.min(fit.nullity, 3);
    for (let j = 0; j < 3; j++) {
      const row = document.getElementById(`fld-free-row-${j}`);
      const show = j < modeCount;
      row.hidden = !show;
      if (show) {
        document.getElementById(`fld-free-lbl-${j}`).textContent = labels[j];
        const w = Number(weights[j] || 0);
        document.getElementById(`fld-free-w${j}`).value = String(w);
        document.getElementById(`fld-free-val-${j}`).textContent = w.toFixed(2);
      }
    }
    document.getElementById('fld-isolate-null').checked = Boolean(fs.isolateNullMode);
  } else {
    kerCard.hidden = true;
  }

  renderFieldsStatsOnly();
}

function ensurePairedFieldStatsDOM() {
  const stats = document.getElementById('fld-stats');
  if (stats.dataset.built === '1') return;
  const defs = [
    ['rmse', 'Pin RMSE', 'Root-mean-square residual across active velocity and vortex pins.'],
    ['leak', 'Max wall |ξ·n|', 'Maximum normal velocity leakage along exterior walls ∂Σ.'],
    ['div', 'Mean |∇·ξ|', 'Mean absolute divergence sampled inside Σ.'],
    ['area', 'Parcel A(t)/A₀ · esc', 'Area ratio of the advected polygon (1.000 = area-preserving) and tracer wall escapes.'],
  ];
  stats.innerHTML = defs.map(([key, label, tip]) => (
    `<div class="stat-box paired-stat" data-tip="${tip}">` +
    `<div class="stat-label">${label}</div>` +
    `<div class="stat-pair"><span class="paired-prop" id="fld-p-${key}">—</span><span class="paired-base" id="fld-b-${key}" hidden></span></div>` +
    `</div>`
  )).join('');
  stats.dataset.built = '1';
}

function updateFieldsLiveTelemetry() {
  const fit = ctxData.fieldFit;
  if (!fit) return;
  ensurePairedFieldStatsDOM();
  const tel = ctxData.escapeStats2D || stage.getFieldTelemetry();
  const pArea = document.getElementById('fld-p-area');
  const bArea = document.getElementById('fld-b-area');
  if (pArea) pArea.textContent = `Prop: ${tel.propAreaRatio.toFixed(3)} · ${tel.propEscapes} esc`;
  if (bArea) {
    if (ctxData.uncFit) {
      bArea.hidden = false;
      bArea.textContent = `Base: ${tel.baseAreaRatio.toFixed(3)} · ${tel.baseEscapes} esc`;
    } else {
      bArea.hidden = true;
    }
  }
}

function renderFieldsStatsOnly() {
  const fit = ctxData.fieldFit;
  const unc = ctxData.uncFit;
  const badge = document.getElementById('fld-status-badge');
  const jumps = document.getElementById('fld-jumps');
  if (!fit) {
    badge.className = 'status-badge';
    badge.textContent = 'Select cells';
    document.getElementById('fld-stats').innerHTML = '';
    delete document.getElementById('fld-stats').dataset.built;
    jumps.innerHTML = '';
    return;
  }
  let regime;
  let badgeCls = 'free';
  if (fit.numEqs === 0) {
    regime = `No pins · ${fit.nullity} free DOF${fit.nullity === 1 ? '' : 's'}`;
    badgeCls = 'spog';
  } else if (fit.isolatedNull) {
    regime = 'Isolated null mode (0 at pins)';
    badgeCls = 'spog';
  } else if (fit.nullity > 0 && fit.rmse < 1e-6) {
    regime = `Exact fit · +${fit.nullity} free DOF${fit.nullity === 1 ? '' : 's'}`;
  } else if (fit.nullity === 0 && fit.rmse < 1e-6) {
    regime = 'Unique exact fit';
  } else {
    regime = 'Least-squares fit';
  }
  badge.className = `status-badge ${badgeCls}`;
  badge.textContent = regime;

  ensurePairedFieldStatsDOM();
  const fmt = (v) => (v < 1e-10 ? '<1e-10' : v.toExponential(1));
  const setPair = (key, pTxt, bTxt) => {
    const pEl = document.getElementById(`fld-p-${key}`);
    const bEl = document.getElementById(`fld-b-${key}`);
    if (pEl) pEl.textContent = `Prop: ${pTxt}`;
    if (bEl) {
      bEl.hidden = !unc;
      if (unc) bEl.textContent = `Base: ${bTxt}`;
    }
  };
  setPair('rmse', fmt(fit.rmse), unc ? fmt(unc.rmse) : '');
  setPair('leak', fmt(fit.maxLeak), unc ? fmt(unc.maxLeak) : '');
  setPair('div', fmt(fit.meanDiv), unc ? fmt(unc.meanDiv) : '');
  updateFieldsLiveTelemetry();

  const outPins = (store.state.velPins.length + store.state.vortexPins.length) - (fit.activeVelCount + fit.activeVortCount);
  document.getElementById('fld-tech-summary').textContent =
    `Details: dim ${fit.dim}${unc ? ` vs ${unc.dim}` : ''} · rank ${fit.rank}/${fit.numEqs}${outPins > 0 ? ` · ${outPins} outside Σ` : ''}`;
  if (ctxData.complex?.interiorEdgeCount > 0) {
    jumps.innerHTML = ['C⁰ jump', 'C¹ jump', 'C² jump'].map((lbl, ord) => {
      const val = fit.seamJumps[ord];
      return `<div class="jump-box ${val < 1e-7 ? 'smooth' : 'rough'}" data-tip="Max component jump across interior seams at derivative order ${ord}.">${lbl}: ${val < 1e-10 ? '<1e-10' : val.toExponential(1)}</div>`;
    }).join('');
  } else {
    jumps.innerHTML = '<div class="jump-box" style="grid-column:1/-1">Single convex cell — no interior seams.</div>';
  }
  const sr = document.getElementById('stage-sr-summary');
  if (sr) {
    sr.textContent = `${regime}. Max wall leakage ${fmt(fit.maxLeak)}, mean divergence ${fmt(fit.meanDiv)}.`;
  }
}

function renderFields3DPanels() {
  const f3 = store.state.field3d;
  const fs = store.state.fieldSettings;

  document.getElementById('f3d-baseline-mode').value = f3.baselineMode;
  document.getElementById('f3d-degree').value = String(f3.degree);
  document.getElementById('f3d-deg-val').textContent = String(f3.degree);
  document.getElementById('f3d-nobs').value = String(f3.nObs);
  document.getElementById('f3d-nobs-val').textContent = String(f3.nObs);
  document.getElementById('f3d-noise').value = String(f3.noise);
  document.getElementById('f3d-noise-val').textContent = f3.noise.toFixed(2);
  document.getElementById('f3d-slab-only').checked = f3.slabOnly;
  document.getElementById('f3d-slice-pos').value = String(f3.slicePos);
  document.getElementById('f3d-slice-pos-val').textContent = f3.slicePos.toFixed(2);
  document.getElementById('f3d-slice-pos-row').hidden = f3.sliceAxis === 'none';
  document.getElementById('f3d-show-streaks').checked = f3.showStreaks;
  document.getElementById('f3d-show-parcel').checked = f3.showParcel;
  document.getElementById('f3d-show-leak').checked = f3.showLeakTint;
  document.getElementById('f3d-show-probes').checked = f3.showProbes;
  for (const btn of document.querySelectorAll('#f3d-slice-group button')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.axis === f3.sliceAxis));
  }

  if (!ctxData.data3d) return;
  const { poly, baseFit, propFit, tanDim } = ctxData.data3d;
  document.getElementById('f3d-base-title').textContent =
    f3.baselineMode === 'tangential' ? 'Baseline: Tangential only (∇·ξ ≠ 0)' : 'Baseline: Unconstrained';
  document.getElementById('f3d-base-badge').textContent = `dim = ${baseFit.dim}`;
  document.getElementById('f3d-prop-badge').textContent = `dim = ${propFit.dim}`;

  const formulaVal = poly.formulaDim ? poly.formulaDim(f3.degree) : '—';
  document.getElementById('f3d-stats').innerHTML = [
    ['Polyhedron', `${poly.shortLabel} (${poly.faces.length}f)`, poly.tip],
    ['Tangential dim', `${tanDim}`, 'Computed dimension of boundary-tangent degree-k polynomial vector fields.'],
    [`Formula (${poly.formulaText})`, `${formulaVal}`, 'Closed-form dimension formula for the degree-k boundary-tangent polynomial module D(Q).'],
    ['Div-Free Tan dim', `${propFit.dim}`, 'Compact divergence-free + boundary-tangent parameter count.'],
  ].map(([k, v, tip]) => `<div class="stat-box" data-tip="${tip}"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

  renderFields3DTableOnly();
}

function renderFields3DTableOnly() {
  if (!ctxData.data3d) return;
  const { baseFit, propFit } = ctxData.data3d;
  const tel = ctxData.telemetry3d || field3dView.getTelemetry();
  const f3 = store.state.field3d;
  const baseLabel = f3.baselineMode === 'tangential' ? 'Tangential only' : 'Unconstrained';
  const fmtExp = (v) => (v < 1e-10 ? '<1e-10' : v.toExponential(2));
  const vClass = (v) => (Math.abs(v - 1) < 0.02 ? 'metric-good' : Math.abs(v - 1) < 0.08 ? 'metric-warn' : 'metric-bad');
  const eClass = (e) => (e === 0 ? 'metric-good' : 'metric-bad');

  document.getElementById('f3d-metrics-table').innerHTML = `
    <thead>
      <tr>
        <th>Model</th>
        <th>dim</th>
        <th>3D Rel L² Err</th>
        <th>Max |ξ·n|</th>
        <th>Mean |∇·ξ|</th>
        <th>Wall Escapes</th>
        <th>Volume V(t)/V₀</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Proposed (Tangent + Div-Free)</td>
        <td>${propFit.dim}</td>
        <td class="metric-good">${(100 * propFit.relErr).toFixed(1)}%</td>
        <td class="${propFit.maxLeak < 1e-8 ? 'metric-good' : 'metric-warn'}">${fmtExp(propFit.maxLeak)}</td>
        <td class="${propFit.meanDiv < 1e-8 ? 'metric-good' : 'metric-warn'}">${fmtExp(propFit.meanDiv)}</td>
        <td class="${eClass(tel.propEscapes)}">${tel.propEscapes} / ${tel.totalTracers}</td>
        <td class="${vClass(tel.propVolRatio)}">${tel.propVolRatio.toFixed(3)}</td>
      </tr>
      <tr>
        <td>Baseline (${baseLabel})</td>
        <td>${baseFit.dim}</td>
        <td>${(100 * baseFit.relErr).toFixed(1)}%</td>
        <td class="${baseFit.maxLeak < 1e-8 ? 'metric-good' : 'metric-bad'}">${fmtExp(baseFit.maxLeak)}</td>
        <td class="${baseFit.meanDiv < 1e-8 ? 'metric-good' : 'metric-bad'}">${fmtExp(baseFit.meanDiv)}</td>
        <td class="${eClass(tel.baseEscapes)}">${tel.baseEscapes} / ${tel.totalTracers}</td>
        <td class="${vClass(tel.baseVolRatio)}">${tel.baseVolRatio.toFixed(3)}</td>
      </tr>
    </tbody>
  `;
}

function renderAll({ skipAlgebraUI = false } = {}) {
  renderPresetsUI();
  renderToolbar();
  if (store.state.mode === 'arrangements' && !skipAlgebraUI) renderArrangementsPanels();
  if (store.state.mode === 'chambers') renderChambersPanels();
  if (store.state.mode === 'fields') {
    if (store.state.fieldDim === '3d') {
      renderFields3DPanels();
      field3dView.draw();
    } else {
      renderFieldsPanels();
      stage.draw();
    }
  } else {
    stage.draw();
  }
  if (store.state.showConingPanel && store.state.mode !== 'fields') coningView.draw();
}

function switchMode(mode, { fit = false } = {}) {
  togglePresetCatalog(null);
  toggleViewMenu(false);
  guideMoreOpen = false;
  const s = store.state;
  s.mode = mode;
  s.showConingPanel = mode === 'arrangements';
  if (mode === 'arrangements' && s.coningSubmode === 'shi-ish' && s.presetId !== 'shi_3' && s.presetId !== 'ish_3') {
    s.coningSubmode = 'rp2';
  }
  probePill.textContent = '(0.00, 0.00)';
  stage.clearPendingStep();
  syncUrl();
  recompute({ fit });
  syncParticleLoop();
}

function performUndoRedo(isRedo = false) {
  const s = store.state;
  if (s.mode === 'fields' && s.fieldDim === '3d') return false;
  const prevPreset = s.presetId;
  const ok = isRedo ? store.redo() : store.undo();
  if (!ok) return false;
  syncUrl();
  recompute({ fit: s.presetId !== prevPreset });
  syncParticleLoop();
  return true;
}

// --- Event Wiring ---
for (const a of document.querySelectorAll('.tab-bar a')) {
  a.addEventListener('click', (e) => { e.preventDefault(); switchMode(a.dataset.mode, { fit: a.dataset.mode === 'fields' }); });
}
document.getElementById('btn-prev-preset').addEventListener('click', () => stepPreset(-1));
document.getElementById('btn-next-preset').addEventListener('click', () => stepPreset(1));
document.getElementById('btn-browse-2d').addEventListener('click', () => togglePresetCatalog('2d'));
document.getElementById('btn-browse-3d').addEventListener('click', () => togglePresetCatalog('3d'));
document.getElementById('preset-more-toggle').addEventListener('click', () => {
  guideMoreOpen = !guideMoreOpen;
  renderPresetsUI();
});
document.getElementById('preset-guide-action').addEventListener('click', (e) => {
  const actId = e.currentTarget.dataset.actionId;
  if (actId) runGuideAction(actId);
});
document.getElementById('tb-view-btn').addEventListener('click', () => toggleViewMenu());
document.getElementById('btn-reset-preset').addEventListener('click', () => {
  const s = store.state;
  if (s.mode === 'fields' && s.fieldDim === '3d') {
    const poly = getPolyhedron3D(s.field3d.polyId);
    s.field3d.degree = poly.defaultDegree;
    s.field3d.nObs = 36;
    s.field3d.noise = 0.05;
    s.field3d.slabOnly = false;
    s.field3d.sliceAxis = 'z';
    s.field3d.slicePos = 0;
    s.field3d.seed = DEFAULT_SEED_3D;
    field3dView.resetCamera();
    recomputeFields3D();
    syncParticleLoop();
  } else {
    select2DPreset(s.presetId);
  }
});
document.getElementById('btn-undo').addEventListener('click', () => performUndoRedo(false));
document.getElementById('btn-redo').addEventListener('click', () => performUndoRedo(true));

// GeoGebra Algebra Input Bar
document.getElementById('algebra-input-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const input = document.getElementById('algebra-input');
  const msgEl = document.getElementById('algebra-input-msg');
  const res = parseAlgebraInput(input.value, store.state);
  if (!res.ok) {
    msgEl.className = 'input-msg';
    msgEl.textContent = res.error;
    return;
  }
  store.commit(res.mutate);
  input.value = '';
  msgEl.className = 'input-msg ok';
  msgEl.textContent = res.message;
  recompute();
  setTimeout(() => { if (msgEl.classList.contains('ok')) msgEl.textContent = ''; }, 2400);
});

// Toolbar & Canvas Dock
document.getElementById('tb-snap').addEventListener('change', (e) => {
  store.state.snapGrid = e.target.checked;
  if (store.state.mode === 'chambers') renderChambersPanels();
});
document.getElementById('tb-coned').addEventListener('change', (e) => {
  store.commit((s) => { s.coned = e.target.checked; });
  recompute();
});
document.getElementById('tb-conic').addEventListener('change', (e) => {
  store.state.showZieglerConic = e.target.checked;
  stage.draw();
});
document.getElementById('tb-gen-select').addEventListener('change', (e) => {
  store.state.selectedGenIdx = Number(e.target.value);
  if (store.state.mode === 'arrangements') renderArrangementsPanels();
  stage.draw();
});
document.getElementById('tb-layer-select').addEventListener('change', (e) => {
  store.state.fieldSettings.scalarLayer = e.target.value;
  stage.invalidateHeatmap();
  stage.draw();
});
document.getElementById('tb-toggle-cone-view').addEventListener('click', () => {
  store.state.showConingPanel = !store.state.showConingPanel;
  renderToolbar(); stage.draw();
  if (store.state.showConingPanel) coningView.draw();
});
document.getElementById('cone-mode-3d').addEventListener('click', () => { store.state.coningSubmode = '3d'; renderToolbar(); coningView.draw(); });
document.getElementById('cone-mode-rp2').addEventListener('click', () => { store.state.coningSubmode = 'rp2'; renderToolbar(); coningView.draw(); });
document.getElementById('cone-mode-shi-ish').addEventListener('click', () => { store.state.coningSubmode = 'shi-ish'; renderToolbar(); coningView.draw(); });
document.getElementById('cone-cam-reset').addEventListener('click', () => coningView.resetCamera());

document.getElementById('view-grid').addEventListener('change', (e) => { store.state.viewPrefs.showGrid = e.target.checked; stage.draw(); });
document.getElementById('view-axes').addEventListener('change', (e) => { store.state.viewPrefs.showAxes = e.target.checked; stage.draw(); });
document.getElementById('view-labels').addEventListener('change', (e) => { store.state.viewPrefs.showLabels = e.target.checked; stage.draw(); });
document.getElementById('tb-zoom-in').addEventListener('click', () => stage.zoomBy(1.22));
document.getElementById('tb-zoom-out').addEventListener('click', () => stage.zoomBy(1 / 1.22));
document.getElementById('tb-fit').addEventListener('click', () => { stage.fitView(ctxData.analysis, ctxData.complex); stage.draw(); });

// Quick multiplicity controls in Algebra View
document.getElementById('btn-all-m2').addEventListener('click', () => {
  store.commit((s) => {
    for (const l of s.lines) if (l.active) l.multiplicity = 2;
    if (s.coned) s.infMultiplicity = 2;
    s.selectedGenIdx = 0;
  });
  recompute();
});
document.getElementById('btn-reset-m1').addEventListener('click', () => {
  store.commit((s) => {
    for (const l of s.lines) l.multiplicity = 1;
    s.infMultiplicity = 1;
  });
  recompute();
});

// Addition–Deletion actions
document.getElementById('btn-toggle-selected-line').addEventListener('click', () => {
  const id = store.state.selectedLineId;
  if (id === null) return;
  store.commit((s) => { const line = s.lines.find((l) => l.id === id); if (line) line.active = !line.active; });
  recompute();
});

document.getElementById('btn-find-free').addEventListener('click', () => {
  const wrap = document.getElementById('free-hits');
  wrap.textContent = 'Searching…';
  setTimeout(() => {
    const hits = searchFreeAdditions2D(store.state.lines, { coned: store.state.coned, limit: 6 });
    wrap.innerHTML = '';
    if (!hits.length) { wrap.textContent = 'No free addition found among crossing pairs & small grid slopes.'; return; }
    if (ctxData.isWeighted) {
      const note = document.createElement('div');
      note.className = 'mini-note';
      note.style.width = '100%';
      note.textContent = 'Note: search results apply to the underlying simple (m = 1) arrangement.';
      wrap.appendChild(note);
    }
    for (const h of hits) {
      const btn = document.createElement('button');
      btn.type = 'button'; btn.className = 'preset-btn';
      btn.textContent = `+ ${h.eq} → (${h.degrees.join(',')})`;
      btn.setAttribute('data-tip', `${h.reason}. Click to add this line.`);
      btn.addEventListener('mouseenter', () => { store.state.previewAdditionLine = h; stage.draw(); });
      btn.addEventListener('mouseleave', () => { store.state.previewAdditionLine = null; stage.draw(); });
      btn.addEventListener('click', () => {
        store.state.previewAdditionLine = null;
        store.commit((s) => {
          const id = s.nextLineId++;
          s.lines.push({ ...h.line, id, label: nextLineLabel(s.lines), kind: 'eq', defined: true, active: true });
          s.selectedLineId = id;
        });
        wrap.innerHTML = '';
        recompute();
      });
      wrap.appendChild(btn);
    }
  }, 15);
});

// Chambers controls
document.getElementById('ch-reduce-btn').addEventListener('click', () => {
  store.commit((s) => { s.lines = reduceLineOffsets(s.lines, s.snapGrid); });
  recompute();
});
document.getElementById('ch-separate-btn').addEventListener('click', () => {
  store.commit((s) => { s.lines = separateLineOffsets(s.lines); });
  recompute();
});

// Close preset catalog and View popover when clicking outside
document.addEventListener('pointerdown', (e) => {
  if (presetCatalogKind !== null) {
    const bar = document.getElementById('preset-bar');
    if (bar && !bar.contains(e.target)) togglePresetCatalog(null);
  }
  if (viewMenuOpen) {
    const wrap = document.getElementById('tb-view-wrap');
    if (wrap && !wrap.contains(e.target)) toggleViewMenu(false);
  }
});

// Shared PIV toolbar playback & 3D camera reset controls
const toggleFieldPlay = () => {
  store.state.fieldSettings.playing = !store.state.fieldSettings.playing;
  if (store.state.fieldSettings.playing) explicitPlayOverride = true;
  renderToolbar();
  if (store.state.fieldDim === '3d') renderFields3DPanels();
  else renderFieldsPanels();
  syncParticleLoop();
};
const replayFieldAnim = () => {
  if (store.state.fieldDim === '3d') {
    field3dView.resetSimulation();
    field3dView.draw();
  } else {
    stage.resetParticles(ctxData.complex);
    stage.draw();
    renderFieldsStatsOnly();
  }
};
document.getElementById('tb-fld-play').addEventListener('click', toggleFieldPlay);
document.getElementById('tb-fld-replay').addEventListener('click', replayFieldAnim);
document.getElementById('tb-f3d-cam-reset').addEventListener('click', () => field3dView.resetCamera());

// Fields 2D controls
document.getElementById('fld-select-all').addEventListener('click', () => {
  store.commit((s) => {
    const allIdx = ctxData.analysis.chambers.map((c, i) => (c.bounded ? i : -1)).filter((i) => i >= 0);
    syncSelectionFromIndices(s, allIdx);
  });
  recompute();
});
document.getElementById('fld-clear-cells').addEventListener('click', () => {
  store.commit((s) => {
    syncSelectionFromIndices(s, []);
  });
  recompute();
});
document.getElementById('fld-tangential').addEventListener('change', (e) => {
  store.commit((s) => { s.fieldSettings.tangential = e.target.checked; resetFreeModes(s.fieldSettings); });
  recompute();
});
document.getElementById('fld-divfree').addEventListener('change', (e) => {
  store.commit((s) => { s.fieldSettings.divFree = e.target.checked; resetFreeModes(s.fieldSettings); });
  recompute();
});
document.getElementById('fld-compare-unc').addEventListener('change', (e) => {
  store.state.fieldSettings.compareUnconstrained = e.target.checked;
  stage.invalidateHeatmap();
  recomputeFields();
  renderToolbar();
  stage.fitView(ctxData.analysis, ctxData.complex);
  stage.resetParticles(ctxData.complex);
  renderFieldsStatsOnly();
  stage.draw();
});
document.getElementById('fld-show-piv').addEventListener('change', (e) => {
  store.state.fieldSettings.showPivGrid = e.target.checked;
  stage.draw();
});
document.getElementById('fld-show-particles').addEventListener('change', (e) => {
  store.state.fieldSettings.showParticles = e.target.checked;
  syncParticleLoop(); stage.draw();
});
document.getElementById('fld-show-parcel').addEventListener('change', (e) => {
  store.state.fieldSettings.showParcel = e.target.checked;
  if (e.target.checked) stage.resetParcel(ctxData.complex);
  renderToolbar();
  syncParticleLoop(); stage.draw();
});

// Fields 3D controls
document.getElementById('f3d-baseline-mode').addEventListener('change', (e) => {
  store.state.field3d.baselineMode = e.target.value;
  recomputeFields3D();
});
document.getElementById('f3d-degree').addEventListener('input', (e) => {
  store.state.field3d.degree = Number(e.target.value);
  document.getElementById('f3d-deg-val').textContent = e.target.value;
  recomputeFields3D();
});
document.getElementById('f3d-nobs').addEventListener('input', (e) => {
  store.state.field3d.nObs = Number(e.target.value);
  document.getElementById('f3d-nobs-val').textContent = e.target.value;
  recomputeFields3D();
});
document.getElementById('f3d-noise').addEventListener('input', (e) => {
  store.state.field3d.noise = Number(e.target.value);
  document.getElementById('f3d-noise-val').textContent = Number(e.target.value).toFixed(2);
  recomputeFields3D();
});
document.getElementById('f3d-slab-only').addEventListener('change', (e) => {
  store.state.field3d.slabOnly = e.target.checked;
  recomputeFields3D();
});
document.getElementById('f3d-resample-btn').addEventListener('click', () => {
  store.state.field3d.seed += 19;
  recomputeFields3D();
});
for (const btn of document.querySelectorAll('#f3d-slice-group button')) {
  btn.addEventListener('click', () => {
    store.state.field3d.sliceAxis = btn.dataset.axis;
    renderFields3DPanels();
    field3dView.draw();
  });
}
document.getElementById('f3d-slice-pos').addEventListener('input', (e) => {
  store.state.field3d.slicePos = Number(e.target.value);
  document.getElementById('f3d-slice-pos-val').textContent = Number(e.target.value).toFixed(2);
  field3dView.draw();
});
document.getElementById('f3d-show-streaks').addEventListener('change', (e) => {
  store.state.field3d.showStreaks = e.target.checked;
  syncParticleLoop(); field3dView.draw();
});
document.getElementById('f3d-show-parcel').addEventListener('change', (e) => {
  store.state.field3d.showParcel = e.target.checked;
  syncParticleLoop(); field3dView.draw();
});
document.getElementById('f3d-show-leak').addEventListener('change', (e) => {
  store.state.field3d.showLeakTint = e.target.checked;
  field3dView.draw();
});
document.getElementById('f3d-show-probes').addEventListener('change', (e) => {
  store.state.field3d.showProbes = e.target.checked;
  field3dView.draw();
});
for (const btn of document.querySelectorAll('#fld-smooth-group button')) {
  btn.addEventListener('click', () => {
    store.commit((s) => { s.fieldSettings.smoothness = Number(btn.dataset.smooth); resetFreeModes(s.fieldSettings); });
    stage.flashSeams();
    recompute();
  });
}

function bindUndoableRange(el, onInputVal, onAfterEnd) {
  let dirty = false;
  el.addEventListener('input', () => {
    if (!dirty) {
      store.beginGesture();
      dirty = true;
    }
    onInputVal(Number(el.value));
  });
  const finish = () => {
    if (!dirty) return;
    dirty = false;
    store.endGesture();
    onAfterEnd?.();
  };
  el.addEventListener('change', finish);
  el.addEventListener('pointerup', finish);
  el.addEventListener('pointercancel', finish);
  el.addEventListener('blur', finish);
}

bindUndoableRange(
  document.getElementById('fld-degree'),
  (deg) => {
    store.state.fieldSettings.degree = deg;
    resetFreeModes(store.state.fieldSettings);
    document.getElementById('fld-deg-val').textContent = String(deg);
    recomputeFields();
    stage.invalidateHeatmap();
    renderToolbar();
    renderFieldsPanels();
    stage.draw();
  },
  () => recompute(),
);
document.getElementById('fld-loocv-btn').addEventListener('click', () => {
  const note = document.getElementById('fld-loocv-note');
  if (!ctxData.complex?.cells.length) { note.textContent = 'Select at least one chamber first.'; return; }
  const fs = store.state.fieldSettings;
  const res = autoSelectDegreeLoo(ctxData.complex, {
    velPins: store.state.velPins, vortexPins: store.state.vortexPins,
    tangential: fs.tangential, divFree: fs.divFree, smoothness: fs.smoothness, minDeg: 1, maxDeg: 7,
  });
  if (res.bestDegree === null) { note.textContent = 'Add more pins so at least one degree is overdetermined (rank < #eqs).'; return; }
  store.commit((s) => { s.fieldSettings.degree = res.bestDegree; resetFreeModes(s.fieldSettings); });
  note.textContent = `LOO-CV selected k = ${res.bestDegree}: ` + res.scores.filter((x) => Number.isFinite(x.score)).map((x) => `k${x.degree}:${x.score.toExponential(1)}`).join(' · ');
  recompute();
});

// Toggleable Selected Pin numeric editor controls
const getSelectedPinObj = () => {
  const s = store.state;
  if (!s.selectedPin) return null;
  const list = s.selectedPin.kind === 'vel' ? s.velPins : s.vortexPins;
  return list.find((p) => p.id === s.selectedPin.id) || null;
};

document.getElementById('tb-pin-inspector').addEventListener('click', () => {
  const s = store.state;
  const fs = s.fieldSettings;
  const isOpen = Boolean(fs.showPinInspector && s.selectedPin);
  if (isOpen) {
    fs.showPinInspector = false;
  } else {
    fs.showPinInspector = true;
    if (!s.selectedPin) {
      if (s.velPins.length) s.selectedPin = { kind: 'vel', id: s.velPins[0].id };
      else if (s.vortexPins.length) s.selectedPin = { kind: 'vortex', id: s.vortexPins[0].id };
    }
  }
  renderToolbar();
  renderFieldsPanels();
  stage.draw();
});
document.getElementById('pin-insp-close').addEventListener('click', () => {
  store.state.fieldSettings.showPinInspector = false;
  renderToolbar();
  renderFieldsPanels();
});
document.getElementById('pin-insp-del').addEventListener('click', () => {
  const sel = store.state.selectedPin;
  if (!sel) return;
  store.commit((s) => {
    if (sel.kind === 'vel') s.velPins = s.velPins.filter((p) => p.id !== sel.id);
    else s.vortexPins = s.vortexPins.filter((p) => p.id !== sel.id);
    s.selectedPin = null;
    resetFreeModes(s.fieldSettings);
  });
  recompute();
});
document.getElementById('pin-insp-flip').addEventListener('click', () => {
  const sel = store.state.selectedPin;
  if (!sel || sel.kind !== 'vel') return;
  store.commit((s) => {
    const p = s.velPins.find((x) => x.id === sel.id);
    if (p) { p.u = -p.u; p.v = -p.v; }
  });
  recompute();
});

const bindPinNumberInput = (id, applyFn, formatFn, { commitOnInput = true } = {}) => {
  const el = document.getElementById(id);
  let openedGesture = false;
  let dirtyPinKey = null;
  const currentPinKey = () => (store.state.selectedPin ? `${store.state.selectedPin.kind}:${store.state.selectedPin.id}` : null);
  el.addEventListener('input', () => {
    const key = currentPinKey();
    const pin = getSelectedPinObj();
    if (!pin || !key) return;
    dirtyPinKey = key;
    if (!commitOnInput) return;
    const raw = el.value.trim();
    if (raw === '' || raw === '-' || raw === '.') return;
    const val = Number(raw);
    if (!Number.isFinite(val)) return;
    if (!openedGesture) { store.beginGesture(); openedGesture = true; }
    applyFn(pin, val);
    recomputeFields();
    stage.invalidateHeatmap();
    renderFieldsPanels();
    stage.draw();
  });
  const finish = () => {
    const key = currentPinKey();
    const matchesOrigin = dirtyPinKey !== null && dirtyPinKey === key;
    const pin = getSelectedPinObj();
    const raw = el.value.trim();
    const val = Number(raw);
    let committed = false;
    if (matchesOrigin && pin && !commitOnInput && raw !== '' && Number.isFinite(val)) {
      if (!openedGesture) { store.beginGesture(); openedGesture = true; }
      applyFn(pin, val);
      committed = true;
    }
    const shouldEnd = openedGesture;
    dirtyPinKey = null;
    openedGesture = false;
    if (shouldEnd) {
      store.endGesture();
      committed = true;
    }
    if (pin) el.value = formatFn(pin);
    if (committed) recompute();
  };
  el.addEventListener('change', finish);
  el.addEventListener('blur', finish);
};

bindPinNumberInput(
  'pin-insp-x',
  (p, val) => { const [cx, cy] = clampPointToComplex(ctxData.complex, val, p.y); p.x = cx; p.y = cy; },
  (p) => p.x.toFixed(2),
  { commitOnInput: false },
);
bindPinNumberInput(
  'pin-insp-y',
  (p, val) => { const [cx, cy] = clampPointToComplex(ctxData.complex, p.x, val); p.x = cx; p.y = cy; },
  (p) => p.y.toFixed(2),
  { commitOnInput: false },
);
bindPinNumberInput(
  'pin-insp-u',
  (p, val) => { p.u = Math.max(-10, Math.min(10, val)); },
  (p) => p.u.toFixed(2),
);
bindPinNumberInput(
  'pin-insp-v',
  (p, val) => { p.v = Math.max(-10, Math.min(10, val)); },
  (p) => p.v.toFixed(2),
);
bindPinNumberInput(
  'pin-insp-omega',
  (p, val) => { p.omega = Math.max(-30, Math.min(30, val)); },
  (p) => p.omega.toFixed(2),
);

const omegaRangeEl = document.getElementById('pin-insp-omega-range');
bindUndoableRange(
  omegaRangeEl,
  (val) => {
    const pin = getSelectedPinObj();
    if (!pin || store.state.selectedPin?.kind !== 'vortex') return;
    pin.omega = val;
    setInputValIfUnfocused(document.getElementById('pin-insp-omega'), pin.omega.toFixed(2));
    recomputeFields();
    stage.invalidateHeatmap();
    stage.draw();
    renderFieldsStatsOnly();
  },
  () => recompute(),
);

// Unpinned flow modes controls
for (let j = 0; j < 3; j++) {
  const sl = document.getElementById(`fld-free-w${j}`);
  sl.addEventListener('input', () => {
    const val = Number(sl.value);
    if (!Array.isArray(store.state.fieldSettings.freeWeights)) store.state.fieldSettings.freeWeights = [0, 0, 0];
    store.state.fieldSettings.freeWeights[j] = val;
    document.getElementById(`fld-free-val-${j}`).textContent = val.toFixed(2);
    recomputeFields();
    stage.invalidateHeatmap();
    renderFieldsStatsOnly();
    stage.draw();
  });
}
document.getElementById('fld-isolate-null').addEventListener('change', (e) => {
  store.state.fieldSettings.isolateNullMode = e.target.checked;
  recomputeFields();
  stage.invalidateHeatmap();
  stage.resetParticles(ctxData.complex);
  renderToolbar();
  renderPresetsUI();
  renderFieldsPanels();
  stage.draw();
});
document.getElementById('fld-kappa-reset').addEventListener('click', () => {
  resetFreeModes(store.state.fieldSettings);
  recomputeFields();
  stage.invalidateHeatmap();
  stage.resetParticles(ctxData.complex);
  renderToolbar();
  renderPresetsUI();
  renderFieldsPanels();
  stage.draw();
});
document.getElementById('fld-clear-pins').addEventListener('click', () => {
  store.commit((s) => { s.velPins = []; s.vortexPins = []; s.selectedPin = null; resetFreeModes(s.fieldSettings); });
  document.getElementById('fld-loocv-note').textContent = '';
  recompute();
});
document.getElementById('fld-sample-btn').addEventListener('click', () => {
  const complex = ctxData.complex;
  if (!complex?.cells.length) return;
  const rng = makeRng(2026);
  const [x0, x1, y0, y1] = complex.bbox;
  const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
  const pts = [];
  for (let i = 0; i < 18; i++) {
    for (let attempt = 0; attempt < 30; attempt++) {
      const px = x0 + 0.08 * (x1 - x0) + rng() * 0.84 * (x1 - x0);
      const py = y0 + 0.08 * (y1 - y0) + rng() * 0.84 * (y1 - y0);
      if (findCellsContaining(complex, px, py, 1e-4).length > 0) {
        const dx = px - cx, dy = py - cy, decay = Math.exp(-(dx * dx + dy * dy));
        pts.push({ x: px, y: py, u: -dy * decay + 0.025 * normalRand(rng), v: dx * decay + 0.025 * normalRand(rng) });
        break;
      }
    }
  }
  store.commit((s) => { s.velPins = pts.map((p) => ({ id: s.nextPinId++, ...p })); s.vortexPins = []; s.selectedPin = null; resetFreeModes(s.fieldSettings); });
  recompute();
});

// Keyboard shortcuts (Esc -> close menus / Move, [ / ] -> step preset, Undo/Redo, Delete, tool keys, Arrow nudge)
window.addEventListener('keydown', (e) => {
  const isTextInput = e.target.matches('input[type="text"], input[type="number"], input:not([type]), textarea');
  const isControlInput = e.target.matches('input[type="range"], select');
  if (e.key === 'Escape') {
    if (viewMenuOpen) { toggleViewMenu(false); return; }
    if (presetCatalogKind !== null) { togglePresetCatalog(null); return; }
    hideContextMenu();
    hideInlineEditor();
    stage.clearPendingStep();
    if (!isTextInput) {
      store.setTool(store.state.mode === 'fields' ? 'edit-pins' : 'select');
      renderToolbar();
      stage.draw();
    }
    return;
  }
  if (isTextInput) return;
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) { e.preventDefault(); performUndoRedo(false); return; }
  if ((mod && e.key.toLowerCase() === 'y') || (mod && e.key.toLowerCase() === 'z' && e.shiftKey)) { e.preventDefault(); performUndoRedo(true); return; }
  if (isControlInput) return;
  if (e.key === '[' && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); stepPreset(-1); return; }
  if (e.key === ']' && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); stepPreset(1); return; }

  const s = store.state;
  const isFields2D = s.mode === 'fields' && s.fieldDim === '2d';
  const isFields3D = s.mode === 'fields' && s.fieldDim === '3d';
  if (isFields3D) return;

  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (isFields2D && s.selectedPin) {
      e.preventDefault();
      store.commit((st) => {
        if (st.selectedPin.kind === 'vel') st.velPins = st.velPins.filter((p) => p.id !== st.selectedPin.id);
        else st.vortexPins = st.vortexPins.filter((p) => p.id !== st.selectedPin.id);
        st.selectedPin = null;
      });
      recompute();
    } else if (s.mode !== 'fields' && s.selectedPointId !== null) {
      e.preventDefault();
      store.commit((st) => { st.points = st.points.filter((p) => p.id !== st.selectedPointId); st.selectedPointId = null; });
      recompute();
    } else if (s.mode !== 'fields' && s.selectedLineId !== null) {
      e.preventDefault();
      store.commit((st) => { st.lines = st.lines.filter((l) => l.id !== st.selectedLineId); st.selectedLineId = st.lines[0]?.id ?? null; });
      recompute();
    }
    return;
  }

  // Arrow-key nudging
  const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
  if (arrows[e.key]) {
    const [dx, dy] = arrows[e.key];
    const den = e.shiftKey ? 20n : 2n;
    const stepF = new Frac(1n, den);
    const stepNum = e.shiftKey ? 0.05 : 0.2;
    if (s.mode !== 'fields' && s.selectedPointId !== null) {
      const pt = s.points.find((p) => p.id === s.selectedPointId);
      if (pt && !pt.locked && pt.kind === 'free') {
        e.preventDefault();
        store.commit((st) => {
          const p = st.points.find((x) => x.id === pt.id);
          p.x = p.x.add(stepF.mul(new Frac(BigInt(dx), 1n)));
          p.y = p.y.add(stepF.mul(new Frac(BigInt(dy), 1n)));
        });
        recompute();
      }
      return;
    }
    if (s.mode !== 'fields' && s.selectedLineId !== null) {
      const ln = s.lines.find((l) => l.id === s.selectedLineId);
      if (ln && (!ln.kind || ln.kind === 'eq')) {
        e.preventDefault();
        const delta = dx !== 0 ? dx : dy;
        store.commit((st) => {
          const l = st.lines.find((x) => x.id === ln.id);
          l.c = l.c.add(stepF.mul(new Frac(BigInt(delta), 1n)));
        });
        recompute();
      }
      return;
    }
    if (isFields2D && s.selectedPin) {
      e.preventDefault();
      store.commit((st) => {
        const list = st.selectedPin.kind === 'vel' ? st.velPins : st.vortexPins;
        const p = list.find((x) => x.id === st.selectedPin.id);
        if (p) {
          const [cx, cy] = clampPointToComplex(ctxData.complex, p.x + dx * stepNum, p.y + dy * stepNum);
          p.x = cx;
          p.y = cy;
        }
      });
      recompute();
      return;
    }
  }

  if (e.ctrlKey || e.metaKey || e.altKey) return;

  // Number keys 1-6 set multiplicity of selected line in Arrangements/Chambers
  if (s.mode !== 'fields' && s.selectedLineId !== null && /^[1-6]$/.test(e.key)) {
    const mVal = Number(e.key);
    store.commit((st) => {
      const ln = st.lines.find((l) => l.id === st.selectedLineId);
      if (ln) ln.multiplicity = mVal;
    });
    recompute();
    return;
  }

  const k = e.key.toLowerCase();
  if (k === 'v') { store.setTool(isFields2D ? 'edit-pins' : 'select'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'p' && s.mode !== 'fields') { store.setTool('point'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'l' && s.mode !== 'fields') { store.setTool('add-line'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'g' && s.mode !== 'fields') { store.setTool('parallel'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 't' && s.mode !== 'fields') { store.setTool('perp'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'a' && isFields2D) { store.setTool('add-vel'); renderToolbar(); }
  else if (k === 'w' && isFields2D) { store.setTool('add-vortex'); renderToolbar(); }
  else if (k === 'd' && isFields2D) { store.setTool('toggle-cells'); renderToolbar(); }
});

window.addEventListener('hashchange', () => {
  const next = parseInitialHash();
  const s = store.state;
  const queryPart = location.hash.slice(1).split('?')[1] || '';
  const hasPresetParam = new URLSearchParams(queryPart).has('preset');
  const presetChanged = (hasPresetParam || Boolean(next.unknownPreset)) && next.presetId !== s.presetId;
  s.mode = next.mode;
  s.fieldDim = next.fieldDim;
  if (next.polyId) {
    const poly = getPolyhedron3D(next.polyId);
    s.field3d.polyId = poly.id;
    s.field3d.degree = poly.defaultDegree;
  }
  s.showConingPanel = next.mode === 'arrangements';
  presetNoticeText = next.unknownPreset
    ? `Unknown preset "${next.unknownPreset}" — showing ${getPresetById(next.presetId).shortLabel}.`
    : '';
  togglePresetCatalog(null);
  toggleViewMenu(false);
  if (presetChanged) store.loadPreset(next.presetId, { recordUndo: true, preserveMode: true });
  recompute({ fit: presetChanged || next.mode === 'fields' });
  syncParticleLoop();
});

window.addEventListener('resize', () => {
  if (store.state.mode === 'fields' && store.state.fieldDim === '3d') field3dView.draw();
  else stage.draw();
  if (store.state.showConingPanel && store.state.mode !== 'fields') coningView.draw();
});

recompute({ fit: true });
syncParticleLoop();
