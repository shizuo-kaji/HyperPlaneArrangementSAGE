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
  parseLinearEquation,
  resolveConstruction,
  toSuperscript,
} from './construction.js';
import {
  FEATURED_PRESETS_BY_MODE,
  PRESETS,
  PRESET_CATEGORIES,
  buildPresetThumbSVG,
  getPresetById,
} from './presets.js';
import {
  autoSelectDegreeLoo,
  buildComplexFromPolys,
  buildFieldSpace2D,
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
  let mode = 'arrangements';
  let fieldDim = '2d';
  if (rawName === 'chambers') mode = 'chambers';
  else if (rawName === 'fields3d' || rawName === 'recon3d') { mode = 'fields'; fieldDim = '3d'; }
  else if (rawName === 'fields' || rawName === 'recon2d') mode = 'fields';
  const presetId = query.get('preset') || (mode === 'chambers' ? 'b2_2222' : mode === 'fields' ? 'l_shape_domain' : 'braid_a3');
  return { mode, fieldDim, presetId };
}

const initial = parseInitialHash();
const store = createStore(initial.presetId);
store.state.mode = initial.mode;
store.state.fieldDim = initial.fieldDim;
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
let presetCatalogOpen = false;
let presetCatalogCat = 'all';

function matchSelectedChamberIndices(analysis, centroids) {
  const chosen = [];
  const used = new Set();
  for (const [cx, cy] of centroids) {
    let bestIdx = -1, bestD = Infinity;
    analysis.chambers.forEach((ch, idx) => {
      if (!ch.bounded || used.has(idx)) return;
      const d = Math.hypot(ch.centroid[0] - cx, ch.centroid[1] - cy);
      if (d < bestD) { bestD = d; bestIdx = idx; }
    });
    if (bestIdx >= 0 && bestD < 0.75) { used.add(bestIdx); chosen.push(bestIdx); }
  }
  return chosen;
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
  const indices = matchSelectedChamberIndices(analysis, s.selectedChamberCentroids);
  ctxData.selectedChamberIndices = indices;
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
    velPins: s.velPins, vortexPins: s.vortexPins, kernelMode: fs.kernelMode, kernelAmp: fs.kernelAmp,
  });

  if (fs.compareUnconstrained && (fs.tangential || fs.divFree)) {
    const uncSpace = buildFieldSpace2D(complex, fs.degree, {
      tangential: false, divFree: false, smoothness: fs.smoothness,
    });
    ctxData.uncFit = solveFieldFit2D(complex, uncSpace, {
      velPins: s.velPins, vortexPins: s.vortexPins, kernelMode: 0, kernelAmp: 0,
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
    let eqStr = val;
    let parsedMult = Math.max(1, Math.min(9, Math.trunc(Number(inlineMultEl.value) || 1)));
    const bracketM = /\s*\[\s*m\s*=\s*(\d+)\s*\]\s*$/i.exec(eqStr);
    const powM = /\s*\^\s*(\d+)\s*$/.exec(eqStr);
    if (bracketM) {
      const m = Number(bracketM[1]);
      if (m >= 1 && m <= 9) parsedMult = m;
      eqStr = eqStr.slice(0, bracketM.index).trim();
    } else if (powM) {
      const m = Number(powM[1]);
      if (m >= 1 && m <= 9) parsedMult = m;
      eqStr = eqStr.slice(0, powM.index).trim();
    }
    const parsed = parseLinearEquation(eqStr);
    if (parsed) {
      store.commit((s) => {
        const ln = s.lines.find((l) => l.id === tgt.id);
        if (ln) {
          ln.a = parsed.a; ln.b = parsed.b; ln.c = parsed.c;
          ln.multiplicity = parsedMult;
          ln.kind = 'eq'; ln.p1Id = null; ln.p2Id = null; ln.pointId = null; ln.refLineId = null;
          ln.defined = true; ln.active = true;
        }
      });
      hideInlineEditor();
      recompute();
    }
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
    b.textContent = it.label;
    if (it.cls) b.className = it.cls;
    b.addEventListener('click', () => { hideContextMenu(); it.fn(); });
    ctxMenuEl.appendChild(b);
  }
  ctxMenuEl.hidden = false;
  ctxMenuEl.style.left = `${Math.max(8, Math.min(window.innerWidth - 210, info.clientX))}px`;
  ctxMenuEl.style.top = `${Math.max(8, Math.min(window.innerHeight - ctxMenuEl.offsetHeight - 8, info.clientY))}px`;
}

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

function toggleChamberByIndex(chIdx) {
  const ch = ctxData.analysis.chambers[chIdx];
  if (!ch || !ch.bounded) return;
  const matched = ctxData.selectedChamberIndices || [];
  store.commit((s) => {
    const pos = matched.indexOf(chIdx);
    if (pos >= 0) {
      s.selectedChamberCentroids = matched.filter((i) => i !== chIdx).map((i) => ctxData.analysis.chambers[i].centroid.slice());
    } else {
      s.selectedChamberCentroids = [...matched, chIdx].map((i) => ctxData.analysis.chambers[i].centroid.slice());
    }
    s.userClearedDomain = s.selectedChamberCentroids.length === 0;
    s.fieldSettings.kernelAmp = 0;
  });
  recompute();
}

const stage = createCanvasStage(mainCanvas, store, {
  baseCanvas: document.getElementById('fld-base-canvas'),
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
  onProbeChange: (text) => { probePill.textContent = text; },
  onToggleChamber: (chIdx) => {
    toggleChamberByIndex(chIdx);
  },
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
  if (store.state.mode !== 'fields' || !store.state.fieldSettings.playing || prefersReducedMotion()) return;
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
        renderFieldsStatsOnly();
      }
    }
    particleFrame = requestAnimationFrame(tick);
  };
  particleFrame = requestAnimationFrame(tick);
}

// --- Rendering Helpers ---

function select2DPreset(presetId) {
  togglePresetCatalog(false);
  store.loadPreset(presetId, { recordUndo: true, preserveMode: true });
  const s = store.state;
  const hashName = s.mode === 'fields' && s.fieldDim === '3d' ? 'fields3d' : s.mode;
  history.replaceState(null, '', `#${hashName}?preset=${encodeURIComponent(s.presetId)}`);
  document.getElementById('free-hits').innerHTML = '';
  document.getElementById('algebra-input-msg').textContent = '';
  recompute({ fit: true });
  syncParticleLoop();
}

function select3DPoly(polyId) {
  const poly = getPolyhedron3D(polyId);
  togglePresetCatalog(false);
  store.state.field3d.polyId = poly.id;
  store.state.field3d.degree = poly.defaultDegree;
  recomputeFields3D();
  renderPresetsUI();
  syncParticleLoop();
}

function stepPreset(delta) {
  const s = store.state;
  const is3d = s.mode === 'fields' && s.fieldDim === '3d';
  if (is3d) {
    const idx = Math.max(0, POLYHEDRA_3D.findIndex((p) => p.id === s.field3d.polyId));
    const next = POLYHEDRA_3D[(idx + delta + POLYHEDRA_3D.length) % POLYHEDRA_3D.length];
    select3DPoly(next.id);
  } else {
    const idx = Math.max(0, PRESETS.findIndex((p) => p.id === s.presetId));
    const next = PRESETS[(idx + delta + PRESETS.length) % PRESETS.length];
    select2DPreset(next.id);
  }
}

function togglePresetCatalog(open = !presetCatalogOpen) {
  presetCatalogOpen = Boolean(open);
  const drawer = document.getElementById('preset-catalog');
  const btn = document.getElementById('btn-browse-presets');
  if (drawer) drawer.hidden = !presetCatalogOpen;
  if (btn) btn.setAttribute('aria-expanded', String(presetCatalogOpen));
  if (presetCatalogOpen) renderPresetCatalog();
}

function renderPresetCatalog() {
  const s = store.state;
  const is3d = s.mode === 'fields' && s.fieldDim === '3d';
  const drawer = document.getElementById('preset-catalog');
  drawer.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'catalog-head';
  const filters = document.createElement('div');
  filters.className = 'catalog-filters';

  if (is3d) {
    const title = document.createElement('strong');
    title.style.fontSize = '0.84rem';
    title.textContent = `3D Polyhedral Benchmarks (${POLYHEDRA_3D.length})`;
    filters.appendChild(title);
  } else {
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

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'btn ghost small';
  closeBtn.textContent = 'Close ✕';
  closeBtn.addEventListener('click', () => togglePresetCatalog(false));
  head.append(filters, closeBtn);
  drawer.appendChild(head);

  if (is3d) {
    const grid = document.createElement('div');
    grid.className = 'catalog-grid';
    grid.style.marginTop = '10px';
    for (const poly of POLYHEDRA_3D) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `catalog-card${s.field3d.polyId === poly.id ? ' active' : ''}`;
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

    const footer = document.createElement('div');
    footer.className = 'catalog-footer';
    const sw = document.createElement('button');
    sw.type = 'button';
    sw.className = 'btn secondary small';
    sw.textContent = `Switch to 2D Planar Σ (${PRESETS.length} line & domain presets) →`;
    sw.addEventListener('click', () => {
      togglePresetCatalog(false);
      s.fieldDim = '2d';
      history.replaceState(null, '', `#fields?preset=${s.presetId}`);
      recompute({ fit: true });
      syncParticleLoop();
    });
    footer.appendChild(sw);
    drawer.appendChild(footer);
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
    for (const p of items) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `catalog-card${s.presetId === p.id ? ' active' : ''}`;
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
      grid.appendChild(card);
    }
    drawer.appendChild(grid);
  }
}

function renderPresetsUI() {
  const s = store.state;
  const is3d = s.mode === 'fields' && s.fieldDim === '3d';
  const quickEl = document.getElementById('quick-presets');
  quickEl.innerHTML = '';

  const indexPill = document.getElementById('preset-index-pill');
  const catTag = document.getElementById('preset-cat-tag');
  const activeLabel = document.getElementById('preset-active-label');
  const activeBadge = document.getElementById('preset-active-badge');
  const activeTip = document.getElementById('preset-active-tip');
  const browseLabel = document.getElementById('browse-presets-label');
  const featLabel = document.getElementById('preset-featured-label');
  const resetBtn = document.getElementById('btn-reset-preset');
  resetBtn.hidden = false;

  if (is3d) {
    const idx = Math.max(0, POLYHEDRA_3D.findIndex((x) => x.id === s.field3d.polyId));
    const poly = POLYHEDRA_3D[idx];
    indexPill.textContent = `${idx + 1} / ${POLYHEDRA_3D.length}`;
    catTag.textContent = '3D Polyhedra';
    activeLabel.textContent = poly.label;
    activeBadge.textContent = poly.badge;
    activeTip.textContent = poly.tip;
    activeTip.title = poly.tip;
    browseLabel.textContent = `All ${POLYHEDRA_3D.length} 3D Benchmarks`;
    featLabel.textContent = '3D Polyhedra:';

    for (const p of POLYHEDRA_3D) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `preset-btn${s.field3d.polyId === p.id ? ' active' : ''}`;
      btn.textContent = p.shortLabel;
      btn.setAttribute('data-tip', p.tip);
      btn.addEventListener('click', () => select3DPoly(p.id));
      quickEl.appendChild(btn);
    }
  } else {
    const idx = Math.max(0, PRESETS.findIndex((x) => x.id === s.presetId));
    const p = PRESETS[idx];
    indexPill.textContent = `${idx + 1} / ${PRESETS.length}`;
    catTag.textContent = p.category;
    activeLabel.textContent = p.label;
    activeBadge.textContent = p.badge;
    activeTip.textContent = p.tip;
    activeTip.title = p.tip;
    browseLabel.textContent = `All ${PRESETS.length} Presets`;
    const modeLabel = s.mode === 'chambers' ? 'Chambers' : s.mode === 'fields' ? '2D Fields' : 'Arrangements';
    featLabel.textContent = `Featured in ${modeLabel}:`;

    const featuredIds = [...(FEATURED_PRESETS_BY_MODE[s.mode] || FEATURED_PRESETS_BY_MODE.arrangements)];
    if (!featuredIds.includes(p.id)) featuredIds.push(p.id);

    for (const id of featuredIds) {
      const item = getPresetById(id);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `preset-btn${s.presetId === item.id ? ' active' : ''}`;
      btn.textContent = item.shortLabel || item.label.replace(/\s*·.*$/, '');
      btn.setAttribute('data-tip', `${item.badge} — ${item.tip}`);
      btn.addEventListener('click', () => select2DPreset(item.id));
      quickEl.appendChild(btn);
    }

    const remaining = PRESETS.length - featuredIds.length;
    if (remaining > 0) {
      const moreBtn = document.createElement('button');
      moreBtn.type = 'button';
      moreBtn.className = 'preset-more-btn';
      moreBtn.textContent = `+${remaining} more in catalog ▾`;
      moreBtn.addEventListener('click', () => togglePresetCatalog());
      quickEl.appendChild(moreBtn);
    }
  }

  if (presetCatalogOpen) renderPresetCatalog();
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

  document.getElementById('btn-undo').disabled = !store.canUndo();
  document.getElementById('btn-redo').disabled = !store.canRedo();

  for (const m of ['arrangements', 'chambers', 'fields']) {
    document.getElementById(`side-${m}`).classList.toggle('active', m === mode);
    document.getElementById(`bottom-${m}`).classList.toggle('active', m === mode);
  }
  document.getElementById('side-fields-2d').classList.toggle('active', !is3d);
  document.getElementById('side-fields-3d').classList.toggle('active', is3d);
  document.getElementById('bottom-fields-2d').classList.toggle('active', !is3d);
  document.getElementById('bottom-fields-3d').classList.toggle('active', is3d);
  for (const btn of document.querySelectorAll('#fld-dim-switch button')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.fdim === s.fieldDim));
  }

  const pillsWrap = document.getElementById('tool-pills');
  pillsWrap.hidden = is3d;
  if (is3d) {
    document.getElementById('tool-hint').textContent = 'Drag either 3D viewport to orbit in sync · Scroll to zoom';
  } else {
    const tools = isFields
      ? [
          ['edit-pins', 'Move', 'Drag velocity anchors/tips or vortex centers/rim dots (V).'],
          ['add-vel', 'Velocity', 'Drag inside Σ to place a velocity pin (A).'],
          ['add-vortex', 'Vortex', 'Click inside Σ to place a vortex pin ω = ∂v/∂x − ∂u/∂y (Shift for −ω) (W).'],
          ['toggle-cells', 'Cells', 'Click bounded chambers of the arrangement to add/remove them from Σ (D).'],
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
    document.getElementById('tool-hint').textContent = TOOL_HINTS[tool] || '';
  }

  document.getElementById('tb-snap').closest('.tb-check').hidden = is3d;
  document.getElementById('tb-snap').checked = s.snapGrid;
  document.getElementById('tb-coned').checked = s.coned;
  document.getElementById('tb-coned-wrap').hidden = isFields;
  document.getElementById('tb-conic').checked = s.showZieglerConic;
  document.getElementById('tb-conic-wrap').hidden = isFields;
  document.getElementById('tb-gen-wrap').hidden = mode !== 'arrangements';
  document.getElementById('tb-layer-wrap').hidden = !isFields || is3d;
  document.getElementById('tb-layer-select').value = s.fieldSettings.scalarLayer;

  const tbPlay = document.getElementById('tb-fld-play');
  const tbReplay = document.getElementById('tb-fld-replay');
  tbPlay.hidden = !isFields;
  tbReplay.hidden = !isFields;
  tbPlay.textContent = s.fieldSettings.playing ? 'Pause' : 'Play';
  tbPlay.setAttribute('aria-pressed', String(s.fieldSettings.playing));

  document.getElementById('dock-grid').setAttribute('aria-pressed', String(s.viewPrefs.showGrid));
  document.getElementById('dock-axes').setAttribute('aria-pressed', String(s.viewPrefs.showAxes));
  document.getElementById('dock-labels').setAttribute('aria-pressed', String(s.viewPrefs.showLabels));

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

  const showDual2D = isFields && !is3d && s.fieldSettings.compareUnconstrained && Boolean(ctxData.uncFit);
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
  document.getElementById('cone-mode-3d').setAttribute('aria-pressed', String(s.coningSubmode === '3d'));
  document.getElementById('cone-mode-rp2').setAttribute('aria-pressed', String(s.coningSubmode === 'rp2'));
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
    row.addEventListener('mouseenter', () => { s.hoveredObject = { type: 'point', id: pt.id }; stage.draw(); coningView.draw(); });
    row.addEventListener('mouseleave', () => { s.hoveredObject = null; stage.draw(); coningView.draw(); });
    row.addEventListener('click', () => { s.selectedPointId = pt.id; s.selectedLineId = null; renderAll(); });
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
    row.addEventListener('mouseenter', () => { s.hoveredObject = { type: 'line', id: l.id }; stage.draw(); coningView.draw(); });
    row.addEventListener('mouseleave', () => { s.hoveredObject = null; stage.draw(); coningView.draw(); });
    row.addEventListener('click', () => {
      s.selectedLineId = l.id;
      s.selectedPointId = null;
      ctxData.adr = analyzeAdditionDeletion(s.lines, l.id, { coned: s.coned, infMultiplicity: s.infMultiplicity, maxDegree: 6 });
      renderAll();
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
  const decMBtn = document.getElementById('btn-dec-m');
  const incMBtn = document.getElementById('btn-inc-m');
  if (!adr) {
    decMBtn.disabled = true;
    incMBtn.disabled = true;
    adrEl.innerHTML = '<div class="adr-chi">Select a line on the canvas or Algebra view to inspect (A′, A, Aᴴ).</div>';
  } else {
    const tMult = getLineMultiplicity(adr.targetLine);
    decMBtn.disabled = !adr.isTargetActive || tMult <= 1;
    incMBtn.disabled = !adr.isTargetActive || tMult >= 9;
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
    document.getElementById('btn-toggle-selected-line').textContent = adr.isTargetActive ? 'Delete H' : 'Restore H';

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
    const planeLabel = saito.isWeighted ? `|A|=${s.lines.filter(isLineActive).length + (s.coned ? 1 : 0)}, Σm=${saito.totalWeight}` : `${s.lines.filter(isLineActive).length}${s.coned ? ' + H∞' : ''}`;
    document.getElementById('arr-stats').innerHTML = [
      [saito.isWeighted ? 'Planes / Σm' : '|Planes|', planeLabel, 'Active central hyperplanes in Q³ and total divisor weight Σm(H).'],
      ['Chambers C_aff', `${analysis.chamberCount} (${analysis.boundedCount} bdd)`, 'Exact affine chamber count and bounded count |χ_aff(1)|.'],
      ['χ(A, t)', formatChiPolynomial(lattice.chi), 'Characteristic polynomial of the central arrangement in Q³.'],
      ['Degrees', `(${saito.degrees.join(', ')})`, 'Minimal homogeneous generator degrees found for D(A).'],
      ['mdr(A)', String(mdr), 'Least degree of a non-Euler logarithmic derivation (Ziegler A=6 vs B=5).'],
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

  const listEl = document.getElementById('ch-offset-list');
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
      sl.type = 'range'; sl.min = '-3.5'; sl.max = '3.5';
      sl.step = s.snapGrid ? '0.5' : '0.05'; sl.value = String(fl.cf);
      const val = document.createElement('span'); val.textContent = formatFracClean(fl.c);
      sl.addEventListener('pointerdown', () => store.beginGesture());
      sl.addEventListener('input', () => {
        const line = s.lines.find((x) => x.id === fl.id);
        if (!line) return;
        line.kind = 'eq';
        const step = s.snapGrid ? 2 : 20;
        line.c = new Frac(BigInt(Math.round(Number(sl.value) * step)), BigInt(step));
        val.textContent = formatFracClean(line.c);
        recompute({ deferAlgebra: true });
      });
      sl.addEventListener('change', () => { store.endGesture(); recompute(); });
      row.append(lbl, sl, val);
      box.appendChild(row);
    });
    listEl.appendChild(box);
  });

  const profStr = [...a.profile.entries()].sort((x, y) => x[0] - y[0]).map(([k, v]) => `p${k}=${v}`).join(' ') || '—';
  document.getElementById('ch-stats').innerHTML = [
    ['Chambers C', `${a.chamberCount} (${a.boundedCount} bdd)`, 'Total affine chambers and bounded polygons inside R².'],
    ['Certified min', `${a.certifiedLower}`, `Subarrangement ≥ ${a.subBound}, Ceiling (q=${a.qBound}) ≥ ${a.ceilBound}.`],
    ['Generic max', `${a.maxChambers}`, 'Maximum chambers when all crossings are simple (k = 2).'],
    ['Reduction ω', `${a.omega}`, 'ω = C_max − C = Σ C(k−1, 2) p_k saved by triple+ crossings.'],
    ['Profile p_k', profStr, 'Count of finite intersections of multiplicity k.'],
  ].map(([k, v, tip]) => `<div class="stat-box" data-tip="${tip}"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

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

function renderFieldsPanels() {
  const s = store.state;
  const fs = s.fieldSettings;
  const complex = ctxData.complex;
  const fit = ctxData.fieldFit;

  document.getElementById('fld-tangential').checked = fs.tangential;
  document.getElementById('fld-divfree').checked = fs.divFree;
  document.getElementById('fld-compare-unc').checked = fs.compareUnconstrained;
  document.getElementById('fld-show-piv').checked = fs.showPivGrid;
  document.getElementById('fld-show-particles').checked = fs.showParticles;
  document.getElementById('fld-show-parcel').checked = fs.showParcel;
  document.getElementById('fld-degree').value = String(fs.degree);
  document.getElementById('fld-deg-val').textContent = String(fs.degree);
  const pBtn = document.getElementById('fld-particles-btn');
  pBtn.textContent = fs.playing ? 'Pause' : 'Play';
  pBtn.setAttribute('aria-pressed', String(fs.playing));

  for (const btn of document.querySelectorAll('#fld-smooth-group button')) {
    btn.setAttribute('aria-pressed', String(Number(btn.dataset.smooth) === fs.smoothness));
  }
  document.getElementById('fld-cell-summary').textContent = complex?.cells.length
    ? `${complex.cells.length} cell${complex.cells.length === 1 ? '' : 's'} · ${complex.interiorEdgeCount} seam${complex.interiorEdgeCount === 1 ? '' : 's'}`
    : 'Empty Σ';
  document.getElementById('fld-dim-badge').textContent = fit ? `dim = ${fit.dim}` : 'dim = 0';

  const kerCard = document.getElementById('fld-kernel-card');
  if (fit && fit.nullity > 0) {
    kerCard.hidden = false;
    document.getElementById('fld-nullity-badge').textContent = `${fit.nullity}D kernel`;
    const modeRow = document.getElementById('fld-kmode-row');
    const modeSel = document.getElementById('fld-kernel-mode');
    if (fit.nullity > 1) {
      modeRow.hidden = false;
      modeSel.innerHTML = Array.from({ length: Math.min(fit.nullity, 8) }, (_, i) => `<option value="${i}">Kernel mode ${i + 1} / ${fit.nullity}</option>`).join('');
      modeSel.value = String(fit.kernelMode);
    } else modeRow.hidden = true;
    document.getElementById('fld-kappa').value = String(fit.kernelAmp);
    document.getElementById('fld-kappa-val').textContent = fit.kernelAmp.toFixed(2);
  } else kerCard.hidden = true;

  const pinList = document.getElementById('fld-pin-list');
  pinList.innerHTML = '';
  for (const p of s.velPins) {
    const isSel = s.selectedPin?.kind === 'vel' && s.selectedPin.id === p.id;
    const row = document.createElement('div');
    row.className = `pin-row${isSel ? ' selected' : ''}`;
    row.innerHTML = `<div class="pin-row-head"><span>v(${p.x.toFixed(2)},${p.y.toFixed(2)})=(${p.u.toFixed(2)},${p.v.toFixed(2)})</span><button type="button" class="btn ghost small" style="padding:1px 5px">×</button></div>`;
    row.addEventListener('click', () => { s.selectedPin = { kind: 'vel', id: p.id }; renderFieldsPanels(); stage.draw(); });
    row.querySelector('button').addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => { st.velPins = st.velPins.filter((x) => x.id !== p.id); if (st.selectedPin?.id === p.id) st.selectedPin = null; });
      recompute();
    });
    pinList.appendChild(row);
  }
  for (const p of s.vortexPins) {
    const isSel = s.selectedPin?.kind === 'vortex' && s.selectedPin.id === p.id;
    const row = document.createElement('div');
    row.className = `pin-row${isSel ? ' selected' : ''}`;
    const head = document.createElement('div'); head.className = 'pin-row-head';
    const txt = document.createElement('span'); txt.textContent = `ω(${p.x.toFixed(2)},${p.y.toFixed(2)}) = ${p.omega.toFixed(2)}`;
    const del = document.createElement('button'); del.type = 'button'; del.className = 'btn ghost small'; del.style.padding = '1px 5px'; del.textContent = '×';
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      store.commit((st) => { st.vortexPins = st.vortexPins.filter((x) => x.id !== p.id); if (st.selectedPin?.id === p.id) st.selectedPin = null; });
      recompute();
    });
    head.append(txt, del);
    const sl = document.createElement('input');
    sl.type = 'range'; sl.min = '-15'; sl.max = '15'; sl.step = '0.25'; sl.value = String(p.omega);
    sl.addEventListener('pointerdown', () => store.beginGesture());
    sl.addEventListener('input', () => {
      p.omega = Number(sl.value);
      txt.textContent = `ω(${p.x.toFixed(2)},${p.y.toFixed(2)}) = ${p.omega.toFixed(2)}`;
      recomputeFields(); stage.invalidateHeatmap(); stage.draw(); renderFieldsStatsOnly();
    });
    sl.addEventListener('change', () => { store.endGesture(); recompute(); });
    row.append(head, sl);
    row.addEventListener('click', () => { s.selectedPin = { kind: 'vortex', id: p.id }; renderFieldsPanels(); stage.draw(); });
    pinList.appendChild(row);
  }
  if (!s.velPins.length && !s.vortexPins.length) {
    pinList.innerHTML = '<div class="mini-note" style="margin:0">Pick Velocity or Vortex on the toolbar to place pins inside Σ.</div>';
  }
  renderFieldsStatsOnly();
}

function renderFieldsStatsOnly() {
  const fit = ctxData.fieldFit;
  const badge = document.getElementById('fld-status-badge');
  const stats = document.getElementById('fld-stats');
  const jumps = document.getElementById('fld-jumps');
  if (!fit) { badge.className = 'status-badge'; badge.textContent = 'Select cells'; stats.innerHTML = ''; jumps.innerHTML = ''; return; }
  const regime = fit.numEqs === 0 ? 'No pins' : fit.nullity > 0 ? `Underdetermined (${fit.nullity}D ker)` : fit.rmse < 1e-6 ? 'Exact fit' : 'Least-squares';
  badge.className = `status-badge ${fit.nullity > 0 ? 'spog' : 'free'}`;
  badge.textContent = regime;
  const tel = ctxData.escapeStats2D || stage.getFieldTelemetry();
  const uncNote = ctxData.uncFit ? ` (base ${ctxData.uncFit.maxLeak.toFixed(2)})` : '';
  const areaStr = ctxData.uncFit
    ? `${tel.propAreaRatio.toFixed(3)} (base ${tel.baseAreaRatio.toFixed(2)})`
    : tel.propAreaRatio.toFixed(3);
  const escStr = ctxData.uncFit
    ? `${tel.propEscapes} (base ${tel.baseEscapes})`
    : `${tel.propEscapes}`;
  stats.innerHTML = [
    ['Space dim', `${fit.dim}`, 'Dimension of the constrained piecewise polynomial space V(Σ).'],
    ['Rank / Eqs', `${fit.rank} / ${fit.numEqs}`, 'Effective rank of the pin observation matrix (2 rows/vel, 1 row/vortex).'],
    ['Max |ξ·n|', `${fit.maxLeak < 1e-10 ? '<1e-10' : fit.maxLeak.toExponential(1)}${uncNote}`, 'Maximum normal velocity leakage along exterior walls ∂Σ.'],
    ['Mean |∇·ξ|', fit.meanDiv < 1e-10 ? '<1e-10' : fit.meanDiv.toExponential(1), 'Mean absolute divergence sampled inside Σ.'],
    ['Area A/A₀', areaStr, 'Exact shoelace area ratio of the advected fluid parcel (1.000 = volume/area-preserving).'],
    ['Wall escapes', escStr, 'Active tracer trajectories breaching exterior walls ∂Σ.'],
  ].map(([k, v, tip]) => `<div class="stat-box" data-tip="${tip}"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

  if (ctxData.complex?.interiorEdgeCount > 0) {
    jumps.innerHTML = ['C⁰ jump', 'C¹ jump', 'C² jump'].map((lbl, ord) => {
      const val = fit.seamJumps[ord];
      return `<div class="jump-box ${val < 1e-7 ? 'smooth' : 'rough'}" data-tip="Max component jump across interior seams at derivative order ${ord}.">${lbl}: ${val < 1e-10 ? '<1e-10' : val.toExponential(1)}</div>`;
    }).join('');
  } else jumps.innerHTML = '<div class="jump-box" style="grid-column:1/-1">Single convex cell — no interior seams.</div>';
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
  document.getElementById('f3d-show-streaks').checked = f3.showStreaks;
  document.getElementById('f3d-show-parcel').checked = f3.showParcel;
  document.getElementById('f3d-show-leak').checked = f3.showLeakTint;
  document.getElementById('f3d-show-probes').checked = f3.showProbes;
  for (const btn of document.querySelectorAll('#f3d-slice-group button')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.axis === f3.sliceAxis));
  }
  const p3Btn = document.getElementById('f3d-play-btn');
  p3Btn.textContent = fs.playing ? 'Pause' : 'Play';
  p3Btn.setAttribute('aria-pressed', String(fs.playing));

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
        <td>Baseline (${baseLabel})</td>
        <td>${baseFit.dim}</td>
        <td>${(100 * baseFit.relErr).toFixed(1)}%</td>
        <td class="${baseFit.maxLeak < 1e-8 ? 'metric-good' : 'metric-bad'}">${fmtExp(baseFit.maxLeak)}</td>
        <td class="${baseFit.meanDiv < 1e-8 ? 'metric-good' : 'metric-bad'}">${fmtExp(baseFit.meanDiv)}</td>
        <td class="${eClass(tel.baseEscapes)}">${tel.baseEscapes} / ${tel.totalTracers}</td>
        <td class="${vClass(tel.baseVolRatio)}">${tel.baseVolRatio.toFixed(3)}</td>
      </tr>
      <tr>
        <td>Proposed (Div-Free + Tangent)</td>
        <td>${propFit.dim}</td>
        <td class="metric-good">${(100 * propFit.relErr).toFixed(1)}%</td>
        <td class="${propFit.maxLeak < 1e-8 ? 'metric-good' : 'metric-warn'}">${fmtExp(propFit.maxLeak)}</td>
        <td class="${propFit.meanDiv < 1e-8 ? 'metric-good' : 'metric-warn'}">${fmtExp(propFit.meanDiv)}</td>
        <td class="${eClass(tel.propEscapes)}">${tel.propEscapes} / ${tel.totalTracers}</td>
        <td class="${vClass(tel.propVolRatio)}">${tel.propVolRatio.toFixed(3)}</td>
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
  togglePresetCatalog(false);
  const s = store.state;
  s.mode = mode;
  s.showConingPanel = mode === 'arrangements';
  probePill.textContent = '(0.00, 0.00)';
  stage.clearPendingStep();
  const hashName = mode === 'fields' && s.fieldDim === '3d' ? 'fields3d' : mode;
  history.replaceState(null, '', `#${hashName}?preset=${s.presetId}`);
  recompute({ fit });
  syncParticleLoop();
}

// --- Event Wiring ---
for (const a of document.querySelectorAll('.tab-bar a')) {
  a.addEventListener('click', (e) => { e.preventDefault(); switchMode(a.dataset.mode, { fit: a.dataset.mode === 'fields' }); });
}
document.getElementById('btn-prev-preset').addEventListener('click', () => stepPreset(-1));
document.getElementById('btn-next-preset').addEventListener('click', () => stepPreset(1));
document.getElementById('btn-browse-presets').addEventListener('click', () => togglePresetCatalog());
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
document.getElementById('btn-undo').addEventListener('click', () => { if (store.undo()) recompute(); });
document.getElementById('btn-redo').addEventListener('click', () => { if (store.redo()) recompute(); });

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
document.getElementById('cone-cam-reset').addEventListener('click', () => coningView.resetCamera());

document.getElementById('dock-grid').addEventListener('click', () => { store.state.viewPrefs.showGrid = !store.state.viewPrefs.showGrid; renderToolbar(); stage.draw(); });
document.getElementById('dock-axes').addEventListener('click', () => { store.state.viewPrefs.showAxes = !store.state.viewPrefs.showAxes; renderToolbar(); stage.draw(); });
document.getElementById('dock-labels').addEventListener('click', () => { store.state.viewPrefs.showLabels = !store.state.viewPrefs.showLabels; renderToolbar(); stage.draw(); });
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
document.getElementById('btn-dec-m').addEventListener('click', () => {
  const id = store.state.selectedLineId;
  if (id === null) return;
  store.commit((s) => {
    const line = s.lines.find((l) => l.id === id);
    if (line) line.multiplicity = Math.max(1, getLineMultiplicity(line) - 1);
  });
  recompute();
});
document.getElementById('btn-inc-m').addEventListener('click', () => {
  const id = store.state.selectedLineId;
  if (id === null) return;
  store.commit((s) => {
    const line = s.lines.find((l) => l.id === id);
    if (line) line.multiplicity = Math.min(9, getLineMultiplicity(line) + 1);
  });
  recompute();
});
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

// Close preset catalog when clicking outside #preset-bar
document.addEventListener('pointerdown', (e) => {
  if (presetCatalogOpen) {
    const bar = document.getElementById('preset-bar');
    if (bar && !bar.contains(e.target)) togglePresetCatalog(false);
  }
});

// Fields 2D/3D switcher & shared PIV toolbar controls
for (const btn of document.querySelectorAll('#fld-dim-switch button')) {
  btn.addEventListener('click', () => {
    togglePresetCatalog(false);
    store.state.fieldDim = btn.dataset.fdim;
    const hashName = store.state.fieldDim === '3d' ? 'fields3d' : 'fields';
    history.replaceState(null, '', `#${hashName}?preset=${store.state.presetId}`);
    recompute({ fit: store.state.fieldDim === '2d' });
    syncParticleLoop();
  });
}
const toggleFieldPlay = () => {
  store.state.fieldSettings.playing = !store.state.fieldSettings.playing;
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

// Fields 2D controls
document.getElementById('fld-select-all').addEventListener('click', () => {
  store.commit((s) => {
    s.selectedChamberCentroids = ctxData.analysis.chambers.filter((c) => c.bounded).map((c) => c.centroid.slice());
    s.userClearedDomain = false;
  });
  recompute();
});
document.getElementById('fld-clear-cells').addEventListener('click', () => {
  store.commit((s) => {
    s.selectedChamberCentroids = [];
    s.userClearedDomain = true;
  });
  recompute();
});
document.getElementById('fld-tangential').addEventListener('change', (e) => {
  store.commit((s) => { s.fieldSettings.tangential = e.target.checked; s.fieldSettings.kernelAmp = 0; });
  recompute();
});
document.getElementById('fld-divfree').addEventListener('change', (e) => {
  store.commit((s) => { s.fieldSettings.divFree = e.target.checked; s.fieldSettings.kernelAmp = 0; });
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
  syncParticleLoop(); stage.draw();
});
document.getElementById('fld-particles-btn').addEventListener('click', toggleFieldPlay);
document.getElementById('fld-replay-btn').addEventListener('click', replayFieldAnim);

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
document.getElementById('f3d-play-btn').addEventListener('click', toggleFieldPlay);
document.getElementById('f3d-replay-btn').addEventListener('click', replayFieldAnim);
document.getElementById('f3d-cam-reset').addEventListener('click', () => field3dView.resetCamera());
for (const btn of document.querySelectorAll('#fld-smooth-group button')) {
  btn.addEventListener('click', () => {
    store.commit((s) => { s.fieldSettings.smoothness = Number(btn.dataset.smooth); s.fieldSettings.kernelAmp = 0; });
    recompute();
  });
}
document.getElementById('fld-degree').addEventListener('input', (e) => {
  store.state.fieldSettings.degree = Number(e.target.value);
  store.state.fieldSettings.kernelAmp = 0;
  document.getElementById('fld-deg-val').textContent = e.target.value;
  recomputeFields(); stage.invalidateHeatmap(); renderFieldsPanels(); stage.draw();
});
document.getElementById('fld-loocv-btn').addEventListener('click', () => {
  const note = document.getElementById('fld-loocv-note');
  if (!ctxData.complex?.cells.length) { note.textContent = 'Select at least one chamber first.'; return; }
  const fs = store.state.fieldSettings;
  const res = autoSelectDegreeLoo(ctxData.complex, {
    velPins: store.state.velPins, vortexPins: store.state.vortexPins,
    tangential: fs.tangential, divFree: fs.divFree, smoothness: fs.smoothness, minDeg: 1, maxDeg: 7,
  });
  if (res.bestDegree === null) { note.textContent = 'Add more pins so at least one degree is overdetermined (rank < #eqs).'; return; }
  store.commit((s) => { s.fieldSettings.degree = res.bestDegree; s.fieldSettings.kernelAmp = 0; });
  note.textContent = `LOO-CV selected k = ${res.bestDegree}: ` + res.scores.filter((x) => Number.isFinite(x.score)).map((x) => `k${x.degree}:${x.score.toExponential(1)}`).join(' · ');
  recompute();
});
document.getElementById('fld-kernel-mode').addEventListener('change', (e) => {
  store.state.fieldSettings.kernelMode = Number(e.target.value);
  recomputeFields(); stage.invalidateHeatmap(); stage.draw();
});
document.getElementById('fld-kappa').addEventListener('input', (e) => {
  store.state.fieldSettings.kernelAmp = Number(e.target.value);
  document.getElementById('fld-kappa-val').textContent = store.state.fieldSettings.kernelAmp.toFixed(2);
  recomputeFields(); stage.invalidateHeatmap(); renderFieldsStatsOnly(); stage.draw();
});
document.getElementById('fld-kappa-reset').addEventListener('click', () => {
  store.state.fieldSettings.kernelAmp = 0;
  recomputeFields(); stage.invalidateHeatmap(); renderFieldsPanels(); stage.draw();
});
document.getElementById('fld-clear-pins').addEventListener('click', () => {
  store.commit((s) => { s.velPins = []; s.vortexPins = []; s.selectedPin = null; s.fieldSettings.kernelAmp = 0; });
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
  store.commit((s) => { s.velPins = pts.map((p) => ({ id: s.nextPinId++, ...p })); s.vortexPins = []; s.selectedPin = null; s.fieldSettings.kernelAmp = 0; });
  recompute();
});

// Keyboard shortcuts (Esc -> close catalog / Move, [ / ] -> step preset, Undo/Redo, Delete, tool keys, Arrow nudge)
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (presetCatalogOpen) { togglePresetCatalog(false); return; }
    hideContextMenu();
    hideInlineEditor();
    stage.clearPendingStep();
    if (!e.target.matches('input, select, textarea')) {
      store.setTool(store.state.mode === 'fields' ? 'edit-pins' : 'select');
      renderToolbar();
      stage.draw();
    }
    return;
  }
  if (e.target.matches('input, select, textarea')) return;
  if (e.key === '[' && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); stepPreset(-1); return; }
  if (e.key === ']' && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); stepPreset(1); return; }
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) { e.preventDefault(); if (store.undo()) recompute(); return; }
  if ((mod && e.key.toLowerCase() === 'y') || (mod && e.key.toLowerCase() === 'z' && e.shiftKey)) { e.preventDefault(); if (store.redo()) recompute(); return; }

  const s = store.state;
  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (s.mode === 'fields' && s.selectedPin) {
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
    if (s.mode === 'fields' && s.selectedPin) {
      e.preventDefault();
      store.commit((st) => {
        const list = st.selectedPin.kind === 'vel' ? st.velPins : st.vortexPins;
        const p = list.find((x) => x.id === st.selectedPin.id);
        if (p) { p.x += dx * stepNum; p.y += dy * stepNum; }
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
  if (k === 'v') { store.setTool(s.mode === 'fields' ? 'edit-pins' : 'select'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'p' && s.mode !== 'fields') { store.setTool('point'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'l' && s.mode !== 'fields') { store.setTool('add-line'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'g' && s.mode !== 'fields') { store.setTool('parallel'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 't' && s.mode !== 'fields') { store.setTool('perp'); stage.clearPendingStep(); renderToolbar(); }
  else if (k === 'a' && s.mode === 'fields') { store.setTool('add-vel'); renderToolbar(); }
  else if (k === 'w' && s.mode === 'fields') { store.setTool('add-vortex'); renderToolbar(); }
  else if (k === 'd' && s.mode === 'fields') { store.setTool('toggle-cells'); renderToolbar(); }
});

window.addEventListener('hashchange', () => {
  const next = parseInitialHash();
  const s = store.state;
  const presetChanged = new URLSearchParams(location.hash.slice(1).split('?')[1]).has('preset') && next.presetId !== s.presetId;
  s.mode = next.mode;
  s.fieldDim = next.fieldDim;
  s.showConingPanel = next.mode === 'arrangements';
  togglePresetCatalog(false);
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
