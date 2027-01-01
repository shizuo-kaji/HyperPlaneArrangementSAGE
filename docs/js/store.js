// Shared workbench state store with dynamic constructions and transactional Undo/Redo (DOM-free).

import { Frac } from './rational.js';
import { cloneLine } from './planar.js';
import { clonePoint, makePoint, resolveConstruction } from './construction.js';
import { getPresetById, instantiatePresetLines } from './presets.js';
import { prefersReducedMotion } from './ui.js';

const MAX_UNDO = 80;
export const DEFAULT_SEED_3D = 2026;

function clonePin(p) {
  return { ...p };
}

function serializeSnapshot(snap) {
  return JSON.stringify({
    presetId: snap.presetId,
    points: snap.points.map((p) => [
      p.id, p.label, p.kind, p.x.toString(), p.y.toString(),
      p.hostLineId ?? null, p.line1Id ?? null, p.line2Id ?? null,
      Boolean(p.locked), p.active,
    ]),
    lines: snap.lines.map((l) => [
      l.id, l.label, l.kind || 'eq', l.a, l.b, l.c.toString(), l.active,
      Math.max(1, Math.min(9, Math.trunc(l.multiplicity ?? 1))),
      l.p1Id ?? null, l.p2Id ?? null, l.pointId ?? null, l.refLineId ?? null,
    ]),
    coned: snap.coned,
    infMultiplicity: Math.max(1, Math.min(9, Math.trunc(snap.infMultiplicity ?? 1))),
    selectedLineId: snap.selectedLineId,
    selectedPointId: snap.selectedPointId,
    selectedChamberCentroids: snap.selectedChamberCentroids.map(([x, y]) => [Number(x.toFixed(6)), Number(y.toFixed(6))]),
    selectedChamberSigs: (snap.selectedChamberSigs || []).map((sig) => (sig || []).map(([id, sgn]) => [id, sgn])),
    userClearedDomain: Boolean(snap.userClearedDomain),
    velPins: snap.velPins.map((p) => [p.id, Number(p.x.toFixed(6)), Number(p.y.toFixed(6)), Number(p.u.toFixed(6)), Number(p.v.toFixed(6))]),
    vortexPins: snap.vortexPins.map((p) => [p.id, Number(p.x.toFixed(6)), Number(p.y.toFixed(6)), Number(p.omega.toFixed(6))]),
    fieldSettings: {
      degree: snap.fieldSettings.degree,
      smoothness: snap.fieldSettings.smoothness,
      tangential: snap.fieldSettings.tangential,
      divFree: snap.fieldSettings.divFree,
    },
    showZieglerConic: snap.showZieglerConic,
  });
}

function cloneSnapshot(state) {
  return {
    presetId: state.presetId,
    points: state.points.map(clonePoint),
    lines: state.lines.map(cloneLine),
    coned: state.coned,
    infMultiplicity: Math.max(1, Math.min(9, Math.trunc(state.infMultiplicity ?? 1))),
    selectedLineId: state.selectedLineId,
    selectedPointId: state.selectedPointId,
    selectedChamberCentroids: state.selectedChamberCentroids.map(([x, y]) => [x, y]),
    selectedChamberSigs: (state.selectedChamberSigs || []).map((sig) => (sig || []).map(([id, sgn]) => [id, sgn])),
    userClearedDomain: Boolean(state.userClearedDomain),
    velPins: state.velPins.map(clonePin),
    vortexPins: state.vortexPins.map(clonePin),
    fieldSettings: {
      degree: state.fieldSettings.degree,
      smoothness: state.fieldSettings.smoothness,
      tangential: state.fieldSettings.tangential,
      divFree: state.fieldSettings.divFree,
    },
    showZieglerConic: Boolean(state.showZieglerConic),
    nextLineId: state.nextLineId,
    nextPointId: state.nextPointId,
    nextPinId: state.nextPinId,
  };
}

function restoreSnapshot(state, snap) {
  state.presetId = snap.presetId;
  state.points = snap.points.map((p) => clonePoint(p));
  state.lines = snap.lines.map((l) => ({
    ...cloneLine(l),
    c: new Frac(l.c.num, l.c.den),
  }));
  state.coned = snap.coned;
  state.infMultiplicity = Math.max(1, Math.min(9, Math.trunc(snap.infMultiplicity ?? 1)));
  state.selectedLineId = snap.selectedLineId;
  state.selectedPointId = snap.selectedPointId;
  state.selectedChamberCentroids = snap.selectedChamberCentroids.map(([x, y]) => [x, y]);
  state.selectedChamberSigs = (snap.selectedChamberSigs || []).map((sig) => (sig || []).map(([id, sgn]) => [id, sgn]));
  state.userClearedDomain = Boolean(snap.userClearedDomain);
  state.velPins = snap.velPins.map(clonePin);
  state.vortexPins = snap.vortexPins.map(clonePin);
  state.fieldSettings = {
    ...state.fieldSettings,
    degree: snap.fieldSettings.degree,
    smoothness: snap.fieldSettings.smoothness,
    tangential: snap.fieldSettings.tangential,
    divFree: snap.fieldSettings.divFree,
  };
  state.showZieglerConic = Boolean(snap.showZieglerConic);
  state.nextLineId = Math.max(state.nextLineId, snap.nextLineId);
  state.nextPointId = Math.max(state.nextPointId, snap.nextPointId);
  state.nextPinId = Math.max(state.nextPinId, snap.nextPinId);
  resolveConstruction(state.points, state.lines);
  if (state.selectedLineId !== null && !state.lines.some((l) => l.id === state.selectedLineId)) {
    state.selectedLineId = state.lines[0]?.id ?? null;
  }
  if (state.selectedPointId !== null && !state.points.some((p) => p.id === state.selectedPointId)) {
    state.selectedPointId = null;
  }
  if (state.selectedPin) {
    const exists = state.selectedPin.kind === 'vel'
      ? state.velPins.some((p) => p.id === state.selectedPin.id)
      : state.vortexPins.some((p) => p.id === state.selectedPin.id);
    if (!exists) state.selectedPin = null;
  }
}

function instantiatePresetGeometry(preset, startLineId, startPointId) {
  const lines = instantiatePresetLines(preset).map((l, idx) => ({ ...l, id: startLineId + idx }));
  const points = [];
  let nextPointId = startPointId;
  const ptByLabel = new Map();

  for (const pd of preset.points || []) {
    const hostLine = pd.hostLineIdx !== undefined ? lines[pd.hostLineIdx] : null;
    const pt = makePoint(pd.x, pd.y, {
      id: nextPointId++,
      label: pd.label,
      kind: pd.kind || 'free',
      hostLineId: hostLine?.id ?? null,
      locked: Boolean(pd.locked),
    });
    if (pt) {
      points.push(pt);
      ptByLabel.set(pt.label, pt);
    }
  }

  for (const ld of preset.lineDefs || []) {
    const ln = lines[ld.lineIdx];
    if (!ln) continue;
    if (ld.kind === 'two-point') {
      const p1 = ptByLabel.get(ld.p1Label);
      const p2 = ptByLabel.get(ld.p2Label);
      if (p1 && p2) {
        ln.kind = 'two-point';
        ln.p1Id = p1.id;
        ln.p2Id = p2.id;
      }
    }
  }

  resolveConstruction(points, lines);
  return {
    lines,
    points,
    nextLineId: startLineId + lines.length,
    nextPointId,
  };
}

export function createStore(initialPresetId = 'braid_a3') {
  const preset = getPresetById(initialPresetId);
  const geom = instantiatePresetGeometry(preset, 1, 1);
  let nextPinId = 1;
  const velPins = (preset.velPins || []).map((p) => ({ id: nextPinId++, ...p }));
  const vortexPins = (preset.vortexPins || []).map((p) => ({ id: nextPinId++, ...p }));

  const state = {
    mode: 'arrangements', // 'arrangements' | 'chambers' | 'fields'
    presetId: preset.id,
    points: geom.points,
    lines: geom.lines,
    coned: preset.coned !== false,
    infMultiplicity: Math.max(1, Math.min(9, Math.trunc(preset.infMultiplicity ?? 1))),
    selectedLineId: geom.lines[preset.selectedLineIdx ?? 0]?.id ?? geom.lines[0]?.id ?? null,
    selectedPointId: null,
    hoveredObject: null, // { type: 'line' | 'point', id }
    previewAdditionLine: null,
    toolByMode: {
      arrangements: 'select', // 'select' | 'point' | 'add-line' | 'parallel' | 'perp'
      chambers: 'select',     // 'select' | 'point' | 'add-line' | 'parallel' | 'perp'
      fields: 'edit-pins',    // 'edit-pins' | 'add-vel' | 'add-vortex' | 'toggle-cells'
    },
    snapGrid: true,
    viewPrefs: {
      showGrid: true,
      showAxes: true,
      showLabels: true,
    },
    showConingPanel: true,
    coningSubmode: '3d', // '3d' | 'rp2'
    selectedGenIdx: 1,   // -1 = off, 0.. = generator index
    hoverFlatId: null,
    pinnedFlatId: null,
    showZieglerConic: Boolean(preset.showZieglerConic),
    selectedChamberCentroids: (preset.domainCentroids || []).map(([x, y]) => [x, y]),
    selectedChamberSigs: [],
    userClearedDomain: false,
    velPins,
    vortexPins,
    selectedPin: null,
    fieldDim: '2d', // '2d' | '3d'
    fieldSettings: {
      degree: preset.fieldSettings?.degree ?? 4,
      smoothness: preset.fieldSettings?.smoothness ?? 1,
      tangential: preset.fieldSettings?.tangential ?? true,
      divFree: preset.fieldSettings?.divFree ?? true,
      compareUnconstrained: true,
      scalarLayer: 'vorticity', // 'none' | 'vorticity' | 'speed' | 'divergence'
      showPivGrid: true,
      showParticles: true,
      showParcel: true,
      playing: !prefersReducedMotion(),
      parcelCenter: null,
      kernelMode: 0,
      kernelAmp: 0,
      freeWeights: [0, 0, 0],
      isolateNullMode: false,
      showPinInspector: true,
    },
    field3d: {
      polyId: 'octahedron',
      baselineMode: 'unconstrained', // 'unconstrained' | 'tangential'
      proposedMode: 'div-free',
      degree: 6,
      nObs: 36,
      noise: 0.05,
      slabOnly: false,
      seed: DEFAULT_SEED_3D,
      sliceAxis: 'z', // 'none' | 'x' | 'y' | 'z'
      slicePos: 0.0,
      showStreaks: true,
      showParcel: true,
      showProbes: false,
      showLeakTint: true,
    },
    viewport: { panX: 0, panY: 0, zoom: 1 },
    nextLineId: geom.nextLineId,
    nextPointId: geom.nextPointId,
    nextPinId,
    reachedChamberCounts: new Set(),
  };

  let undoStack = [];
  let redoStack = [];
  let gestureSnap = null;
  let gestureKey = null;

  function canUndo() { return undoStack.length > 0; }
  function canRedo() { return redoStack.length > 0; }

  function pushUndo(snap) {
    undoStack.push(snap);
    if (undoStack.length > MAX_UNDO) undoStack.shift();
    redoStack = [];
  }

  function commit(mutatorFn) {
    const before = cloneSnapshot(state);
    const beforeKey = serializeSnapshot(before);
    mutatorFn(state);
    resolveConstruction(state.points, state.lines);
    const afterKey = serializeSnapshot(state);
    if (afterKey !== beforeKey) {
      pushUndo(before);
      return true;
    }
    return false;
  }

  function beginGesture() {
    if (gestureSnap) return;
    gestureSnap = cloneSnapshot(state);
    gestureKey = serializeSnapshot(gestureSnap);
  }

  function endGesture() {
    if (!gestureSnap) return false;
    resolveConstruction(state.points, state.lines);
    const afterKey = serializeSnapshot(state);
    const changed = afterKey !== gestureKey;
    if (changed) pushUndo(gestureSnap);
    gestureSnap = null;
    gestureKey = null;
    return changed;
  }

  function undo() {
    if (!undoStack.length) return false;
    const cur = cloneSnapshot(state);
    const prev = undoStack.pop();
    redoStack.push(cur);
    restoreSnapshot(state, prev);
    state.fieldSettings.kernelAmp = 0;
    state.fieldSettings.freeWeights = [0, 0, 0];
    state.fieldSettings.isolateNullMode = false;
    return true;
  }

  function redo() {
    if (!redoStack.length) return false;
    const cur = cloneSnapshot(state);
    const next = redoStack.pop();
    undoStack.push(cur);
    restoreSnapshot(state, next);
    state.fieldSettings.kernelAmp = 0;
    state.fieldSettings.freeWeights = [0, 0, 0];
    state.fieldSettings.isolateNullMode = false;
    return true;
  }

  function loadPreset(presetId, { recordUndo = true, preserveMode = true } = {}) {
    const p = getPresetById(presetId);
    const apply = (s) => {
      const g = instantiatePresetGeometry(p, s.nextLineId, s.nextPointId);
      s.presetId = p.id;
      s.lines = g.lines;
      s.points = g.points;
      s.nextLineId = g.nextLineId;
      s.nextPointId = g.nextPointId;
      s.coned = p.coned !== false;
      s.infMultiplicity = Math.max(1, Math.min(9, Math.trunc(p.infMultiplicity ?? 1)));
      s.selectedGenIdx = p.infMultiplicity > 1 || p.lineMultiplicity > 1 ? 0 : 1;
      s.selectedLineId = s.lines[p.selectedLineIdx ?? 0]?.id ?? s.lines[0]?.id ?? null;
      s.selectedPointId = null;
      s.hoveredObject = null;
      s.showZieglerConic = Boolean(p.showZieglerConic);
      s.selectedChamberCentroids = (p.domainCentroids || []).map(([x, y]) => [x, y]);
      s.selectedChamberSigs = [];
      s.userClearedDomain = false;
      s.velPins = (p.velPins || []).map((pin) => ({ id: s.nextPinId++, ...pin }));
      s.vortexPins = (p.vortexPins || []).map((pin) => ({ id: s.nextPinId++, ...pin }));
      s.selectedPin = null;
      s.fieldSettings = {
        ...s.fieldSettings,
        degree: p.fieldSettings?.degree ?? 4,
        smoothness: p.fieldSettings?.smoothness ?? 1,
        tangential: p.fieldSettings?.tangential ?? true,
        divFree: p.fieldSettings?.divFree ?? true,
        parcelCenter: null,
        kernelMode: 0,
        kernelAmp: 0,
        freeWeights: [0, 0, 0],
        isolateNullMode: false,
        showPinInspector: s.fieldSettings?.showPinInspector ?? true,
      };
      s.hoverFlatId = null;
      s.pinnedFlatId = null;
      s.previewAdditionLine = null;
      s.reachedChamberCounts = new Set();
      s.viewport = { panX: 0, panY: 0, zoom: 1 };
      if (!preserveMode) s.mode = 'arrangements';
    };
    if (recordUndo) commit(apply);
    else apply(state);
    return p;
  }

  function currentTool() {
    return state.toolByMode[state.mode] || 'select';
  }

  function setTool(tool) {
    state.toolByMode[state.mode] = tool;
  }

  return {
    state,
    commit,
    beginGesture,
    endGesture,
    undo,
    redo,
    canUndo,
    canRedo,
    loadPreset,
    currentTool,
    setTool,
  };
}
