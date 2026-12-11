// Tab 2: Planar Affine Line Arrangements, Chamber Decomposition, Multiplicity Crossings,
// B2-Type Determinant Criterion, & Certified Lower Bounds (matching chamber_bounds.py).

import { prepCanvas } from './i18n.js';

const DIR_COLORS = ['#1d4ed8', '#0f766e', '#d97706', '#7c3aed', '#db2777'];

const PRESETS = [
  {
    id: 'b2_2222',
    label: 'B₂ (2,2,2,2) — Min 25',
    normals: [[1, 0], [0, 1], [1, 1], [1, -1]],
    offsets: [[0, 1], [0, 1], [0, 1], [0, 1]],
  },
  {
    id: 'nonb2_2222',
    label: 'Non-B₂ (2,2,2,2) — Min 26',
    normals: [[0, 1], [1, 0], [1, 2], [2, 1]],
    offsets: [[-1, 0], [0, 2], [-2, 0], [-1, 0]],
  },
  {
    id: 'generic_2222',
    label: 'Generic (2,2,2,2) — Max 33',
    normals: [[1, 0], [0, 1], [1, 1], [1, -1]],
    offsets: [[-1.6, 1.3], [-1.2, 1.7], [-0.4, 2.2], [-2.1, 0.9]],
  },
  {
    id: 'triple_333',
    label: '3 Directions (3,3,3) — Min 28',
    normals: [[1, 0], [0, 1], [1, 1]],
    offsets: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
  },
  {
    id: 'five_dirs',
    label: '5 Directions (2,2,2,2,2)',
    normals: [[1, 0], [0, 1], [1, 1], [1, -1], [2, 1]],
    offsets: [[-0.5, 0.5], [-0.5, 0.5], [0, 1], [-1, 0], [-0.5, 1.5]],
  },
];

function det2(a, b) {
  return a[0] * b[1] - a[1] * b[0];
}

export function isB2Type(normals) {
  if (normals.length !== 4) return false;
  const [a, b, c, d] = normals;
  for (const [a1, a2, a3, a4] of [[a, b, c, d], [a, c, b, d], [a, d, b, c]]) {
    if (det2(a3, a1) * det2(a4, a2) + det2(a3, a2) * det2(a4, a1) === 0) return true;
  }
  return false;
}

function minchamberN2(a, b) { return (a + 1) * (b + 1); }
function minchamberN3(vals) {
  const [a1, a2, a3] = [...vals].sort((x, y) => y - x);
  return (a1 + 1) * (a2 + a3 + 1) + Math.floor(Math.max(-a1 + a2 + a3, 1) ** 2 / 4);
}
function ordinaryPointLowerBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  if (n < 2) return 0;
  const h = total + 1;
  const proj = h === 7 ? Math.floor((3 * h + 6) / 7) : Math.floor((6 * h + 12) / 13);
  return Math.max(0, 3 + total - 2 * n, proj - m.filter((v) => v === 1).length);
}
function subarrangementBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  let best = 1;
  for (let i = 0; i < n; i++) {
    best = Math.max(best, (m[i] + 1) + (m[i] + 1) * (total - m[i]));
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const small = minchamberN2(m[i], m[j]);
      const mx = Math.max(m[i], m[j]);
      best = Math.max(best, small + (mx + 1) * (total - m[i] - m[j]));
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (let k = j + 1; k < n; k++) {
        const small = minchamberN3([m[i], m[j], m[k]]);
        const mx = Math.max(m[i], m[j], m[k]);
        best = Math.max(best, small + (mx + 1) * (total - m[i] - m[j] - m[k]));
      }
    }
  }
  return best;
}
function ceilingBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  if (n < 2) return total + 1;
  let pairs = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs += m[i] * m[j];
  const q = ordinaryPointLowerBound(m);
  const num = 2 * pairs + (n - 2) * q;
  return 1 + total + Math.ceil(num / n);
}

// Clip a convex polygon against a*x + b*y <= c (keepNeg=true) or >= c (keepNeg=false)
function clipPolyHalfplane(poly, a, b, c, keepNeg) {
  const sgn = keepNeg ? 1 : -1;
  const val = (p) => sgn * (a * p[0] + b * p[1] - c);
  const out = [];
  const n = poly.length;
  const eps = 1e-10;
  for (let i = 0; i < n; i++) {
    const P = poly[i];
    const Q = poly[(i + 1) % n];
    const vP = val(P), vQ = val(Q);
    const inP = vP <= eps, inQ = vQ <= eps;
    if (inP && inQ) {
      out.push(Q);
    } else if (inP && !inQ) {
      const t = vP / (vP - vQ);
      out.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])]);
    } else if (!inP && inQ) {
      const t = vP / (vP - vQ);
      out.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])]);
      out.push(Q);
    }
  }
  // Remove tiny duplicate edges
  const cleaned = [];
  for (const p of out) {
    if (!cleaned.length || Math.hypot(p[0] - cleaned[cleaned.length - 1][0], p[1] - cleaned[cleaned.length - 1][1]) > 1e-8) {
      cleaned.push(p);
    }
  }
  if (cleaned.length > 1 && Math.hypot(cleaned[0][0] - cleaned[cleaned.length - 1][0], cleaned[0][1] - cleaned[cleaned.length - 1][1]) <= 1e-8) {
    cleaned.pop();
  }
  return cleaned;
}

function polyArea(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    a += x1 * y2 - x2 * y1;
  }
  return 0.5 * Math.abs(a);
}

export function analyzePlanarArrangement(normals, offsetsByDir, B = 6.5) {
  // Flatten & deduplicate nearly-coincident lines
  const lines = [];
  normals.forEach((n, dirIdx) => {
    const normLen = Math.hypot(n[0], n[1]);
    offsetsByDir[dirIdx].forEach((c, lineIdx) => {
      const keyNorm = [n[0] / normLen, n[1] / normLen, c / normLen];
      const dup = lines.some(
        (L) => Math.abs(L.un[0] - keyNorm[0]) < 1e-8 && Math.abs(L.un[1] - keyNorm[1]) < 1e-8 && Math.abs(L.uc - keyNorm[2]) < 1e-6,
      );
      if (!dup) {
        lines.push({ dirIdx, lineIdx, a: n[0], b: n[1], c, un: [keyNorm[0], keyNorm[1]], uc: keyNorm[2] });
      }
    });
  });

  // Compute intersection points & multiplicities
  const points = [];
  const eps = 1e-6;
  for (let i = 0; i < lines.length; i++) {
    for (let j = i + 1; j < lines.length; j++) {
      const l1 = lines[i], l2 = lines[j];
      const d = l1.a * l2.b - l1.b * l2.a;
      if (Math.abs(d) < 1e-9) continue;
      const x = (l1.c * l2.b - l1.b * l2.c) / d;
      const y = (l1.a * l2.c - l1.c * l2.a) / d;
      let hit = points.find((pt) => Math.hypot(pt.x - x, pt.y - y) < eps);
      if (!hit) {
        hit = { x, y, lines: new Set([i, j]) };
        points.push(hit);
      } else {
        hit.lines.add(i);
        hit.lines.add(j);
      }
    }
  }

  const profile = new Map();
  let omega = 0;
  for (const pt of points) {
    const k = pt.lines.size;
    profile.set(k, (profile.get(k) || 0) + 1);
    if (k >= 3) omega += ((k - 1) * (k - 2)) / 2;
  }

  let extra = 0;
  for (const [k, num] of profile.entries()) extra += (k - 1) * num;
  const chamberCount = 1 + lines.length + extra;

  // Clip chambers inside [-B, B]^2
  let polys = [[[-B, -B], [B, -B], [B, B], [-B, B]]];
  for (const L of lines) {
    const next = [];
    for (const p of polys) {
      const pNeg = clipPolyHalfplane(p, L.a, L.b, L.c, true);
      if (pNeg.length >= 3 && polyArea(pNeg) > 1e-8) next.push(pNeg);
      const pPos = clipPolyHalfplane(p, L.a, L.b, L.c, false);
      if (pPos.length >= 3 && polyArea(pPos) > 1e-8) next.push(pPos);
    }
    polys = next;
  }

  const chambers = polys.map((poly) => {
    const bounded = poly.every(([x, y]) => Math.abs(x) < B - 1e-5 && Math.abs(y) < B - 1e-5);
    return { poly, bounded };
  });

  // Theoretical bounds
  const m = offsetsByDir.map((arr) => arr.length);
  const totalN = m.reduce((a, b) => a + b, 0);
  let pairs = 0;
  for (let i = 0; i < m.length; i++) for (let j = i + 1; j < m.length; j++) pairs += m[i] * m[j];
  const maxChambers = 1 + totalN + pairs;
  const b2 = isB2Type(normals);
  const subBound = subarrangementBound(m);
  const ceilBound = ceilingBound(m);
  const qBound = ordinaryPointLowerBound(m);
  const fourDoubleExact = (m.length === 4 && m.every((v) => v === 2)) ? (b2 ? 25 : 26) : null;
  const n3Exact = m.length === 3 ? minchamberN3(m) : null;
  const certifiedLower = Math.max(subBound, ceilBound, fourDoubleExact || 0, n3Exact || 0);

  return {
    lines,
    points,
    profile,
    omega,
    chamberCount,
    chambers,
    m,
    maxChambers,
    b2,
    subBound,
    ceilBound,
    qBound,
    fourDoubleExact,
    n3Exact,
    certifiedLower,
  };
}

export function initChambersTab() {
  const state = {
    presetId: 'b2_2222',
    normals: [],
    offsets: [],
    snapHalf: true,
    analysis: null,
    dragging: null, // { dirIdx, lineIdx }
    viewHalf: 3.6,
  };

  const presetWrap = document.getElementById('ch-presets');
  const controlsWrap = document.getElementById('ch-controls-list');
  const canvas = document.getElementById('ch-canvas');
  const snapCheckbox = document.getElementById('ch-snap-half');

  function loadPreset(id) {
    const p = PRESETS.find((x) => x.id === id) || PRESETS[0];
    state.presetId = p.id;
    state.normals = p.normals.map((n) => n.slice());
    state.offsets = p.offsets.map((arr) => arr.slice());
    recompute();
  }

  function recompute() {
    state.analysis = analyzePlanarArrangement(state.normals, state.offsets);
    renderPresets();
    renderOffsetControls();
    renderStats();
    draw();
  }

  function renderPresets() {
    presetWrap.innerHTML = '';
    for (const p of PRESETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `preset-btn${p.id === state.presetId ? ' active' : ''}`;
      btn.textContent = p.label;
      btn.addEventListener('click', () => loadPreset(p.id));
      presetWrap.appendChild(btn);
    }
  }

  function renderOffsetControls() {
    controlsWrap.innerHTML = '';
    state.normals.forEach((n, dIdx) => {
      const box = document.createElement('div');
      box.className = 'offset-group';
      const head = document.createElement('div');
      head.className = 'offset-group-head';
      head.innerHTML = `<span style="color:${DIR_COLORS[dIdx % DIR_COLORS.length]}">(${n[0]}, ${n[1]})·x = c</span><span>m${dIdx + 1} = ${state.offsets[dIdx].length}</span>`;
      box.appendChild(head);

      state.offsets[dIdx].forEach((val, lIdx) => {
        const row = document.createElement('div');
        row.className = 'offset-slider-item';
        const lbl = document.createElement('span');
        lbl.textContent = `c${dIdx + 1},${lIdx + 1}`;
        const slider = document.createElement('input');
        slider.type = 'range';
        slider.min = '-3.5';
        slider.max = '3.5';
        slider.step = state.snapHalf ? '0.5' : '0.05';
        slider.value = String(val);
        const valSpan = document.createElement('span');
        valSpan.textContent = Number(val).toFixed(2);
        slider.addEventListener('input', () => {
          state.offsets[dIdx][lIdx] = Number(slider.value);
          valSpan.textContent = Number(slider.value).toFixed(2);
          state.analysis = analyzePlanarArrangement(state.normals, state.offsets);
          renderStats();
          draw();
        });
        row.append(lbl, slider, valSpan);
        box.appendChild(row);
      });
      controlsWrap.appendChild(box);
    });
  }

  function renderStats() {
    const a = state.analysis;
    const badge = document.getElementById('ch-b2-badge');
    if (state.normals.length === 4) {
      badge.className = 'status-badge ' + (a.b2 ? 'free' : 'spog');
      badge.textContent = a.b2 ? 'B₂ Type (Min = 25)' : 'Non-B₂ Type (Min = 26)';
    } else {
      badge.className = 'status-badge';
      badge.textContent = `${state.normals.length} Directions, m = (${a.m.join(',')})`;
    }

    const boundedCount = a.chambers.filter((c) => c.bounded).length;
    const profEntries = [...a.profile.entries()].sort((x, y) => x[0] - y[0]);
    const profStr = profEntries.map(([k, v]) => `p${k}=${v}`).join(', ') || '–';

    document.getElementById('ch-stats').innerHTML = [
      ['Chambers C', `${a.chamberCount} (${boundedCount} bounded)`],
      ['Certified Lower', `${a.certifiedLower}`],
      ['Generic Max', `${a.maxChambers}`],
      ['Reduction ω', `${a.omega}`],
      ['Crossings p_k', profStr],
    ]
      .map(([k, v]) => `<div class="stat-box"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`)
      .join('');

    const details = [
      ['Subarrangement Bound (≤3 dirs)', a.subBound],
      [`Ceiling Bound (q=${a.qBound})`, a.ceilBound],
      ['Exact Known Minimum', a.fourDoubleExact ?? a.n3Exact ?? 'Open (search gives upper bound)'],
    ];
    document.getElementById('ch-bounds-detail').innerHTML = details
      .map(([k, v]) => `<div class="bound-item"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`)
      .join('');

    document.getElementById('ch-legend').innerHTML = `
      <span class="legend-chip"><span class="swatch" style="background:rgba(29,78,216,0.14);border:1px solid #1d4ed8"></span>Bounded chamber</span>
      <span class="legend-chip"><span class="swatch" style="background:rgba(148,163,184,0.12);border:1px solid #94a3b8"></span>Unbounded chamber</span>
      <span class="legend-chip"><span class="swatch" style="background:#f59e0b;border-radius:99px"></span>Triple crossing (k=3)</span>
      <span class="legend-chip"><span class="swatch" style="background:#dc2626;border-radius:99px"></span>k≥4 crossing</span>
    `;
  }

  function worldToPx(x, y, w, h) {
    const scale = Math.min(w, h) / (2 * state.viewHalf);
    return [w / 2 + x * scale, h / 2 - y * scale];
  }

  function pxToWorld(px, py, w, h) {
    const scale = Math.min(w, h) / (2 * state.viewHalf);
    return [(px - w / 2) / scale, (h / 2 - py) / scale];
  }

  function draw() {
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const a = state.analysis;

    // 1. Fill chambers
    for (const ch of a.chambers) {
      ctx.beginPath();
      ch.poly.forEach(([x, y], idx) => {
        const [px, py] = worldToPx(x, y, w, h);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = ch.bounded ? 'rgba(29, 78, 216, 0.12)' : 'rgba(148, 163, 184, 0.08)';
      ctx.fill();
    }

    // Light grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    ctx.lineWidth = 1;
    for (let g = -3; g <= 3; g++) {
      const [gx] = worldToPx(g, 0, w, h);
      const [, gy] = worldToPx(0, g, w, h);
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    // 2. Lines
    const B = 8;
    for (const L of a.lines) {
      const isDrag = state.dragging && state.dragging.dirIdx === L.dirIdx && state.dragging.lineIdx === L.lineIdx;
      ctx.strokeStyle = isDrag ? '#ef4444' : DIR_COLORS[L.dirIdx % DIR_COLORS.length];
      ctx.lineWidth = isDrag ? 3.5 : 2.2;
      let p0, p1;
      if (Math.abs(L.b) >= Math.abs(L.a)) {
        p0 = [-B, (L.c - L.a * -B) / L.b];
        p1 = [B, (L.c - L.a * B) / L.b];
      } else {
        p0 = [(L.c - L.b * -B) / L.a, -B];
        p1 = [(L.c - L.b * B) / L.a, B];
      }
      const [x0, y0] = worldToPx(p0[0], p0[1], w, h);
      const [x1, y1] = worldToPx(p1[0], p1[1], w, h);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }

    // 3. Crossings
    for (const pt of a.points) {
      const mult = pt.lines.size;
      const [px, py] = worldToPx(pt.x, pt.y, w, h);
      if (px < -15 || px > w + 15 || py < -15 || py > h + 15) continue;
      if (mult === 2) {
        ctx.fillStyle = '#334155';
        ctx.beginPath(); ctx.arc(px, py, 2.7, 0, Math.PI * 2); ctx.fill();
      } else {
        const col = mult === 3 ? '#f59e0b' : '#dc2626';
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(px, py, 6.2, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 9px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(mult), px, py + 0.5);
      }
    }
  }

  // Interactive line dragging
  canvas.addEventListener('mousedown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const [wx, wy] = pxToWorld(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    let best = null;
    let bestDist = 0.28;
    state.normals.forEach((n, dirIdx) => {
      const len = Math.hypot(n[0], n[1]);
      state.offsets[dirIdx].forEach((c, lineIdx) => {
        const d = Math.abs(n[0] * wx + n[1] * wy - c) / len;
        if (d < bestDist) {
          bestDist = d;
          best = { dirIdx, lineIdx };
        }
      });
    });
    if (best) {
      state.dragging = best;
      draw();
    }
  });

  window.addEventListener('mousemove', (e) => {
    if (!state.dragging) return;
    const rect = canvas.getBoundingClientRect();
    const [wx, wy] = pxToWorld(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    const { dirIdx, lineIdx } = state.dragging;
    const n = state.normals[dirIdx];
    let c = n[0] * wx + n[1] * wy;
    if (state.snapHalf) c = Math.round(c * 2) / 2;
    else c = Math.round(c * 20) / 20;
    c = Math.max(-3.5, Math.min(3.5, c));
    // Avoid overlapping exact duplicate in same family
    const dup = state.offsets[dirIdx].some((v, idx) => idx !== lineIdx && Math.abs(v - c) < 1e-4);
    if (!dup) {
      state.offsets[dirIdx][lineIdx] = c;
      recompute();
    }
  });

  window.addEventListener('mouseup', () => {
    if (state.dragging) {
      state.dragging = null;
      draw();
    }
  });

  // Greedy coordinate-descent minimization of chamber count
  document.getElementById('ch-minimize-btn').addEventListener('click', () => {
    let bestOffsets = state.offsets.map((a) => a.slice());
    let bestCount = analyzePlanarArrangement(state.normals, bestOffsets).chamberCount;
    for (let pass = 0; pass < 3; pass++) {
      let improved = false;
      for (let dIdx = 0; dIdx < state.normals.length; dIdx++) {
        const n = state.normals[dIdx];
        for (let lIdx = 0; lIdx < bestOffsets[dIdx].length; lIdx++) {
          // Candidate offsets: half-integer grid + exact intersections of other lines
          const cands = new Set();
          for (let v = -3; v <= 3; v += 0.5) cands.add(v);
          const tempWithout = bestOffsets.map((arr, i) => (i === dIdx ? arr.filter((_, j) => j !== lIdx) : arr));
          const sub = analyzePlanarArrangement(state.normals, tempWithout);
          for (const pt of sub.points) {
            const c = Math.round((n[0] * pt.x + n[1] * pt.y) * 1e6) / 1e6;
            if (Math.abs(c) <= 3.5) cands.add(c);
          }
          for (const cand of cands) {
            if (bestOffsets[dIdx].some((v, idx) => idx !== lIdx && Math.abs(v - cand) < 1e-5)) continue;
            const trial = bestOffsets.map((a) => a.slice());
            trial[dIdx][lIdx] = cand;
            const cnt = analyzePlanarArrangement(state.normals, trial).chamberCount;
            if (cnt < bestCount) {
              bestCount = cnt;
              bestOffsets = trial;
              improved = true;
            }
          }
        }
      }
      if (!improved) break;
    }
    state.offsets = bestOffsets;
    recompute();
  });

  document.getElementById('ch-generic-btn').addEventListener('click', () => {
    // Perturb lines into non-concurrent generic positions
    const primeShifts = [0.13, 0.37, -0.29, 0.53, -0.41];
    state.offsets = state.offsets.map((arr, dIdx) =>
      arr.map((_, lIdx) => {
        const base = (lIdx - (arr.length - 1) / 2) * 1.35 + primeShifts[dIdx % primeShifts.length];
        return Math.round(base * 20) / 20;
      }),
    );
    recompute();
  });

  snapCheckbox.addEventListener('change', () => {
    state.snapHalf = snapCheckbox.checked;
    renderOffsetControls();
  });

  loadPreset('b2_2222');

  return {
    onActivate: draw,
    onResize: draw,
  };
}
