// Interactive Coning Visualizer: 3D Central Cone + z=1 Affine Slice, and RP^2 Hemisphere Disk.

import { prepCanvas } from './ui.js';
import { analyzeArrangement2D, getLineMultiplicity } from './planar.js';
import { getPresetById, instantiatePresetLines } from './presets.js';

export const LINE_PALETTE = [
  '#006d66', '#ce582a', '#18566c', '#6f377f', '#2f6f4e',
  '#b45309', '#3b5b6e', '#93370e', '#0f766e', '#475569',
];

let _shiIshCache = null;
function getShiIshData() {
  if (_shiIshCache) return _shiIshCache;
  const load = (id) => {
    const p = getPresetById(id);
    const lines = instantiatePresetLines(p);
    return { lines, analysis: analyzeArrangement2D(lines, { coned: true }) };
  };
  _shiIshCache = { shi: load('shi_3'), ish: load('ish_3') };
  return _shiIshCache;
}

export function createConingView(canvas, { getState, getContext, onSelectLine }) {
  let yaw = 0.62;
  let pitch = 0.44;
  let dragging = false;
  let lastPt = null;

  function draw3DCone(ctx, w, h, state, ctxData) {
    const { analysis, lattice, planeMap } = ctxData;
    const R = Math.min(w, h) * 0.34;
    const cx = w * 0.5;
    const cy = h * 0.54;
    const cyaw = Math.cos(yaw);
    const syaw = Math.sin(yaw);
    const cpitch = Math.cos(pitch);
    const spitch = Math.sin(pitch);

    const rot = ([x, y, z]) => {
      const x1 = cyaw * x - syaw * y;
      const y1 = syaw * x + cyaw * y;
      const z2 = cpitch * z + spitch * y1;
      const depth = cpitch * y1 - spitch * z;
      return [cx + x1 * R, cy - z2 * R, depth];
    };

    // Soft sphere halo behind the cone
    const grad = ctx.createRadialGradient(cx - R * 0.25, cy - R * 0.25, R * 0.08, cx, cy, R);
    grad.addColorStop(0, 'rgba(255,255,255,0.95)');
    grad.addColorStop(1, 'rgba(226,240,237,0.52)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#cbd5d3';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Equatorial plane H_inf: z = 0 disk
    const infMult = Math.max(1, Math.trunc(state.infMultiplicity ?? 1));
    const eqPts = [];
    for (let i = 0; i <= 72; i++) {
      const th = (i / 72) * Math.PI * 2;
      eqPts.push(rot([Math.cos(th), Math.sin(th), 0]));
    }
    ctx.save();
    ctx.beginPath();
    eqPts.forEach(([sx, sy], i) => (i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
    ctx.closePath();
    ctx.fillStyle = state.coned ? (infMult >= 2 ? 'rgba(0, 109, 102, 0.14)' : 'rgba(0, 109, 102, 0.09)') : 'rgba(100, 116, 139, 0.04)';
    ctx.fill();
    ctx.strokeStyle = state.coned ? '#006d66' : '#94a3b8';
    ctx.lineWidth = state.coned ? (infMult >= 2 ? 2.4 : 1.8) : 1.0;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    if (state.coned && infMult >= 2) {
      const eqInner = [];
      for (let i = 0; i <= 72; i++) {
        const th = (i / 72) * Math.PI * 2;
        eqInner.push(rot([0.94 * Math.cos(th), 0.94 * Math.sin(th), 0]));
      }
      ctx.beginPath();
      eqInner.forEach(([sx, sy], i) => (i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
      ctx.closePath();
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    ctx.restore();

    // Active flat highlight from Hasse diagram
    const fid = state.hoverFlatId !== null ? state.hoverFlatId : state.pinnedFlatId;
    const activeFlat = fid !== null && lattice ? lattice.flats.find((f) => f.id === fid) : null;
    const hlPlaneSet = activeFlat ? new Set(activeFlat.planes) : null;

    // Affine slice z = 1 (scaled down to fit cleanly inside the unit sphere view)
    const sliceScale = 0.24; // world [-2.5, 2.5] -> [-0.6, 0.6] at z = 0.72
    const sliceZ = 0.72;
    const S = 2.6;
    const quadCorners = [
      rot([-S * sliceScale, -S * sliceScale, sliceZ]),
      rot([S * sliceScale, -S * sliceScale, sliceZ]),
      rot([S * sliceScale, S * sliceScale, sliceZ]),
      rot([-S * sliceScale, S * sliceScale, sliceZ]),
    ];

    // Clip each active line to [-S, S]^2 on the affine slice and draw translucent cone fan from (0,0,0)
    const origin = rot([0, 0, 0]);
    const colorByLineId = new Map();
    state.lines.forEach((l, i) => colorByLineId.set(l.id, LINE_PALETTE[i % LINE_PALETTE.length]));

    const clipSeg = (a, b, c) => {
      const pts = [];
      const add = (x, y) => {
        if (Math.abs(x) <= S + 1e-6 && Math.abs(y) <= S + 1e-6) {
          if (!pts.some((p) => Math.hypot(p[0] - x, p[1] - y) < 1e-5)) pts.push([x, y]);
        }
      };
      if (Math.abs(b) > 1e-8) {
        add(-S, (c + a * S) / b);
        add(S, (c - a * S) / b);
      }
      if (Math.abs(a) > 1e-8) {
        add((c + b * S) / a, -S);
        add((c - b * S) / a, S);
      }
      return pts.length >= 2 ? [pts[0], pts[1]] : null;
    };

    const segs = [];
    for (const l of analysis.lines) {
      const seg = clipSeg(l.a, l.b, l.cf);
      if (!seg) continue;
      const pIdx = planeMap ? planeMap.findIndex((m) => !m.isInfinity && m.lineIds.includes(l.id)) : -1;
      const isSelected = l.id === state.selectedLineId || (hlPlaneSet ? hlPlaneSet.has(pIdx) : false);
      const col = isSelected ? '#ce582a' : (colorByLineId.get(l.id) || '#006d66');
      const a3 = rot([seg[0][0] * sliceScale, seg[0][1] * sliceScale, sliceZ]);
      const b3 = rot([seg[1][0] * sliceScale, seg[1][1] * sliceScale, sliceZ]);
      segs.push({ l, a3, b3, col, isSelected, depth: 0.5 * (a3[2] + b3[2]) });
    }
    // Painter's order (back to front)
    segs.sort((u, v) => v.depth - u.depth);

    for (const s of segs) {
      const mult = getLineMultiplicity(s.l);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(s.a3[0], s.a3[1]);
      ctx.lineTo(s.b3[0], s.b3[1]);
      ctx.closePath();
      ctx.fillStyle = s.col;
      ctx.globalAlpha = s.isSelected ? 0.24 : Math.min(0.28, 0.06 + mult * 0.04);
      ctx.fill();
      ctx.strokeStyle = s.col;
      ctx.globalAlpha = s.isSelected ? 0.68 : Math.min(0.6, 0.18 + mult * 0.08);
      ctx.lineWidth = s.isSelected ? 1.4 : (mult >= 2 ? 1.15 : 0.7);
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(s.a3[0], s.a3[1]);
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(s.b3[0], s.b3[1]);
      ctx.stroke();
      ctx.restore();
    }

    // Translucent z = 1 slice plane
    ctx.save();
    ctx.beginPath();
    quadCorners.forEach(([sx, sy], i) => (i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.58)';
    ctx.fill();
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();

    // Lines drawn on z = 1 slice (thicker / doubled for multiplicity >= 2)
    for (const s of segs) {
      const mult = getLineMultiplicity(s.l);
      ctx.strokeStyle = s.col;
      if (mult >= 2) {
        const dx = s.b3[0] - s.a3[0];
        const dy = s.b3[1] - s.a3[1];
        const len = Math.hypot(dx, dy) || 1;
        const nx = -dy / len, ny = dx / len;
        ctx.save();
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = Math.min(10, 3.5 + mult * 1.4);
        ctx.beginPath(); ctx.moveTo(s.a3[0], s.a3[1]); ctx.lineTo(s.b3[0], s.b3[1]); ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.lineWidth = s.isSelected ? 2.0 : 1.3;
        for (const off of [-1.7, 1.7]) {
          ctx.beginPath();
          ctx.moveTo(s.a3[0] + nx * off, s.a3[1] + ny * off);
          ctx.lineTo(s.b3[0] + nx * off, s.b3[1] + ny * off);
          ctx.stroke();
        }
        ctx.restore();
      } else {
        ctx.lineWidth = s.isSelected ? 2.6 : 1.5;
        ctx.beginPath();
        ctx.moveTo(s.a3[0], s.a3[1]);
        ctx.lineTo(s.b3[0], s.b3[1]);
        ctx.stroke();
      }
    }

    // Points at infinity on equatorial circle z = 0 (where parallel families meet H_inf)
    for (const ip of analysis.infinitePoints) {
      const dx = -ip.b;
      const dy = ip.a;
      const len = Math.hypot(dx, dy) || 1;
      for (const sgn of [1, -1]) {
        const [px, py, pz] = rot([(sgn * dx) / len, (sgn * dy) / len, 0]);
        ctx.save();
        ctx.globalAlpha = pz <= 0 ? 1 : 0.32;
        ctx.fillStyle = state.coned ? '#ce582a' : '#64748b';
        ctx.beginPath();
        ctx.arc(px, py, ip.parallelCount >= 2 ? 4.4 : 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      }
    }

    // Origin dot
    ctx.fillStyle = '#172f39';
    ctx.beginPath();
    ctx.arc(origin[0], origin[1], 3.8, 0, Math.PI * 2);
    ctx.fill();

    // Compact labels with subtle white halo
    ctx.font = '600 10.5px ui-monospace, Consolas, monospace';
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(252,253,251,0.92)';
    ctx.fillStyle = '#172f39';
    ctx.strokeText('(0,0,0)', origin[0] + 6, origin[1] + 4);
    ctx.fillText('(0,0,0)', origin[0] + 6, origin[1] + 4);
    ctx.fillStyle = '#50656e';
    ctx.strokeText('z = 1', quadCorners[2][0] + 4, quadCorners[2][1] + 2);
    ctx.fillText('z = 1', quadCorners[2][0] + 4, quadCorners[2][1] + 2);
    ctx.fillStyle = state.coned ? '#006d66' : '#64748b';
    const infLbl = rot([0, -1.08, 0]);
    const infText = state.coned
      ? (infMult >= 2 ? `H∞ (×${infMult}): z=0` : 'H∞: z=0')
      : 'z=0 (off)';
    ctx.textAlign = 'center';
    ctx.strokeText(infText, infLbl[0], infLbl[1] + 16);
    ctx.fillText(infText, infLbl[0], infLbl[1] + 16);
    ctx.textAlign = 'left';
  }

  function drawSingleRP2Disk(ctx, cx, cy, R, lines, analysis, opts = {}) {
    const {
      coned = true,
      infMult = 1,
      selectedLineId = null,
      title = '',
      subtitle = '',
      highlightQuadInf = false,
      compact = false,
    } = opts;
    const R0 = 2.4;
    const proj = (x, y) => {
      const denom = Math.sqrt(x * x + y * y + R0 * R0);
      return [cx + (x / denom) * R, cy - (y / denom) * R];
    };

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#edf2f0';
    ctx.lineWidth = 1;
    for (const rr of [1, 2, 4]) {
      const pr = (rr / Math.sqrt(rr * rr + R0 * R0)) * R;
      ctx.beginPath();
      ctx.arc(cx, cy, pr, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.clip();

    const colorByLineId = new Map();
    lines.forEach((l, i) => colorByLineId.set(l.id, LINE_PALETTE[i % LINE_PALETTE.length]));

    for (const l of analysis.lines) {
      const len = Math.hypot(l.a, l.b) || 1;
      const x0 = (l.a * l.cf) / (len * len);
      const y0 = (l.b * l.cf) / (len * len);
      const tx = -l.b / len;
      const ty = l.a / len;
      const isSelected = selectedLineId !== null && l.id === selectedLineId;
      const mult = getLineMultiplicity(l);
      const col = isSelected ? '#ce582a' : (colorByLineId.get(l.id) || '#006d66');
      ctx.strokeStyle = col;
      ctx.beginPath();
      const N = 80;
      for (let i = 0; i <= N; i++) {
        const ang = -Math.PI * 0.499 + (i / N) * Math.PI * 0.998;
        const s = R0 * Math.tan(ang);
        const [px, py] = proj(x0 + s * tx, y0 + s * ty);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      if (mult >= 2) {
        ctx.save();
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = Math.min(10, 3.2 + mult * 1.5);
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.lineWidth = isSelected ? 2.4 : 1.7;
        ctx.stroke();
        ctx.beginPath();
        const shiftWorld = 0.08;
        for (let i = 0; i <= N; i++) {
          const ang = -Math.PI * 0.499 + (i / N) * Math.PI * 0.998;
          const s = R0 * Math.tan(ang);
          const [px, py] = proj(x0 + s * tx + (l.a / len) * shiftWorld, y0 + s * ty + (l.b / len) * shiftWorld);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.restore();
      } else {
        ctx.lineWidth = isSelected ? 2.6 : (compact ? 1.35 : 1.5);
        ctx.stroke();
      }
    }

    for (const pt of analysis.points) {
      const [px, py] = proj(pt.xf, pt.yf);
      const k = pt.multiplicity;
      ctx.fillStyle = k >= 4 ? '#b91c1c' : k === 3 ? '#ce582a' : '#172f39';
      ctx.beginPath();
      ctx.arc(px, py, k >= 3 ? (compact ? 3.5 : 4.2) : (compact ? 1.9 : 2.3), 0, Math.PI * 2);
      ctx.fill();
      if (k >= 3) {
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    ctx.restore();

    ctx.save();
    ctx.strokeStyle = coned ? '#006d66' : '#64748b';
    ctx.lineWidth = coned ? (infMult >= 2 ? 2.2 : 2.4) : 1.4;
    ctx.setLineDash(coned ? [] : [6, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();
    if (coned && infMult >= 2) {
      const rings = Math.min(3, infMult);
      for (let rIdx = 1; rIdx < rings; rIdx++) {
        ctx.beginPath();
        ctx.lineWidth = 1.4;
        ctx.arc(cx, cy, R + rIdx * 3.8, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.restore();

    for (const ip of analysis.infinitePoints) {
      const dx = -ip.b;
      const dy = ip.a;
      const len = Math.hypot(dx, dy) || 1;
      const isHlLine = selectedLineId !== null && ip.lineIds.includes(selectedLineId);
      const mult = ip.weightedMultiplicity ?? ip.conedMultiplicity;
      const isQuadHighlight = highlightQuadInf && mult >= 4;
      for (const sgn of [1, -1]) {
        const ux = (sgn * dx) / len;
        const uy = (sgn * dy) / len;
        const px = cx + ux * R;
        const py = cy - uy * R;
        if (isQuadHighlight) {
          ctx.save();
          ctx.strokeStyle = '#b91c1c';
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(px, py, 12.2, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        ctx.fillStyle = isQuadHighlight ? '#b91c1c' : isHlLine ? '#f59e0b' : (mult >= 3 ? '#ce582a' : '#006d66');
        ctx.beginPath();
        ctx.arc(px, py, mult >= 3 ? (compact ? 6.8 : 7.6) : (compact ? 3.8 : 4.4), 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
        if (mult >= 3) {
          ctx.fillStyle = '#fff';
          ctx.font = `700 ${compact ? 7.8 : 8.5}px ui-monospace, Consolas, monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(String(mult), px, py + 0.5);
        }
      }
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    if (title) {
      ctx.font = '700 11.5px "Segoe UI", sans-serif';
      ctx.fillStyle = '#172f39';
      ctx.fillText(title, cx, cy - R - 10);
    }
    if (subtitle) {
      ctx.font = '600 9.8px ui-monospace, Consolas, monospace';
      ctx.fillStyle = highlightQuadInf ? '#b91c1c' : '#50656e';
      ctx.fillText(subtitle, cx, cy + R + 15);
    }
    ctx.textAlign = 'left';
  }

  function drawRP2Disk(ctx, w, h, state, ctxData) {
    const { analysis } = ctxData;
    const R = Math.min(w, h) * 0.41;
    const infMult = Math.max(1, Math.trunc(state.infMultiplicity ?? 1));
    const rimLbl = state.coned
      ? (infMult >= 2 ? `Boundary = H∞ (×${infMult})` : 'Boundary = H∞ (included)')
      : 'Boundary = H∞ (excluded)';
    drawSingleRP2Disk(ctx, w * 0.5, h * 0.5, R, state.lines, analysis, {
      coned: state.coned,
      infMult,
      selectedLineId: state.selectedLineId,
      subtitle: rimLbl,
    });
  }

  function drawShiIshCompare(ctx, w, h) {
    const { shi, ish } = getShiIshData();
    const stacked = w < 330;
    if (stacked) {
      const R = Math.min(w * 0.36, h * 0.18);
      drawSingleRP2Disk(ctx, w * 0.5, h * 0.27, R, shi.lines, shi.analysis, {
        title: 'Shi(3) · exp (1,3,3) · 16 ch',
        subtitle: 'three 3-fold pts on H∞',
        compact: true,
      });
      drawSingleRP2Disk(ctx, w * 0.5, h * 0.72, R, ish.lines, ish.analysis, {
        title: 'Ish(3) · exp (1,3,3) · 16 ch',
        subtitle: '4-fold pt on H∞ (red ring!)',
        highlightQuadInf: true,
        compact: true,
      });
    } else {
      const R = Math.min(w * 0.21, h * 0.33);
      const cy = h * 0.48;
      drawSingleRP2Disk(ctx, w * 0.26, cy, R, shi.lines, shi.analysis, {
        title: 'Shi(3) · exp (1,3,3)',
        subtitle: 'three 3-fold on H∞',
        compact: true,
      });
      drawSingleRP2Disk(ctx, w * 0.74, cy, R, ish.lines, ish.analysis, {
        title: 'Ish(3) · exp (1,3,3)',
        subtitle: '4-fold on H∞!',
        highlightQuadInf: true,
        compact: true,
      });
    }
    ctx.font = '600 10.2px "Segoe UI", sans-serif';
    ctx.fillStyle = '#50656e';
    ctx.textAlign = 'center';
    ctx.fillText('Same χ(t), exponents (1,3,3), and 16 chambers — different L(A)!', w * 0.5, h - 10);
    ctx.textAlign = 'left';
  }

  function draw() {
    const state = getState();
    const ctxData = getContext();
    if (!ctxData?.analysis) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (state.coningSubmode === 'shi-ish') {
      drawShiIshCompare(ctx, w, h);
    } else if (state.coningSubmode === 'rp2') {
      drawRP2Disk(ctx, w, h, state, ctxData);
    } else {
      draw3DCone(ctx, w, h, state, ctxData);
    }
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (getState().coningSubmode !== '3d') return;
    canvas.setPointerCapture(e.pointerId);
    dragging = true;
    lastPt = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging || !lastPt) return;
    const dx = e.clientX - lastPt[0];
    const dy = e.clientY - lastPt[1];
    lastPt = [e.clientX, e.clientY];
    yaw += dx * 0.011;
    pitch = Math.max(-1.35, Math.min(1.42, pitch + dy * 0.011));
    draw();
  });
  canvas.addEventListener('lostpointercapture', () => { dragging = false; lastPt = null; });
  canvas.addEventListener('pointerup', () => { dragging = false; lastPt = null; });

  return {
    draw,
    resetCamera: () => {
      yaw = 0.62;
      pitch = 0.44;
      draw();
    },
  };
}
