// Tab 1: Central Hyperplane Arrangements in Q[x,y,z], D(A), L(A) Hasse Diagram,
// Projective Slice Streamlines, 3D Sphere Intersection, Free Additions, & Saito Diagnostic.

import {
  computeIntersectionLattice3D,
  computeMinimalGenerators3D,
  normalizeIntNormal,
  polyEval,
  polyToString,
  saitoDiagnostic3D,
} from './rational.js';
import { prepCanvas } from './i18n.js';

const PALETTE = [
  '#1d4ed8', '#0f766e', '#d97706', '#dc2626', '#7c3aed',
  '#0284c7', '#65a30d', '#db2777', '#475569', '#0891b2',
];

const PRESETS = [
  {
    id: 'braidA3',
    label: 'Braid A₃ (6 planes, Free)',
    planes: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 0], [0, 1, -1], [1, 0, -1]],
  },
  {
    id: 'b2cone',
    label: 'B₂ Cone (5 planes, Free)',
    planes: [[1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 1, 0], [0, 0, 1]],
  },
  {
    id: 'b3',
    label: 'B₃ Arrangement (9 planes, Free)',
    planes: [
      [1, 0, 0], [0, 1, 0], [0, 0, 1],
      [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
    ],
  },
  {
    id: 'fourGeneric',
    label: '4 Generic Planes (SPOG, Non-Free)',
    planes: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
  },
  {
    id: 'closeToFree',
    label: 'Close-to-Free SPOG (Delete/Add)',
    planes: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0], [1, 2, 1]],
  },
];

export function initArrangementsTab() {
  const state = {
    presetId: 'braidA3',
    planes: [], // [{ normal: [a,b,c], active: true }]
    lattice: null,
    gens: [],
    saito: null,
    selectedGenIdx: 1,
    hoverFlatId: null,
    freeHits: [],
    yaw: 0.65,
    pitch: 0.42,
    dragging3d: false,
    lastMouse: null,
  };

  const presetWrap = document.getElementById('arr-presets');
  const planeListEl = document.getElementById('arr-plane-list');
  const genSelect = document.getElementById('arr-gen-select');
  const canvas2d = document.getElementById('arr-2d-canvas');
  const canvas3d = document.getElementById('arr-3d-canvas');
  const freeHitsEl = document.getElementById('arr-free-hits');

  function formatPlaneEq(n) {
    const vars = ['x', 'y', 'z'];
    let s = '';
    for (let i = 0; i < 3; i++) {
      const c = n[i];
      if (c === 0) continue;
      const absC = Math.abs(c);
      const term = (absC === 1 ? '' : String(absC)) + vars[i];
      if (!s) s = (c < 0 ? '-' : '') + term;
      else s += (c < 0 ? ' - ' : ' + ') + term;
    }
    return `${s || '0'} = 0`;
  }

  function loadPreset(id) {
    const preset = PRESETS.find((p) => p.id === id) || PRESETS[0];
    state.presetId = preset.id;
    state.planes = preset.planes.map((n) => ({ normal: n.slice(), active: true }));
    state.freeHits = [];
    freeHitsEl.textContent = '';
    recompute();
  }

  function recompute() {
    const activeNormals = state.planes.filter((p) => p.active).map((p) => p.normal);
    state.lattice = computeIntersectionLattice3D(activeNormals);
    state.gens = computeMinimalGenerators3D(activeNormals, 5);
    state.saito = saitoDiagnostic3D(activeNormals, state.gens);
    if (state.selectedGenIdx >= state.gens.length) {
      state.selectedGenIdx = state.gens.length > 1 ? 1 : 0;
    }
    renderPresets();
    renderPlaneList();
    renderAlgebraPanel();
    drawAll();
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

  function renderPlaneList() {
    planeListEl.innerHTML = '';
    state.planes.forEach((p, idx) => {
      const row = document.createElement('div');
      row.className = 'plane-item';
      const label = document.createElement('label');
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = p.active;
      cb.addEventListener('change', () => {
        p.active = cb.checked;
        state.freeHits = [];
        recompute();
      });
      const swatch = document.createElement('span');
      swatch.className = 'plane-color';
      swatch.style.background = PALETTE[idx % PALETTE.length];
      const text = document.createElement('span');
      text.textContent = `H${idx + 1}: ${formatPlaneEq(p.normal)}`;
      label.append(cb, swatch, text);

      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'btn ghost small';
      del.textContent = '×';
      del.addEventListener('click', () => {
        state.planes.splice(idx, 1);
        state.freeHits = [];
        recompute();
      });

      row.append(label, del);
      planeListEl.appendChild(row);
    });
  }

  function renderAlgebraPanel() {
    const { lattice, gens, saito } = state;
    const activeCount = state.planes.filter((p) => p.active).length;

    // Status badge
    const badge = document.getElementById('arr-status-badge');
    badge.className = 'status-badge ' + (saito.isFree ? 'free' : saito.isSpog ? 'spog' : 'nonfree');
    if (saito.isFree) {
      badge.textContent = 'Free Arrangement';
    } else if (saito.isSpog) {
      badge.textContent = 'SPOG (Non-Free, pd=1)';
    } else {
      badge.textContent = `Non-Free (${gens.length} gens)`;
    }

    // Characteristic polynomial string
    const terms = [];
    for (let d = 3; d >= 0; d--) {
      const c = lattice.chi[d];
      if (c === 0) continue;
      const v = d === 0 ? '' : d === 1 ? 't' : `t^${d}`;
      const absC = Math.abs(c);
      const num = (v && absC === 1) ? '' : String(absC);
      if (!terms.length) terms.push((c < 0 ? '-' : '') + num + v);
      else terms.push((c < 0 ? ' - ' : ' + ') + num + v);
    }
    const chiStr = terms.join('') || '0';

    const stats = document.getElementById('arr-stats');
    stats.innerHTML = [
      ['|A| Planes', `${activeCount}`],
      ['Rank r(A)', `${lattice.rank}`],
      ['Chambers', `${lattice.chambers}`],
      ['χ(A, t)', chiStr],
      ['Generator Degrees', `(${saito.degrees.join(', ')})`],
    ]
      .map(([k, v]) => `<div class="stat-box"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`)
      .join('');

    // Generator selector + list
    genSelect.innerHTML = '';
    const genList = document.getElementById('arr-gens-list');
    genList.innerHTML = '';
    gens.forEach((g, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      const isEuler = idx === 0 && g.degree === 1 && activeCount > 0;
      opt.textContent = isEuler ? `θ₁ (deg 1, Euler)` : `θ${idx + 1} (deg ${g.degree})`;
      genSelect.appendChild(opt);

      const line = document.createElement('div');
      const comps = g.polys.map((p) => polyToString(p)).join(', ');
      line.textContent = `deg ${g.degree}${isEuler ? ' [Euler]' : ''}: (${comps})`;
      genList.appendChild(line);
    });
    genSelect.value = String(state.selectedGenIdx);

    // Saito box
    const saitoBox = document.getElementById('arr-saito-box');
    if (saito.isFree) {
      saitoBox.innerHTML = `<b>Saito Criterion holds:</b> Σdᵢ = ${saito.sumDeg} = |A| and <code>det M(θ₁,θ₂,θ₃) / Q(A) = ${saito.detQuotient} ∈ Q×</code>`;
    } else if (saito.isSpog && saito.scaledMinors) {
      saitoBox.innerHTML =
        `<b>SPOG Scaled Saito Minors det(Mᵢ) / Q(A):</b><br>` +
        `<code>[${saito.scaledMinors.join(', ')}]</code>`;
    } else {
      saitoBox.innerHTML = `${gens.length} minimal generators (degree sum ${saito.sumDeg}, |A| = ${activeCount})`;
    }

    renderHasse();
  }

  function renderHasse() {
    const wrap = document.getElementById('arr-hasse-wrap');
    const flats = state.lattice.flats;
    const W = 380, H = 250;
    const byRank = [[], [], [], []];
    for (const f of flats) byRank[f.rank].push(f);
    const pos = new Map();
    const yLevels = [215, 152, 90, 28];
    for (let r = 0; r <= 3; r++) {
      const row = byRank[r];
      row.forEach((f, idx) => {
        const x = ((idx + 1) / (row.length + 1)) * (W - 36) + 18;
        pos.set(f.id, { x, y: yLevels[r] });
      });
    }

    const activePlanes = state.planes.filter((p) => p.active);
    let edgesSvg = '';
    for (const f of flats) {
      const p1 = pos.get(f.id);
      for (const cid of f.children) {
        const p2 = pos.get(cid);
        const hl = state.hoverFlatId === f.id || state.hoverFlatId === cid;
        edgesSvg += `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="${hl ? '#1d4ed8' : '#cbd5e1'}" stroke-width="${hl ? 2 : 1.1}" />`;
      }
    }

    let nodesSvg = '';
    const rankColors = ['#475569', '#1d4ed8', '#0f766e', '#b45309'];
    for (const f of flats) {
      const p = pos.get(f.id);
      const isHover = state.hoverFlatId === f.id;
      const lbl = f.rank === 0 ? '0̂' : f.planes.map((i) => i + 1).join(',');
      const titleText = f.rank === 0
        ? 'R³'
        : `H{${f.planes.map((i) => i + 1).join(',')}} (${f.planes.length <= activePlanes.length ? '' : ''})`;
      nodesSvg += `<g class="hasse-node" data-fid="${f.id}" style="cursor:pointer">
        <circle cx="${p.x}" cy="${p.y}" r="${isHover ? 14 : 11}" fill="${isHover ? '#fef3c7' : '#ffffff'}" stroke="${rankColors[f.rank]}" stroke-width="${isHover ? 2.5 : 1.8}"/>
        <text x="${p.x}" y="${p.y + 3}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#162032">μ=${f.mu}</text>
        <text x="${p.x}" y="${p.y + 21}" text-anchor="middle" font-size="8" fill="#64748b">${lbl}</text>
        <title>${titleText}</title>
      </g>`;
    }

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${edgesSvg}${nodesSvg}</svg>`;
    for (const node of wrap.querySelectorAll('.hasse-node')) {
      const fid = Number(node.dataset.fid);
      node.addEventListener('mouseenter', () => {
        state.hoverFlatId = fid;
        drawAll();
      });
      node.addEventListener('mouseleave', () => {
        state.hoverFlatId = null;
        drawAll();
      });
    }
  }

  function draw2DSlice() {
    const { ctx, w, h } = prepCanvas(canvas2d);
    ctx.clearRect(0, 0, w, h);

    const view = 2.6;
    const scale = Math.min(w, h) / (2 * view);
    const toPx = (x, y) => [w / 2 + x * scale, h / 2 - y * scale];

    // Grid
    ctx.strokeStyle = '#eef2f8';
    ctx.lineWidth = 1;
    for (let g = -2; g <= 2; g++) {
      const [gx] = toPx(g, 0);
      const [, gy] = toPx(0, g);
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    // Selected generator projective field on z=1: [theta_x - x theta_z, theta_y - y theta_z]
    const gen = state.gens[state.selectedGenIdx];
    const evalSlice = (x, y) => {
      if (!gen) return [0, 0];
      const tx = polyEval(gen.polys[0], x, y, 1);
      const ty = polyEval(gen.polys[1], x, y, 1);
      const tz = polyEval(gen.polys[2], x, y, 1);
      return [tx - x * tz, ty - y * tz];
    };

    if (gen) {
      // Streamlines from seed grid
      ctx.strokeStyle = 'rgba(29, 78, 216, 0.34)';
      ctx.lineWidth = 1.2;
      const seeds = [];
      for (let sx = -2.1; sx <= 2.11; sx += 0.6) {
        for (let sy = -2.1; sy <= 2.11; sy += 0.6) {
          seeds.push([sx, sy]);
        }
      }
      for (const [sx, sy] of seeds) {
        let px = sx, py = sy;
        ctx.beginPath();
        const [x0, y0] = toPx(px, py);
        ctx.moveTo(x0, y0);
        for (let step = 0; step < 26; step++) {
          const [vx, vy] = evalSlice(px, py);
          const mag = Math.hypot(vx, vy);
          if (mag < 1e-6) break;
          const ds = 0.08 / Math.max(mag, 0.35);
          px += vx * ds;
          py += vy * ds;
          if (Math.abs(px) > view + 0.4 || Math.abs(py) > view + 0.4) break;
          const [nx, ny] = toPx(px, py);
          ctx.lineTo(nx, ny);
        }
        ctx.stroke();
      }

      // Quiver arrows
      ctx.strokeStyle = '#1d4ed8';
      ctx.fillStyle = '#1d4ed8';
      ctx.lineWidth = 1.25;
      for (let gx = -2.0; gx <= 2.01; gx += 0.5) {
        for (let gy = -2.0; gy <= 2.01; gy += 0.5) {
          const [vx, vy] = evalSlice(gx, gy);
          const mag = Math.hypot(vx, vy);
          if (mag < 1e-6) continue;
          const len = Math.min(0.28, 0.14 + 0.08 * Math.log1p(mag));
          const ux = (vx / mag) * len;
          const uy = (vy / mag) * len;
          const [x1, y1] = toPx(gx, gy);
          const [x2, y2] = toPx(gx + ux, gy + uy);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          const ang = Math.atan2(y2 - y1, x2 - x1);
          ctx.beginPath();
          ctx.moveTo(x2, y2);
          ctx.lineTo(x2 - 5 * Math.cos(ang - 0.5), y2 - 5 * Math.sin(ang - 0.5));
          ctx.lineTo(x2 - 5 * Math.cos(ang + 0.5), y2 - 5 * Math.sin(ang + 0.5));
          ctx.closePath();
          ctx.fill();
        }
      }
    }

    // Highlighted flat planes
    const hoverFlat = state.hoverFlatId !== null
      ? state.lattice.flats.find((f) => f.id === state.hoverFlatId)
      : null;
    const hlSet = hoverFlat ? new Set(hoverFlat.planes) : null;

    // Draw hyperplanes sliced at z=1: a*x + b*y + c = 0
    const active = state.planes.filter((p) => p.active);
    active.forEach((pl, aIdx) => {
      const origIdx = state.planes.indexOf(pl);
      const [a, b, c] = pl.normal;
      if (a === 0 && b === 0) return; // line at infinity z=0
      const isHl = hlSet ? hlSet.has(aIdx) : false;
      ctx.strokeStyle = isHl ? '#f59e0b' : PALETTE[origIdx % PALETTE.length];
      ctx.lineWidth = isHl ? 3.4 : 2.0;
      const pts = [];
      if (Math.abs(b) >= Math.abs(a)) {
        for (const x of [-view - 1, view + 1]) pts.push([x, -(a * x + c) / b]);
      } else {
        for (const y of [-view - 1, view + 1]) pts.push([-(b * y + c) / a, y]);
      }
      const [p0x, p0y] = toPx(pts[0][0], pts[0][1]);
      const [p1x, p1y] = toPx(pts[1][0], pts[1][1]);
      ctx.beginPath(); ctx.moveTo(p0x, p0y); ctx.lineTo(p1x, p1y); ctx.stroke();
    });

    // If hovered flat has rank 2, draw the intersection point on z=1
    if (hoverFlat && hoverFlat.rank === 2 && hoverFlat.rrefRows.length === 2) {
      const r0 = hoverFlat.rrefRows[0].map((v) => v.toFloat());
      const r1 = hoverFlat.rrefRows[1].map((v) => v.toFloat());
      // Cross product of the two normals gives homogeneous point [x,y,z]
      const px = r0[1] * r1[2] - r0[2] * r1[1];
      const py = r0[2] * r1[0] - r0[0] * r1[2];
      const pz = r0[0] * r1[1] - r0[1] * r1[0];
      if (Math.abs(pz) > 1e-8) {
        const [cx, cy] = toPx(px / pz, py / pz);
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath(); ctx.arc(cx, cy, 6.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#162032'; ctx.lineWidth = 1.5; ctx.stroke();
      }
    }
  }

  function draw3DSphere() {
    const { ctx, w, h } = prepCanvas(canvas3d);
    ctx.clearRect(0, 0, w, h);

    const R = Math.min(w, h) * 0.37;
    const cx = w / 2, cy = h / 2;
    const cyaw = Math.cos(state.yaw), syaw = Math.sin(state.yaw);
    const cpitch = Math.cos(state.pitch), spitch = Math.sin(state.pitch);

    const rot = ([x, y, z]) => {
      const x1 = cyaw * x - syaw * y;
      const y1 = syaw * x + cyaw * y;
      const y2 = cpitch * y1 - spitch * z;
      const z2 = spitch * y1 + cpitch * z;
      return [x1, z2, y2]; // screen x, screen y (up), depth
    };

    // Sphere background circle
    const grad = ctx.createRadialGradient(cx - R * 0.28, cy - R * 0.28, R * 0.1, cx, cy, R);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(1, '#e6edf7');
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    const hoverFlat = state.hoverFlatId !== null
      ? state.lattice.flats.find((f) => f.id === state.hoverFlatId)
      : null;
    const hlSet = hoverFlat ? new Set(hoverFlat.planes) : null;

    // Draw great circles on the unit sphere for each active plane
    const active = state.planes.filter((p) => p.active);
    active.forEach((pl, aIdx) => {
      const origIdx = state.planes.indexOf(pl);
      const [a, b, c] = pl.normal;
      const norm = Math.hypot(a, b, c);
      if (norm === 0) return;
      const n = [a / norm, b / norm, c / norm];
      const ref = Math.abs(n[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
      // u = normalize(n x ref), v = n x u
      const ux = n[1] * ref[2] - n[2] * ref[1];
      const uy = n[2] * ref[0] - n[0] * ref[2];
      const uz = n[0] * ref[1] - n[1] * ref[0];
      const ul = Math.hypot(ux, uy, uz);
      const u = [ux / ul, uy / ul, uz / ul];
      const v = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
      ];

      const isHl = hlSet ? hlSet.has(aIdx) : false;
      const color = isHl ? '#f59e0b' : PALETTE[origIdx % PALETTE.length];
      const N = 96;
      const pts = [];
      for (let i = 0; i <= N; i++) {
        const th = (i / N) * Math.PI * 2;
        const ct = Math.cos(th), st = Math.sin(th);
        const p3 = [u[0] * ct + v[0] * st, u[1] * ct + v[1] * st, u[2] * ct + v[2] * st];
        pts.push(rot(p3));
      }

      for (const front of [false, true]) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = front ? 0.95 : 0.22;
        ctx.lineWidth = isHl ? (front ? 3.2 : 1.6) : (front ? 2.0 : 1.0);
        ctx.setLineDash(front ? [] : [4, 4]);
        ctx.beginPath();
        let drawing = false;
        for (let i = 0; i <= N; i++) {
          const [rx, ry, rz] = pts[i];
          const isFront = rz >= 0;
          if (isFront === front) {
            const sx = cx + rx * R, sy = cy - ry * R;
            if (!drawing) { ctx.moveTo(sx, sy); drawing = true; }
            else ctx.lineTo(sx, sy);
          } else {
            drawing = false;
          }
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1.0;
    });

    // Coordinate axes
    const axes = [
      [[1.25, 0, 0], 'x'],
      [[0, 1.25, 0], 'y'],
      [[0, 0, 1.25], 'z'],
    ];
    ctx.font = '600 12px sans-serif';
    ctx.fillStyle = '#475569';
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1;
    for (const [vec, lbl] of axes) {
      const [rx, ry] = rot(vec);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + rx * R, cy - ry * R);
      ctx.stroke();
      ctx.fillText(lbl, cx + rx * R * 1.08 - 4, cy - ry * R * 1.08 + 4);
    }
  }

  function drawAll() {
    draw2DSlice();
    draw3DSphere();
  }

  // Event wiring
  document.getElementById('arr-add-btn').addEventListener('click', () => {
    const a = Number(document.getElementById('arr-nx').value);
    const b = Number(document.getElementById('arr-ny').value);
    const c = Number(document.getElementById('arr-nz').value);
    const norm = normalizeIntNormal([a, b, c]);
    if (!norm) return;
    const key = norm.join(',');
    const dup = state.planes.find((p) => p.normal.join(',') === key);
    if (dup) dup.active = true;
    else state.planes.push({ normal: norm, active: true });
    state.freeHits = [];
    recompute();
  });

  document.getElementById('arr-reset-btn').addEventListener('click', () => loadPreset(state.presetId));
  document.getElementById('arr-cam-reset').addEventListener('click', () => {
    state.yaw = 0.65;
    state.pitch = 0.42;
    draw3DSphere();
  });

  genSelect.addEventListener('change', () => {
    state.selectedGenIdx = Number(genSelect.value);
    draw2DSlice();
  });

  document.getElementById('arr-search-free').addEventListener('click', () => {
    const activeNormals = state.planes.filter((p) => p.active).map((p) => p.normal);
    const existing = new Set(activeNormals.map((n) => n.join(',')));
    const hits = [];
    for (let a = -2; a <= 2 && hits.length < 8; a++) {
      for (let b = -2; b <= 2 && hits.length < 8; b++) {
        for (let c = -2; c <= 2 && hits.length < 8; c++) {
          const cand = normalizeIntNormal([a, b, c]);
          if (!cand || existing.has(cand.join(','))) continue;
          existing.add(cand.join(','));
          const aug = [...activeNormals, cand];
          const gens = computeMinimalGenerators3D(aug, 5);
          const diag = saitoDiagnostic3D(aug, gens);
          if (diag.isFree) {
            hits.push({ normal: cand, degrees: diag.degrees });
          }
        }
      }
    }
    if (!hits.length) {
      freeHitsEl.textContent = 'No free addition found in [-2,2]³.';
    } else {
      freeHitsEl.innerHTML = 'Free additions (click to add): ';
      hits.forEach((h) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'preset-btn';
        btn.style.margin = '2px';
        btn.textContent = `(${h.normal.join(',')}) → (${h.degrees.join(',')})`;
        btn.addEventListener('click', () => {
          state.planes.push({ normal: h.normal, active: true });
          freeHitsEl.textContent = '';
          recompute();
        });
        freeHitsEl.appendChild(btn);
      });
    }
  });

  // 3D sphere drag rotation
  canvas3d.addEventListener('mousedown', (e) => {
    state.dragging3d = true;
    state.lastMouse = [e.clientX, e.clientY];
  });
  window.addEventListener('mousemove', (e) => {
    if (!state.dragging3d) return;
    const dx = e.clientX - state.lastMouse[0];
    const dy = e.clientY - state.lastMouse[1];
    state.lastMouse = [e.clientX, e.clientY];
    state.yaw += dx * 0.01;
    state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.01));
    draw3DSphere();
  });
  window.addEventListener('mouseup', () => { state.dragging3d = false; });

  loadPreset('braidA3');

  return {
    onActivate: () => {
      drawAll();
    },
    onResize: drawAll,
  };
}
