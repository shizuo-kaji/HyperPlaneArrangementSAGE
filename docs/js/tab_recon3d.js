// Tab 4: 3D Polyhedral Vector-Field Reconstruction
// Exact 3D shifted-Legendre basis, face-tangency constraints, divergence-free subspace,
// RdBu normal-leakage face shading, & 3D RK4 particle trails with red escape markers.

import { leastSquares, matMul, matVec, nullspace } from './linalg.js';
import { prepCanvas, t } from './i18n.js';

function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let x = Math.imul(a ^ (a >>> 15), 1 | a);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
function normalRand(rng) {
  return Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
}

function comb(n, k) {
  if (k < 0 || k > n) return 0;
  let res = 1;
  for (let i = 1; i <= k; i++) res = (res * (n - k + i)) / i;
  return Math.round(res);
}

function legendreAll(tVal, deg, maxDeriv = 1) {
  const table = Array.from({ length: maxDeriv + 1 }, () => new Float64Array(deg + 1));
  table[0][0] = 1;
  if (deg >= 1) table[0][1] = tVal;
  for (let n = 2; n <= deg; n++) {
    table[0][n] = ((2 * n - 1) * tVal * table[0][n - 1] - (n - 1) * table[0][n - 2]) / n;
  }
  for (let d = 1; d <= maxDeriv; d++) {
    if (deg >= 1) table[d][1] = d === 1 ? 1 : 0;
    for (let n = 2; n <= deg; n++) {
      table[d][n] = (n + d - 1) * table[d - 1][n - 1] + tVal * table[d][n - 1];
    }
  }
  return table;
}

function monomialTriples3D(deg) {
  const out = [];
  for (let tot = 0; tot <= deg; tot++) {
    for (let a = tot; a >= 0; a--) {
      for (let b = tot - a; b >= 0; b--) {
        out.push([a, b, tot - a - b]);
      }
    }
  }
  return out;
}

function buildPolyhedra() {
  // 1. Octahedron |x|+|y|+|z| <= 1
  const octVerts = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const octFaces = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const a = sx > 0 ? 0 : 1, b = sy > 0 ? 2 : 3, c = sz > 0 ? 4 : 5;
        const nLen = Math.sqrt(3);
        const normal = [sx / nLen, sy / nLen, sz / nLen];
        const tris = [[octVerts[a], octVerts[b], octVerts[c]]];
        octFaces.push({ normal, c0: 1 / nLen, verts: [octVerts[a], octVerts[b], octVerts[c]], tris });
      }
    }
  }
  const octEdges = [];
  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      if (Math.abs(octVerts[i][0] + octVerts[j][0]) + Math.abs(octVerts[i][1] + octVerts[j][1]) + Math.abs(octVerts[i][2] + octVerts[j][2]) > 0.1) {
        octEdges.push([octVerts[i], octVerts[j]]);
      }
    }
  }

  // 2. Unit Cube [0,1]^3 (shifted view centered at 0.5)
  const cubeVerts = [];
  for (let i = 0; i < 8; i++) cubeVerts.push([i & 1, (i >> 1) & 1, (i >> 2) & 1]);
  const cubeFaces = [
    { normal: [-1, 0, 0], c0: 0, verts: [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]] },
    { normal: [1, 0, 0], c0: 1, verts: [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]] },
    { normal: [0, -1, 0], c0: 0, verts: [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]] },
    { normal: [0, 1, 0], c0: 1, verts: [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]] },
    { normal: [0, 0, -1], c0: 0, verts: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]] },
    { normal: [0, 0, 1], c0: 1, verts: [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]] },
  ].map((f) => ({
    ...f,
    tris: [[f.verts[0], f.verts[1], f.verts[2]], [f.verts[0], f.verts[2], f.verts[3]]],
  }));
  const cubeEdges = [];
  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      const diff = (i ^ j);
      if (diff === 1 || diff === 2 || diff === 4) cubeEdges.push([cubeVerts[i], cubeVerts[j]]);
    }
  }

  // 3. Tetrahedron [(0,0,0), (1,0,0), (0,1,0), (0,0,1)]
  const tetVerts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const s3 = 1 / Math.sqrt(3);
  const tetFaces = [
    { normal: [-1, 0, 0], c0: 0, verts: [tetVerts[0], tetVerts[2], tetVerts[3]] },
    { normal: [0, -1, 0], c0: 0, verts: [tetVerts[0], tetVerts[3], tetVerts[1]] },
    { normal: [0, 0, -1], c0: 0, verts: [tetVerts[0], tetVerts[1], tetVerts[2]] },
    { normal: [s3, s3, s3], c0: s3, verts: [tetVerts[1], tetVerts[2], tetVerts[3]] },
  ].map((f) => ({ ...f, tris: [f.verts] }));
  const tetEdges = [
    [tetVerts[0], tetVerts[1]], [tetVerts[0], tetVerts[2]], [tetVerts[0], tetVerts[3]],
    [tetVerts[1], tetVerts[2]], [tetVerts[1], tetVerts[3]], [tetVerts[2], tetVerts[3]],
  ];

  return {
    octahedron: {
      id: 'octahedron',
      label: 'Octahedron |x|+|y|+|z| ≤ 1 (8 faces)',
      center: [0, 0, 0],
      half: [1, 1, 1],
      radius: 1.0,
      faces: octFaces,
      edges: octEdges,
      formulaDim: (k) => 2 * comb(k, 3) + 3 * comb(k - 1, 3) - 2 * comb(k - 2, 3),
      formulaText: '2 C(k,3) + 3 C(k-1,3) - 2 C(k-2,3)',
    },
    cube: {
      id: 'cube',
      label: 'Unit Cube [0,1]³ (6 faces)',
      center: [0.5, 0.5, 0.5],
      half: [0.5, 0.5, 0.5],
      radius: 0.87,
      faces: cubeFaces,
      edges: cubeEdges,
      formulaDim: (k) => 3 * comb(k + 1, 3),
      formulaText: '3 C(k+1,3)',
    },
    tetrahedron: {
      id: 'tetrahedron',
      label: 'Standard Tetrahedron (4 faces)',
      center: [0.5, 0.5, 0.5],
      half: [0.5, 0.5, 0.5],
      radius: 0.72,
      faces: tetFaces,
      edges: tetEdges,
      formulaDim: null,
      formulaText: '–',
    },
  };
}

const POLYHEDRA = buildPolyhedra();

function pointInside3D(poly, x, y, z, tol = 1e-8) {
  return poly.faces.every((f) => f.normal[0] * x + f.normal[1] * y + f.normal[2] * z - f.c0 <= tol);
}

// Reference 3D divergence-free tangential flows
function refFlow3D(polyId, p) {
  const [x, y, z] = p;
  if (polyId === 'octahedron') {
    // Bubble W vortex ring: curl(B * W) on |x|+|y|+|z| <= 1 (from paper_experiments.ipynb)
    const signs = [
      [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
      [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
    ];
    const lin = signs.map((s) => 1 - (s[0] * x + s[1] * y + s[2] * z));
    let B = 1;
    for (const v of lin) B *= v;
    const gradB = [0, 0, 0];
    for (let i = 0; i < 8; i++) {
      let prod = 1;
      for (let j = 0; j < 8; j++) if (j !== i) prod *= lin[j];
      gradB[0] -= prod * signs[i][0];
      gradB[1] -= prod * signs[i][1];
      gradB[2] -= prod * signs[i][2];
    }
    const a = Math.PI / 2;
    const W = [-Math.sin(a * y) / a, Math.sin(a * x) / a, 0.15 * Math.cos(a * z)];
    const curlW = [0, 0, Math.cos(a * x) + Math.cos(a * y)];
    return [
      gradB[1] * W[2] - gradB[2] * W[1] + B * curlW[0],
      gradB[2] * W[0] - gradB[0] * W[2] + B * curlW[1],
      gradB[0] * W[1] - gradB[1] * W[0] + B * curlW[2],
    ];
  }
  if (polyId === 'cube') {
    const pi = Math.PI;
    return [
      Math.sin(pi * x) * Math.cos(pi * y) * Math.cos(pi * z),
      -0.5 * Math.cos(pi * x) * Math.sin(pi * y) * Math.cos(pi * z),
      -0.5 * Math.cos(pi * x) * Math.cos(pi * y) * Math.sin(pi * z),
    ];
  }
  // Tetrahedron: curl(x*y*z*(1-x-y-z) * (-y, x, 0.4)) scaled
  const B = x * y * z * (1 - x - y - z);
  const gB = [
    y * z * (1 - 2 * x - y - z),
    x * z * (1 - x - 2 * y - z),
    x * y * (1 - x - y - 2 * z),
  ];
  const W = [-(y - 0.25), x - 0.25, 0.35];
  const cW = [0, 0, 2];
  return [
    36 * (gB[1] * W[2] - gB[2] * W[1] + B * cW[0]),
    36 * (gB[2] * W[0] - gB[0] * W[2] + B * cW[1]),
    36 * (gB[0] * W[1] - gB[1] * W[0] + B * cW[2]),
  ];
}

function evalBasis3D(poly, triples, deg, p, dx = 0, dy = 0, dz = 0) {
  const u = (p[0] - poly.center[0]) / poly.half[0];
  const v = (p[1] - poly.center[1]) / poly.half[1];
  const w = (p[2] - poly.center[2]) / poly.half[2];
  const lu = legendreAll(u, deg, dx);
  const lv = legendreAll(v, deg, dy);
  const lw = legendreAll(w, deg, dz);
  const scale = (poly.half[0] ** (-dx)) * (poly.half[1] ** (-dy)) * (poly.half[2] ** (-dz));
  const out = new Float64Array(triples.length);
  for (let i = 0; i < triples.length; i++) {
    const [a, b, c] = triples[i];
    out[i] = lu[dx][a] * lv[dy][b] * lw[dz][c] * scale;
  }
  return out;
}

function buildSpace3D(poly, deg, { tangential = true, divFree = false }) {
  const triples = monomialTriples3D(deg);
  const nMon = triples.length;
  const totalCols = 3 * nMon;
  const rows = [];
  const pushRow = (r) => {
    let ss = 0;
    for (let i = 0; i < totalCols; i++) ss += r[i] * r[i];
    if (ss > 1e-24) rows.push(r);
  };

  if (tangential) {
    for (const face of poly.faces) {
      const n = face.normal;
      for (const tri of face.tris) {
        const [v0, v1, v2] = tri;
        for (let i = 0; i <= deg; i++) {
          for (let j = 0; j <= deg - i; j++) {
            const b0 = i / deg, b1 = j / deg, b2 = (deg - i - j) / deg;
            const pt = [
              b0 * v0[0] + b1 * v1[0] + b2 * v2[0],
              b0 * v0[1] + b1 * v1[1] + b2 * v2[1],
              b0 * v0[2] + b1 * v1[2] + b2 * v2[2],
            ];
            const bv = evalBasis3D(poly, triples, deg, pt);
            const row = new Float64Array(totalCols);
            for (let m = 0; m < nMon; m++) {
              row[m] = bv[m] * n[0];
              row[nMon + m] = bv[m] * n[1];
              row[2 * nMon + m] = bv[m] * n[2];
            }
            pushRow(row);
          }
        }
      }
    }
  }

  if (divFree && deg >= 1) {
    const mDiv = deg - 1;
    const M = Math.max(1, deg);
    for (let i = 0; i <= mDiv; i++) {
      for (let j = 0; j <= mDiv - i; j++) {
        for (let k = 0; k <= mDiv - i - j; k++) {
          const u = -0.85 + (1.7 * i) / M;
          const v = -0.85 + (1.7 * j) / M;
          const w = -0.85 + (1.7 * k) / M;
          const pt = [
            poly.center[0] + u * poly.half[0],
            poly.center[1] + v * poly.half[1],
            poly.center[2] + w * poly.half[2],
          ];
          const bx = evalBasis3D(poly, triples, deg, pt, 1, 0, 0);
          const by = evalBasis3D(poly, triples, deg, pt, 0, 1, 0);
          const bz = evalBasis3D(poly, triples, deg, pt, 0, 0, 1);
          const row = new Float64Array(totalCols);
          for (let m = 0; m < nMon; m++) {
            row[m] = bx[m];
            row[nMon + m] = by[m];
            row[2 * nMon + m] = bz[m];
          }
          pushRow(row);
        }
      }
    }
  }

  const mRows = rows.length;
  const C = new Float64Array(mRows * totalCols);
  rows.forEach((r, idx) => C.set(r, idx * totalCols));
  const { Z, dim } = nullspace(C, mRows, totalCols, 1e-10);
  return { deg, triples, nMon, totalCols, Z, dim };
}

function assembleVel3D(poly, space, pts) {
  const m = pts.length;
  const Araw = new Float64Array(3 * m * space.totalCols);
  for (let p = 0; p < m; p++) {
    const bv = evalBasis3D(poly, space.triples, space.deg, pts[p]);
    for (let i = 0; i < space.nMon; i++) {
      Araw[(3 * p) * space.totalCols + i] = bv[i];
      Araw[(3 * p + 1) * space.totalCols + space.nMon + i] = bv[i];
      Araw[(3 * p + 2) * space.totalCols + 2 * space.nMon + i] = bv[i];
    }
  }
  return matMul(Araw, space.Z, 3 * m, space.totalCols, space.dim);
}

function evalVec3D(poly, space, full, p) {
  const bv = evalBasis3D(poly, space.triples, space.deg, p);
  let vx = 0, vy = 0, vz = 0;
  for (let i = 0; i < space.nMon; i++) {
    vx += full[i] * bv[i];
    vy += full[space.nMon + i] * bv[i];
    vz += full[2 * space.nMon + i] * bv[i];
  }
  return [vx, vy, vz];
}

function rdBuColor(val, vmax, alpha) {
  const s = Math.max(-1, Math.min(1, val / Math.max(vmax, 1e-6)));
  // Negative = blue, 0 = pale white, Positive = red
  let r, g, b;
  if (s >= 0) {
    r = 246;
    g = Math.round(246 - 180 * s);
    b = Math.round(246 - 185 * s);
  } else {
    const u = -s;
    r = Math.round(246 - 190 * u);
    g = Math.round(246 - 135 * u);
    b = 246;
  }
  return `rgba(${r},${g},${b},${alpha})`;
}

export function initRecon3dTab() {
  const state = {
    polyId: 'octahedron',
    rightMode: 'divergence-free', // 'tangential' | 'divergence-free'
    degree: 5,
    nObs: 100,
    noise: 0.04,
    seed: 2026,
    yaw: 0.72,
    pitch: 0.36,
    zoom: 1.0,
    playing: true,
    active: false,
    dragging: false,
    lastMouse: null,
    result: null,
    particlesUnc: [],
    particlesTgt: [],
  };

  const domSel = document.getElementById('r3-domain');
  const modSel = document.getElementById('r3-model');
  const degInput = document.getElementById('r3-degree');
  const nObsInput = document.getElementById('r3-nobs');
  const noiseInput = document.getElementById('r3-noise');
  const uncCanvas = document.getElementById('r3-unc-canvas');
  const tgtCanvas = document.getElementById('r3-tgt-canvas');

  function populateSelects() {
    domSel.innerHTML = Object.values(POLYHEDRA).map((p) => `<option value="${p.id}">${p.label}</option>`).join('');
    domSel.value = state.polyId;
    modSel.innerHTML = [
      ['tangential', 'Tangential V_∂(P)'],
      ['divergence-free', 'Div-Free Tangential DivFree_∂(P)'],
    ].map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
    modSel.value = state.rightMode;
  }

  function initParticles(poly) {
    const rng = makeRng(331 + state.seed);
    const seeds = [];
    let guard = 0;
    while (seeds.length < 22 && guard++ < 4000) {
      const p = [
        poly.center[0] + (rng() * 1.5 - 0.75) * poly.half[0],
        poly.center[1] + (rng() * 1.5 - 0.75) * poly.half[1],
        poly.center[2] + (rng() * 1.5 - 0.75) * poly.half[2],
      ];
      if (pointInside3D(poly, p[0], p[1], p[2], -0.14 * poly.radius)) seeds.push(p);
    }
    const makeList = () => seeds.map((p) => ({ pos: p.slice(), trail: [p.slice()], escaped: false, escapePt: null }));
    state.particlesUnc = makeList();
    state.particlesTgt = makeList();
  }

  function fitOne(poly, obs, testPts, truth, { tangential, divFree, deg }) {
    const space = buildSpace3D(poly, deg, { tangential, divFree });
    if (space.dim === 0) {
      return { space, full: new Float64Array(space.totalCols), relErr: 1, maxLeak: 0 };
    }
    const A = assembleVel3D(poly, space, obs.pts);
    const ls = leastSquares(A, obs.b, obs.b.length, space.dim);
    const full = matVec(space.Z, ls.c, space.totalCols, space.dim);

    let errSq = 0, refSq = 0;
    testPts.forEach((pt, i) => {
      const v = evalVec3D(poly, space, full, pt);
      const t0 = truth[i];
      errSq += (v[0] - t0[0]) ** 2 + (v[1] - t0[1]) ** 2 + (v[2] - t0[2]) ** 2;
      refSq += t0[0] ** 2 + t0[1] ** 2 + t0[2] ** 2;
    });
    const relErr = refSq > 0 ? Math.sqrt(errSq / refSq) : 0;

    let maxLeak = 0;
    for (const face of poly.faces) {
      for (const [v0, v1, v2] of face.tris) {
        for (let i = 0; i <= 4; i++) {
          for (let j = 0; j <= 4 - i; j++) {
            const b0 = i / 4, b1 = j / 4, b2 = (4 - i - j) / 4;
            const pt = [
              b0 * v0[0] + b1 * v1[0] + b2 * v2[0],
              b0 * v0[1] + b1 * v1[1] + b2 * v2[1],
              b0 * v0[2] + b1 * v1[2] + b2 * v2[2],
            ];
            const v = evalVec3D(poly, space, full, pt);
            const lk = Math.abs(v[0] * face.normal[0] + v[1] * face.normal[1] + v[2] * face.normal[2]);
            if (lk > maxLeak) maxLeak = lk;
          }
        }
      }
    }

    return { space, full, relErr, maxLeak };
  }

  function recompute() {
    document.getElementById('r3-deg-val').textContent = String(state.degree);
    document.getElementById('r3-nobs-val').textContent = String(state.nObs);
    document.getElementById('r3-noise-val').textContent = state.noise.toFixed(2);

    const poly = POLYHEDRA[state.polyId];
    const rng = makeRng(state.seed);
    const pts = [];
    let guard = 0;
    while (pts.length < state.nObs && guard++ < 10000) {
      const p = [
        poly.center[0] + (rng() * 1.9 - 0.95) * poly.half[0],
        poly.center[1] + (rng() * 1.9 - 0.95) * poly.half[1],
        poly.center[2] + (rng() * 1.9 - 0.95) * poly.half[2],
      ];
      if (pointInside3D(poly, p[0], p[1], p[2], -0.05 * poly.radius)) pts.push(p);
    }

    const clean = pts.map((p) => refFlow3D(poly.id, p));
    let energy = 0;
    clean.forEach(([x, y, z]) => { energy += x * x + y * y + z * z; });
    const sd = state.noise * Math.sqrt(energy / Math.max(1, 3 * pts.length));
    const b = new Float64Array(3 * pts.length);
    clean.forEach(([vx, vy, vz], i) => {
      b[3 * i] = vx + sd * normalRand(rng);
      b[3 * i + 1] = vy + sd * normalRand(rng);
      b[3 * i + 2] = vz + sd * normalRand(rng);
    });

    const testPts = [];
    const rngTest = makeRng(777);
    let gt = 0;
    while (testPts.length < 180 && gt++ < 6000) {
      const p = [
        poly.center[0] + (rngTest() * 1.9 - 0.95) * poly.half[0],
        poly.center[1] + (rngTest() * 1.9 - 0.95) * poly.half[1],
        poly.center[2] + (rngTest() * 1.9 - 0.95) * poly.half[2],
      ];
      if (pointInside3D(poly, p[0], p[1], p[2], 1e-8)) testPts.push(p);
    }
    const truth = testPts.map((p) => refFlow3D(poly.id, p));

    const tanDim = buildSpace3D(poly, state.degree, { tangential: true, divFree: false }).dim;
    const unc = fitOne(poly, { pts, b }, testPts, truth, { tangential: false, divFree: false, deg: state.degree });
    const divFree = state.rightMode === 'divergence-free';
    const tgt = fitOne(poly, { pts, b }, testPts, truth, { tangential: true, divFree, deg: state.degree });

    // Precompute subdivided face triangles for RdBu shading
    const subTris = [];
    const subN = 5;
    for (const face of poly.faces) {
      for (const [a, bv, c] of face.tris) {
        for (let i = 0; i < subN; i++) {
          for (let j = 0; j < subN - i; j++) {
            const p00 = [
              a[0] + ((i * (bv[0] - a[0]) + j * (c[0] - a[0])) / subN),
              a[1] + ((i * (bv[1] - a[1]) + j * (c[1] - a[1])) / subN),
              a[2] + ((i * (bv[2] - a[2]) + j * (c[2] - a[2])) / subN),
            ];
            const ptAt = (ii, jj) => [
              a[0] + (ii * (bv[0] - a[0]) + jj * (c[0] - a[0])) / subN,
              a[1] + (ii * (bv[1] - a[1]) + jj * (c[1] - a[1])) / subN,
              a[2] + (ii * (bv[2] - a[2]) + jj * (c[2] - a[2])) / subN,
            ];
            const makeTri = (q0, q1, q2) => {
              const cent = [(q0[0] + q1[0] + q2[0]) / 3, (q0[1] + q1[1] + q2[1]) / 3, (q0[2] + q1[2] + q2[2]) / 3];
              const vu = evalVec3D(poly, unc.space, unc.full, cent);
              const vt = evalVec3D(poly, tgt.space, tgt.full, cent);
              const n = face.normal;
              subTris.push({
                verts: [q0, q1, q2],
                cent,
                normal: n,
                leakUnc: vu[0] * n[0] + vu[1] * n[1] + vu[2] * n[2],
                leakTgt: vt[0] * n[0] + vt[1] * n[1] + vt[2] * n[2],
              });
            };
            makeTri(p00, ptAt(i + 1, j), ptAt(i, j + 1));
            if (i + j + 1 < subN) {
              makeTri(ptAt(i + 1, j), ptAt(i + 1, j + 1), ptAt(i, j + 1));
            }
          }
        }
      }
    }

    const leakNormMax = Math.max(0.05, ...subTris.map((tr) => Math.abs(tr.leakUnc)));
    state.result = { poly, unc, tgt, tanDim, subTris, leakNormMax };
    initParticles(poly);
    renderStats();
    drawBoth();
  }

  function renderStats() {
    const { poly, unc, tgt, tanDim } = state.result;
    document.getElementById('r3-unc-badge').textContent = `dim = ${unc.space.dim}`;
    document.getElementById('r3-tgt-badge').textContent = `dim = ${tgt.space.dim}`;

    const formulaVal = poly.formulaDim ? poly.formulaDim(state.degree) : '–';
    document.getElementById('r3-stats').innerHTML = [
      ['Ambient dim', `${unc.space.dim}`],
      ['Computed dim V_∂', `${tanDim}`],
      [`Formula (${poly.formulaText})`, `${formulaVal}`],
      ['Right Model dim', `${tgt.space.dim}`],
    ].map(([k, v]) => `<div class="stat-box"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`).join('');

    const uncEsc = state.particlesUnc.filter((p) => p.escaped).length;
    const tgtEsc = state.particlesTgt.filter((p) => p.escaped).length;
    const headers = ['Model', 'dim', '3D Rel L² Error', 'Max Normal Leak |ξ·n|', 'Escapes'];
    const rows = [
      ['Unconstrained', unc.space.dim, `${(100 * unc.relErr).toFixed(2)}%`, unc.maxLeak.toExponential(2), `${uncEsc} / ${state.particlesUnc.length}`],
      [state.rightMode === 'divergence-free' ? 'Div-Free Tangential' : 'Tangential',
        tgt.space.dim, `${(100 * tgt.relErr).toFixed(2)}%`, tgt.maxLeak < 1e-11 ? `${tgt.maxLeak.toExponential(1)} (≈0)` : tgt.maxLeak.toExponential(2), `${tgtEsc} / ${state.particlesTgt.length}`],
    ];
    document.getElementById('r3-metrics-table').innerHTML =
      `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>` +
      `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
  }

  function stepParticles() {
    if (!state.result || !state.playing) return;
    const { poly, unc, tgt } = state.result;
    const dt = 0.018 * poly.radius;

    const advance = (plist, model) => {
      if (model.space.dim === 0) return;
      for (const pt of plist) {
        const last = pt.pos;
        if (Math.hypot(last[0] - poly.center[0], last[1] - poly.center[1], last[2] - poly.center[2]) > 1.75 * poly.radius) continue;
        const k1 = evalVec3D(poly, model.space, model.full, last);
        const k2 = evalVec3D(poly, model.space, model.full, [last[0] + 0.5 * dt * k1[0], last[1] + 0.5 * dt * k1[1], last[2] + 0.5 * dt * k1[2]]);
        const k3 = evalVec3D(poly, model.space, model.full, [last[0] + 0.5 * dt * k2[0], last[1] + 0.5 * dt * k2[1], last[2] + 0.5 * dt * k2[2]]);
        const k4 = evalVec3D(poly, model.space, model.full, [last[0] + dt * k3[0], last[1] + dt * k3[1], last[2] + dt * k3[2]]);
        const nxt = [
          last[0] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
          last[1] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
          last[2] + (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
        ];
        if (!pt.escaped && !pointInside3D(poly, nxt[0], nxt[1], nxt[2], 1e-4 * poly.radius)) {
          pt.escaped = true;
          pt.escapePt = nxt.slice();
        }
        pt.pos = nxt;
        pt.trail.push(nxt);
        if (pt.trail.length > 42) pt.trail.shift();
      }
    };
    advance(state.particlesUnc, unc);
    advance(state.particlesTgt, tgt);
  }

  function render3D(canvas, isTgt, particles) {
    if (!state.result) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const { poly, subTris, leakNormMax } = state.result;

    const cyaw = Math.cos(state.yaw), syaw = Math.sin(state.yaw);
    const cpitch = Math.cos(state.pitch), spitch = Math.sin(state.pitch);
    const scale = (Math.min(w, h) * 0.36 * state.zoom) / poly.radius;
    const cx = w / 2, cy = h / 2;

    const project = (p) => {
      const x = p[0] - poly.center[0];
      const y = p[1] - poly.center[1];
      const z = p[2] - poly.center[2];
      const x1 = cyaw * x - syaw * y;
      const y1 = syaw * x + cyaw * y;
      const y2 = cpitch * y1 - spitch * z;
      const z2 = spitch * y1 + cpitch * z;
      // Camera looks along +y2; perspective subtle depth factor
      const persp = 1 / (1 - y2 / (6.0 * poly.radius));
      return { sx: cx + x1 * scale * persp, sy: cy - z2 * scale * persp, depth: y2 };
    };

    const rotNormal = (n) => {
      const x1 = cyaw * n[0] - syaw * n[1];
      const y1 = syaw * n[0] + cyaw * n[1];
      const y2 = cpitch * y1 - spitch * n[2];
      return [x1, y2]; // y2 < 0 faces camera, y2 > 0 is back side
    };

    // Depth-sorted triangles
    const sorted = subTris.map((tr) => {
      const p0 = project(tr.verts[0]), p1 = project(tr.verts[1]), p2 = project(tr.verts[2]);
      const [, nyCam] = rotNormal(tr.normal);
      return { tr, p0, p1, p2, depth: (p0.depth + p1.depth + p2.depth) / 3, isBack: nyCam > 0 };
    }).sort((a, b) => b.depth - a.depth);

    // Draw back faces first, then interior particle trails, then front faces & edges
    const drawTriList = (backOnly) => {
      for (const item of sorted) {
        if (item.isBack !== backOnly) continue;
        const val = isTgt ? item.tr.leakTgt : item.tr.leakUnc;
        const alpha = backOnly ? 0.85 : 0.20;
        ctx.fillStyle = rdBuColor(val, leakNormMax, alpha);
        ctx.beginPath();
        ctx.moveTo(item.p0.sx, item.p0.sy);
        ctx.lineTo(item.p1.sx, item.p1.sy);
        ctx.lineTo(item.p2.sx, item.p2.sy);
        ctx.closePath();
        ctx.fill();
      }
    };

    drawTriList(true);

    // Particles
    for (const pt of particles) {
      ctx.strokeStyle = pt.escaped ? '#c8102e' : '#0f766e';
      ctx.lineWidth = pt.escaped ? 2.1 : 1.7;
      ctx.beginPath();
      pt.trail.forEach((p3, idx) => {
        const pr = project(p3);
        if (idx === 0) ctx.moveTo(pr.sx, pr.sy);
        else ctx.lineTo(pr.sx, pr.sy);
      });
      ctx.stroke();

      const head = project(pt.pos);
      ctx.fillStyle = pt.escaped ? '#c8102e' : '#0f766e';
      ctx.beginPath(); ctx.arc(head.sx, head.sy, 3.0, 0, Math.PI * 2); ctx.fill();

      if (pt.escapePt) {
        const ep = project(pt.escapePt);
        ctx.fillStyle = '#c8102e';
        ctx.beginPath(); ctx.arc(ep.sx, ep.sy, 4.8, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2; ctx.stroke();
      }
    }

    drawTriList(false);

    // Edges
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.6;
    for (const [e0, e1] of poly.edges) {
      const p0 = project(e0), p1 = project(e1);
      ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
    }
  }

  function drawBoth() {
    if (!state.result) return;
    render3D(uncCanvas, false, state.particlesUnc);
    render3D(tgtCanvas, true, state.particlesTgt);
  }

  // Orbit drag & wheel zoom on both 3D canvases
  for (const cv of [uncCanvas, tgtCanvas]) {
    cv.addEventListener('mousedown', (e) => {
      state.dragging = true;
      state.lastMouse = [e.clientX, e.clientY];
    });
    cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.55, Math.min(2.2, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      drawBoth();
    }, { passive: false });
  }
  window.addEventListener('mousemove', (e) => {
    if (!state.dragging) return;
    const dx = e.clientX - state.lastMouse[0];
    const dy = e.clientY - state.lastMouse[1];
    state.lastMouse = [e.clientX, e.clientY];
    state.yaw += dx * 0.01;
    state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.01));
    drawBoth();
  });
  window.addEventListener('mouseup', () => { state.dragging = false; });

  domSel.addEventListener('change', () => { state.polyId = domSel.value; recompute(); });
  modSel.addEventListener('change', () => { state.rightMode = modSel.value; recompute(); });
  degInput.addEventListener('input', () => { state.degree = Number(degInput.value); recompute(); });
  nObsInput.addEventListener('input', () => { state.nObs = Number(nObsInput.value); recompute(); });
  noiseInput.addEventListener('input', () => { state.noise = Number(noiseInput.value); recompute(); });
  document.getElementById('r3-resample-btn').addEventListener('click', () => { state.seed += 19; recompute(); });
  document.getElementById('r3-play-btn').addEventListener('click', (e) => {
    state.playing = !state.playing;
    e.target.textContent = state.playing ? t('pauseParticlesBtn') : t('resumeParticlesBtn');
  });
  document.getElementById('r3-reset-cam-btn').addEventListener('click', () => {
    state.yaw = 0.72; state.pitch = 0.36; state.zoom = 1.0;
    drawBoth();
  });
  document.getElementById('r3-reset-part-btn').addEventListener('click', () => {
    if (state.result) {
      initParticles(state.result.poly);
      drawBoth();
      renderStats();
    }
  });

  populateSelects();
  recompute();

  return {
    onActivate: () => { state.active = true; drawBoth(); },
    onDeactivate: () => { state.active = false; },
    onResize: drawBoth,
    tick: () => {
      if (!state.active || !state.playing) return;
      stepParticles();
      drawBoth();
      renderStats();
    },
  };
}
