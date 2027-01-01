// 3D polyhedral boundary-tangent, divergence-free polynomial vector-field fitting,
// laser-sheet cross-section slicing, and Lagrangian icosphere volume advection (DOM-free).

import { matMul, matVec, nullspace, svd } from './linalg.js';
import { legendreAll, makeRng, normalRand } from './ui.js';

function comb(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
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

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a) { return Math.hypot(a[0], a[1], a[2]); }

function orientFaceCCW(verts, outwardNormal) {
  if (verts.length < 3) return verts;
  const e1 = sub3(verts[1], verts[0]);
  const e2 = sub3(verts[2], verts[0]);
  return dot3(cross3(e1, e2), outwardNormal) >= 0 ? verts : [verts[0], ...verts.slice(1).reverse()];
}

function buildPolyhedra3D() {
  // 1. Regular Octahedron |x|+|y|+|z| <= 1
  const octVerts = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const octFaces = [];
  const s3 = 1 / Math.sqrt(3);
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const a = sx > 0 ? 0 : 1, b = sy > 0 ? 2 : 3, c = sz > 0 ? 4 : 5;
        const normal = [sx * s3, sy * s3, sz * s3];
        const verts = orientFaceCCW([octVerts[a], octVerts[b], octVerts[c]], normal);
        octFaces.push({ normal, c0: s3, verts, tris: [verts] });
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

  // 2. Unit Cube [0,1]^3
  const cubeVerts = [];
  for (let i = 0; i < 8; i++) cubeVerts.push([i & 1, (i >> 1) & 1, (i >> 2) & 1]);
  const cubeFaces = [
    { normal: [-1, 0, 0], c0: 0, verts: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]] },
    { normal: [1, 0, 0], c0: 1, verts: [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]] },
    { normal: [0, -1, 0], c0: 0, verts: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]] },
    { normal: [0, 1, 0], c0: 1, verts: [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]] },
    { normal: [0, 0, -1], c0: 0, verts: [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]] },
    { normal: [0, 0, 1], c0: 1, verts: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]] },
  ].map((f) => {
    const verts = orientFaceCCW(f.verts, f.normal);
    return { ...f, verts, tris: [[verts[0], verts[1], verts[2]], [verts[0], verts[2], verts[3]]] };
  });
  const cubeEdges = [];
  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      const diff = i ^ j;
      if (diff === 1 || diff === 2 || diff === 4) cubeEdges.push([cubeVerts[i], cubeVerts[j]]);
    }
  }

  // 3. Triangular Prism Delta_2 x [0,1]
  const s2 = 1 / Math.sqrt(2);
  const prVerts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]];
  const prFaces = [
    { normal: [-1, 0, 0], c0: 0, verts: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]] },
    { normal: [0, -1, 0], c0: 0, verts: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]] },
    { normal: [s2, s2, 0], c0: s2, verts: [[1, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 1]] },
    { normal: [0, 0, -1], c0: 0, verts: [[0, 0, 0], [0, 1, 0], [1, 0, 0]] },
    { normal: [0, 0, 1], c0: 1, verts: [[0, 0, 1], [1, 0, 1], [0, 1, 1]] },
  ].map((f) => {
    const verts = orientFaceCCW(f.verts, f.normal);
    const tris = verts.length === 4
      ? [[verts[0], verts[1], verts[2]], [verts[0], verts[2], verts[3]]]
      : [verts];
    return { ...f, verts, tris };
  });
  const prEdges = [
    [prVerts[0], prVerts[1]], [prVerts[1], prVerts[2]], [prVerts[2], prVerts[0]],
    [prVerts[3], prVerts[4]], [prVerts[4], prVerts[5]], [prVerts[5], prVerts[3]],
    [prVerts[0], prVerts[3]], [prVerts[1], prVerts[4]], [prVerts[2], prVerts[5]],
  ];

  // 4. Standard Tetrahedron [(0,0,0), (1,0,0), (0,1,0), (0,0,1)]
  const tetVerts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const tetFaces = [
    { normal: [-1, 0, 0], c0: 0, verts: [tetVerts[0], tetVerts[3], tetVerts[2]] },
    { normal: [0, -1, 0], c0: 0, verts: [tetVerts[0], tetVerts[1], tetVerts[3]] },
    { normal: [0, 0, -1], c0: 0, verts: [tetVerts[0], tetVerts[2], tetVerts[1]] },
    { normal: [s3, s3, s3], c0: s3, verts: [tetVerts[1], tetVerts[2], tetVerts[3]] },
  ].map((f) => {
    const verts = orientFaceCCW(f.verts, f.normal);
    return { ...f, verts, tris: [verts] };
  });
  const tetEdges = [
    [tetVerts[0], tetVerts[1]], [tetVerts[0], tetVerts[2]], [tetVerts[0], tetVerts[3]],
    [tetVerts[1], tetVerts[2]], [tetVerts[1], tetVerts[3]], [tetVerts[2], tetVerts[3]],
  ];

  return [
    {
      id: 'octahedron',
      label: 'Octahedron · Vortex Ring',
      shortLabel: 'Octahedron',
      badge: '8 faces · Non-free',
      tip: 'Regular octahedron |x|+|y|+|z| ≤ 1 (8 faces) with an analytic divergence-free vortex ring u = curl(B W) vanishing normally on all 8 faces.',
      guide: 'Compare Left (Proposed: ξ·n = 0 & ∇·ξ = 0) vs Right (Baseline). No-penetration removes red/blue wall leaks and crimson breaches, while incompressibility keeps the droplet volume V(t)/V₀ near 1.000 (numerical mesh estimate) — drag either view to orbit in sync.',
      center: [0, 0, 0],
      half: [1, 1, 1],
      radius: 1.0,
      defaultDegree: 6,
      faces: octFaces,
      edges: octEdges,
      formulaDim: (k) => 2 * comb(k, 3) + 3 * comb(k - 1, 3) - 2 * comb(k - 2, 3),
      formulaText: '2C(k,3)+3C(k−1,3)−2C(k−2,3)',
      parcelSeed: [0.34, 0.22, 0.14],
      parcelRadius: 0.115,
    },
    {
      id: 'cube',
      label: 'Cube · Taylor–Green',
      shortLabel: 'Cube',
      badge: '6 faces · Free',
      tip: 'Unit cube [0,1]³ (6 faces) with a 3D incompressible Taylor–Green cellular flow tangent to every wall.',
      guide: 'Watch Proposed enforce exact no-penetration (ξ·n = 0) and ∇·ξ = 0 across all 6 faces with zero breaches and V(t)/V₀ ≈ 1.000. Switch Baseline model (right) to "Tangential only" to isolate pure compressibility drift without wall leaks!',
      center: [0.5, 0.5, 0.5],
      half: [0.5, 0.5, 0.5],
      radius: 0.87,
      defaultDegree: 5,
      faces: cubeFaces,
      edges: cubeEdges,
      formulaDim: (k) => 3 * comb(k + 1, 3),
      formulaText: '3 C(k+1, 3)',
      parcelSeed: [0.20, 0.22, 0.78],
      parcelRadius: 0.10,
    },
    {
      id: 'prism',
      label: 'Tri-Prism · Corner Swirl',
      shortLabel: 'Tri-Prism',
      badge: '5 faces · Helical',
      tip: 'Triangular prism Δ₂ × [0,1] (5 faces) carrying a helical divergence-free swirl tangent to all 5 faces.',
      guide: 'Compare the helical swirl reconstructed from noisy 3D probes: Proposed enforces ξ·n = 0 on all 5 faces (no crimson wall exits) and ∇·ξ = 0 so the droplet keeps V(t)/V₀ ≈ 1.000 despite a much smaller parameter count.',
      center: [0.5, 0.5, 0.5],
      half: [0.5, 0.5, 0.5],
      radius: 0.82,
      defaultDegree: 5,
      faces: prFaces,
      edges: prEdges,
      formulaDim: null,
      formulaText: '5 faces',
      parcelSeed: [0.24, 0.20, 0.72],
      parcelRadius: 0.075,
    },
    {
      id: 'tetrahedron',
      label: 'Tetrahedron · Simplex Swirl',
      shortLabel: 'Tetrahedron',
      badge: '4 faces · Simplex',
      tip: 'Standard tetrahedron (4 faces) with a bubble-potential divergence-free swirl tangent to all 4 faces.',
      guide: 'In a tight 4-face simplex, unconstrained fits quickly shoot through the triangular walls and distort volume. Proposed enforces exact ξ·n = 0 and ∇·ξ = 0, eliminating wall breaches and preserving droplet volume V(t)/V₀ ≈ 1.000.',
      center: [0.5, 0.5, 0.5],
      half: [0.5, 0.5, 0.5],
      radius: 0.72,
      defaultDegree: 5,
      faces: tetFaces,
      edges: tetEdges,
      formulaDim: null,
      formulaText: '4 faces',
      parcelSeed: [0.18, 0.18, 0.42],
      parcelRadius: 0.06,
    },
  ];
}

export const POLYHEDRA_3D = buildPolyhedra3D();

export function getPolyhedron3D(id) {
  return POLYHEDRA_3D.find((p) => p.id === id) || POLYHEDRA_3D[0];
}

export function pointInside3D(poly, x, y, z, tol = 1e-7) {
  return poly.faces.every((f) => f.normal[0] * x + f.normal[1] * y + f.normal[2] * z - f.c0 <= tol);
}

// Find exact first intersection point along segment p0 -> p1 exiting poly.
export function segmentFaceExit3D(poly, p0, p1) {
  const dx = p1[0] - p0[0];
  const dy = p1[1] - p0[1];
  const dz = p1[2] - p0[2];
  let bestT = 1;
  let found = false;
  let hitNormal = null;
  for (const f of poly.faces) {
    const n = f.normal;
    const d0 = n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2] - f.c0;
    const d1 = n[0] * p1[0] + n[1] * p1[1] + n[2] * p1[2] - f.c0;
    if (d0 <= 1e-6 && d1 > 1e-6) {
      const denom = d1 - d0;
      const t = Math.max(0, Math.min(1, -d0 / denom));
      if (!found || t < bestT) {
        bestT = t;
        found = true;
        hitNormal = n;
      }
    }
  }
  if (!found) return p1.slice();
  return {
    point: [p0[0] + bestT * dx, p0[1] + bestT * dy, p0[2] + bestT * dz],
    normal: hitNormal,
    t: bestT,
  };
}

const OCT_SIGNS = [
  [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
  [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
];

// Analytic divergence-free, boundary-tangent reference flows for each 3D polyhedron.
export function refFlow3D(polyId, p) {
  const [x, y, z] = p;
  if (polyId === 'octahedron') {
    const lin = OCT_SIGNS.map((s) => 1 - (s[0] * x + s[1] * y + s[2] * z));
    let B = 1;
    for (const v of lin) B *= v;
    const gradB = [0, 0, 0];
    for (let i = 0; i < 8; i++) {
      let prod = 1;
      for (let j = 0; j < 8; j++) if (j !== i) prod *= lin[j];
      gradB[0] -= prod * OCT_SIGNS[i][0];
      gradB[1] -= prod * OCT_SIGNS[i][1];
      gradB[2] -= prod * OCT_SIGNS[i][2];
    }
    const a = Math.PI / 2;
    const W = [-Math.sin(a * y) / a, Math.sin(a * x) / a, 0.15 * Math.cos(a * z)];
    const curlW = [0, 0, Math.cos(a * x) + Math.cos(a * y)];
    const sc = 1.4;
    return [
      sc * (gradB[1] * W[2] - gradB[2] * W[1] + B * curlW[0]),
      sc * (gradB[2] * W[0] - gradB[0] * W[2] + B * curlW[1]),
      sc * (gradB[0] * W[1] - gradB[1] * W[0] + B * curlW[2]),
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
  if (polyId === 'prism') {
    const xy = x * y * (1 - x - y);
    const zz = z * (1 - z);
    const B = xy * zz;
    const gB = [
      y * (1 - 2 * x - y) * zz,
      x * (1 - x - 2 * y) * zz,
      xy * (1 - 2 * z),
    ];
    const W = [-(y - 0.3), x - 0.3, 0.45 * (x - y)];
    const cW = [-0.45, -0.45, 2];
    const sc = 28;
    return [
      sc * (gB[1] * W[2] - gB[2] * W[1] + B * cW[0]),
      sc * (gB[2] * W[0] - gB[0] * W[2] + B * cW[1]),
      sc * (gB[0] * W[1] - gB[1] * W[0] + B * cW[2]),
    ];
  }
  // Tetrahedron: 36 * curl(x*y*z*(1-x-y-z) * [-(y-0.25), x-0.25, 0.35])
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

// L^2(box)-scaled shifted-Legendre 3D tensor basis and first partial derivatives.
export function evalBasis3D(poly, triples, deg, p, dx = 0, dy = 0, dz = 0) {
  const u = (p[0] - poly.center[0]) / poly.half[0];
  const v = (p[1] - poly.center[1]) / poly.half[1];
  const w = (p[2] - poly.center[2]) / poly.half[2];
  const lu = legendreAll(u, deg, dx);
  const lv = legendreAll(v, deg, dy);
  const lw = legendreAll(w, deg, dz);
  const scale = (poly.half[0] ** (-dx)) * (poly.half[1] ** (-dy)) * (poly.half[2] ** (-dz));
  const inv = 0.125 / (poly.half[0] * poly.half[1] * poly.half[2]);
  const out = new Float64Array(triples.length);
  for (let i = 0; i < triples.length; i++) {
    const [a, b, c] = triples[i];
    const l2 = Math.sqrt((2 * a + 1) * (2 * b + 1) * (2 * c + 1) * inv);
    out[i] = lu[dx][a] * lv[dy][b] * lw[dz][c] * scale * l2;
  }
  return out;
}

const SPACE3D_CACHE = new Map();
const MAX_CACHE_3D = 32;

export function buildFieldSpace3D(poly, deg, { tangential = true, divFree = true } = {}) {
  const cacheKey = `${poly.id}|k=${deg}|t=${+tangential}|d=${+divFree}`;
  if (SPACE3D_CACHE.has(cacheKey)) {
    const hit = SPACE3D_CACHE.get(cacheKey);
    SPACE3D_CACHE.delete(cacheKey);
    SPACE3D_CACHE.set(cacheKey, hit);
    return hit;
  }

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
    // One non-degenerate triangle per planar face is unisolvent for degree-deg forms on that plane.
    for (const face of poly.faces) {
      const n = face.normal;
      const [v0, v1, v2] = face.tris[0];
      for (let i = 0; i <= deg; i++) {
        for (let j = 0; j <= deg - i; j++) {
          const b0 = deg === 0 ? 1 / 3 : i / deg;
          const b1 = deg === 0 ? 1 / 3 : j / deg;
          const b2 = deg === 0 ? 1 / 3 : (deg - i - j) / deg;
          const pt = [
            b0 * v0[0] + b1 * v1[0] + b2 * v2[0],
            b0 * v0[1] + b1 * v1[1] + b2 * v2[1],
            b0 * v0[2] + b1 * v1[2] + b2 * v2[2],
          ];
          const bv = evalBasis3D(poly, triples, deg, pt, 0, 0, 0);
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

  if (divFree && deg >= 1) {
    const mDiv = deg - 1;
    const M = Math.max(1, deg);
    for (let i = 0; i <= mDiv; i++) {
      for (let j = 0; j <= mDiv - i; j++) {
        for (let k = 0; k <= mDiv - i - j; k++) {
          const pt = [
            poly.center[0] + (-0.85 + (1.7 * i) / M) * poly.half[0],
            poly.center[1] + (-0.85 + (1.7 * j) / M) * poly.half[1],
            poly.center[2] + (-0.85 + (1.7 * k) / M) * poly.half[2],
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
  const space = { deg, triples, nMon, totalCols, Z, dim, tangential, divFree };

  SPACE3D_CACHE.set(cacheKey, space);
  if (SPACE3D_CACHE.size > MAX_CACHE_3D) {
    const oldest = SPACE3D_CACHE.keys().next().value;
    SPACE3D_CACHE.delete(oldest);
  }
  return space;
}

export function sampleObservations3D(poly, { nObs = 60, noise = 0.04, seed = 2026, slabOnly = false } = {}) {
  const rng = makeRng(seed + poly.id.charCodeAt(0) * 131);
  const pts = [];
  const b = [];
  const cleanVals = [];
  let guard = 0;
  const slabHalf = 0.42 * poly.half[2];

  while (pts.length < nObs && guard++ < 15000) {
    const p = [
      poly.center[0] + (rng() * 1.92 - 0.96) * poly.half[0],
      poly.center[1] + (rng() * 1.92 - 0.96) * poly.half[1],
      poly.center[2] + (slabOnly ? (rng() * 2 - 1) * slabHalf : (rng() * 1.92 - 0.96) * poly.half[2]),
    ];
    if (!pointInside3D(poly, p[0], p[1], p[2], -0.05 * poly.radius)) continue;
    const v = refFlow3D(poly.id, p);
    pts.push(p);
    cleanVals.push(v);
  }

  // Noise scaled relative to RMS reference speed so slider feels uniform across polyhedra.
  let sumSq = 0;
  for (const v of cleanVals) sumSq += v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const rmsSpeed = cleanVals.length ? Math.sqrt(sumSq / cleanVals.length) : 1;
  const sigma = noise * rmsSpeed;
  for (const v of cleanVals) {
    b.push(
      v[0] + sigma * normalRand(rng),
      v[1] + sigma * normalRand(rng),
      v[2] + sigma * normalRand(rng),
    );
  }

  const testPts = [];
  const truth = [];
  let tGuard = 0;
  while (testPts.length < 120 && tGuard++ < 12000) {
    const p = [
      poly.center[0] + (rng() * 1.94 - 0.97) * poly.half[0],
      poly.center[1] + (rng() * 1.94 - 0.97) * poly.half[1],
      poly.center[2] + (rng() * 1.94 - 0.97) * poly.half[2],
    ];
    if (!pointInside3D(poly, p[0], p[1], p[2], -0.02 * poly.radius)) continue;
    testPts.push(p);
    truth.push(refFlow3D(poly.id, p));
  }

  return { pts, b: Float64Array.from(b), testPts, truth, rmsSpeed, nObs: pts.length };
}

function subdivideFaceTris(poly, subN = 5) {
  const subTris = [];
  for (const face of poly.faces) {
    for (const tri of face.tris) {
      const [a, bv, c] = tri;
      const ptAt = (ii, jj) => [
        a[0] + (ii * (bv[0] - a[0]) + jj * (c[0] - a[0])) / subN,
        a[1] + (ii * (bv[1] - a[1]) + jj * (c[1] - a[1])) / subN,
        a[2] + (ii * (bv[2] - a[2]) + jj * (c[2] - a[2])) / subN,
      ];
      for (let i = 0; i < subN; i++) {
        for (let j = 0; j < subN - i; j++) {
          const p00 = ptAt(i, j);
          const p10 = ptAt(i + 1, j);
          const p01 = ptAt(i, j + 1);
          const addTri = (q0, q1, q2) => {
            subTris.push({
              verts: [q0, q1, q2],
              cent: [
                (q0[0] + q1[0] + q2[0]) / 3,
                (q0[1] + q1[1] + q2[1]) / 3,
                (q0[2] + q1[2] + q2[2]) / 3,
              ],
              normal: face.normal,
            });
          };
          addTri(p00, p10, p01);
          if (i + j + 1 < subN) addTri(p10, ptAt(i + 1, j + 1), p01);
        }
      }
    }
  }
  return subTris;
}

export function solveFieldFit3D(poly, space, obs, { noise = 0.04 } = {}) {
  const m = obs.pts.length;
  const evalRaw = (full, p) => {
    const bv = evalBasis3D(poly, space.triples, space.deg, p, 0, 0, 0);
    let vx = 0, vy = 0, vz = 0;
    for (let i = 0; i < space.nMon; i++) {
      vx += full[i] * bv[i];
      vy += full[space.nMon + i] * bv[i];
      vz += full[2 * space.nMon + i] * bv[i];
    }
    return [vx, vy, vz];
  };

  if (space.dim === 0) {
    const zeroFn = () => [0, 0, 0];
    return {
      space,
      dim: 0,
      full: new Float64Array(space.totalCols),
      relErr: 1,
      maxLeak: 0,
      meanDiv: 0,
      rmsSpeed: obs.rmsSpeed || 1,
      subTris: subdivideFaceTris(poly, 5).map((t) => ({ ...t, leak: 0 })),
      evalVelocity: zeroFn,
      evalDivergence: () => 0,
    };
  }

  const Araw = new Float64Array(3 * m * space.totalCols);
  for (let p = 0; p < m; p++) {
    const bv = evalBasis3D(poly, space.triples, space.deg, obs.pts[p], 0, 0, 0);
    for (let i = 0; i < space.nMon; i++) {
      Araw[(3 * p) * space.totalCols + i] = bv[i];
      Araw[(3 * p + 1) * space.totalCols + space.nMon + i] = bv[i];
      Araw[(3 * p + 2) * space.totalCols + 2 * space.nMon + i] = bv[i];
    }
  }
  const A = matMul(Araw, space.Z, 3 * m, space.totalCols, space.dim);
  const { U, S, V } = svd(A, 3 * m, space.dim);
  const sMax = S[0] || 0;
  const lam = noise > 0 ? (sMax * Math.min(0.08, 0.45 * noise)) ** 2 : 0;
  const tol = lam === 0 ? Math.max(3 * m, space.dim) * 1e-10 * (sMax || 1) : 0;
  const r = S.length;
  const c = new Float64Array(space.dim);
  for (let k = 0; k < r; k++) {
    const sk = S[k];
    if (lam === 0 && sk <= tol) continue;
    let dot = 0;
    for (let i = 0; i < obs.b.length; i++) dot += U[i * r + k] * obs.b[i];
    const w = lam > 0 ? sk / (sk * sk + lam) : 1 / sk;
    for (let j = 0; j < space.dim; j++) c[j] += V[j * r + k] * w * dot;
  }
  const full = matVec(space.Z, c, space.totalCols, space.dim);

  const evalVelocity = (p) => {
    const dx = p[0] - poly.center[0];
    const dy = p[1] - poly.center[1];
    const dz = p[2] - poly.center[2];
    if (Math.hypot(dx, dy, dz) > 1.85 * poly.radius) return [0, 0, 0];
    return evalRaw(full, p);
  };

  const evalDivergence = (p) => {
    const bx = evalBasis3D(poly, space.triples, space.deg, p, 1, 0, 0);
    const by = evalBasis3D(poly, space.triples, space.deg, p, 0, 1, 0);
    const bz = evalBasis3D(poly, space.triples, space.deg, p, 0, 0, 1);
    let div = 0;
    for (let i = 0; i < space.nMon; i++) {
      div += full[i] * bx[i] + full[space.nMon + i] * by[i] + full[2 * space.nMon + i] * bz[i];
    }
    return div;
  };

  let errSq = 0, refSq = 0, divSum = 0;
  for (let i = 0; i < obs.testPts.length; i++) {
    const pt = obs.testPts[i];
    const v = evalRaw(full, pt);
    const tr = obs.truth[i];
    errSq += (v[0] - tr[0]) ** 2 + (v[1] - tr[1]) ** 2 + (v[2] - tr[2]) ** 2;
    refSq += tr[0] ** 2 + tr[1] ** 2 + tr[2] ** 2;
    divSum += Math.abs(evalDivergence(pt));
  }
  const relErr = refSq > 0 ? Math.sqrt(errSq / refSq) : 0;
  const meanDiv = obs.testPts.length ? divSum / obs.testPts.length : 0;

  let maxLeak = 0;
  const rawTris = subdivideFaceTris(poly, 5);
  const subTris = rawTris.map((tr) => {
    const v = evalRaw(full, tr.cent);
    const leak = dot3(v, tr.normal);
    if (Math.abs(leak) > maxLeak) maxLeak = Math.abs(leak);
    return { ...tr, leak };
  });

  return {
    space,
    dim: space.dim,
    full,
    relErr,
    maxLeak,
    meanDiv,
    rmsSpeed: obs.rmsSpeed || 1,
    subTris,
    evalVelocity,
    evalDivergence,
  };
}

// --- 3D Laser-Sheet Cross-Section Slicing (axis: 0=X, 1=Y, 2=Z) ---

export function slicePolyhedronPlane3D(poly, axis, sNorm, gridRes = 8) {
  const s = Math.max(-0.88, Math.min(0.88, sNorm));
  const coordVal = poly.center[axis] + s * poly.half[axis];
  const rawPts = [];

  for (const [a, b] of poly.edges) {
    const va = a[axis] - coordVal;
    const vb = b[axis] - coordVal;
    if (Math.abs(va) < 1e-8 && Math.abs(vb) < 1e-8) {
      rawPts.push(a.slice(), b.slice());
    } else if ((va <= 0 && vb >= 0) || (va >= 0 && vb <= 0)) {
      const denom = vb - va;
      if (Math.abs(denom) < 1e-12) continue;
      const t = Math.max(0, Math.min(1, -va / denom));
      rawPts.push([
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
      ]);
    }
  }

  // Deduplicate vertices
  const verts = [];
  for (const p of rawPts) {
    if (!verts.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) < 1e-5)) {
      verts.push(p);
    }
  }
  if (verts.length < 3) return { polygon: [], gridPts: [], axis, coordVal };

  // Sort CCW in the remaining 2D coordinate axes (uAx, vAx)
  const axes2 = [0, 1, 2].filter((k) => k !== axis);
  const uAx = axes2[0], vAx = axes2[1];
  const cu = verts.reduce((acc, p) => acc + p[uAx], 0) / verts.length;
  const cv = verts.reduce((acc, p) => acc + p[vAx], 0) / verts.length;
  verts.sort((p, q) => Math.atan2(p[vAx] - cv, p[uAx] - cu) - Math.atan2(q[vAx] - cv, q[uAx] - cu));

  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const p of verts) {
    if (p[uAx] < minU) minU = p[uAx];
    if (p[uAx] > maxU) maxU = p[uAx];
    if (p[vAx] < minV) minV = p[vAx];
    if (p[vAx] > maxV) maxV = p[vAx];
  }

  const gridPts = [];
  for (let i = 0; i < gridRes; i++) {
    const u = minU + ((i + 0.5) / gridRes) * (maxU - minU);
    for (let j = 0; j < gridRes; j++) {
      const v = minV + ((j + 0.5) / gridRes) * (maxV - minV);
      const pt = [0, 0, 0];
      pt[axis] = coordVal;
      pt[uAx] = u;
      pt[vAx] = v;
      if (pointInside3D(poly, pt[0], pt[1], pt[2], -0.02 * poly.radius)) {
        gridPts.push(pt);
      }
    }
  }

  return { polygon: verts, gridPts, axis, coordVal };
}

// --- 3D Icosphere Fluid Droplet & Exact Divergence-Theorem Volume ---

export function computeMeshVolume3D(verts, tris) {
  let vol6 = 0;
  for (const [i, j, k] of tris) {
    const a = verts[i];
    const b = verts[j];
    const c = verts[k];
    vol6 += a[0] * (b[1] * c[2] - b[2] * c[1])
          + a[1] * (b[2] * c[0] - b[0] * c[2])
          + a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return Math.abs(vol6) / 6;
}

export function createIcosphereParcel3D(center, radius, subdiv = 2, poly = null) {
  const phi = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ].map((v) => {
    const l = norm3(v);
    return [v[0] / l, v[1] / l, v[2] / l];
  });
  let tris = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];

  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const midpoint = (i, j) => {
      const key = i < j ? `${i}_${j}` : `${j}_${i}`;
      if (midCache.has(key)) return midCache.get(key);
      const a = verts[i], b = verts[j];
      const m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
      const l = norm3(m) || 1;
      const idx = verts.length;
      verts.push([m[0] / l, m[1] / l, m[2] / l]);
      midCache.set(key, idx);
      return idx;
    };
    const nextTris = [];
    for (const [i, j, k] of tris) {
      const a = midpoint(i, j);
      const b = midpoint(j, k);
      const c = midpoint(k, i);
      nextTris.push([i, a, c], [j, b, a], [k, c, b], [a, b, c]);
    }
    tris = nextTris;
  }

  // Scale & translate, ensure outward orientation relative to center
  verts = verts.map((v) => [
    center[0] + v[0] * radius,
    center[1] + v[1] * radius,
    center[2] + v[2] * radius,
  ]);
  tris = tris.map(([i, j, k]) => {
    const a = verts[i], b = verts[j], c = verts[k];
    const rel = sub3(a, center);
    const n = cross3(sub3(b, a), sub3(c, a));
    return dot3(rel, n) >= 0 ? [i, j, k] : [i, k, j];
  });

  const initialVolume = computeMeshVolume3D(verts, tris);
  const vertexInside = verts.map((v) => (poly ? pointInside3D(poly, v[0], v[1], v[2], 1e-4 * poly.radius) : true));
  const breachedCount = vertexInside.filter((f) => !f).length;
  return {
    center: center.slice(),
    radius,
    verts,
    tris,
    initialVolume,
    volume: initialVolume,
    volumeRatio: 1,
    vertexInside,
    breachedCount,
  };
}

export function advectParcel3D(parcel, evalVel, poly, dt) {
  const stepVert = (p) => {
    const k1 = evalVel(p);
    const k2 = evalVel([p[0] + 0.5 * dt * k1[0], p[1] + 0.5 * dt * k1[1], p[2] + 0.5 * dt * k1[2]]);
    const k3 = evalVel([p[0] + 0.5 * dt * k2[0], p[1] + 0.5 * dt * k2[1], p[2] + 0.5 * dt * k2[2]]);
    const k4 = evalVel([p[0] + dt * k3[0], p[1] + dt * k3[1], p[2] + dt * k3[2]]);
    return [
      p[0] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      p[1] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
      p[2] + (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
    ];
  };

  let breachedCount = 0;
  for (let i = 0; i < parcel.verts.length; i++) {
    const nxt = stepVert(parcel.verts[i]);
    parcel.verts[i] = nxt;
    const inside = poly ? pointInside3D(poly, nxt[0], nxt[1], nxt[2], 5e-4 * poly.radius) : true;
    parcel.vertexInside[i] = inside;
    if (!inside) breachedCount++;
  }
  parcel.breachedCount = breachedCount;
  parcel.volume = computeMeshVolume3D(parcel.verts, parcel.tris);
  parcel.volumeRatio = parcel.initialVolume > 1e-12 ? parcel.volume / parcel.initialVolume : 1;
  return parcel;
}

const polyThumbCache = new Map();

export function buildPolyhedronThumbSVG(poly) {
  if (polyThumbCache.has(poly.id)) return polyThumbCache.get(poly.id);
  const yaw = -0.68;
  const pitch = 0.46;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const size = 48;
  const scale = 17.5;
  const fmt = (v) => v.toFixed(1);

  const rotate = (p) => {
    const dx = (p[0] - poly.center[0]) / poly.radius;
    const dy = (p[1] - poly.center[1]) / poly.radius;
    const dz = (p[2] - poly.center[2]) / poly.radius;
    const x1 = cy * dx - sy * dy;
    const y1 = sy * dx + cy * dy;
    const z1 = dz;
    const y2 = cp * y1 - sp * z1;
    const z2 = sp * y1 + cp * z1;
    return [x1, y2, z2];
  };
  const proj = (p) => {
    const [rx, , rz] = rotate(p);
    return [size / 2 + rx * scale, size / 2 - rz * scale];
  };

  // Match front-facing normals in rotated view space (camera along -y2)
  const frontFaceKey = new Set();
  const facePolys = [];
  for (const f of poly.faces) {
    const [nx, ny, nz] = [
      cy * f.normal[0] - sy * f.normal[1],
      cp * (sy * f.normal[0] + cy * f.normal[1]) - sp * f.normal[2],
      sp * (sy * f.normal[0] + cy * f.normal[1]) + cp * f.normal[2],
    ];
    if (ny < 0.02) {
      const pts = f.verts.map(proj).map(([u, v]) => `${fmt(u)},${fmt(v)}`).join(' ');
      const depth = f.verts.reduce((acc, v) => acc + rotate(v)[1], 0) / f.verts.length;
      const shade = Math.max(0.08, Math.min(0.24, 0.14 + 0.08 * nz - 0.04 * nx));
      facePolys.push({ pts, depth, shade });
      for (let i = 0; i < f.verts.length; i++) {
        const a = f.verts[i], b = f.verts[(i + 1) % f.verts.length];
        const ka = a.map((x) => x.toFixed(3)).join(',');
        const kb = b.map((x) => x.toFixed(3)).join(',');
        frontFaceKey.add(ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`);
      }
    }
  }
  facePolys.sort((a, b) => b.depth - a.depth);

  const parts = [
    `<svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" aria-hidden="true">`,
    `<rect width="${size}" height="${size}" rx="6" fill="#f6faf8"/>`,
  ];

  // Back edges first (dashed & faint)
  for (const [a, b] of poly.edges) {
    const ka = a.map((x) => x.toFixed(3)).join(',');
    const kb = b.map((x) => x.toFixed(3)).join(',');
    const key = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
    if (frontFaceKey.has(key)) continue;
    const [x0, y0] = proj(a), [x1, y1] = proj(b);
    parts.push(`<line x1="${fmt(x0)}" y1="${fmt(y0)}" x2="${fmt(x1)}" y2="${fmt(y1)}" stroke="#4e7480" stroke-width="0.9" stroke-dasharray="1.8 1.6" stroke-opacity="0.38"/>`);
  }

  for (const fp of facePolys) {
    parts.push(`<polygon points="${fp.pts}" fill="rgba(0,109,102,${fp.shade.toFixed(2)})"/>`);
  }

  // Front edges crisp
  for (const [a, b] of poly.edges) {
    const ka = a.map((x) => x.toFixed(3)).join(',');
    const kb = b.map((x) => x.toFixed(3)).join(',');
    const key = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
    if (!frontFaceKey.has(key)) continue;
    const [x0, y0] = proj(a), [x1, y1] = proj(b);
    parts.push(`<line x1="${fmt(x0)}" y1="${fmt(y0)}" x2="${fmt(x1)}" y2="${fmt(y1)}" stroke="#0f4c5c" stroke-width="1.25" stroke-linejoin="round"/>`);
  }

  // Subtle curved flow indicator inside
  parts.push(`<path d="M16 27 C20 18, 28 18, 32 25" fill="none" stroke="#d97706" stroke-width="1.35" stroke-linecap="round"/>`);
  parts.push(`<path d="M29.5 24.8 L32.4 25.4 L31.7 22.4" fill="none" stroke="#d97706" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>`);
  parts.push('</svg>');

  const svg = parts.join('');
  polyThumbCache.set(poly.id, svg);
  return svg;
}
