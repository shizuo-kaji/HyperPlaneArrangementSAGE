// Tab 3: 2D Convex & Piecewise Boundary-Tangent Vector-Field Reconstruction
// Local shifted-Legendre polynomial basis per cell, C^0/C^1 gluing, DivFree_∂ subspace,
// Velocity & Vorticity fitting, Block LOO-CV degree selection, & animated RK4 particles.

import { blockLooScore, leastSquares, matMul, matVec, nullspace } from './linalg.js';
import { prepCanvas, t } from './i18n.js';

// Deterministic PRNG (Mulberry32) so plots & resamples are reproducible per seed
function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return function rand() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRand(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Evaluate 1D Legendre polynomials P_0..P_deg and derivatives up to maxDeriv at t
// Returns table[deriv][n]
function legendreAll(t, deg, maxDeriv = 1) {
  const table = Array.from({ length: maxDeriv + 1 }, () => new Float64Array(deg + 1));
  table[0][0] = 1;
  if (deg >= 1) table[0][1] = t;
  for (let n = 2; n <= deg; n++) {
    table[0][n] = ((2 * n - 1) * t * table[0][n - 1] - (n - 1) * table[0][n - 2]) / n;
  }
  for (let d = 1; d <= maxDeriv; d++) {
    if (deg >= 1) table[d][1] = d === 1 ? 1 : 0;
    for (let n = 2; n <= deg; n++) {
      table[d][n] = (n + d - 1) * table[d - 1][n - 1] + t * table[d][n - 1];
    }
  }
  return table;
}

function monomialPairs2D(deg) {
  const out = [];
  for (let total = 0; total <= deg; total++) {
    for (let a = total; a >= 0; a--) out.push([a, total - a]);
  }
  return out;
}

function chebNodes(a, b, count, open = false) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const theta = open
      ? ((2 * i + 1) / (2 * count)) * Math.PI
      : count === 1 ? Math.PI / 2 : (i / (count - 1)) * Math.PI;
    const s = 0.5 * (1 - Math.cos(theta));
    pts.push([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]);
  }
  return pts;
}

// Build PolyhedralComplex structure from list of CCW vertex polygons
function buildComplex2D(cellPolys) {
  const cells = cellPolys.map((verts) => {
    const n = verts.length;
    let cx = 0, cy = 0;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of verts) {
      cx += x; cy += y;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
    cx /= n; cy /= n;
    const midX = 0.5 * (minX + maxX), halfX = Math.max(0.5 * (maxX - minX), 1e-6);
    const midY = 0.5 * (minY + maxY), halfY = Math.max(0.5 * (maxY - minY), 1e-6);
    const edges = [];
    for (let i = 0; i < n; i++) {
      const p0 = verts[i];
      const p1 = verts[(i + 1) % n];
      const ex = p1[0] - p0[0], ey = p1[1] - p0[1];
      const len = Math.hypot(ex, ey);
      // Outward unit normal for CCW polygon is (ey, -ex)/len
      let nx = ey / len, ny = -ex / len;
      if (nx * (p0[0] - cx) + ny * (p0[1] - cy) < 0) {
        nx = -nx; ny = -ny;
      }
      edges.push({ p0, p1, len, normal: [nx, ny], c0: nx * p0[0] + ny * p0[1], isExterior: true });
    }
    return { verts, edges, centroid: [cx, cy], mid: [midX, midY], half: [halfX, halfY] };
  });

  // Detect shared interior edges (1-D interfaces) and shared vertices (0-D)
  const interfaces = [];
  const near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-8;
  for (let c1 = 0; c1 < cells.length; c1++) {
    for (let c2 = c1 + 1; c2 < cells.length; c2++) {
      let edgeMatched = false;
      for (const e1 of cells[c1].edges) {
        for (const e2 of cells[c2].edges) {
          if ((near(e1.p0, e2.p0) && near(e1.p1, e2.p1)) || (near(e1.p0, e2.p1) && near(e1.p1, e2.p0))) {
            e1.isExterior = false;
            e2.isExterior = false;
            interfaces.push({ c1, c2, type: 'edge', p0: e1.p0, p1: e1.p1 });
            edgeMatched = true;
          }
        }
      }
      if (!edgeMatched) {
        for (const v1 of cells[c1].verts) {
          for (const v2 of cells[c2].verts) {
            if (near(v1, v2)) {
              interfaces.push({ c1, c2, type: 'vertex', p: v1 });
            }
          }
        }
      }
    }
  }

  // Global bounding box
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const c of cells) {
    for (const [x, y] of c.verts) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  return { cells, interfaces, bbox: [minX, maxX, minY, maxY] };
}

function pointInCell(cell, x, y, tol = 1e-8) {
  return cell.edges.every((e) => e.normal[0] * x + e.normal[1] * y - e.c0 <= tol);
}

function findCell(complex, x, y, tol = 1e-8) {
  for (let c = 0; c < complex.cells.length; c++) {
    if (pointInCell(complex.cells[c], x, y, tol)) return c;
  }
  return -1;
}

// Local shifted-Legendre basis evaluator at (x, y) on cell c
function evalCellBasis(cell, pairs, deg, x, y, dxOrder = 0, dyOrder = 0) {
  const u = (x - cell.mid[0]) / cell.half[0];
  const v = (y - cell.mid[1]) / cell.half[1];
  const lu = legendreAll(u, deg, dxOrder);
  const lv = legendreAll(v, deg, dyOrder);
  const scale = (cell.half[0] ** (-dxOrder)) * (cell.half[1] ** (-dyOrder));
  const out = new Float64Array(pairs.length);
  for (let i = 0; i < pairs.length; i++) {
    const [a, b] = pairs[i];
    out[i] = lu[dxOrder][a] * lv[dyOrder][b] * scale;
  }
  return out;
}

function buildSpace2D(complex, deg, { tangential = true, divFree = false, smoothness = 0 }) {
  const pairs = monomialPairs2D(deg);
  const nMon = pairs.length;
  const nCells = complex.cells.length;
  const totalCols = nCells * 2 * nMon;
  const rows = [];

  const pushRow = (arr) => {
    let norm = 0;
    for (let i = 0; i < totalCols; i++) norm += arr[i] * arr[i];
    if (norm > 1e-24) rows.push(arr);
  };

  // 1. Exterior tangency
  if (tangential) {
    for (let c = 0; c < nCells; c++) {
      const cell = complex.cells[c];
      for (const e of cell.edges) {
        if (!e.isExterior) continue;
        for (const [px, py] of chebNodes(e.p0, e.p1, deg + 1, false)) {
          const bv = evalCellBasis(cell, pairs, deg, px, py, 0, 0);
          const row = new Float64Array(totalCols);
          const base = c * 2 * nMon;
          for (let i = 0; i < nMon; i++) {
            row[base + i] = bv[i] * e.normal[0];
            row[base + nMon + i] = bv[i] * e.normal[1];
          }
          pushRow(row);
        }
      }
    }
  }

  // 2. Interface matching C^0 or C^1
  for (const iface of complex.interfaces) {
    const { c1, c2 } = iface;
    const cell1 = complex.cells[c1];
    const cell2 = complex.cells[c2];
    const maxOrd = Math.min(smoothness, deg);
    if (iface.type === 'edge') {
      const tx = iface.p1[0] - iface.p0[0], ty = iface.p1[1] - iface.p0[1];
      const len = Math.hypot(tx, ty);
      const nx = -ty / len, ny = tx / len;
      for (let ord = 0; ord <= maxOrd; ord++) {
        for (const [px, py] of chebNodes(iface.p0, iface.p1, deg - ord + 1, false)) {
          // Normal directional derivative order ord: sum_{a=0}^ord C(ord,a) nx^a ny^(ord-a) d_x^a d_y^(ord-a)
          const left = new Float64Array(nMon);
          const right = new Float64Array(nMon);
          let binom = 1;
          for (let a = 0; a <= ord; a++) {
            if (a > 0) binom = (binom * (ord - a + 1)) / a;
            const w = binom * (nx ** a) * (ny ** (ord - a));
            const b1 = evalCellBasis(cell1, pairs, deg, px, py, a, ord - a);
            const b2 = evalCellBasis(cell2, pairs, deg, px, py, a, ord - a);
            for (let i = 0; i < nMon; i++) {
              left[i] += w * b1[i];
              right[i] += w * b2[i];
            }
          }
          for (let q = 0; q < 2; q++) {
            const row = new Float64Array(totalCols);
            const off1 = c1 * 2 * nMon + q * nMon;
            const off2 = c2 * 2 * nMon + q * nMon;
            for (let i = 0; i < nMon; i++) {
              row[off1 + i] = left[i];
              row[off2 + i] = -right[i];
            }
            pushRow(row);
          }
        }
      }
    } else {
      const [px, py] = iface.p;
      for (let ord = 0; ord <= maxOrd; ord++) {
        for (let a = 0; a <= ord; a++) {
          const b1 = evalCellBasis(cell1, pairs, deg, px, py, a, ord - a);
          const b2 = evalCellBasis(cell2, pairs, deg, px, py, a, ord - a);
          for (let q = 0; q < 2; q++) {
            const row = new Float64Array(totalCols);
            const off1 = c1 * 2 * nMon + q * nMon;
            const off2 = c2 * 2 * nMon + q * nMon;
            for (let i = 0; i < nMon; i++) {
              row[off1 + i] = b1[i];
              row[off2 + i] = -b2[i];
            }
            pushRow(row);
          }
        }
      }
    }
  }

  // 3. Divergence-free per cell (sample (deg+1)^2 interior Chebyshev grid per cell)
  if (divFree && deg >= 1) {
    const mPts = deg;
    for (let c = 0; c < nCells; c++) {
      const cell = complex.cells[c];
      for (let i = 0; i < mPts; i++) {
        const ui = -Math.cos(((2 * i + 1) * Math.PI) / (2 * mPts));
        for (let j = 0; j < mPts; j++) {
          if (i + j > deg - 1) continue;
          const vj = -Math.cos(((2 * j + 1) * Math.PI) / (2 * mPts));
          const px = cell.mid[0] + ui * cell.half[0];
          const py = cell.mid[1] + vj * cell.half[1];
          const bx = evalCellBasis(cell, pairs, deg, px, py, 1, 0);
          const by = evalCellBasis(cell, pairs, deg, px, py, 0, 1);
          const row = new Float64Array(totalCols);
          const base = c * 2 * nMon;
          for (let k = 0; k < nMon; k++) {
            row[base + k] = bx[k];
            row[base + nMon + k] = by[k];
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
  return { deg, pairs, nMon, nCells, totalCols, Z, dim };
}

function assembleVelocityMatrix(complex, space, pts) {
  const m = pts.length;
  const Araw = new Float64Array(2 * m * space.totalCols);
  for (let p = 0; p < m; p++) {
    const [x, y] = pts[p];
    const c = findCell(complex, x, y);
    if (c < 0) continue;
    const bv = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 0, 0);
    const baseCol = c * 2 * space.nMon;
    for (let i = 0; i < space.nMon; i++) {
      Araw[(2 * p) * space.totalCols + baseCol + i] = bv[i];
      Araw[(2 * p + 1) * space.totalCols + baseCol + space.nMon + i] = bv[i];
    }
  }
  return matMul(Araw, space.Z, 2 * m, space.totalCols, space.dim);
}

// Planar curl = dv/dx - du/dy (AGENTS.md convention)
function assembleCurlMatrix(complex, space, pts) {
  const m = pts.length;
  const Araw = new Float64Array(m * space.totalCols);
  for (let p = 0; p < m; p++) {
    const [x, y] = pts[p];
    const c = findCell(complex, x, y);
    if (c < 0) continue;
    const cell = complex.cells[c];
    const bx = evalCellBasis(cell, space.pairs, space.deg, x, y, 1, 0);
    const by = evalCellBasis(cell, space.pairs, space.deg, x, y, 0, 1);
    const baseCol = c * 2 * space.nMon;
    for (let i = 0; i < space.nMon; i++) {
      Araw[p * space.totalCols + baseCol + i] = -by[i]; // -du/dy
      Araw[p * space.totalCols + baseCol + space.nMon + i] = bx[i]; // +dv/dx
    }
  }
  return matMul(Araw, space.Z, m, space.totalCols, space.dim);
}

function evalField(complex, space, coeffs, pts) {
  const full = matVec(space.Z, coeffs, space.totalCols, space.dim);
  const out = new Float64Array(pts.length * 2);
  for (let p = 0; p < pts.length; p++) {
    const [x, y] = pts[p];
    let c = findCell(complex, x, y);
    if (c < 0) {
      // Nearest cell fallback when integrating slightly outside boundary (for unconstrained leaks)
      let bestD = Infinity;
      c = 0;
      for (let ci = 0; ci < complex.cells.length; ci++) {
        const [cx, cy] = complex.cells[ci].centroid;
        const d = Math.hypot(x - cx, y - cy);
        if (d < bestD) { bestD = d; c = ci; }
      }
    }
    const bv = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 0, 0);
    const base = c * 2 * space.nMon;
    let u = 0, v = 0;
    for (let i = 0; i < space.nMon; i++) {
      u += full[base + i] * bv[i];
      v += full[base + space.nMon + i] * bv[i];
    }
    out[2 * p] = u;
    out[2 * p + 1] = v;
  }
  return { full, out };
}

function computeLeakageAndDiv(complex, space, full, samplesPerEdge = 30) {
  let maxLeak = 0;
  for (let c = 0; c < complex.cells.length; c++) {
    const cell = complex.cells[c];
    const base = c * 2 * space.nMon;
    for (const e of cell.edges) {
      if (!e.isExterior) continue;
      for (let s = 0; s < samplesPerEdge; s++) {
        const t = (s + 0.5) / samplesPerEdge;
        const px = e.p0[0] + t * (e.p1[0] - e.p0[0]);
        const py = e.p0[1] + t * (e.p1[1] - e.p0[1]);
        const bv = evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 0);
        let u = 0, v = 0;
        for (let i = 0; i < space.nMon; i++) {
          u += full[base + i] * bv[i];
          v += full[base + space.nMon + i] * bv[i];
        }
        const leak = Math.abs(u * e.normal[0] + v * e.normal[1]);
        if (leak > maxLeak) maxLeak = leak;
      }
    }
  }

  let divSum = 0, divCnt = 0;
  for (let c = 0; c < complex.cells.length; c++) {
    const cell = complex.cells[c];
    const base = c * 2 * space.nMon;
    for (let a = -0.7; a <= 0.71; a += 0.35) {
      for (let b = -0.7; b <= 0.71; b += 0.35) {
        const px = cell.mid[0] + a * cell.half[0];
        const py = cell.mid[1] + b * cell.half[1];
        if (!pointInCell(cell, px, py, 1e-8)) continue;
        const bx = evalCellBasis(cell, space.pairs, space.deg, px, py, 1, 0);
        const by = evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 1);
        let dval = 0;
        for (let i = 0; i < space.nMon; i++) {
          dval += full[base + i] * bx[i] + full[base + space.nMon + i] * by[i];
        }
        divSum += Math.abs(dval);
        divCnt++;
      }
    }
  }

  let mismatch = 0;
  for (const iface of complex.interfaces) {
    if (iface.type !== 'edge') continue;
    const cell1 = complex.cells[iface.c1], cell2 = complex.cells[iface.c2];
    const off1 = iface.c1 * 2 * space.nMon, off2 = iface.c2 * 2 * space.nMon;
    for (let s = 0; s < 20; s++) {
      const t = (s + 0.5) / 20;
      const px = iface.p0[0] + t * (iface.p1[0] - iface.p0[0]);
      const py = iface.p0[1] + t * (iface.p1[1] - iface.p0[1]);
      const b1 = evalCellBasis(cell1, space.pairs, space.deg, px, py, 0, 0);
      const b2 = evalCellBasis(cell2, space.pairs, space.deg, px, py, 0, 0);
      for (let q = 0; q < 2; q++) {
        let v1 = 0, v2 = 0;
        for (let i = 0; i < space.nMon; i++) {
          v1 += full[off1 + q * space.nMon + i] * b1[i];
          v2 += full[off2 + q * space.nMon + i] * b2[i];
        }
        mismatch = Math.max(mismatch, Math.abs(v1 - v2));
      }
    }
  }

  return { maxLeak, meanDiv: divCnt ? divSum / divCnt : 0, mismatch };
}

// Domains definition
const DOMAINS = [
  {
    id: 'pentagon',
    label: 'Pentagon (Stommel Basin)',
    isPiecewise: false,
    cells: [[[0, 0], [1, 0], [1, 0.5], [0.5, 1], [0, 1]]],
  },
  {
    id: 'square',
    label: 'Unit Square [0,1]²',
    isPiecewise: false,
    cells: [[[0, 0], [1, 0], [1, 1], [0, 1]]],
  },
  {
    id: 'hexagon',
    label: 'Regular Hexagon',
    isPiecewise: false,
    cells: [Array.from({ length: 6 }, (_, i) => [Math.cos((i * Math.PI) / 3), Math.sin((i * Math.PI) / 3)])],
  },
  {
    id: 'l_shape',
    label: 'L-Shape Complex (3 cells)',
    isPiecewise: true,
    cells: [
      [[0, 0], [1, 0], [1, 1], [0, 1]],
      [[1, 0], [2, 0], [2, 1], [1, 1]],
      [[0, 1], [1, 1], [1, 2], [0, 2]],
    ],
  },
  {
    id: 'annulus',
    label: 'Square Annulus (4 cells, non-simply-connected)',
    isPiecewise: true,
    cells: [
      [[-2, -2], [2, -2], [1, -1], [-1, -1]],
      [[2, -2], [2, 2], [1, 1], [1, -1]],
      [[2, 2], [-2, 2], [-1, 1], [1, 1]],
      [[-2, 2], [-2, -2], [-1, -1], [-1, 1]],
    ],
  },
];

// Smooth exact divergence-free tangential reference stream functions psi(x, y)
function makeReferenceFlow(domainId, flowId, complex) {
  const outerForms = complex.cells.flatMap((c) =>
    c.edges.filter((e) => e.isExterior).map((e) => [e.normal[0], e.normal[1], -e.c0]),
  );

  function stream(x, y) {
    if (domainId === 'annulus') {
      // Smooth distance to outer boundary [-2,2]^2 and inner hole [-1,1]^2
      const dOut = Math.min(2 - x, 2 + x, 2 - y, 2 + y);
      const dIn = Math.max(Math.abs(x) - 1, Math.abs(y) - 1);
      const a = Math.max(dOut, 0);
      const b = Math.max(dIn, 0);
      const w = a + b > 1e-12 ? a / (a + b) : 0;
      if (flowId === 'gyre') {
        return w + 0.55 * w * (1 - w) * Math.sin(1.2 * x) * Math.cos(1.1 * y);
      }
      return w + 0.45 * w * (1 - w) * (Math.cos(1.5 * x) - Math.sin(1.4 * y));
    }
    if (domainId === 'l_shape') {
      const u = 1 - x, v = 1 - y;
      const corner = u + v + Math.sqrt(u * u + v * v + 1e-18);
      const bubble = x * y * (2 - x) * (2 - y) * corner;
      if (flowId === 'gyre') {
        return 0.4 * bubble * Math.exp(-1.4 * x) * (1 + 0.5 * Math.sin(2 * y));
      }
      return 0.35 * bubble * (Math.cos(1.8 * x) + 0.8 * Math.sin(2.1 * y));
    }
    // Convex polygons: exact product of exterior affine forms h_i(x) <= 0
    let B = 1.0;
    for (const [a, b, c0] of outerForms) {
      B *= -(a * x + b * y + c0);
    }
    const scale = domainId === 'hexagon' ? 1.5 : 22.0;
    if (flowId === 'gyre') {
      return scale * B * Math.exp(-2.6 * x) * (1 + 0.6 * (y - 0.3));
    }
    return scale * B * (1 + 0.8 * Math.sin(2.4 * x + 0.5 * y) - 0.5 * Math.cos(2.1 * y));
  }

  function velocity(x, y) {
    const h = 2e-4;
    const u = (stream(x, y + h) - stream(x, y - h)) / (2 * h);
    const v = -(stream(x + h, y) - stream(x - h, y)) / (2 * h);
    return [u, v];
  }

  function vorticity(x, y) {
    const h = 4e-4;
    const [, vp] = velocity(x + h, y);
    const [, vm] = velocity(x - h, y);
    const [up] = velocity(x, y + h);
    const [um] = velocity(x, y - h);
    return (vp - vm) / (2 * h) - (up - um) / (2 * h);
  }

  return { velocity, vorticity };
}

export function initRecon2dTab() {
  const state = {
    domainId: 'pentagon',
    flowId: 'gyre',
    constraint: 'divergence-free', // 'tangential' | 'divergence-free'
    smoothness: 0,
    obsMode: 'velocity', // 'velocity' | 'vorticity'
    degree: 6,
    nObs: 48,
    noise: 0.03,
    seed: 101,
    customPts: [],
    looScores: null,
    playing: true,
    particlesUnc: [],
    particlesTgt: [],
    result: null,
    active: false,
  };

  const domSel = document.getElementById('r2-domain');
  const flowSel = document.getElementById('r2-flow');
  const constSel = document.getElementById('r2-constraint');
  const smoothRow = document.getElementById('r2-smooth-row');
  const smoothSel = document.getElementById('r2-smoothness');
  const obsSel = document.getElementById('r2-obs-mode');
  const degInput = document.getElementById('r2-degree');
  const nObsInput = document.getElementById('r2-nobs');
  const noiseInput = document.getElementById('r2-noise');
  const uncCanvas = document.getElementById('r2-unc-canvas');
  const tgtCanvas = document.getElementById('r2-tgt-canvas');

  function populateSelects() {
    domSel.innerHTML = DOMAINS.map((d) => `<option value="${d.id}">${d.label}</option>`).join('');
    domSel.value = state.domainId;

    flowSel.innerHTML = [
      ['gyre', 'Stommel Boundary Gyre'],
      ['vortex', 'Divergence-Free Vortex'],
    ].map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
    flowSel.value = state.flowId;

    constSel.innerHTML = [
      ['tangential', 'Tangential V_∂'],
      ['divergence-free', 'Div-Free Tangential DivFree_∂'],
    ].map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
    constSel.value = state.constraint;

    obsSel.innerHTML = [
      ['velocity', 'Velocity (u, v)'],
      ['vorticity', 'Scalar Vorticity ω = dv/dx - du/dy'],
    ].map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
    obsSel.value = state.obsMode;
  }

  function sampleObservations(complex, flow) {
    const rng = makeRng(state.seed);
    const [minX, maxX, minY, maxY] = complex.bbox;
    const margin = 0.04 * Math.max(maxX - minX, maxY - minY);
    const pts = [];
    let guard = 0;
    while (pts.length < state.nObs && guard++ < 8000) {
      const x = minX + margin + rng() * (maxX - minX - 2 * margin);
      const y = minY + margin + rng() * (maxY - minY - 2 * margin);
      if (findCell(complex, x, y, -margin * 0.5) >= 0) {
        pts.push([x, y]);
      }
    }
    for (const cp of state.customPts) pts.push(cp);

    const cleanVel = pts.map(([x, y]) => flow.velocity(x, y));
    const cleanVort = pts.map(([x, y]) => flow.vorticity(x, y));
    let velEnergy = 0, vortEnergy = 0;
    cleanVel.forEach(([u, v]) => { velEnergy += u * u + v * v; });
    cleanVort.forEach((w) => { vortEnergy += w * w; });
    const velSd = state.noise * Math.sqrt(velEnergy / Math.max(1, 2 * pts.length));
    const vortSd = state.noise * Math.sqrt(vortEnergy / Math.max(1, pts.length));

    const noisyVel = cleanVel.map(([u, v]) => [u + velSd * normalRand(rng), v + velSd * normalRand(rng)]);
    const noisyVort = cleanVort.map((w) => w + vortSd * normalRand(rng));
    return { pts, noisyVel, noisyVort };
  }

  function initParticles(complex) {
    const rng = makeRng(991 + state.seed);
    const [minX, maxX, minY, maxY] = complex.bbox;
    const seeds = [];
    let guard = 0;
    while (seeds.length < 36 && guard++ < 4000) {
      const x = minX + rng() * (maxX - minX);
      const y = minY + rng() * (maxY - minY);
      if (findCell(complex, x, y, -0.04 * (maxX - minX)) >= 0) {
        seeds.push([x, y]);
      }
    }
    state.particlesUnc = seeds.map(([x, y]) => ({ x, y, trail: [[x, y]], escaped: false }));
    state.particlesTgt = seeds.map(([x, y]) => ({ x, y, trail: [[x, y]], escaped: false }));
  }

  function solveModel(complex, flow, obs, { tangential, divFree, deg }) {
    const space = buildSpace2D(complex, deg, {
      tangential,
      divFree,
      smoothness: state.smoothness,
    });
    if (space.dim === 0) {
      return { space, coeffs: new Float64Array(0), relErr: 1, maxLeak: 0, meanDiv: 0, mismatch: 0, full: new Float64Array(space.totalCols) };
    }
    let A, b;
    if (state.obsMode === 'velocity') {
      A = assembleVelocityMatrix(complex, space, obs.pts);
      b = new Float64Array(2 * obs.pts.length);
      obs.noisyVel.forEach(([u, v], i) => { b[2 * i] = u; b[2 * i + 1] = v; });
    } else {
      A = assembleCurlMatrix(complex, space, obs.pts);
      b = new Float64Array(obs.pts.length);
      obs.noisyVort.forEach((w, i) => { b[i] = w; });
    }
    const ls = leastSquares(A, b, b.length, space.dim);
    const coeffs = ls.c;

    // Evaluate relative L2 velocity error on dense interior grid
    const [minX, maxX, minY, maxY] = complex.bbox;
    const testPts = [];
    const G = 26;
    for (let i = 0; i < G; i++) {
      const x = minX + ((i + 0.5) / G) * (maxX - minX);
      for (let j = 0; j < G; j++) {
        const y = minY + ((j + 0.5) / G) * (maxY - minY);
        if (findCell(complex, x, y, 1e-8) >= 0) testPts.push([x, y]);
      }
    }
    const { full, out: pred } = evalField(complex, space, coeffs, testPts);
    let errSq = 0, refSq = 0;
    testPts.forEach(([x, y], i) => {
      const [ru, rv] = flow.velocity(x, y);
      const du = pred[2 * i] - ru, dv = pred[2 * i + 1] - rv;
      errSq += du * du + dv * dv;
      refSq += ru * ru + rv * rv;
    });
    const relErr = refSq > 0 ? Math.sqrt(errSq / refSq) : 0;
    const diag = computeLeakageAndDiv(complex, space, full);
    return { space, coeffs, full, relErr, ...diag };
  }

  function recompute(clearLoo = true) {
    const domMeta = DOMAINS.find((d) => d.id === state.domainId) || DOMAINS[0];
    smoothRow.style.display = domMeta.isPiecewise ? 'block' : 'none';
    const maxDeg = domMeta.isPiecewise ? 6 : 8;
    degInput.max = String(maxDeg);
    if (state.degree > maxDeg) {
      state.degree = maxDeg;
      degInput.value = String(maxDeg);
    }
    document.getElementById('r2-deg-val').textContent = String(state.degree);
    document.getElementById('r2-nobs-val').textContent = String(state.nObs);
    document.getElementById('r2-noise-val').textContent = state.noise.toFixed(2);

    const complex = buildComplex2D(domMeta.cells);
    const flow = makeReferenceFlow(domMeta.id, state.flowId, complex);
    const obs = sampleObservations(complex, flow);
    if (clearLoo) state.looScores = null;

    const divFree = state.constraint === 'divergence-free';
    const unc = solveModel(complex, flow, obs, { tangential: false, divFree: false, deg: state.degree });
    const tgt = solveModel(complex, flow, obs, { tangential: true, divFree, deg: state.degree });

    // Precompute heatmap grid for crisp rendering
    const [minX, maxX, minY, maxY] = complex.bbox;
    const gn = 34;
    const gridPts = [];
    const gridMask = [];
    for (let j = 0; j < gn; j++) {
      const y = minY + ((j + 0.5) / gn) * (maxY - minY);
      for (let i = 0; i < gn; i++) {
        const x = minX + ((i + 0.5) / gn) * (maxX - minX);
        const inside = findCell(complex, x, y, 1e-8) >= 0;
        gridMask.push(inside);
        if (inside) gridPts.push([x, y]);
      }
    }
    const evalHeat = (model) => {
      const vals = new Float64Array(gn * gn).fill(NaN);
      if (model.space.dim === 0) return vals;
      const { out } = evalField(complex, model.space, model.coeffs, gridPts);
      let k = 0;
      for (let idx = 0; idx < gn * gn; idx++) {
        if (gridMask[idx]) {
          vals[idx] = Math.hypot(out[2 * k], out[2 * k + 1]);
          k++;
        }
      }
      return vals;
    };
    const heatUnc = evalHeat(unc);
    const heatTgt = evalHeat(tgt);
    let vmax = 0.2;
    for (const arr of [heatUnc, heatTgt]) {
      for (const v of arr) if (Number.isFinite(v) && v > vmax) vmax = v;
    }

    state.result = { domMeta, complex, flow, obs, unc, tgt, gn, heatUnc, heatTgt, vmax };
    initParticles(complex);
    renderMetrics();
    renderLooChart();
    drawBoth();
  }

  function renderMetrics() {
    const { unc, tgt, domMeta } = state.result;
    document.getElementById('r2-unc-dim').textContent = `dim = ${unc.space.dim}`;
    document.getElementById('r2-tgt-dim').textContent = `dim = ${tgt.space.dim}`;

    const uncEsc = state.particlesUnc.filter((p) => p.escaped).length;
    const tgtEsc = state.particlesTgt.filter((p) => p.escaped).length;

    const tbl = document.getElementById('r2-metrics-table');
    const headers = ['Model', 'dim', 'Rel L² Error', 'Max Wall Leak |ξ·n|', 'Mean |div ξ|', domMeta.isPiecewise ? 'Interface Jump' : null, 'Escapes'];
    const rows = [
      [
        'Unconstrained',
        unc.space.dim,
        `${(100 * unc.relErr).toFixed(2)}%`,
        unc.maxLeak.toExponential(2),
        unc.meanDiv.toExponential(2),
        domMeta.isPiecewise ? unc.mismatch.toExponential(2) : null,
        `${uncEsc} / ${state.particlesUnc.length}`,
      ],
      [
        state.constraint === 'divergence-free' ? 'Div-Free Tangential' : 'Tangential',
        tgt.space.dim,
        `${(100 * tgt.relErr).toFixed(2)}%`,
        tgt.maxLeak < 1e-11 ? `${tgt.maxLeak.toExponential(1)} (≈0)` : tgt.maxLeak.toExponential(2),
        tgt.meanDiv.toExponential(2),
        domMeta.isPiecewise ? tgt.mismatch.toExponential(2) : null,
        `${tgtEsc} / ${state.particlesTgt.length}`,
      ],
    ];
    tbl.innerHTML =
      `<thead><tr>${headers.filter(Boolean).map((h) => `<th>${h}</th>`).join('')}</tr></thead>` +
      `<tbody>${rows.map((r) => `<tr>${r.filter((x) => x !== null).map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
  }

  function renderLooChart() {
    const wrap = document.getElementById('r2-loocv-chart');
    if (!state.looScores) {
      wrap.innerHTML = '';
      return;
    }
    const entries = state.looScores;
    const valid = entries.filter((e) => Number.isFinite(e.score));
    if (!valid.length) {
      wrap.innerHTML = '<div class="mini-note">No full-rank degrees available</div>';
      return;
    }
    const best = valid.reduce((a, b) => (b.score < a.score ? b : a));
    const maxS = Math.max(...valid.map((e) => Math.log10(e.score + 1e-12)));
    const minS = Math.min(...valid.map((e) => Math.log10(e.score + 1e-12)));
    const span = Math.max(0.5, maxS - minS);

    wrap.innerHTML = `<div class="mini-note"><strong>Block LOO-CV Selected: k = ${best.k}</strong>` +
      entries.map((e) => {
        const pct = Number.isFinite(e.score)
          ? Math.round(((Math.log10(e.score + 1e-12) - minS) / span) * 75 + 20)
          : 0;
        const color = e.k === best.k ? '#0f766e' : '#94a3b8';
        return `<div style="display:flex;align-items:center;gap:6px;margin-top:3px;font-size:0.75rem">
          <span style="width:26px">k=${e.k}</span>
          <div style="flex:1;background:#e2e8f0;height:8px;border-radius:4px;overflow:hidden">
            <div style="width:${pct}%;height:100%;background:${color}"></div>
          </div>
          <span style="width:52px;text-align:right">${Number.isFinite(e.score) ? e.score.toExponential(1) : 'rank<'}</span>
        </div>`;
      }).join('') + `</div>`;
  }

  function stepParticles() {
    if (!state.result || !state.playing) return;
    const { complex, unc, tgt } = state.result;
    const [minX, maxX, minY, maxY] = complex.bbox;
    const scale = Math.max(maxX - minX, maxY - minY);
    const dt = 0.015 * scale;

    const advance = (plist, model) => {
      if (model.space.dim === 0) return;
      for (const p of plist) {
        if (p.escaped) continue;
        const evalOne = (x, y) => {
          const { out } = evalField(complex, model.space, model.coeffs, [[x, y]]);
          return [out[0], out[1]];
        };
        const [k1x, k1y] = evalOne(p.x, p.y);
        const [k2x, k2y] = evalOne(p.x + 0.5 * dt * k1x, p.y + 0.5 * dt * k1y);
        const [k3x, k3y] = evalOne(p.x + 0.5 * dt * k2x, p.y + 0.5 * dt * k2y);
        const [k4x, k4y] = evalOne(p.x + dt * k3x, p.y + dt * k3y);
        p.x += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
        p.y += (dt / 6) * (k1y + 2 * k2y + 2 * k3y + k4y);
        p.trail.push([p.x, p.y]);
        if (p.trail.length > 36) p.trail.shift();
        if (findCell(complex, p.x, p.y, 1e-4 * scale) < 0) {
          p.escaped = true;
        }
      }
    };

    advance(state.particlesUnc, unc);
    advance(state.particlesTgt, tgt);
  }

  function speedColor(val, vmax) {
    const t = Math.max(0, Math.min(1, val / vmax));
    // Soft Viridis-inspired blue-teal-yellow tint
    const r = Math.round(235 - 170 * t + 140 * Math.max(0, t - 0.55));
    const g = Math.round(244 - 75 * t + 45 * Math.sin(Math.PI * t));
    const b = Math.round(252 - 145 * t);
    return `rgba(${r},${g},${b},0.62)`;
  }

  function drawPanel(canvas, model, heat, particles) {
    if (!state.result) return;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const { complex, obs, gn, vmax } = state.result;
    const [minX, maxX, minY, maxY] = complex.bbox;
    const pad = 0.14 * Math.max(maxX - minX, maxY - minY);
    const vx0 = minX - pad, vx1 = maxX + pad, vy0 = minY - pad, vy1 = maxY + pad;
    const sc = Math.min(w / (vx1 - vx0), h / (vy1 - vy0));
    const ox = (w - (vx1 - vx0) * sc) / 2;
    const oy = (h - (vy1 - vy0) * sc) / 2;
    const toPx = (x, y) => [ox + (x - vx0) * sc, h - oy - (y - vy0) * sc];

    // Speed heatmap cells inside domain
    const dx = (maxX - minX) / gn, dy = (maxY - minY) / gn;
    for (let j = 0; j < gn; j++) {
      const y = minY + (j + 0.5) * dy;
      for (let i = 0; i < gn; i++) {
        const val = heat[j * gn + i];
        if (!Number.isFinite(val)) continue;
        const x = minX + (i + 0.5) * dx;
        const [px0, py0] = toPx(x - 0.55 * dx, y + 0.55 * dy);
        const [px1, py1] = toPx(x + 0.55 * dx, y - 0.55 * dy);
        ctx.fillStyle = speedColor(val, vmax);
        ctx.fillRect(px0, py0, Math.ceil(px1 - px0), Math.ceil(py1 - py0));
      }
    }

    // Polygon outlines (solid exterior, dashed interior interfaces)
    for (const cell of complex.cells) {
      for (const e of cell.edges) {
        const [x0, y0] = toPx(e.p0[0], e.p0[1]);
        const [x1, y1] = toPx(e.p1[0], e.p1[1]);
        ctx.strokeStyle = e.isExterior ? '#0f172a' : '#64748b';
        ctx.lineWidth = e.isExterior ? 2.2 : 1.1;
        ctx.setLineDash(e.isExterior ? [] : [5, 4]);
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }
    ctx.setLineDash([]);

    // Quiver arrows on interior grid
    if (model.space.dim > 0) {
      const qn = 11;
      const qPts = [];
      for (let i = 0; i < qn; i++) {
        const x = minX + ((i + 0.5) / qn) * (maxX - minX);
        for (let j = 0; j < qn; j++) {
          const y = minY + ((j + 0.5) / qn) * (maxY - minY);
          if (findCell(complex, x, y, -1e-5) >= 0) qPts.push([x, y]);
        }
      }
      const { out } = evalField(complex, model.space, model.coeffs, qPts);
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)';
      ctx.lineWidth = 1.1;
      const arrowScale = (0.065 * Math.max(maxX - minX, maxY - minY)) / vmax;
      qPts.forEach(([x, y], i) => {
        const u = out[2 * i], v = out[2 * i + 1];
        const mag = Math.hypot(u, v);
        if (mag < 1e-6) return;
        const [x0, y0] = toPx(x, y);
        const [x1, y1] = toPx(x + u * arrowScale, y + v * arrowScale);
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      });
    }

    // Observation points
    ctx.fillStyle = '#f59e0b';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 0.8;
    for (const [oxp, oyp] of obs.pts) {
      const [px, py] = toPx(oxp, oyp);
      ctx.beginPath(); ctx.arc(px, py, 2.7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }

    // RK4 particle trails & heads
    for (const p of particles) {
      ctx.strokeStyle = p.escaped ? '#dc2626' : '#0f766e';
      ctx.lineWidth = p.escaped ? 1.8 : 1.4;
      ctx.beginPath();
      p.trail.forEach(([tx, ty], idx) => {
        const [px, py] = toPx(tx, ty);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      const [hx, hy] = toPx(p.x, p.y);
      ctx.fillStyle = p.escaped ? '#dc2626' : '#0f766e';
      ctx.beginPath(); ctx.arc(hx, hy, p.escaped ? 4.0 : 2.8, 0, Math.PI * 2); ctx.fill();
    }
  }

  function drawBoth() {
    if (!state.result) return;
    drawPanel(uncCanvas, state.result.unc, state.result.heatUnc, state.particlesUnc);
    drawPanel(tgtCanvas, state.result.tgt, state.result.heatTgt, state.particlesTgt);
  }

  // Click on canvas to add custom observation site
  function handleCanvasClick(canvas, e) {
    if (!state.result) return;
    const { complex } = state.result;
    const rect = canvas.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    const [minX, maxX, minY, maxY] = complex.bbox;
    const pad = 0.14 * Math.max(maxX - minX, maxY - minY);
    const vx0 = minX - pad, vx1 = maxX + pad, vy0 = minY - pad, vy1 = maxY + pad;
    const sc = Math.min(w / (vx1 - vx0), h / (vy1 - vy0));
    const ox = (w - (vx1 - vx0) * sc) / 2;
    const oy = (h - (vy1 - vy0) * sc) / 2;
    const wx = vx0 + (e.clientX - rect.left - ox) / sc;
    const wy = vy0 + (h - oy - (e.clientY - rect.top)) / sc;
    if (findCell(complex, wx, wy, 1e-6) >= 0) {
      state.customPts.push([wx, wy]);
      recompute(true);
    }
  }

  uncCanvas.addEventListener('click', (e) => handleCanvasClick(uncCanvas, e));
  tgtCanvas.addEventListener('click', (e) => handleCanvasClick(tgtCanvas, e));

  domSel.addEventListener('change', () => {
    state.domainId = domSel.value;
    state.customPts = [];
    recompute();
  });
  flowSel.addEventListener('change', () => {
    state.flowId = flowSel.value;
    recompute();
  });
  constSel.addEventListener('change', () => {
    state.constraint = constSel.value;
    recompute();
  });
  smoothSel.addEventListener('change', () => {
    state.smoothness = Number(smoothSel.value);
    recompute();
  });
  obsSel.addEventListener('change', () => {
    state.obsMode = obsSel.value;
    recompute();
  });
  degInput.addEventListener('input', () => {
    state.degree = Number(degInput.value);
    recompute(false);
  });
  nObsInput.addEventListener('input', () => {
    state.nObs = Number(nObsInput.value);
    recompute();
  });
  noiseInput.addEventListener('input', () => {
    state.noise = Number(noiseInput.value);
    recompute();
  });
  document.getElementById('r2-resample-btn').addEventListener('click', () => {
    state.seed += 17;
    recompute();
  });
  document.getElementById('r2-clear-custom-btn').addEventListener('click', () => {
    state.customPts = [];
    recompute();
  });
  document.getElementById('r2-play-btn').addEventListener('click', (e) => {
    state.playing = !state.playing;
    e.target.textContent = state.playing ? t('pauseParticlesBtn') : t('resumeParticlesBtn');
  });

  document.getElementById('r2-loocv-btn').addEventListener('click', () => {
    if (!state.result) return;
    const { complex, obs, domMeta } = state.result;
    const divFree = state.constraint === 'divergence-free';
    const maxDeg = domMeta.isPiecewise ? 6 : 7;
    const scores = [];
    const obsDim = state.obsMode === 'velocity' ? 2 : 1;
    const b = new Float64Array(obs.pts.length * obsDim);
    if (obsDim === 2) obs.noisyVel.forEach(([u, v], i) => { b[2 * i] = u; b[2 * i + 1] = v; });
    else obs.noisyVort.forEach((w, i) => { b[i] = w; });

    for (let k = 2; k <= maxDeg; k++) {
      const sp = buildSpace2D(complex, k, { tangential: true, divFree, smoothness: state.smoothness });
      let score = Infinity;
      if (sp.dim > 0 && sp.dim < b.length) {
        const A = obsDim === 2
          ? assembleVelocityMatrix(complex, sp, obs.pts)
          : assembleCurlMatrix(complex, sp, obs.pts);
        score = obsDim === 2
          ? blockLooScore(A, b, obs.pts.length, 2, sp.dim)
          : (() => {
              // 1D LOO via standard ridge/hat matrix
              const ls = leastSquares(A, b, obs.pts.length, sp.dim);
              if (ls.rank < sp.dim) return Infinity;
              const pred = matVec(A, ls.c, obs.pts.length, sp.dim);
              const { U, S } = ls;
              const r = S.length;
              let mse = 0;
              for (let i = 0; i < obs.pts.length; i++) {
                let hii = 0;
                for (let j = 0; j < r; j++) if (S[j] > 1e-12 * S[0]) hii += U[i * r + j] * U[i * r + j];
                if (1 - hii < 1e-9) return Infinity;
                const e = (b[i] - pred[i]) / (1 - hii);
                mse += e * e;
              }
              return mse / obs.pts.length;
            })();
      }
      scores.push({ k, score });
    }
    state.looScores = scores;
    const best = scores.filter((s) => Number.isFinite(s.score)).sort((a, b) => a.score - b.score)[0];
    if (best) {
      state.degree = best.k;
      degInput.value = String(best.k);
    }
    recompute(false);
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
      renderMetrics();
    },
  };
}
