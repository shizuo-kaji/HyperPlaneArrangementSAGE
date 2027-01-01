// Convex and piecewise boundary-tangent vector-field fitting over conforming
// planar complexes built directly from bounded chambers of a line arrangement.
// Planar curl / vorticity convention: omega = dv/dx - du/dy everywhere.

import { leastSquares, matMul, matVec, minNormFit, nullspace, svd } from './linalg.js';
import { ensureCCW, polyCentroid, signedPolyArea } from './planar.js';
import { legendreAll } from './ui.js';

function monomialPairs2D(deg) {
  const out = [];
  for (let total = 0; total <= deg; total++) {
    for (let a = total; a >= 0; a--) out.push([a, total - a]);
  }
  return out;
}

function chebNodes(a, b, count) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const theta = count === 1 ? Math.PI / 2 : (i / (count - 1)) * Math.PI;
    const s = 0.5 * (1 - Math.cos(theta));
    pts.push([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])]);
  }
  return pts;
}

function nearPt(p, q, tol = 1e-6) {
  return Math.hypot(p[0] - q[0], p[1] - q[1]) < tol;
}

// Build a conforming PolyhedralComplex from CCW polygon vertex arrays.
export function buildComplexFromPolys(cellPolys) {
  const cells = cellPolys.map((raw) => {
    const verts = ensureCCW(raw);
    const [cx, cy] = polyCentroid(verts);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of verts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const mid = [0.5 * (minX + maxX), 0.5 * (minY + maxY)];
    const half = [Math.max(0.5 * (maxX - minX), 1e-6), Math.max(0.5 * (maxY - minY), 1e-6)];
    const edges = [];
    for (let i = 0; i < verts.length; i++) {
      const p0 = verts[i];
      const p1 = verts[(i + 1) % verts.length];
      const ex = p1[0] - p0[0];
      const ey = p1[1] - p0[1];
      const len = Math.hypot(ex, ey);
      if (len < 1e-9) continue;
      let nx = ey / len;
      let ny = -ex / len;
      if (nx * (p0[0] - cx) + ny * (p0[1] - cy) < 0) {
        nx = -nx;
        ny = -ny;
      }
      edges.push({ p0, p1, len, normal: [nx, ny], c0: nx * p0[0] + ny * p0[1], isExterior: true });
    }
    return { verts, edges, centroid: [cx, cy], mid, half, area: Math.abs(signedPolyArea(verts)) };
  });

  const interfaces = [];
  let interiorEdgeCount = 0;
  let interiorVertexCount = 0;
  for (let c1 = 0; c1 < cells.length; c1++) {
    for (let c2 = c1 + 1; c2 < cells.length; c2++) {
      let edgeMatched = false;
      for (const e1 of cells[c1].edges) {
        for (const e2 of cells[c2].edges) {
          if ((nearPt(e1.p0, e2.p0) && nearPt(e1.p1, e2.p1)) || (nearPt(e1.p0, e2.p1) && nearPt(e1.p1, e2.p0))) {
            e1.isExterior = false;
            e2.isExterior = false;
            interfaces.push({ c1, c2, type: 'edge', p0: e1.p0, p1: e1.p1 });
            interiorEdgeCount++;
            edgeMatched = true;
          }
        }
      }
      if (!edgeMatched) {
        for (const v1 of cells[c1].verts) {
          for (const v2 of cells[c2].verts) {
            if (nearPt(v1, v2)) {
              interfaces.push({ c1, c2, type: 'vertex', p: v1 });
              interiorVertexCount++;
            }
          }
        }
      }
    }
  }

  let exteriorEdgeCount = 0;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const c of cells) {
    for (const e of c.edges) if (e.isExterior) exteriorEdgeCount++;
    for (const [x, y] of c.verts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (!cells.length) { minX = -1; maxX = 1; minY = -1; maxY = 1; }

  const key = JSON.stringify(cells.map((c) => c.verts));

  return {
    cells,
    interfaces,
    bbox: [minX, maxX, minY, maxY],
    exteriorEdgeCount,
    interiorEdgeCount,
    interiorVertexCount,
    key,
  };
}

export function pointInCell(cell, x, y, tol = 1e-6) {
  return cell.edges.every((e) => e.normal[0] * x + e.normal[1] * y - e.c0 <= tol);
}

export function findCellsContaining(complex, x, y, tol = 1e-6) {
  const out = [];
  for (let c = 0; c < complex.cells.length; c++) {
    if (pointInCell(complex.cells[c], x, y, tol)) out.push(c);
  }
  return out;
}

export function clampPointToComplex(complex, x, y) {
  if (!complex || !complex.cells.length) return [x, y];
  if (findCellsContaining(complex, x, y, 1e-7).length > 0) return [x, y];
  let best = [x, y];
  let bestD = Infinity;
  for (const cell of complex.cells) {
    // Project onto nearest exterior edge or vertex
    for (const e of cell.edges) {
      const ex = e.p1[0] - e.p0[0];
      const ey = e.p1[1] - e.p0[1];
      const lenSq = ex * ex + ey * ey || 1;
      const t = Math.max(0, Math.min(1, ((x - e.p0[0]) * ex + (y - e.p0[1]) * ey) / lenSq));
      const qx = e.p0[0] + t * ex;
      const qy = e.p0[1] + t * ey;
      const d = Math.hypot(x - qx, y - qy);
      if (d < bestD) {
        bestD = d;
        // Nudge slightly inward along cell centroid direction so point lies cleanly inside
        const dx = cell.centroid[0] - qx;
        const dy = cell.centroid[1] - qy;
        const dl = Math.hypot(dx, dy) || 1;
        best = [qx + (dx / dl) * 1e-3, qy + (dy / dl) * 1e-3];
      }
    }
  }
  return best;
}

// Bounding-box shifted-Legendre tensor-product basis and partial derivatives.
// Orthonormal on each cell's axis-aligned bounding box [mid-half, mid+half].
export function evalCellBasis(cell, pairs, deg, x, y, dxOrder = 0, dyOrder = 0) {
  const u = (x - cell.mid[0]) / cell.half[0];
  const v = (y - cell.mid[1]) / cell.half[1];
  const lu = legendreAll(u, deg, dxOrder);
  const lv = legendreAll(v, deg, dyOrder);
  const dScale = (cell.half[0] ** (-dxOrder)) * (cell.half[1] ** (-dyOrder));
  const out = new Float64Array(pairs.length);
  const inv2hx = 0.5 / cell.half[0];
  const inv2hy = 0.5 / cell.half[1];
  for (let i = 0; i < pairs.length; i++) {
    const [a, b] = pairs[i];
    const l2 = Math.sqrt((2 * a + 1) * inv2hx) * Math.sqrt((2 * b + 1) * inv2hy);
    out[i] = lu[dxOrder][a] * lv[dyOrder][b] * dScale * l2;
  }
  return out;
}

// LRU cache for assembled constrained polynomial spaces.
const SPACE_CACHE = new Map();
const MAX_CACHE = 24;

export function clearFieldSpaceCache() {
  SPACE_CACHE.clear();
}

export function buildFieldSpace2D(complex, deg, { tangential = true, divFree = true, smoothness = 1 } = {}) {
  const cacheKey = `${complex.key}|k=${deg}|t=${+tangential}|d=${+divFree}|s=${smoothness}`;
  if (SPACE_CACHE.has(cacheKey)) {
    const hit = SPACE_CACHE.get(cacheKey);
    SPACE_CACHE.delete(cacheKey);
    SPACE_CACHE.set(cacheKey, hit);
    return hit;
  }

  const pairs = monomialPairs2D(deg);
  const nMon = pairs.length;
  const nCells = complex.cells.length;
  const totalCols = nCells * 2 * nMon;
  const rows = [];

  const pushRow = (arr) => {
    let s = 0;
    for (let i = 0; i < totalCols; i++) s += arr[i] * arr[i];
    if (s > 1e-24) rows.push(arr);
  };

  if (nCells === 0) {
    return { deg, pairs, nMon, nCells: 0, totalCols: 0, Z: new Float64Array(0), dim: 0, tangential, divFree, smoothness };
  }

  // 1. Exterior wall tangency xi . n = 0
  if (tangential) {
    for (let c = 0; c < nCells; c++) {
      const cell = complex.cells[c];
      const base = c * 2 * nMon;
      for (const e of cell.edges) {
        if (!e.isExterior) continue;
        for (const [px, py] of chebNodes(e.p0, e.p1, deg + 1)) {
          const bv = evalCellBasis(cell, pairs, deg, px, py, 0, 0);
          const row = new Float64Array(totalCols);
          for (let i = 0; i < nMon; i++) {
            row[base + i] = bv[i] * e.normal[0];
            row[base + nMon + i] = bv[i] * e.normal[1];
          }
          pushRow(row);
        }
      }
    }
  }

  // 2. Interface C^r gluing (smoothness = -1 leaves cells uncoupled)
  if (smoothness >= 0) {
    const maxOrd = Math.min(smoothness, deg);
    for (const iface of complex.interfaces) {
      const { c1, c2 } = iface;
      const cell1 = complex.cells[c1];
      const cell2 = complex.cells[c2];
      if (iface.type === 'edge') {
        const tx = iface.p1[0] - iface.p0[0];
        const ty = iface.p1[1] - iface.p0[1];
        const len = Math.hypot(tx, ty) || 1;
        const nx = -ty / len;
        const ny = tx / len;
        for (let ord = 0; ord <= maxOrd; ord++) {
          for (const [px, py] of chebNodes(iface.p0, iface.p1, deg - ord + 1)) {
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
  }

  // 3. Cellwise divergence-free constraint du/dx + dv/dy = 0
  if (divFree && deg >= 1) {
    const mPts = deg;
    for (let c = 0; c < nCells; c++) {
      const cell = complex.cells[c];
      const base = c * 2 * nMon;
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
  const space = { deg, pairs, nMon, nCells, totalCols, Z, dim, tangential, divFree, smoothness };

  SPACE_CACHE.set(cacheKey, space);
  if (SPACE_CACHE.size > MAX_CACHE) {
    const oldest = SPACE_CACHE.keys().next().value;
    SPACE_CACHE.delete(oldest);
  }
  return space;
}

// Assemble observation rows for velocity pins (2 rows each) and vortex pins (1 row each).
// Pins lying on a shared seam or vertex average the row across owning cells.
function assemblePinSystem(complex, space, velPins, vortexPins) {
  const activeVel = [];
  const activeVort = [];
  const rawRows = [];
  const rhs = [];
  const blocks = [];

  for (const pin of velPins) {
    const owners = findCellsContaining(complex, pin.x, pin.y, 1e-5);
    if (!owners.length) continue;
    activeVel.push(pin);
    const w = 1 / owners.length;
    const rU = new Float64Array(space.totalCols);
    const rV = new Float64Array(space.totalCols);
    for (const c of owners) {
      const bv = evalCellBasis(complex.cells[c], space.pairs, space.deg, pin.x, pin.y, 0, 0);
      const base = c * 2 * space.nMon;
      for (let i = 0; i < space.nMon; i++) {
        rU[base + i] += w * bv[i];
        rV[base + space.nMon + i] += w * bv[i];
      }
    }
    blocks.push({ start: rawRows.length, size: 2 });
    rawRows.push(rU, rV);
    rhs.push(pin.u, pin.v);
  }

  for (const pin of vortexPins) {
    const owners = findCellsContaining(complex, pin.x, pin.y, 1e-5);
    if (!owners.length) continue;
    activeVort.push(pin);
    const w = 1 / owners.length;
    const rW = new Float64Array(space.totalCols);
    for (const c of owners) {
      const bx = evalCellBasis(complex.cells[c], space.pairs, space.deg, pin.x, pin.y, 1, 0);
      const by = evalCellBasis(complex.cells[c], space.pairs, space.deg, pin.x, pin.y, 0, 1);
      const base = c * 2 * space.nMon;
      for (let i = 0; i < space.nMon; i++) {
        rW[base + i] += -w * by[i];            // -du/dy
        rW[base + space.nMon + i] += w * bx[i]; // +dv/dx
      }
    }
    blocks.push({ start: rawRows.length, size: 1 });
    rawRows.push(rW);
    rhs.push(pin.omega);
  }

  const m = rawRows.length;
  const Araw = new Float64Array(m * space.totalCols);
  let rawNormSq = 0;
  rawRows.forEach((r, idx) => {
    Araw.set(r, idx * space.totalCols);
    for (let j = 0; j < r.length; j++) rawNormSq += r[j] * r[j];
  });
  const sRef = Math.sqrt(rawNormSq);
  const A = m > 0 && space.dim > 0 ? matMul(Araw, space.Z, m, space.totalCols, space.dim) : new Float64Array(0);
  const b = Float64Array.from(rhs);
  return { A, b, m, sRef, blocks, activeVel, activeVort };
}

export function solveFieldFit2D(
  complex,
  space,
  {
    velPins = [],
    vortexPins = [],
    kernelMode = 0,
    kernelAmp = 0,
    freeWeights = null,
    isolateNullMode = false,
    computeNullModes = true,
  } = {},
) {
  const { A, b, m, sRef, activeVel, activeVort } = assemblePinSystem(complex, space, velPins, vortexPins);
  const fit = minNormFit(A, b, m, space.dim, 1e-10, sRef);

  // Build Dirichlet-smoothness-ordered, RMS-speed-normalized, sign-stabilized (+ = CCW swirl) nullspace modes
  let nModes = 0;
  const modeVecs = [];
  if (fit.nullity > 0 && computeNullModes && space.dim > 0) {
    const samples = [];
    for (let c = 0; c < complex.cells.length; c++) {
      const cell = complex.cells[c];
      let added = 0;
      for (const a of [-0.6, 0, 0.6]) {
        for (const bvCoord of [-0.6, 0, 0.6]) {
          const px = cell.mid[0] + a * cell.half[0];
          const py = cell.mid[1] + bvCoord * cell.half[1];
          if (!pointInCell(cell, px, py, 1e-7)) continue;
          samples.push({
            c,
            bv: evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 0),
            bx: evalCellBasis(cell, space.pairs, space.deg, px, py, 1, 0),
            by: evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 1),
          });
          added++;
        }
      }
      if (!added) {
        const [px, py] = cell.centroid;
        samples.push({
          c,
          bv: evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 0),
          bx: evalCellBasis(cell, space.pairs, space.deg, px, py, 1, 0),
          by: evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 1),
        });
      }
    }

    const full0 = matVec(space.Z, fit.c0, space.totalCols, space.dim);
    let rms0Sq = 0;
    for (const s of samples) {
      const base = s.c * 2 * space.nMon;
      let u = 0, v = 0;
      for (let i = 0; i < space.nMon; i++) {
        u += full0[base + i] * s.bv[i];
        v += full0[base + space.nMon + i] * s.bv[i];
      }
      rms0Sq += u * u + v * v;
    }
    const vRef = Math.max(0.45, samples.length ? Math.sqrt(rms0Sq / samples.length) : 0.45);

    const q = Math.min(fit.nullity, 32);
    const Ksub = new Float64Array(space.dim * q);
    for (let i = 0; i < space.dim; i++) {
      for (let r = 0; r < q; r++) {
        Ksub[i * q + r] = fit.kernelBasis[i * fit.nullity + r];
      }
    }

    if (q === 1) {
      const vec = new Float64Array(space.dim);
      for (let i = 0; i < space.dim; i++) vec[i] = Ksub[i];
      modeVecs.push(vec);
      nModes = 1;
    } else {
      const Fsub = matMul(space.Z, Ksub, space.totalCols, space.dim, q);
      const mRows = 4 * samples.length;
      const Mgrad = new Float64Array(mRows * q);
      for (let si = 0; si < samples.length; si++) {
        const s = samples[si];
        const base = s.c * 2 * space.nMon;
        const rOff = 4 * si * q;
        for (let r = 0; r < q; r++) {
          let ux = 0, uy = 0, vx = 0, vy = 0;
          for (let i = 0; i < space.nMon; i++) {
            const cu = Fsub[(base + i) * q + r];
            const cv = Fsub[(base + space.nMon + i) * q + r];
            ux += cu * s.bx[i];
            uy += cu * s.by[i];
            vx += cv * s.bx[i];
            vy += cv * s.by[i];
          }
          Mgrad[rOff + r] = ux;
          Mgrad[rOff + q + r] = uy;
          Mgrad[rOff + 2 * q + r] = vx;
          Mgrad[rOff + 3 * q + r] = vy;
        }
      }
      const { V } = svd(Mgrad, mRows, q);
      nModes = Math.min(q, 3);
      for (let j = 0; j < nModes; j++) {
        const col = q - 1 - j; // ascending gradient energy = smoothest global swirl first
        const vec = new Float64Array(space.dim);
        for (let i = 0; i < space.dim; i++) {
          let acc = 0;
          for (let r = 0; r < q; r++) acc += Ksub[i * q + r] * V[r * q + col];
          vec[i] = acc;
        }
        modeVecs.push(vec);
      }
    }

    for (let j = 0; j < nModes; j++) {
      const fj = matVec(space.Z, modeVecs[j], space.totalCols, space.dim);
      let rmsJSq = 0;
      let swirlJ = 0;
      let maxSpd = -1;
      let firstVel = 1;
      for (const s of samples) {
        const base = s.c * 2 * space.nMon;
        let u = 0, v = 0, dudy = 0, dvdx = 0;
        for (let i = 0; i < space.nMon; i++) {
          const cu = fj[base + i];
          const cv = fj[base + space.nMon + i];
          u += cu * s.bv[i];
          v += cv * s.bv[i];
          dudy += cu * s.by[i];
          dvdx += cv * s.bx[i];
        }
        const spd2 = u * u + v * v;
        rmsJSq += spd2;
        swirlJ += dvdx - dudy;
        if (spd2 > maxSpd) {
          maxSpd = spd2;
          firstVel = Math.abs(u) >= Math.abs(v) ? u : v;
        }
      }
      const rmsJ = samples.length ? Math.sqrt(rmsJSq / samples.length) : 1;
      const sgn = Math.abs(swirlJ) > 1e-7 ? (swirlJ >= 0 ? 1 : -1) : (firstVel >= 0 ? 1 : -1);
      const scale = sgn * (vRef / Math.max(rmsJ, 1e-6));
      const vec = modeVecs[j];
      for (let i = 0; i < space.dim; i++) vec[i] *= scale;
    }
  }

  const clampedMode = fit.nullity > 0 ? Math.max(0, Math.min(fit.nullity - 1, kernelMode)) : 0;
  const wArr = new Array(nModes).fill(0);
  if (nModes > 0) {
    if (Array.isArray(freeWeights)) {
      for (let j = 0; j < nModes; j++) wArr[j] = Number(freeWeights[j] || 0);
    } else if (kernelAmp !== 0) {
      wArr[Math.min(nModes - 1, clampedMode)] = kernelAmp;
    }
  }

  const isolatedNull = Boolean(isolateNullMode && fit.nullity > 0 && nModes > 0);
  const coeffs = isolatedNull ? new Float64Array(space.dim) : new Float64Array(fit.c0);
  if (nModes > 0) {
    if (isolatedNull && wArr.every((w) => Math.abs(w) < 1e-9)) {
      wArr[0] = 1.0;
    }
    for (let j = 0; j < nModes; j++) {
      const wj = wArr[j];
      if (wj === 0) continue;
      const vec = modeVecs[j];
      for (let i = 0; i < space.dim; i++) coeffs[i] += wj * vec[i];
    }
  }

  const full = space.dim > 0 ? matVec(space.Z, coeffs, space.totalCols, space.dim) : new Float64Array(space.totalCols);

  const [x0, x1, y0, y1] = complex.bbox;
  const maxSpan = Math.max(x1 - x0, y1 - y0, 1);

  const evalCellRaw = (c, x, y) => {
    const bv = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 0, 0);
    const base = c * 2 * space.nMon;
    let u = 0, v = 0;
    for (let i = 0; i < space.nMon; i++) {
      u += full[base + i] * bv[i];
      v += full[base + space.nMon + i] * bv[i];
    }
    return [u, v];
  };

  const evalVelocity = (x, y) => {
    const owners = findCellsContaining(complex, x, y, 1e-5);
    if (!owners.length) return null;
    let u = 0, v = 0;
    for (const c of owners) {
      const [cu, cv] = evalCellRaw(c, x, y);
      u += cu; v += cv;
    }
    return [u / owners.length, v / owners.length];
  };

  const evalVelocityExtended = (x, y, hintCell = -1) => {
    const owners = findCellsContaining(complex, x, y, 1e-6);
    if (owners.length) {
      return { vel: evalCellRaw(owners[0], x, y), inside: true, cellIdx: owners[0] };
    }
    const pad = 0.45 * maxSpan;
    if (x < x0 - pad || x > x1 + pad || y < y0 - pad || y > y1 + pad) return null;
    const c = (hintCell >= 0 && hintCell < complex.cells.length)
      ? hintCell
      : findNearestCellIndex(complex, x, y);
    if (c < 0) return null;
    return { vel: evalCellRaw(c, x, y), inside: false, cellIdx: c };
  };

  const evalVorticity = (x, y) => {
    const owners = findCellsContaining(complex, x, y, 1e-5);
    if (!owners.length) return null;
    let sum = 0;
    for (const c of owners) {
      const bx = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 1, 0);
      const by = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 0, 1);
      const base = c * 2 * space.nMon;
      let dvdx = 0, dudy = 0;
      for (let i = 0; i < space.nMon; i++) {
        dudy += full[base + i] * by[i];
        dvdx += full[base + space.nMon + i] * bx[i];
      }
      sum += dvdx - dudy;
    }
    return sum / owners.length;
  };

  const evalDivergence = (x, y) => {
    const owners = findCellsContaining(complex, x, y, 1e-6);
    if (!owners.length) return null;
    const c = owners[0];
    const bx = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 1, 0);
    const by = evalCellBasis(complex.cells[c], space.pairs, space.deg, x, y, 0, 1);
    const base = c * 2 * space.nMon;
    let div = 0;
    for (let i = 0; i < space.nMon; i++) {
      div += full[base + i] * bx[i] + full[base + space.nMon + i] * by[i];
    }
    return div;
  };

  // Diagnostics: exterior wall leakage (overall + per edge) + whisker samples
  let maxLeak = 0;
  const leakSamples = [];
  const cellEdgeLeaks = complex.cells.map((cell) => new Array(cell.edges.length).fill(0));
  for (let c = 0; c < complex.cells.length; c++) {
    const cell = complex.cells[c];
    const base = c * 2 * space.nMon;
    for (let eIdx = 0; eIdx < cell.edges.length; eIdx++) {
      const e = cell.edges[eIdx];
      if (!e.isExterior) continue;
      let edgeMax = 0;
      const samples = 16;
      for (let s = 0; s < samples; s++) {
        const t = (s + 0.5) / samples;
        const px = e.p0[0] + t * (e.p1[0] - e.p0[0]);
        const py = e.p0[1] + t * (e.p1[1] - e.p0[1]);
        const bv = evalCellBasis(cell, space.pairs, space.deg, px, py, 0, 0);
        let u = 0, v = 0;
        for (let i = 0; i < space.nMon; i++) {
          u += full[base + i] * bv[i];
          v += full[base + space.nMon + i] * bv[i];
        }
        const val = u * e.normal[0] + v * e.normal[1];
        const absVal = Math.abs(val);
        if (absVal > edgeMax) edgeMax = absVal;
        if (absVal > maxLeak) maxLeak = absVal;
        if (s % 2 === 0) leakSamples.push({ x: px, y: py, nx: e.normal[0], ny: e.normal[1], val });
      }
      cellEdgeLeaks[c][eIdx] = edgeMax;
    }
  }

  // Mean |div xi| on interior sample points
  let divSum = 0;
  let divCnt = 0;
  for (let c = 0; c < complex.cells.length; c++) {
    const cell = complex.cells[c];
    const base = c * 2 * space.nMon;
    for (let a = -0.6; a <= 0.61; a += 0.4) {
      for (let b = -0.6; b <= 0.61; b += 0.4) {
        const px = cell.mid[0] + a * cell.half[0];
        const py = cell.mid[1] + b * cell.half[1];
        if (!pointInCell(cell, px, py, 1e-7)) continue;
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

  // Seam jump staircase [C^0, C^1, C^2] across all shared interior edges (overall + per seam)
  const seamJumps = [0, 0, 0];
  const interfaceJumps = [];
  for (const iface of complex.interfaces) {
    if (iface.type !== 'edge') continue;
    const cell1 = complex.cells[iface.c1];
    const cell2 = complex.cells[iface.c2];
    const off1 = iface.c1 * 2 * space.nMon;
    const off2 = iface.c2 * 2 * space.nMon;
    const localJumps = [0, 0, 0];
    for (let s = 1; s < 12; s++) {
      const t = s / 12;
      const px = iface.p0[0] + t * (iface.p1[0] - iface.p0[0]);
      const py = iface.p0[1] + t * (iface.p1[1] - iface.p0[1]);
      for (let ord = 0; ord <= 2; ord++) {
        for (let a = 0; a <= ord; a++) {
          const b1 = evalCellBasis(cell1, space.pairs, space.deg, px, py, a, ord - a);
          const b2 = evalCellBasis(cell2, space.pairs, space.deg, px, py, a, ord - a);
          for (let q = 0; q < 2; q++) {
            let v1 = 0, v2 = 0;
            for (let i = 0; i < space.nMon; i++) {
              v1 += full[off1 + q * space.nMon + i] * b1[i];
              v2 += full[off2 + q * space.nMon + i] * b2[i];
            }
            const d = Math.abs(v1 - v2);
            if (d > localJumps[ord]) localJumps[ord] = d;
            if (d > seamJumps[ord]) seamJumps[ord] = d;
          }
        }
      }
    }
    interfaceJumps.push({ c1: iface.c1, c2: iface.c2, p0: iface.p0, p1: iface.p1, jumps: localJumps });
  }

  return {
    dim: space.dim,
    numEqs: m,
    rank: fit.rank,
    nullity: fit.nullity,
    truncatedNullspace: Boolean(fit.nullity > 32),
    kernelMode: clampedMode,
    kernelAmp: fit.nullity > 0 ? kernelAmp : 0,
    freeModeCount: nModes,
    isolatedNull,
    rmse: fit.rmse,
    residualNorm: fit.residualNorm,
    maxLeak,
    leakSamples,
    cellEdgeLeaks,
    meanDiv: divCnt ? divSum / divCnt : 0,
    seamJumps,
    interfaceJumps,
    activeVelCount: activeVel.length,
    activeVortCount: activeVort.length,
    evalVelocity,
    evalVelocityExtended,
    evalVorticity,
    evalDivergence,
    full,
  };
}

export function findNearestCellIndex(complex, x, y) {
  let bestIdx = -1;
  let bestViol = Infinity;
  for (let c = 0; c < complex.cells.length; c++) {
    let viol = -Infinity;
    for (const e of complex.cells[c].edges) {
      const d = e.normal[0] * x + e.normal[1] * y - e.c0;
      if (d > viol) viol = d;
    }
    if (viol < bestViol) {
      bestViol = viol;
      bestIdx = c;
    }
  }
  return bestIdx;
}

// Intersect segment (x0,y0)->(x1,y1) with exterior walls of complex to find the exact breach point.
export function segmentWallExit2D(complex, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  let bestT = Infinity;
  let bestPt = null;
  let bestNormal = null;

  for (const cell of complex.cells) {
    for (const e of cell.edges) {
      if (!e.isExterior) continue;
      const ex = e.p1[0] - e.p0[0];
      const ey = e.p1[1] - e.p0[1];
      const denom = dx * ey - dy * ex;
      if (Math.abs(denom) < 1e-12) continue;
      const qx = e.p0[0] - x0;
      const qy = e.p0[1] - y0;
      const t = (qx * ey - qy * ex) / denom;
      const u = (qx * dy - qy * dx) / denom;
      if (t >= -1e-6 && t <= 1 + 1e-6 && u >= -1e-5 && u <= 1 + 1e-5) {
        const tc = Math.max(0, Math.min(1, t));
        if (tc < bestT) {
          bestT = tc;
          bestPt = [x0 + tc * dx, y0 + tc * dy];
          bestNormal = e.normal.slice();
        }
      }
    }
  }
  if (!bestPt) return { point: [x1, y1], normal: [0, 0], t: 1 };
  return { point: bestPt, normal: bestNormal, t: bestT };
}

function minExteriorDist2D(complex, x, y) {
  let best = Infinity;
  for (const cell of complex.cells) {
    for (const e of cell.edges) {
      if (!e.isExterior) continue;
      const ex = e.p1[0] - e.p0[0];
      const ey = e.p1[1] - e.p0[1];
      const lenSq = ex * ex + ey * ey || 1;
      const t = Math.max(0, Math.min(1, ((x - e.p0[0]) * ex + (y - e.p0[1]) * ey) / lenSq));
      const d = Math.hypot(x - (e.p0[0] + t * ex), y - (e.p0[1] + t * ey));
      if (d < best) best = d;
    }
  }
  return best;
}

export function defaultParcelSeed2D(complex, vortexPins = [], velPins = []) {
  if (!complex || !complex.cells.length) return { center: [0, 0], radius: 0.2 };
  const [x0, x1, y0, y1] = complex.bbox;
  const maxSpan = Math.max(x1 - x0, y1 - y0, 0.5);

  let cx = complex.cells[0].centroid[0];
  let cy = complex.cells[0].centroid[1];
  let refCell = complex.cells[0];

  // Prefer the centroid of the largest cell (cleanly inside one cell, away from seam folds)
  let bestArea = -1;
  for (const cell of complex.cells) {
    if (cell.area > bestArea) {
      bestArea = cell.area;
      cx = cell.centroid[0];
      cy = cell.centroid[1];
      refCell = cell;
    }
  }

  const allPins = [...(velPins || []), ...(vortexPins || [])];
  const minHalf = Math.min(refCell.half[0], refCell.half[1]);
  const minPinDist = (px, py) => {
    if (!allPins.length) return Infinity;
    let best = Infinity;
    for (const p of allPins) {
      const d = Math.hypot(px - p.x, py - p.y);
      if (d < best) best = d;
    }
    return best;
  };

  // Shift off-center if a velocity/vortex pin sits near the chosen seed
  if (minPinDist(cx, cy) < 0.26 * minHalf) {
    const [hx, hy] = refCell.half;
    const offsets = [
      [-0.26 * hx, 0.26 * hy],
      [0.26 * hx, 0.26 * hy],
      [-0.26 * hx, -0.26 * hy],
      [0.26 * hx, -0.26 * hy],
      [-0.28 * hx, 0],
      [0.28 * hx, 0],
      [0, 0.28 * hy],
      [0, -0.28 * hy],
    ];
    let bestScore = minPinDist(cx, cy);
    for (const [ox, oy] of offsets) {
      const tx = refCell.centroid[0] + ox;
      const ty = refCell.centroid[1] + oy;
      if (findCellsContaining(complex, tx, ty, 1e-5).length === 0) continue;
      if (minExteriorDist2D(complex, tx, ty) < 0.12 * maxSpan) continue;
      const score = minPinDist(tx, ty);
      if (score > bestScore + 1e-6) {
        bestScore = score;
        cx = tx;
        cy = ty;
      }
    }
  }

  const distWall = minExteriorDist2D(complex, cx, cy);
  const maxSafeRadius = Math.max(0, 0.85 * distWall);
  const radius = Math.min(maxSafeRadius, Math.max(0.055 * maxSpan, Math.min(0.17 * maxSpan, 0.45 * distWall, 0.32 * minHalf)));
  return { center: [cx, cy], radius };
}

export function createAreaParcel2D(cx, cy, radius, numVerts = 96, complex = null) {
  const verts = [];
  const cellHints = [];
  const outsideFlags = [];
  for (let i = 0; i < numVerts; i++) {
    const th = (i / numVerts) * Math.PI * 2;
    const x = cx + radius * Math.cos(th);
    const y = cy + radius * Math.sin(th);
    verts.push([x, y]);
    const owners = complex ? findCellsContaining(complex, x, y, 1e-6) : [];
    cellHints.push(owners.length ? owners[0] : (complex ? findNearestCellIndex(complex, x, y) : -1));
    outsideFlags.push(complex ? owners.length === 0 : false);
  }
  const initialArea = Math.abs(signedPolyArea(verts));
  return {
    center: [cx, cy],
    radius,
    verts,
    cellHints,
    outsideFlags,
    initialArea,
    area: initialArea,
    areaRatio: 1,
    breached: outsideFlags.some(Boolean),
    breachedCount: outsideFlags.filter(Boolean).length,
  };
}

export function advectAreaParcel2D(parcel, fit, complex, dt) {
  if (!fit || !fit.evalVelocityExtended) return parcel;
  let breachedCount = 0;

  for (let i = 0; i < parcel.verts.length; i++) {
    const [x, y] = parcel.verts[i];
    const hint = parcel.cellHints[i];
    const r1 = fit.evalVelocityExtended(x, y, hint);
    if (!r1) {
      const inside = complex ? findCellsContaining(complex, x, y, 2e-4).length > 0 : true;
      parcel.outsideFlags[i] = !inside;
      if (!inside) breachedCount++;
      continue;
    }
    const k1 = r1.vel;
    const r2 = fit.evalVelocityExtended(x + 0.5 * dt * k1[0], y + 0.5 * dt * k1[1], r1.cellIdx);
    const k2 = r2 ? r2.vel : k1;
    const r3 = fit.evalVelocityExtended(x + 0.5 * dt * k2[0], y + 0.5 * dt * k2[1], r2 ? r2.cellIdx : r1.cellIdx);
    const k3 = r3 ? r3.vel : k2;
    const r4 = fit.evalVelocityExtended(x + dt * k3[0], y + dt * k3[1], r3 ? r3.cellIdx : r1.cellIdx);
    const k4 = r4 ? r4.vel : k3;
    const nx = x + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    const ny = y + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    parcel.verts[i] = [nx, ny];
    const inside = complex ? findCellsContaining(complex, nx, ny, 2e-4).length > 0 : true;
    parcel.outsideFlags[i] = !inside;
    if (inside) parcel.cellHints[i] = findCellsContaining(complex, nx, ny, 2e-4)[0];
    else {
      parcel.cellHints[i] = r4 ? r4.cellIdx : r1.cellIdx;
      breachedCount++;
    }
  }

  parcel.breachedCount = breachedCount;
  parcel.breached = breachedCount > 0;
  parcel.area = Math.abs(signedPolyArea(parcel.verts));
  parcel.areaRatio = parcel.initialArea > 1e-12 ? parcel.area / parcel.initialArea : 1;
  return parcel;
}

// Variable-block Leave-One-Pin-Out CV score across degrees minDeg..maxDeg.
// Each velocity pin is a 2-row block; each vortex pin is a 1-row block.
export function autoSelectDegreeLoo(
  complex,
  { velPins = [], vortexPins = [], tangential = true, divFree = true, smoothness = 1, minDeg = 1, maxDeg = 7 } = {},
) {
  const scores = [];
  let bestDegree = null;
  let bestScore = Infinity;

  for (let deg = minDeg; deg <= maxDeg; deg++) {
    const space = buildFieldSpace2D(complex, deg, { tangential, divFree, smoothness });
    const { A, b, m, blocks } = assemblePinSystem(complex, space, velPins, vortexPins);
    if (space.dim === 0 || space.dim >= m || blocks.length < 2) {
      scores.push({ degree: deg, dim: space.dim, score: Infinity });
      continue;
    }
    const ls = leastSquares(A, b, m, space.dim);
    if (ls.rank < space.dim) {
      scores.push({ degree: deg, dim: space.dim, score: Infinity });
      continue;
    }
    const pred = matVec(A, ls.c, m, space.dim);
    const { U, S } = ls;
    const r = S.length;
    const tol = Math.max(m, space.dim) * 1e-11 * (S[0] || 1);
    const active = [];
    for (let k = 0; k < r; k++) if (S[k] > tol) active.push(k);

    let mse = 0;
    let valid = true;
    for (const blk of blocks) {
      if (blk.size === 1) {
        const idx = blk.start;
        let h = 0;
        for (const k of active) h += U[idx * r + k] * U[idx * r + k];
        const denom = 1 - h;
        if (Math.abs(denom) < 1e-10) { valid = false; break; }
        const e = (b[idx] - pred[idx]) / denom;
        mse += e * e;
      } else {
        const i0 = blk.start;
        const i1 = blk.start + 1;
        let h00 = 0, h01 = 0, h11 = 0;
        for (const k of active) {
          const u0 = U[i0 * r + k];
          const u1 = U[i1 * r + k];
          h00 += u0 * u0;
          h01 += u0 * u1;
          h11 += u1 * u1;
        }
        const m00 = 1 - h00, m01 = -h01, m11 = 1 - h11;
        const det = m00 * m11 - m01 * m01;
        if (Math.abs(det) < 1e-10) { valid = false; break; }
        const r0 = b[i0] - pred[i0];
        const r1 = b[i1] - pred[i1];
        const e0 = (m11 * r0 - m01 * r1) / det;
        const e1 = (-m01 * r0 + m00 * r1) / det;
        mse += e0 * e0 + e1 * e1;
      }
    }
    const score = valid ? mse / blocks.length : Infinity;
    scores.push({ degree: deg, dim: space.dim, score });
    if (score < bestScore) {
      bestScore = score;
      bestDegree = deg;
    }
  }
  return { bestDegree, scores };
}
