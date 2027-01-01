// Exact rational 2D line arrangements, chamber decomposition, certified lower bounds,
// homogenization / coning bridge, and live Addition–Deletion–Restriction analysis.

import {
  Frac,
  computeIntersectionLattice3D,
  computeMinimalGenerators3D,
  computeRank2MultiExponents,
  gcdBig,
  normalizeBigNormal,
  normalizeIntNormal,
  parseRational,
  saitoDiagnostic3D,
} from './rational.js';

function absBig(x) {
  return x < 0n ? -x : x;
}

// Canonical affine line a*x + b*y = c with coprime integer (a, b),
// oriented so a > 0 || (a === 0 && b === 1), and exact Frac offset c.
export function makeLine(aIn, bIn, cIn, { id = null, active = true, multiplicity = 1 } = {}) {
  const fa = parseRational(aIn);
  const fb = parseRational(bIn);
  const fc = parseRational(cIn);
  if (!fa || !fb || !fc) return null;
  if (fa.isZero() && fb.isZero()) return null;

  const d1 = fa.den;
  const d2 = fb.den;
  const lcmAB = (d1 / gcdBig(d1, d2)) * d2;
  let ia = fa.num * (lcmAB / d1);
  let ib = fb.num * (lcmAB / d2);
  let c = fc.mul(new Frac(lcmAB, 1n));

  const g = gcdBig(absBig(ia), absBig(ib));
  if (g > 1n) {
    ia /= g;
    ib /= g;
    c = c.div(new Frac(g, 1n));
  }
  if (ia < 0n || (ia === 0n && ib < 0n)) {
    ia = -ia;
    ib = -ib;
    c = c.neg();
  }
  const a = Number(ia);
  const b = Number(ib);
  if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) return null;
  const mVal = Math.max(1, Math.min(9, Math.trunc(multiplicity ?? 1)));
  return { id, a, b, c, active: Boolean(active), multiplicity: mVal, kind: 'eq', defined: true };
}

export function getLineMultiplicity(line) {
  return Math.max(1, Math.min(9, Math.trunc(line?.multiplicity ?? 1)));
}

export function isLineActive(line) {
  return Boolean(line && line.active && line.defined !== false);
}

export function lineKey(line) {
  return `${line.a},${line.b},${line.c.toString()}`;
}

export function directionKey(line) {
  return `${line.a},${line.b}`;
}

export function cloneLine(line) {
  return {
    ...line,
    multiplicity: getLineMultiplicity(line),
    c: new Frac(line.c.num, line.c.den),
  };
}

export function lineThroughPoints(p1, p2, opts = {}) {
  const x1 = parseRational(p1[0]);
  const y1 = parseRational(p1[1]);
  const x2 = parseRational(p2[0]);
  const y2 = parseRational(p2[1]);
  if (!x1 || !y1 || !x2 || !y2) return null;
  const dx = x2.sub(x1);
  const dy = y2.sub(y1);
  if (dx.isZero() && dy.isZero()) return null;
  // Normal (dy, -dx) satisfies dy * x - dx * y = dy * x1 - dx * y1
  const a = dy;
  const b = dx.neg();
  const c = a.mul(x1).add(b.mul(y1));
  return makeLine(a, b, c, opts);
}

// Homogenize a*x + b*y = c -> central plane a*x + b*y - c*z = 0 in Q^3.
export function homogenizeLine(line) {
  const den = line.c.den;
  const num = line.c.num;
  const reduced = normalizeBigNormal([BigInt(line.a) * den, BigInt(line.b) * den, -num]);
  if (!reduced) return null;
  const raw = reduced.map((x) => Number(x));
  return raw.every(Number.isSafeInteger) ? raw : null;
}

export function formatCoeffTerm(coeff, varName, isFirst) {
  if (coeff === 0) return '';
  const neg = coeff < 0;
  const absC = Math.abs(coeff);
  const mag = absC === 1 ? varName : `${absC}${varName}`;
  if (isFirst) return (neg ? '−' : '') + mag;
  return (neg ? ' − ' : ' + ') + mag;
}

export function formatLineEq(line) {
  let lhs = '';
  if (line.a !== 0) lhs += formatCoeffTerm(line.a, 'x', true);
  if (line.b !== 0) lhs += formatCoeffTerm(line.b, 'y', lhs === '');
  const rhs = line.c.toString().replace('-', '−');
  return `${lhs} = ${rhs}`;
}

export function formatFracClean(f) {
  if (!(f instanceof Frac)) return String(f);
  return f.toString().replace('-', '−');
}

// Convert active lines into deduplicated central normals in Q^3 (appending H_inf = (0,0,1) when coned).
// Coincident active lines sum their multiplicities.
export function coneNormals(lines, coned = true, infMultiplicity = 1) {
  const normals = [];
  const multiplicities = [];
  const planeMap = []; // { isInfinity, lineId, lineIds, line }
  const indexByKey = new Map();

  for (const line of lines) {
    if (!isLineActive(line)) continue;
    const n = homogenizeLine(line);
    if (!n) continue;
    const k = n.join(',');
    const w = getLineMultiplicity(line);
    if (indexByKey.has(k)) {
      const idx = indexByKey.get(k);
      planeMap[idx].lineIds.push(line.id);
      multiplicities[idx] += w;
      continue;
    }
    indexByKey.set(k, normals.length);
    normals.push(n);
    multiplicities.push(w);
    planeMap.push({ isInfinity: false, lineId: line.id, lineIds: [line.id], line });
  }

  if (coned) {
    const infKey = '0,0,1';
    const wInf = Math.max(1, Math.min(9, Math.trunc(infMultiplicity ?? 1)));
    if (!indexByKey.has(infKey)) {
      indexByKey.set(infKey, normals.length);
      normals.push([0, 0, 1]);
      multiplicities.push(wInf);
      planeMap.push({ isInfinity: true, lineId: null, lineIds: [], line: null });
    } else {
      multiplicities[indexByKey.get(infKey)] += wInf;
    }
  }

  const totalWeight = multiplicities.reduce((a, b) => a + b, 0);
  const isWeighted = multiplicities.some((w) => w > 1);
  return { normals, multiplicities, planeMap, indexByKey, totalWeight, isWeighted };
}

export function intersectLinesExact(l1, l2) {
  const a1 = BigInt(l1.a), b1 = BigInt(l1.b);
  const a2 = BigInt(l2.a), b2 = BigInt(l2.b);
  const det = a1 * b2 - b1 * a2;
  if (det === 0n) return null;
  const detF = new Frac(det, 1n);
  const x = l1.c.mul(new Frac(b2, 1n)).sub(l2.c.mul(new Frac(b1, 1n))).div(detF);
  const y = l2.c.mul(new Frac(a1, 1n)).sub(l1.c.mul(new Frac(a2, 1n))).div(detF);
  return [x, y];
}

// --- Chamber lower-bound formulas (matching chamber_bounds.py) ---

function det2Big(a, b) {
  return BigInt(a[0]) * BigInt(b[1]) - BigInt(a[1]) * BigInt(b[0]);
}

export function isB2Type(normals2d) {
  if (normals2d.length !== 4) return false;
  const [a, b, c, d] = normals2d;
  for (const [a1, a2, a3, a4] of [[a, b, c, d], [a, c, b, d], [a, d, b, c]]) {
    if (det2Big(a3, a1) * det2Big(a4, a2) + det2Big(a3, a2) * det2Big(a4, a1) === 0n) return true;
  }
  return false;
}

function minChamberN2(a, b) {
  return (a + 1) * (b + 1);
}

function minChamberN3(vals) {
  const [a1, a2, a3] = [...vals].sort((x, y) => y - x);
  return (a1 + 1) * (a2 + a3 + 1) + Math.floor(Math.max(-a1 + a2 + a3, 1) ** 2 / 4);
}

export function ordinaryPointLowerBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  if (n < 2) return 0;
  const h = total + 1;
  const proj = h === 7 ? Math.floor((3 * h + 6) / 7) : Math.floor((6 * h + 12) / 13);
  return Math.max(0, 3 + total - 2 * n, proj - m.filter((v) => v === 1).length);
}

export function subarrangementBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  let best = total + 1;
  for (let i = 0; i < n; i++) {
    best = Math.max(best, (m[i] + 1) + (m[i] + 1) * (total - m[i]));
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const small = minChamberN2(m[i], m[j]);
      const mx = Math.max(m[i], m[j]);
      best = Math.max(best, small + (mx + 1) * (total - m[i] - m[j]));
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (let k = j + 1; k < n; k++) {
        const small = minChamberN3([m[i], m[j], m[k]]);
        const mx = Math.max(m[i], m[j], m[k]);
        best = Math.max(best, small + (mx + 1) * (total - m[i] - m[j] - m[k]));
      }
    }
  }
  return best;
}

export function ceilingBound(m) {
  const n = m.length;
  const total = m.reduce((a, b) => a + b, 0);
  if (n < 2) return total + 1;
  let pairs = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs += m[i] * m[j];
  const q = ordinaryPointLowerBound(m);
  const num = 2 * pairs + (n - 2) * q;
  return 1 + total + Math.ceil(num / n);
}

// --- Polygon clipping & geometry ---

export function clipPolyHalfplane(poly, a, b, c, keepNeg) {
  const sgn = keepNeg ? 1 : -1;
  const val = (p) => sgn * (a * p[0] + b * p[1] - c);
  const out = [];
  const n = poly.length;
  const eps = 1e-10;
  for (let i = 0; i < n; i++) {
    const P = poly[i];
    const Q = poly[(i + 1) % n];
    const vP = val(P);
    const vQ = val(Q);
    const inP = vP <= eps;
    const inQ = vQ <= eps;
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

export function signedPolyArea(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    a += x1 * y2 - x2 * y1;
  }
  return 0.5 * a;
}

export function ensureCCW(poly) {
  return signedPolyArea(poly) < 0 ? poly.slice().reverse() : poly.slice();
}

export function polyCentroid(poly) {
  let a = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    const cross = x1 * y2 - x2 * y1;
    a += cross;
    cx += (x1 + x2) * cross;
    cy += (y1 + y2) * cross;
  }
  if (Math.abs(a) < 1e-12) {
    const n = poly.length || 1;
    return [poly.reduce((s, p) => s + p[0], 0) / n, poly.reduce((s, p) => s + p[1], 0) / n];
  }
  return [cx / (3 * a), cy / (3 * a)];
}

export function pointInPoly(poly, x, y, tol = 1e-7) {
  const ccw = signedPolyArea(poly) >= 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    const ex = x2 - x1;
    const ey = y2 - y1;
    const len = Math.hypot(ex, ey) || 1;
    const cross = (ex * (y - y1) - ey * (x - x1)) / len;
    if (ccw ? cross < -tol : cross > tol) return false;
  }
  return true;
}

// --- Full exact 2D arrangement analysis ---

export function analyzeArrangement2D(lines, { coned = true, infMultiplicity = 1, clipRadius = null } = {}) {
  const wInf = Math.max(1, Math.min(9, Math.trunc(infMultiplicity ?? 1)));
  // Deduplicate active lines while preserving original order (summing multiplicities)
  const uniqueLines = [];
  const lineByKey = new Map();
  for (const l of lines) {
    if (!isLineActive(l)) continue;
    const k = lineKey(l);
    const w = getLineMultiplicity(l);
    if (lineByKey.has(k)) {
      const existing = lineByKey.get(k);
      existing.mergedIds.push(l.id);
      existing.multiplicity += w;
      continue;
    }
    const entry = {
      id: l.id,
      mergedIds: [l.id],
      a: l.a,
      b: l.b,
      c: l.c,
      cf: l.c.toFloat(),
      multiplicity: w,
      active: true,
      key: k,
      dirKey: directionKey(l),
    };
    lineByKey.set(k, entry);
    uniqueLines.push(entry);
  }

  // Group into parallel direction families
  const famMap = new Map();
  for (const l of uniqueLines) {
    if (!famMap.has(l.dirKey)) {
      famMap.set(l.dirKey, { key: l.dirKey, a: l.a, b: l.b, lines: [] });
    }
    famMap.get(l.dirKey).lines.push(l);
  }
  const families = [...famMap.values()];
  const famNormals = families.map((f) => [f.a, f.b]);
  const m = families.map((f) => f.lines.length);

  // Exact finite crossings
  const ptMap = new Map();
  for (let i = 0; i < uniqueLines.length; i++) {
    for (let j = i + 1; j < uniqueLines.length; j++) {
      const hit = intersectLinesExact(uniqueLines[i], uniqueLines[j]);
      if (!hit) continue;
      const [x, y] = hit;
      const key = `${x.toString()},${y.toString()}`;
      if (!ptMap.has(key)) {
        ptMap.set(key, {
          key,
          x,
          y,
          xf: x.toFloat(),
          yf: y.toFloat(),
          lineIdxSet: new Set(),
          lineIdSet: new Set(),
        });
      }
      const p = ptMap.get(key);
      p.lineIdxSet.add(i);
      p.lineIdxSet.add(j);
      p.lineIdSet.add(uniqueLines[i].id);
      p.lineIdSet.add(uniqueLines[j].id);
    }
  }

  const profile = new Map();
  let omega = 0;
  let sumKm1 = 0;
  const points = [];
  for (const raw of ptMap.values()) {
    const lineIndices = [...raw.lineIdxSet].sort((a, b) => a - b);
    const lineIds = [...raw.lineIdSet];
    const k = lineIndices.length;
    const totalWeight = lineIndices.reduce((acc, idx) => acc + uniqueLines[idx].multiplicity, 0);
    profile.set(k, (profile.get(k) || 0) + 1);
    sumKm1 += k - 1;
    if (k >= 3) omega += ((k - 1) * (k - 2)) / 2;
    points.push({
      key: raw.key,
      x: raw.x,
      y: raw.y,
      xf: raw.xf,
      yf: raw.yf,
      lineIndices,
      lineIds,
      multiplicity: k,
      totalWeight,
      hasHighWeight: totalWeight > k,
      mu: k - 1,
      saving: ((k - 1) * (k - 2)) / 2,
    });
  }

  // Infinite intersection points (direction classes on H_inf: z = 0)
  const infinitePoints = families.map((f) => {
    const lineWeightSum = f.lines.reduce((acc, l) => acc + l.multiplicity, 0);
    return {
      key: `inf:${f.key}`,
      a: f.a,
      b: f.b,
      // Direction vector of lines a*x + b*y = c is (-b, a)
      dirAngle: Math.atan2(f.a, -f.b),
      lineIds: f.lines.map((l) => l.id),
      parallelCount: f.lines.length,
      conedMultiplicity: coned ? f.lines.length + 1 : f.lines.length,
      weightedMultiplicity: coned ? lineWeightSum + wInf : lineWeightSum,
    };
  });

  const affineWeightTotal = uniqueLines.reduce((acc, l) => acc + l.multiplicity, 0);
  const totalWeight = affineWeightTotal + (coned ? wInf : 0);
  const isWeighted = uniqueLines.some((l) => l.multiplicity > 1) || (coned && wInf > 1);

  const N = uniqueLines.length;
  const chamberCount = 1 + N + sumKm1;
  // Affine characteristic polynomial chi(A, t) = t^2 - N*t + sum_P (k(P) - 1)
  const chiAffine = [sumKm1, -N, 1];
  const boundedCount = families.length >= 2 ? Math.abs(chiAffine[0] + chiAffine[1] + chiAffine[2]) : 0;

  // Clipping radius strictly larger than all finite crossings and line distances to origin
  let B = clipRadius !== null ? clipRadius : 8;
  for (const pt of points) B = Math.max(B, Math.abs(pt.xf) + 4, Math.abs(pt.yf) + 4);
  for (const l of uniqueLines) {
    const dist = Math.abs(l.cf) / Math.hypot(l.a, l.b);
    B = Math.max(B, dist + 4);
  }

  let polys = [[[-B, -B], [B, -B], [B, B], [-B, B]]];
  for (const l of uniqueLines) {
    const next = [];
    for (const p of polys) {
      const pNeg = clipPolyHalfplane(p, l.a, l.b, l.cf, true);
      if (pNeg.length >= 3 && Math.abs(signedPolyArea(pNeg)) > 1e-8) next.push(pNeg);
      const pPos = clipPolyHalfplane(p, l.a, l.b, l.cf, false);
      if (pPos.length >= 3 && Math.abs(signedPolyArea(pPos)) > 1e-8) next.push(pPos);
    }
    polys = next;
  }

  const chambers = polys.map((rawPoly) => {
    const poly = ensureCCW(rawPoly);
    const bounded = poly.every(([x, y]) => Math.abs(x) < B - 1e-3 && Math.abs(y) < B - 1e-3);
    const [cx, cy] = polyCentroid(poly);
    const area = Math.abs(signedPolyArea(poly));
    const sig = uniqueLines.map((l) => (l.a * cx + l.b * cy - l.cf <= 0 ? -1 : 1)).join('');
    return { poly, bounded, sides: poly.length, centroid: [cx, cy], area, sig };
  });

  // Lower bounds (planar chamber counting)
  let pairs = 0;
  for (let i = 0; i < m.length; i++) for (let j = i + 1; j < m.length; j++) pairs += m[i] * m[j];
  const maxChambers = 1 + N + pairs;
  const b2 = isB2Type(famNormals);
  const subBound = subarrangementBound(m);
  const ceilBound = ceilingBound(m);
  const qBound = ordinaryPointLowerBound(m);
  const fourDoubleExact = m.length === 4 && m.every((v) => v === 2) ? (b2 ? 25 : 26) : null;
  const n3Exact = m.length === 3 ? minChamberN3(m) : null;
  // Yoshinaga's bound for k >= 4 parallel families all of multiplicity 2:
  // chi(A, t) is constrained by exponents >= (k, k) => C >= 1 + 2k + k^2 = (k+1)^2 (when exact theorem applies:
  // for k >= 5 all-two, exp sum = 2k and freeness/multiplicity bound gives >= 1 + 2k + k^2 = (k+1)^2).
  const allTwoYoshinaga = m.length >= 5 && m.every((v) => v === 2) ? (m.length + 1) * (m.length + 1) : 0;
  const certifiedLower = Math.max(subBound, ceilBound, fourDoubleExact || 0, n3Exact || 0, allTwoYoshinaga);
  const isExactMinimum = Boolean(fourDoubleExact !== null || n3Exact !== null || certifiedLower === chamberCount);

  // Per-line finite intersection count helper (shared across coincident merged line IDs)
  const crossingsByLineId = new Map();
  for (const ul of uniqueLines) {
    for (const mid of ul.mergedIds) crossingsByLineId.set(mid, []);
  }
  for (const pt of points) {
    for (const lid of pt.lineIds) crossingsByLineId.get(lid)?.push(pt);
  }
  for (const ul of uniqueLines) {
    const shared = crossingsByLineId.get(ul.id) || [];
    for (const mid of ul.mergedIds) crossingsByLineId.set(mid, shared);
  }

  return {
    lines: uniqueLines,
    families,
    m,
    points,
    infinitePoints,
    profile,
    omega,
    chamberCount,
    boundedCount,
    unboundedCount: chamberCount - boundedCount,
    chiAffine,
    chambers,
    clipB: B,
    maxChambers,
    b2,
    subBound,
    ceilBound,
    qBound,
    fourDoubleExact,
    n3Exact,
    certifiedLower,
    isExactMinimum,
    crossingsByLineId,
    affineWeightTotal,
    totalWeight,
    isWeighted,
    infMultiplicity: wInf,
  };
}

// Add a parallel translate with an unused integer offset in the given direction family.
export function addParallelTranslate(lines, dirA, dirB, nextLineId) {
  const out = lines.map(cloneLine);
  const fam = out.filter((l) => isLineActive(l) && l.a === dirA && l.b === dirB);
  const used = new Set(fam.map((l) => l.c.toString()));
  let chosen = 0;
  if (fam.length > 0) {
    const vals = fam.map((l) => l.c.toFloat());
    const minV = Math.floor(Math.min(...vals));
    const maxV = Math.ceil(Math.max(...vals));
    let found = false;
    for (let step = 1; step <= 20; step++) {
      for (const cand of [maxV + step, minV - step]) {
        const f = new Frac(BigInt(cand), 1n);
        if (!used.has(f.toString())) {
          chosen = cand;
          found = true;
          break;
        }
      }
      if (found) break;
    }
  }
  const nl = makeLine(dirA, dirB, chosen, { id: nextLineId, active: true, multiplicity: 1 });
  if (!nl) return out;
  out.push({ ...nl, label: `l${nextLineId}`, kind: 'eq', defined: true });
  return out;
}

// Remove one translate from the given parallel direction family (preferring plain 'eq' lines).
export function removeParallelTranslate(lines, dirA, dirB) {
  const out = lines.map(cloneLine);
  let targetIdx = -1;
  for (let i = out.length - 1; i >= 0; i--) {
    const l = out[i];
    if (isLineActive(l) && l.a === dirA && l.b === dirB) {
      if (targetIdx < 0 || (l.kind === 'eq' && out[targetIdx].kind !== 'eq')) {
        targetIdx = i;
        if (l.kind === 'eq') break;
      }
    }
  }
  if (targetIdx >= 0) out.splice(targetIdx, 1);
  return out;
}

// Compute the exact Ziegler multirestriction (A^H, m^H) on hyperplane index hPlaneIdx.
export function computeZieglerRestriction(normals, multiplicities, hPlaneIdx) {
  const H = normals[hPlaneIdx];
  if (!H) return { normals2d: [], weights: [], totalWeight: 0, exponents: [0, 0] };
  const p = H.findIndex((v) => v !== 0);
  if (p < 0) return { normals2d: [], weights: [], totalWeight: 0, exponents: [0, 0] };
  const others = [0, 1, 2].filter((idx) => idx !== p);
  const byKey = new Map();
  let totalWeight = 0;
  for (let i = 0; i < normals.length; i++) {
    if (i === hPlaneIdx) continue;
    const w = multiplicities ? Math.max(0, Math.trunc(multiplicities[i] ?? 1)) : 1;
    if (w <= 0) continue;
    const a = normals[i];
    const uBig = BigInt(a[others[0]]) * BigInt(H[p]) - BigInt(a[p]) * BigInt(H[others[0]]);
    const vBig = BigInt(a[others[1]]) * BigInt(H[p]) - BigInt(a[p]) * BigInt(H[others[1]]);
    if (uBig === 0n && vBig === 0n) continue;
    const red = normalizeBigNormal([uBig, vBig]);
    if (!red || (red[0] === 0n && red[1] === 0n)) continue;
    const nu = Number(red[0]), nv = Number(red[1]);
    if (!Number.isSafeInteger(nu) || !Number.isSafeInteger(nv)) continue;
    const key = `${red[0]},${red[1]}`;
    const prev = byKey.get(key);
    if (prev) prev.w += w;
    else byKey.set(key, { n: [nu, nv], w });
    totalWeight += w;
  }
  const entries = [...byKey.values()];
  const normals2d = entries.map((e) => e.n);
  const weights = entries.map((e) => e.w);
  const exponents = computeRank2MultiExponents(normals2d, weights);
  return { normals2d, weights, totalWeight, exponents };
}

// --- Parallel-family offset search helpers ---

function scoreCandidateOffsets(lines, targetLineId, scaleTick = 20, maxTick = 80) {
  const target = lines.find((l) => l.id === targetLineId && l.active);
  if (!target) return new Map();
  const others = lines.filter((l) => l.active && l.id !== targetLineId && !(l.a === target.a && l.b === target.b));
  const aF = new Frac(BigInt(target.a), 1n);
  const bF = new Frac(BigInt(target.b), 1n);
  const scaleF = new Frac(BigInt(scaleTick), 1n);

  const ptMap = new Map();
  for (let i = 0; i < others.length; i++) {
    for (let j = i + 1; j < others.length; j++) {
      const hit = intersectLinesExact(others[i], others[j]);
      if (!hit) continue;
      const key = `${hit[0].toString()},${hit[1].toString()}`;
      if (!ptMap.has(key)) ptMap.set(key, { x: hit[0], y: hit[1], ids: new Set() });
      const p = ptMap.get(key);
      p.ids.add(others[i].id);
      p.ids.add(others[j].id);
    }
  }

  const scores = new Map();
  for (const pt of ptMap.values()) {
    const tick = pt.x.mul(aF).add(pt.y.mul(bF)).mul(scaleF);
    if (tick.den !== 1n) continue;
    const t = Number(tick.num);
    if (Math.abs(t) > maxTick) continue;
    scores.set(t, (scores.get(t) || 0) + pt.ids.size - 1);
  }
  return scores;
}

export function reduceLineOffsets(lines, snapHalf = true) {
  const out = lines.map((l) => ({ ...cloneLine(l), kind: 'eq', p1Id: null, p2Id: null, pointId: null, refLineId: null }));
  const activeIds = out.filter(isLineActive).map((l) => l.id);
  const countChambers = (arr) => analyzeArrangement2D(arr, { coned: false }).chamberCount;
  let currentCount = countChambers(out);
  for (let pass = 0; pass < 3; pass++) {
    let changed = false;
    for (const id of activeIds) {
      const line = out.find((l) => l.id === id);
      if (!line) continue;
      const scores = scoreCandidateOffsets(out, id, 20, 80);
      const parallelUsed = new Set(
        out
          .filter((l) => isLineActive(l) && l.id !== id && l.a === line.a && l.b === line.b)
          .map((l) => l.c.toString()),
      );
      const origC = line.c;
      let bestCount = currentCount;
      let bestTick = null;
      for (const [tick] of scores.entries()) {
        if (snapHalf && tick % 10 !== 0) continue;
        const candC = new Frac(BigInt(tick), 20n);
        if (parallelUsed.has(candC.toString()) || candC.eq(origC)) continue;
        line.c = candC;
        const candCount = countChambers(out);
        if (candCount < bestCount) {
          bestCount = candCount;
          bestTick = tick;
        }
      }
      if (bestTick !== null) {
        line.c = new Frac(BigInt(bestTick), 20n);
        currentCount = bestCount;
        changed = true;
      } else {
        line.c = origC;
      }
    }
    if (!changed) break;
  }
  return out;
}

export function separateLineOffsets(lines) {
  const out = lines.map((l) => ({ ...cloneLine(l), kind: 'eq', p1Id: null, p2Id: null, pointId: null, refLineId: null }));
  const placed = [];
  const fams = new Map();
  for (const l of out) {
    if (!isLineActive(l)) continue;
    const dk = directionKey(l);
    if (!fams.has(dk)) fams.set(dk, []);
    fams.get(dk).push(l);
  }
  for (const famLines of fams.values()) {
    const aF = new Frac(BigInt(famLines[0].a), 1n);
    const bF = new Frac(BigInt(famLines[0].b), 1n);
    const scaleF = new Frac(20n, 1n);
    const forbidden = new Set();
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const hit = intersectLinesExact(placed[i], placed[j]);
        if (!hit) continue;
        const tick = hit[0].mul(aF).add(hit[1].mul(bF)).mul(scaleF);
        if (tick.den === 1n && Math.abs(Number(tick.num)) <= 120) {
          forbidden.add(Number(tick.num));
        }
      }
    }
    const usedInFam = new Set();
    famLines.forEach((l, idx) => {
      const center = (2 * idx + 1 - famLines.length) * 14;
      for (let step = 0; step <= 240; step++) {
        const tick = center + (step % 2 ? -(step + 1) / 2 : step / 2);
        if (Math.abs(tick) > 120) continue;
        if (forbidden.has(tick) || usedInFam.has(tick)) continue;
        l.c = new Frac(BigInt(tick), 20n);
        usedInFam.add(tick);
        break;
      }
      placed.push(l);
    });
  }
  return out;
}

// --- Live Addition–Deletion–Restriction theorem engine ---

function evalChi(chi, t) {
  let s = 0;
  for (let d = chi.length - 1; d >= 0; d--) s = s * t + (chi[d] || 0);
  return s;
}

export function analyzeAdditionDeletion(lines, targetLineId, { coned = true, infMultiplicity = 1, maxDegree = 6 } = {}) {
  const target = lines.find((l) => l.id === targetLineId);
  if (!target) return null;

  const targetMult = getLineMultiplicity(target);
  const targetNormal = homogenizeLine(target);
  if (!targetNormal) return null;
  const targetKey = targetNormal.join(',');

  // Check whether deleting the row leaves the merged hyperplane support unchanged
  const rawWithoutRow = coneNormals(
    lines.map((l) => (l.id === targetLineId ? { ...cloneLine(l), active: false } : cloneLine(l))),
    coned,
    infMultiplicity,
  );
  const mergedWithOtherRow = Boolean(target.active && rawWithoutRow.indexByKey.has(targetKey));
  const isMultStep = Boolean(target.active && (targetMult >= 2 || mergedWithOtherRow));

  const linesWithH = lines.map((l) => (l.id === targetLineId ? { ...cloneLine(l), active: true } : cloneLine(l)));
  const linesWithoutH = lines.map((l) => {
    if (l.id !== targetLineId) return cloneLine(l);
    if (target.active && targetMult >= 2) return { ...cloneLine(l), active: true, multiplicity: targetMult - 1 };
    return { ...cloneLine(l), active: false };
  });

  const coneA = coneNormals(linesWithH, coned, infMultiplicity);
  const coneAprime = coneNormals(linesWithoutH, coned, infMultiplicity);
  const { normals: normalsA, multiplicities: multsA, planeMap: mapA, indexByKey: keyA, totalWeight: weightA, isWeighted } = coneA;
  const { normals: normalsAprime, multiplicities: multsAprime, totalWeight: weightAprime } = coneAprime;

  const hPlaneIdx = keyA.get(targetKey);
  if (hPlaneIdx === undefined) return null;
  const mergedMultA = multsA[hPlaneIdx] ?? targetMult;
  const idxPrime = coneAprime.indexByKey.get(targetKey);
  const mergedMultAprime = idxPrime !== undefined ? (multsAprime[idxPrime] ?? 0) : 0;

  const latA = computeIntersectionLattice3D(normalsA);
  const latAprime = computeIntersectionLattice3D(normalsAprime);

  const restrictedFlats = latA.flats.filter((f) => f.rank === 2 && f.planes.includes(hPlaneIdx));
  const restrictionSize = restrictedFlats.length;

  // Ziegler multirestriction (A^H, m^H) on H
  const ziegler = computeZieglerRestriction(normalsA, multsA, hPlaneIdx);
  const yoshinagaDefect = !isWeighted && latA.rank === 3
    ? (-latA.chi[0]) - ziegler.exponents[0] * ziegler.exponents[1]
    : null;

  // Classify restricted points into finite points on H vs point at infinity on H
  const finiteRestrictionPoints = [];
  let hasInfinityPoint = false;
  for (const f of restrictedFlats) {
    const otherPlaneIdx = f.planes.find((idx) => idx !== hPlaneIdx);
    const meta = otherPlaneIdx !== undefined ? mapA[otherPlaneIdx] : null;
    const zieglerWeight = f.planes.reduce((acc, idx) => (idx === hPlaneIdx ? acc : acc + (multsA[idx] ?? 1)), 0);
    if (meta?.isInfinity) {
      hasInfinityPoint = true;
      continue;
    }
    if (meta?.line) {
      const hit = intersectLinesExact(target, meta.line);
      if (hit) {
        finiteRestrictionPoints.push({
          x: hit[0],
          y: hit[1],
          xf: hit[0].toFloat(),
          yf: hit[1].toFloat(),
          multiplicityOnA: f.planes.length,
          zieglerWeight,
        });
      } else {
        hasInfinityPoint = true;
      }
    }
  }

  // Exact Deletion–Restriction polynomial identity in R^3:
  // chi(A, t) = chi(A', t) - chi(A^H, t), with chi(A^H, t) = t^2 - |A^H| t + max(0, |A^H|-1).
  const chiRestriction = [Math.max(0, restrictionSize - 1), -restrictionSize, 1, 0];
  const chiIdentityHolds = [0, 1, 2, 3].every(
    (d) => (latA.chi[d] || 0) === (latAprime.chi[d] || 0) - (chiRestriction[d] || 0),
  );

  const degCapA = Math.min(8, Math.max(maxDegree, normalsA.length >= 10 ? 7 : 6, Math.ceil(weightA * 0.55) + 1));
  const degCapP = Math.min(8, Math.max(maxDegree, normalsAprime.length >= 10 ? 7 : 6, Math.ceil(weightAprime * 0.55) + 1));
  const gensA = computeMinimalGenerators3D(normalsA, degCapA, multsA);
  const saitoA = saitoDiagnostic3D(normalsA, gensA, multsA);
  const gensAprime = computeMinimalGenerators3D(normalsAprime, degCapP, multsAprime);
  const saitoAprime = saitoDiagnostic3D(normalsAprime, gensAprime, multsAprime);

  const kRestr = Math.max(0, restrictionSize - 1);
  const expA = saitoA.isFree ? (saitoA.isWeighted ? saitoA.degrees : saitoA.degrees.slice(1)) : null;
  const expAprime = saitoAprime.isFree ? (saitoAprime.isWeighted ? saitoAprime.degrees : saitoAprime.degrees.slice(1)) : null;

  // Terao's Addition–Deletion Theorem (rank 3 simple: exp(A^H) = (1, |A^H| - 1))
  const freeAddition = Boolean(!isWeighted && saitoAprime.isFree && expAprime?.includes(kRestr));
  const freeDeletion = Boolean(!isWeighted && saitoA.isFree && expA?.includes(kRestr));
  const spogFromFree = Boolean(!isWeighted && saitoAprime.isFree && saitoA.isSpog);
  const freeFromSpog = Boolean(!isWeighted && saitoA.isFree && saitoAprime.isSpog);

  // Abe's Division Theorem: in rank 3 simple, chi(A^H, t) = (t - 1)(t - kRestr) | chi(A, t) => A is Free.
  // Divide chi(A, t) by (t - 1) first so kRestr = 1 is checked for multiplicity >= 2 rather than trivially passing.
  const chiQuot = (() => {
    const q = [];
    let rem = 0;
    for (let d = latA.chi.length - 1; d >= 1; d--) {
      rem = rem + (latA.chi[d] || 0);
      q[d - 1] = rem;
    }
    return q;
  })();
  const abeDivides = !isWeighted && latA.rank === 3 && restrictionSize >= 1 && evalChi(chiQuot, kRestr) === 0;

  // Affine chamber count delta C_aff(A) - C_aff(A') = 1 + m''_fin (0 when changing multiplicity)
  const affDelta = isMultStep ? 0 : 1 + finiteRestrictionPoints.length;

  return {
    targetLine: cloneLine(target),
    isTargetActive: target.active,
    isMultStep,
    isWeighted,
    stepLabel: isMultStep ? `m(H): ${mergedMultAprime} → ${mergedMultA}` : '0 → 1',
    totalWeightA: weightA,
    totalWeightAprime: weightAprime,
    hPlaneIdx,
    latA,
    latAprime,
    gensA,
    saitoA,
    gensAprime,
    saitoAprime,
    restrictionSize,
    restrictionExponents: latA.rank === 3 ? [1, kRestr] : [restrictionSize],
    ziegler,
    yoshinagaDefect,
    kRestr,
    finiteRestrictionPoints,
    hasInfinityPoint,
    chiRestriction,
    chiIdentityHolds,
    affDelta,
    terao: {
      freeAddition,
      freeDeletion,
      spogFromFree,
      freeFromSpog,
      matchesExpA: Boolean(expA?.includes(kRestr)),
      matchesExpAprime: Boolean(expAprime?.includes(kRestr)),
    },
    abeDivision: {
      divides: abeDivides,
      root: kRestr,
    },
  };
}

// Fast combinatorial + Saito search for a line whose addition yields a Free coned/unconed arrangement.
export function nearestPrimitiveNormal(dx, dy, maxCoord = 5) {
  const r = Math.hypot(dx, dy);
  if (r < 1e-9) return [1, 0];
  const tx = -dy / r;
  const ty = dx / r;
  let bestDot = -2;
  let bestAB = [1, 0];
  for (let a = 0; a <= maxCoord; a++) {
    for (let b = -maxCoord; b <= maxCoord; b++) {
      if (a === 0 && b <= 0) continue;
      if (gcdBig(BigInt(a), BigInt(Math.abs(b))) !== 1n) continue;
      const dot = Math.abs((a * tx + b * ty) / Math.hypot(a, b));
      if (dot > bestDot) {
        bestDot = dot;
        bestAB = [a, b];
      }
    }
  }
  return bestAB;
}

export function searchFreeAdditions2D(lines, { coned = true, limit = 8 } = {}) {
  const activeLines = lines.filter(isLineActive);
  const existingKeys = new Set(activeLines.map(lineKey));
  const baseAnalysis = analyzeArrangement2D(activeLines, { coned });
  const { normals: baseNormals } = coneNormals(activeLines, coned);
  const baseGens = computeMinimalGenerators3D(baseNormals, 6);
  const baseSaito = saitoDiagnostic3D(baseNormals, baseGens);

  const candidates = [];
  const seenCand = new Set(existingKeys);
  const pushCand = (l) => {
    if (!l) return;
    const k = lineKey(l);
    if (seenCand.has(k)) return;
    seenCand.add(k);
    candidates.push(l);
  };

  // 1. Prioritize lines through pairs of existing finite crossings (creates high multiplicities!)
  const pts = baseAnalysis.points;
  for (let i = 0; i < pts.length && candidates.length < 180; i++) {
    for (let j = i + 1; j < pts.length && candidates.length < 180; j++) {
      const l = lineThroughPoints([pts[i].x, pts[i].y], [pts[j].x, pts[j].y], { id: -1, active: true });
      if (l && Math.abs(l.a) <= 4 && Math.abs(l.b) <= 4 && Number(absBig(l.c.num)) <= 8 && Number(l.c.den) <= 2) {
        pushCand(l);
      }
    }
  }

  // 2. Small integer/half-integer grid lines
  const dirs = [];
  for (let a = 0; a <= 2; a++) {
    for (let b = -2; b <= 2; b++) {
      if (a === 0 && b <= 0) continue;
      if (gcdBig(BigInt(a), absBig(BigInt(b))) !== 1n) continue;
      dirs.push([a, b]);
    }
  }
  for (const [a, b] of dirs) {
    for (let c = -3; c <= 3; c++) {
      pushCand(makeLine(a, b, c, { id: -1, active: true }));
    }
  }

  const baseExp = baseSaito.isFree ? new Set(baseSaito.degrees.slice(1)) : null;
  const spogTargets = baseSaito.isSpog
    ? new Set(baseSaito.degrees.slice(1).map((d) => d))
    : null;

  const hits = [];
  const nextIdBase = 10000;
  for (let idx = 0; idx < candidates.length && hits.length < limit; idx++) {
    const cand = { ...candidates[idx], id: nextIdBase + idx };
    // Compute exact restriction size |A^cand| on the new line cheaply in 2D
    const flatSet = new Set();
    let hasInf = coned;
    for (const l of activeLines) {
      const hit = intersectLinesExact(cand, l);
      if (!hit) {
        hasInf = true;
      } else {
        flatSet.add(`${hit[0].toString()},${hit[1].toString()}`);
      }
    }
    const rSize = flatSet.size + (hasInf ? 1 : 0);
    const kR = rSize - 1;

    // Fast combinatorial filter via Terao / Abe
    if (baseExp && !baseExp.has(kR)) continue;
    if (spogTargets && rSize > baseNormals.length) continue;

    const augNormals = [...baseNormals, homogenizeLine(cand)];
    const gens = computeMinimalGenerators3D(augNormals, 6);
    const diag = saitoDiagnostic3D(augNormals, gens);
    if (diag.isFree) {
      hits.push({
        line: cand,
        eq: formatLineEq(cand),
        restrictionSize: rSize,
        degrees: diag.degrees,
        reason: baseSaito.isFree ? `Terao free addition (|Aᴴ|−1 = ${kR})` : `Promotes to Free (${diag.degrees.join(', ')})`,
      });
    }
  }
  return hits;
}
