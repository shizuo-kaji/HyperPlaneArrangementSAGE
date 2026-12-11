// Exact BigInt rational arithmetic, linear algebra over Q, polynomials in Q[x,y,z],
// intersection lattices L(A), logarithmic derivations D(A), and Saito's criterion.

function absBig(a) {
  return a < 0n ? -a : a;
}

export function gcdBig(a, b) {
  a = absBig(a);
  b = absBig(b);
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a === 0n ? 1n : a;
}

export class Frac {
  constructor(num, den = 1n) {
    if (typeof num === 'number') num = BigInt(num);
    if (typeof den === 'number') den = BigInt(den);
    if (den === 0n) throw new Error('Zero denominator in Frac');
    if (num === 0n) {
      this.num = 0n;
      this.den = 1n;
      return;
    }
    if (den < 0n) {
      num = -num;
      den = -den;
    }
    const g = gcdBig(num, den);
    this.num = num / g;
    this.den = den / g;
  }

  static ZERO = new Frac(0n, 1n);
  static ONE = new Frac(1n, 1n);

  isZero() { return this.num === 0n; }
  neg() { return new Frac(-this.num, this.den); }
  inv() { return new Frac(this.den, this.num); }
  add(o) { return new Frac(this.num * o.den + o.num * this.den, this.den * o.den); }
  sub(o) { return new Frac(this.num * o.den - o.num * this.den, this.den * o.den); }
  mul(o) { return new Frac(this.num * o.num, this.den * o.den); }
  div(o) { return new Frac(this.num * o.den, this.den * o.num); }
  eq(o) { return this.num === o.num && this.den === o.den; }
  toFloat() { return Number(this.num) / Number(this.den); }

  toString() {
    if (this.den === 1n) return this.num.toString();
    return `${this.num}/${this.den}`;
  }

  toLatex() {
    if (this.den === 1n) return this.num.toString();
    if (this.num < 0n) return `-\\frac{${-this.num}}{${this.den}}`;
    return `\\frac{${this.num}}{${this.den}}`;
  }
}

export function normalizeIntNormal(v) {
  const ints = v.map((x) => Math.trunc(x));
  let g = 0;
  for (const x of ints) {
    const ax = Math.abs(x);
    if (ax !== 0) g = g === 0 ? ax : Number(gcdBig(BigInt(g), BigInt(ax)));
  }
  if (g === 0) return null;
  const reduced = ints.map((x) => x / g);
  for (const x of reduced) {
    if (x !== 0) {
      return x < 0 ? reduced.map((y) => -y) : reduced;
    }
  }
  return reduced;
}

// Exact rational RREF returning { pivots, rrefRows }
export function rationalRREF(rowsInput, ncols) {
  const rows = rowsInput.map((r) => r.slice());
  const nrows = rows.length;
  const pivots = [];
  let r = 0;
  for (let c = 0; c < ncols && r < nrows; c++) {
    let piv = -1;
    for (let i = r; i < nrows; i++) {
      if (!rows[i][c].isZero()) {
        piv = i;
        break;
      }
    }
    if (piv === -1) continue;
    [rows[r], rows[piv]] = [rows[piv], rows[r]];
    const inv = rows[r][c].inv();
    for (let j = c; j < ncols; j++) {
      rows[r][j] = rows[r][j].mul(inv);
    }
    for (let i = 0; i < nrows; i++) {
      if (i !== r && !rows[i][c].isZero()) {
        const factor = rows[i][c];
        for (let j = c; j < ncols; j++) {
          rows[i][j] = rows[i][j].sub(factor.mul(rows[r][j]));
        }
      }
    }
    pivots.push(c);
    r++;
  }
  return { pivots, rrefRows: rows.slice(0, pivots.length) };
}

export function rationalNullspace(rowsInput, ncols) {
  const { pivots, rrefRows } = rationalRREF(rowsInput, ncols);
  const pivotSet = new Set(pivots);
  const basis = [];
  for (let c = 0; c < ncols; c++) {
    if (pivotSet.has(c)) continue;
    const vec = new Array(ncols).fill(Frac.ZERO);
    vec[c] = Frac.ONE;
    for (let rowIdx = 0; rowIdx < pivots.length; rowIdx++) {
      const pc = pivots[rowIdx];
      if (!rrefRows[rowIdx][c].isZero()) {
        vec[pc] = rrefRows[rowIdx][c].neg();
      }
    }
    basis.push(vec);
  }
  return basis;
}

// Clear denominators on an integer/rational vector so entries are coprime integers (with positive leading sign)
export function clearDenomsVec(vec) {
  let lcm = 1n;
  for (const f of vec) {
    if (!f.isZero()) {
      const g = gcdBig(lcm, f.den);
      lcm = (lcm / g) * f.den;
    }
  }
  let ints = vec.map((f) => (f.num * (lcm / f.den)));
  let gAll = 0n;
  for (const x of ints) {
    if (x !== 0n) gAll = gAll === 0n ? absBig(x) : gcdBig(gAll, x);
  }
  if (gAll > 1n) ints = ints.map((x) => x / gAll);
  for (const x of ints) {
    if (x !== 0n) {
      if (x < 0n) ints = ints.map((y) => -y);
      break;
    }
  }
  return ints.map((x) => new Frac(x, 1n));
}

// Homogeneous monomials of total degree k in n variables, ordered reverse-lex
export function homogeneousExponents(degree, dim = 3) {
  if (degree < 0) return [];
  if (dim === 1) return [[degree]];
  const out = [];
  for (let a = degree; a >= 0; a--) {
    for (const tail of homogeneousExponents(degree - a, dim - 1)) {
      out.push([a, ...tail]);
    }
  }
  return out;
}

// Sparse polynomial in Q[x,y,z]: Map<"i,j,k", Frac>
export function polyFromLinear(normal) {
  const m = new Map();
  const exps = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let i = 0; i < 3; i++) {
    if (normal[i] !== 0) m.set(exps[i].join(','), new Frac(BigInt(normal[i]), 1n));
  }
  return m;
}

export function polyConst(c) {
  const m = new Map();
  if (!c.isZero()) m.set('0,0,0', c);
  return m;
}

export function polyAdd(a, b, sign = 1) {
  const res = new Map(a);
  for (const [k, v] of b.entries()) {
    const term = sign < 0 ? v.neg() : v;
    const sum = (res.get(k) || Frac.ZERO).add(term);
    if (sum.isZero()) res.delete(k);
    else res.set(k, sum);
  }
  return res;
}

export function polyMul(a, b) {
  const res = new Map();
  for (const [ka, va] of a.entries()) {
    const [a0, a1, a2] = ka.split(',').map(Number);
    for (const [kb, vb] of b.entries()) {
      const [b0, b1, b2] = kb.split(',').map(Number);
      const k = `${a0 + b0},${a1 + b1},${a2 + b2}`;
      const val = (res.get(k) || Frac.ZERO).add(va.mul(vb));
      if (val.isZero()) res.delete(k);
      else res.set(k, val);
    }
  }
  return res;
}

export function polyDegree(p) {
  let d = -1;
  for (const k of p.keys()) {
    const [a, b, c] = k.split(',').map(Number);
    if (a + b + c > d) d = a + b + c;
  }
  return d;
}

export function polyLeading(p) {
  let bestKey = null;
  let bestExp = null;
  for (const k of p.keys()) {
    const exp = k.split(',').map(Number);
    if (!bestExp) {
      bestKey = k;
      bestExp = exp;
      continue;
    }
    const degA = exp[0] + exp[1] + exp[2];
    const degB = bestExp[0] + bestExp[1] + bestExp[2];
    if (degA > degB || (degA === degB && (exp[0] > bestExp[0] || (exp[0] === bestExp[0] && (exp[1] > bestExp[1] || (exp[1] === bestExp[1] && exp[2] > bestExp[2])))))) {
      bestKey = k;
      bestExp = exp;
    }
  }
  return bestKey ? { key: bestKey, exp: bestExp, coeff: p.get(bestKey) } : null;
}

// Exact polynomial division over Q[x,y,z] returning quotient q if p = q * div, else null
export function polyDivExact(p, div) {
  let rem = new Map(p);
  const leadD = polyLeading(div);
  if (!leadD) throw new Error('Division by zero polynomial');
  const q = new Map();
  let guard = 0;
  while (rem.size > 0 && guard++ < 500) {
    const leadR = polyLeading(rem);
    if (
      leadR.exp[0] < leadD.exp[0] ||
      leadR.exp[1] < leadD.exp[1] ||
      leadR.exp[2] < leadD.exp[2]
    ) {
      return null;
    }
    const e0 = leadR.exp[0] - leadD.exp[0];
    const e1 = leadR.exp[1] - leadD.exp[1];
    const e2 = leadR.exp[2] - leadD.exp[2];
    const c = leadR.coeff.div(leadD.coeff);
    const term = new Map([[`${e0},${e1},${e2}`, c]]);
    q.set(`${e0},${e1},${e2}`, c);
    rem = polyAdd(rem, polyMul(term, div), -1);
  }
  return rem.size === 0 ? q : null;
}

export function polyDet3x3(M) {
  const m = M;
  const t0 = polyMul(m[0][0], polyAdd(polyMul(m[1][1], m[2][2]), polyMul(m[1][2], m[2][1]), -1));
  const t1 = polyMul(m[0][1], polyAdd(polyMul(m[1][0], m[2][2]), polyMul(m[1][2], m[2][0]), -1));
  const t2 = polyMul(m[0][2], polyAdd(polyMul(m[1][0], m[2][1]), polyMul(m[1][1], m[2][0]), -1));
  return polyAdd(polyAdd(t0, t1, -1), t2, 1);
}

export function polyToString(p, vars = ['x', 'y', 'z']) {
  if (p.size === 0) return '0';
  const entries = [...p.entries()].sort((A, B) => {
    const ea = A[0].split(',').map(Number);
    const eb = B[0].split(',').map(Number);
    const da = ea[0] + ea[1] + ea[2];
    const db = eb[0] + eb[1] + eb[2];
    if (da !== db) return db - da;
    if (ea[0] !== eb[0]) return eb[0] - ea[0];
    if (ea[1] !== eb[1]) return eb[1] - ea[1];
    return eb[2] - ea[2];
  });
  let out = '';
  for (const [k, c] of entries) {
    const exp = k.split(',').map(Number);
    const neg = c.num < 0n;
    const absC = neg ? c.neg() : c;
    let mon = '';
    for (let i = 0; i < vars.length; i++) {
      if (exp[i] === 1) mon += vars[i];
      else if (exp[i] > 1) mon += `${vars[i]}^${exp[i]}`;
    }
    const coeffStr = (mon && absC.eq(Frac.ONE)) ? '' : absC.toString();
    const term = coeffStr + mon;
    if (!out) out = (neg ? '-' : '') + term;
    else out += (neg ? ' - ' : ' + ') + term;
  }
  return out;
}

export function polyEval(p, x, y, z) {
  let s = 0;
  for (const [k, c] of p.entries()) {
    const [a, b, d] = k.split(',').map(Number);
    s += c.toFloat() * (x ** a) * (y ** b) * (z ** d);
  }
  return s;
}

// Intersection Lattice L(A) for central hyperplanes in Q^3
export function computeIntersectionLattice3D(normals) {
  const m = normals.length;
  // Rank 0: {0-bitmask} with basis = []
  const flats = [];
  const byKey = new Map();

  function addFlat(rows) {
    const rref = rationalRREF(rows.map((r) => r.map((v) => new Frac(BigInt(v), 1n))), 3);
    const key = rref.rrefRows.map((row) => row.map((f) => f.toString()).join(',')).join(';');
    if (byKey.has(key)) return byKey.get(key);
    let mask = 0;
    for (let i = 0; i < m; i++) {
      // Check if normal[i] lies in row space of rrefRows
      const test = rref.rrefRows.map((row) => row.slice());
      test.push(normals[i].map((v) => new Frac(BigInt(v), 1n)));
      if (rationalRREF(test, 3).pivots.length === rref.pivots.length) {
        mask |= (1 << i);
      }
    }
    const id = flats.length;
    const flat = {
      id,
      rank: rref.pivots.length,
      dim: 3 - rref.pivots.length,
      mask,
      planes: [...Array(m).keys()].filter((i) => (mask & (1 << i)) !== 0),
      rrefRows: rref.rrefRows,
      mu: 0,
      parents: [],
      children: [],
    };
    flats.push(flat);
    byKey.set(key, flat);
    return flat;
  }

  // BFS by adding planes
  addFlat([]);
  for (let i = 0; i < m; i++) {
    const snap = flats.slice();
    for (const f of snap) {
      if ((f.mask & (1 << i)) !== 0) continue;
      if (f.rank === 3) continue;
      const rows = f.rrefRows.map((r) => r.map((v) => v.num));
      // Better: pass raw normals of f.planes plus i
      const raw = f.planes.map((idx) => normals[idx]).concat([normals[i]]);
      addFlat(raw);
    }
  }

  flats.sort((a, b) => a.rank - b.rank || a.mask - b.mask);
  flats.forEach((f, idx) => { f.id = idx; });

  // Cover relations & Mobius function mu(0hat, F)
  for (let i = 0; i < flats.length; i++) {
    const F = flats[i];
    if (F.rank === 0) {
      F.mu = 1;
      continue;
    }
    let s = 0;
    for (let j = 0; j < i; j++) {
      const G = flats[j];
      if ((G.mask & F.mask) === G.mask) {
        s += G.mu;
      }
    }
    F.mu = -s;
  }

  // Hasse cover edges (rank difference 1 and mask inclusion, or general Hasse check)
  for (let i = 0; i < flats.length; i++) {
    for (let j = i + 1; j < flats.length; j++) {
      const lo = flats[i], hi = flats[j];
      if (lo.rank >= hi.rank || (lo.mask & hi.mask) !== lo.mask) continue;
      let isCover = true;
      for (let k = i + 1; k < j; k++) {
        const mid = flats[k];
        if ((lo.mask & mid.mask) === lo.mask && (mid.mask & hi.mask) === mid.mask) {
          isCover = false;
          break;
        }
      }
      if (isCover) {
        lo.children.push(hi.id);
        hi.parents.push(lo.id);
      }
    }
  }

  // Characteristic polynomial chi(t) = c0 + c1 t + c2 t^2 + c3 t^3
  const chi = [0, 0, 0, 0];
  for (const F of flats) {
    chi[F.dim] += F.mu;
  }
  const chambers = Math.abs(chi[0] - chi[1] + chi[2] - chi[3]);
  const arrRank = flats.reduce((mx, f) => Math.max(mx, f.rank), 0);

  return { flats, chi, chambers, rank: arrRank };
}

// Compute D(A)_k exact basis & minimal generating set up to maxDegree in Q[x,y,z]
export function computeMinimalGenerators3D(normals, maxDegree = 5) {
  const m = normals.length;
  const expsByDeg = [];
  const expIdxByDeg = [];
  for (let d = 0; d <= maxDegree + 1; d++) {
    const exps = homogeneousExponents(d, 3);
    expsByDeg.push(exps);
    const map = new Map();
    exps.forEach((e, idx) => map.set(e.join(','), idx));
    expIdxByDeg.push(map);
  }

  // Precompute tangency constraint matrix M_k for each degree k >= 0
  function homogeneousBasisDA(k) {
    const exps = expsByDeg[k];
    const nMon = exps.length;
    const nCols = 3 * nMon;
    const rows = [];

    for (let h = 0; h < m; h++) {
      const alpha = normals[h];
      // Pick first nonzero coordinate p to eliminate x_p
      const p = alpha.findIndex((v) => v !== 0);
      if (p < 0) continue;
      const ap = new Frac(BigInt(alpha[p]), 1n);
      const others = [0, 1, 2].filter((idx) => idx !== p);
      const ratio0 = new Frac(BigInt(-alpha[others[0]]), 1n).div(ap);
      const ratio1 = new Frac(BigInt(-alpha[others[1]]), 1n).div(ap);

      // Substituting x_p = ratio0 * x_{o0} + ratio1 * x_{o1} into degree-k monomial gives k+1 coefficients
      // Precompute Pascal row powers for mExp = 0..k
      const binomPow = [];
      for (let mExp = 0; mExp <= k; mExp++) {
        const coeffs = new Array(mExp + 1).fill(Frac.ZERO);
        let comb = 1n;
        for (let r = 0; r <= mExp; r++) {
          if (r > 0) comb = (comb * BigInt(mExp - r + 1)) / BigInt(r);
          let p0 = Frac.ONE;
          for (let t = 0; t < r; t++) p0 = p0.mul(ratio0);
          let p1 = Frac.ONE;
          for (let t = 0; t < mExp - r; t++) p1 = p1.mul(ratio1);
          coeffs[r] = new Frac(comb, 1n).mul(p0).mul(p1);
        }
        binomPow.push(coeffs);
      }

      const eqRows = Array.from({ length: k + 1 }, () => new Array(nCols).fill(Frac.ZERO));
      for (let comp = 0; comp < 3; comp++) {
        if (alpha[comp] === 0) continue;
        const acomp = new Frac(BigInt(alpha[comp]), 1n);
        for (let mi = 0; mi < nMon; mi++) {
          const e = exps[mi];
          const e0 = e[others[0]], e1 = e[others[1]], ep = e[p];
          const powCoeffs = binomPow[ep];
          const col = comp * nMon + mi;
          for (let r = 0; r <= ep; r++) {
            const idxOut = e0 + r; // in 0..k
            eqRows[idxOut][col] = eqRows[idxOut][col].add(acomp.mul(powCoeffs[r]));
          }
        }
      }
      for (const row of eqRows) {
        if (row.some((v) => !v.isZero())) rows.push(row);
      }
    }

    if (rows.length === 0) {
      // Unconstrained S_k^3
      return Array.from({ length: nCols }, (_, i) => {
        const v = new Array(nCols).fill(Frac.ZERO);
        v[i] = Frac.ONE;
        return v;
      });
    }
    return rationalNullspace(rows, nCols).map(clearDenomsVec);
  }

  function shiftVec(vec, k, varIdx) {
    const expsK = expsByDeg[k];
    const nMonK = expsK.length;
    const expsNext = expsByDeg[k + 1];
    const idxNext = expIdxByDeg[k + 1];
    const nMonNext = expsNext.length;
    const out = new Array(3 * nMonNext).fill(Frac.ZERO);
    for (let comp = 0; comp < 3; comp++) {
      for (let mi = 0; mi < nMonK; mi++) {
        const v = vec[comp * nMonK + mi];
        if (v.isZero()) continue;
        const e = expsK[mi].slice();
        e[varIdx] += 1;
        const target = idxNext.get(e.join(','));
        out[comp * nMonNext + target] = v;
      }
    }
    return out;
  }

  function vecToPolys(vec, k) {
    const exps = expsByDeg[k];
    const nMon = exps.length;
    const polys = [];
    for (let comp = 0; comp < 3; comp++) {
      const p = new Map();
      for (let mi = 0; mi < nMon; mi++) {
        const v = vec[comp * nMon + mi];
        if (!v.isZero()) p.set(exps[mi].join(','), v);
      }
      polys.push(p);
    }
    return polys;
  }

  // Degree 0 basis (constant derivations in D(A)_0, e.g. when rank < 3)
  let prevBasis = homogeneousBasisDA(0);
  const minimal = [];
  for (const v of prevBasis) {
    minimal.push({ degree: 0, vec: v, polys: vecToPolys(v, 0) });
  }

  for (let k = 1; k <= maxDegree; k++) {
    const curBasis = homogeneousBasisDA(k);
    const nCols = 3 * expsByDeg[k].length;

    // Submodule generated by D(A)_{k-1}
    const genRows = [];
    for (const pv of prevBasis) {
      for (let varIdx = 0; varIdx < 3; varIdx++) {
        genRows.push(shiftVec(pv, k - 1, varIdx));
      }
    }
    let state = rationalRREF(genRows, nCols);

    // Build ordered candidate list, putting Euler field (x, y, z) first at k=1 if present
    let ordered = curBasis;
    if (k === 1) {
      const idxX = expIdxByDeg[1].get('1,0,0');
      const idxY = expIdxByDeg[1].get('0,1,0');
      const idxZ = expIdxByDeg[1].get('0,0,1');
      const nMon1 = expsByDeg[1].length;
      const euler = new Array(nCols).fill(Frac.ZERO);
      euler[0 * nMon1 + idxX] = Frac.ONE;
      euler[1 * nMon1 + idxY] = Frac.ONE;
      euler[2 * nMon1 + idxZ] = Frac.ONE;
      // Check if Euler lies in D(A)_1 (always true for central arrangements)
      const checkTest = rationalRREF([...curBasis, euler], nCols);
      if (checkTest.pivots.length === rationalRREF(curBasis, nCols).pivots.length) {
        ordered = [euler, ...curBasis];
      }
    }

    for (const cand of ordered) {
      const nextState = rationalRREF([...state.rrefRows, cand], nCols);
      if (nextState.pivots.length > state.pivots.length) {
        minimal.push({ degree: k, vec: cand, polys: vecToPolys(cand, k) });
        state = nextState;
      }
    }

    prevBasis = curBasis;
    if (k >= 1 && m > 0 && state.pivots.length === curBasis.length && curBasis.length >= 3) {
      // Stop once we already have all generators? Wait: B_3 has degree 5 generator even though D(B_3)_2 != 0
      // So continue up to maxDegree; maxDegree <= 5 is very fast anyway.
    }
  }

  return minimal;
}

export function saitoDiagnostic3D(normals, minimalGens) {
  const m = normals.length;
  let Q = polyConst(Frac.ONE);
  for (const n of normals) {
    Q = polyMul(Q, polyFromLinear(n));
  }
  const degrees = minimalGens.map((g) => g.degree);
  const sumDeg = degrees.reduce((a, b) => a + b, 0);

  if (minimalGens.length === 3 && sumDeg === m) {
    const M = minimalGens.map((g) => g.polys);
    const det = polyDet3x3(M);
    const quotient = polyDivExact(det, Q);
    const isUnit = quotient !== null && polyDegree(quotient) === 0 && quotient.size > 0;
    return {
      classification: 'free',
      isFree: true,
      isSpog: false,
      degrees,
      sumDeg,
      detQuotient: quotient ? polyToString(quotient) : null,
      scaledMinors: null,
      Q,
      isUnit,
    };
  }

  if (minimalGens.length === 4 && sumDeg >= m) {
    const scaledMinors = [];
    for (let omit = 0; omit < 4; omit++) {
      const sub = minimalGens.filter((_, idx) => idx !== omit).map((g) => g.polys);
      let det = polyDet3x3(sub);
      if (omit % 2 === 1) det = polyAdd(new Map(), det, -1);
      const q = polyDivExact(det, Q);
      scaledMinors.push(q ? polyToString(q) : '?');
    }
    const minorsAllPoly = scaledMinors.every((s) => s !== '?');
    return {
      classification: 'spog',
      isFree: false,
      isSpog: minorsAllPoly,
      degrees,
      sumDeg,
      detQuotient: null,
      scaledMinors,
      Q,
      isUnit: false,
    };
  }

  return {
    classification: minimalGens.length <= 3 ? 'free' : 'nonfree',
    isFree: minimalGens.length <= 3 && sumDeg === m,
    isSpog: false,
    degrees,
    sumDeg,
    detQuotient: null,
    scaledMinors: null,
    Q,
    isUnit: false,
  };
}
