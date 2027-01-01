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

// Parse a Frac, finite Number, or decimal/fraction string into an exact Frac.
export function parseRational(input) {
  if (input instanceof Frac) return input;
  if (typeof input === 'bigint') return new Frac(input, 1n);
  if (typeof input === 'number') {
    if (!Number.isFinite(input)) return null;
    if (Number.isInteger(input)) return new Frac(BigInt(input), 1n);
    const cleaned = Number(input.toPrecision(12));
    const str = String(cleaned);
    return parseRational(str);
  }
  if (typeof input === 'string') {
    const s = input.trim();
    if (!s) return null;
    if (s.includes('/')) {
      const parts = s.split('/');
      if (parts.length !== 2) return null;
      const n = parseRational(parts[0]);
      const d = parseRational(parts[1]);
      if (!n || !d || d.isZero()) return null;
      return n.div(d);
    }
    const m = /^([+-]?(?:\d+\.?\d*|\.\d+))(?:[eE]([+-]?\d+))?$/.exec(s);
    if (!m) return null;
    const mantissa = m[1];
    const exp = m[2] ? Number(m[2]) : 0;
    if (!Number.isFinite(exp) || Math.abs(exp) > 200) return null;
    const dotIdx = mantissa.indexOf('.');
    const fracLen = dotIdx >= 0 ? mantissa.length - dotIdx - 1 : 0;
    const digits = mantissa.replace('.', '');
    const num = BigInt(digits);
    const power = exp - fracLen;
    if (Math.abs(power) > 250) return null;
    if (power >= 0) return new Frac(num * (10n ** BigInt(power)), 1n);
    return new Frac(num, 10n ** BigInt(-power));
  }
  return null;
}

export function formatChiPolynomial(chi, varName = 't') {
  const terms = [];
  for (let d = chi.length - 1; d >= 0; d--) {
    const c = chi[d];
    if (!c) continue;
    const v = d === 0 ? '' : d === 1 ? varName : `${varName}^${d}`;
    const absC = Math.abs(c);
    const num = (v && absC === 1) ? '' : String(absC);
    if (!terms.length) terms.push((c < 0 ? '−' : '') + num + v);
    else terms.push((c < 0 ? ' − ' : ' + ') + num + v);
  }
  return terms.join('') || '0';
}

export function normalizeBigNormal(ints) {
  let g = 0n;
  for (const x of ints) {
    const ax = absBig(x);
    if (ax !== 0n) g = g === 0n ? ax : gcdBig(g, ax);
  }
  if (g === 0n) return null;
  let reduced = ints.map((x) => x / g);
  for (const x of reduced) {
    if (x !== 0n) {
      if (x < 0n) reduced = reduced.map((y) => -y);
      break;
    }
  }
  return reduced;
}

export function normalizeIntNormal(ints) {
  if (!ints.every(Number.isSafeInteger)) return null;
  const reduced = normalizeBigNormal(ints.map((x) => BigInt(x)));
  if (!reduced) return null;
  const out = reduced.map((x) => Number(x));
  return out.every(Number.isSafeInteger) ? out : null;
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
      if (!rows[r][j].isZero()) rows[r][j] = rows[r][j].mul(inv);
    }
    for (let i = 0; i < nrows; i++) {
      if (i !== r && !rows[i][c].isZero()) {
        const factor = rows[i][c];
        for (let j = c; j < ncols; j++) {
          if (!rows[r][j].isZero()) rows[i][j] = rows[i][j].sub(factor.mul(rows[r][j]));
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
  // BigInt masks keep distinct labels beyond the 32-bit bitwise limit.
  const bits = normals.map((_, i) => 1n << BigInt(i));
  const flats = [];
  const byKey = new Map();

  function addFlat(rows) {
    const rref = rationalRREF(rows.map((r) => r.map((v) => new Frac(BigInt(v), 1n))), 3);
    const key = rref.rrefRows.map((row) => row.map((f) => f.toString()).join(',')).join(';');
    if (byKey.has(key)) return byKey.get(key);
    let mask = 0n;
    for (let i = 0; i < m; i++) {
      // Check if normal[i] lies in row space of rrefRows
      const test = rref.rrefRows.map((row) => row.slice());
      test.push(normals[i].map((v) => new Frac(BigInt(v), 1n)));
      if (rationalRREF(test, 3).pivots.length === rref.pivots.length) {
        mask |= bits[i];
      }
    }
    const id = flats.length;
    const flat = {
      id,
      rank: rref.pivots.length,
      dim: 3 - rref.pivots.length,
      mask,
      planes: [...Array(m).keys()].filter((i) => mask & bits[i]),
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
      if (f.mask & bits[i]) continue;
      if (f.rank === 3) continue;
      const raw = f.planes.map((idx) => normals[idx]).concat([normals[i]]);
      addFlat(raw);
    }
  }

  flats.sort((a, b) => a.rank - b.rank || Number(a.mask - b.mask));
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

  // The intersection lattice is graded by codimension.
  for (let i = 0; i < flats.length; i++) {
    for (let j = i + 1; j < flats.length; j++) {
      const lo = flats[i], hi = flats[j];
      if (lo.rank + 1 === hi.rank && (lo.mask & hi.mask) === lo.mask) {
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

// Compute exact rank-2 multiarrangement exponents [e1, e2] (e1 <= e2, e1 + e2 = sum w)
// over Q[u, v]. By Ziegler's theorem, every rank-2 multiarrangement is free.
export function computeRank2MultiExponents(normals2d, weights) {
  const byKey = new Map();
  let totalW = 0;
  for (let i = 0; i < normals2d.length; i++) {
    const w = weights ? Math.max(0, Math.trunc(weights[i] ?? 1)) : 1;
    if (w <= 0) continue;
    const norm = normalizeIntNormal([normals2d[i][0], normals2d[i][1], 0]);
    if (!norm || (norm[0] === 0 && norm[1] === 0)) continue;
    const key = `${norm[0]},${norm[1]}`;
    const prev = byKey.get(key);
    if (prev) prev.w += w;
    else byKey.set(key, { a: norm[0], b: norm[1], w });
    totalW += w;
  }
  if (totalW === 0) return [0, 0];
  const lines = [...byKey.values()];

  for (let k = 0; k <= totalW; k++) {
    const nMon = k + 1;
    const nCols = 2 * nMon;
    const rows = [];
    for (const { a, b, w } of lines) {
      const coeffs = [new Frac(BigInt(a), 1n), new Frac(BigInt(b), 1n)];
      if (w > k) {
        // alpha^w | (a*f + b*g) for deg-k f,g <=> a*f + b*g == 0
        for (let mi = 0; mi < nMon; mi++) {
          const row = new Array(nCols).fill(Frac.ZERO);
          if (!coeffs[0].isZero()) row[mi] = coeffs[0];
          if (!coeffs[1].isZero()) row[nMon + mi] = coeffs[1];
          rows.push(row);
        }
        continue;
      }
      const p = a !== 0 ? 0 : 1;
      const o = 1 - p;
      const ct = Frac.ONE.div(coeffs[p]);
      const r = coeffs[o].neg().div(coeffs[p]);
      const sMax = Math.min(w - 1, k);
      for (let s = 0; s <= sMax; s++) {
        const row = new Array(nCols).fill(Frac.ZERO);
        let ctPow = Frac.ONE;
        for (let t = 0; t < s; t++) ctPow = ctPow.mul(ct);
        for (let mi = 0; mi < nMon; mi++) {
          // Monomial u^mi * v^(k - mi)
          const ep = p === 0 ? mi : k - mi;
          if (ep < s) continue;
          let comb = 1n;
          for (let t = 1; t <= s; t++) comb = (comb * BigInt(ep - t + 1)) / BigInt(t);
          let rPow = Frac.ONE;
          for (let t = 0; t < ep - s; t++) rPow = rPow.mul(r);
          const factor = new Frac(comb, 1n).mul(ctPow).mul(rPow);
          for (let comp = 0; comp < 2; comp++) {
            if (coeffs[comp].isZero()) continue;
            const col = comp * nMon + mi;
            row[col] = row[col].add(coeffs[comp].mul(factor));
          }
        }
        if (row.some((v) => !v.isZero())) rows.push(row);
      }
    }
    if (rows.length === 0 || rationalRREF(rows, nCols).pivots.length < nCols) {
      return [k, totalW - k];
    }
  }
  return [totalW, 0];
}

// Compute D(A, m)_k exact basis & minimal generating set up to maxDegree in Q[x,y,z]
export function computeMinimalGenerators3D(normals, maxDegree = 6, multiplicities = null) {
  const m = normals.length;
  const mults = multiplicities
    ? normals.map((_, i) => Math.max(0, Math.trunc(multiplicities[i] ?? 1)))
    : normals.map(() => 1);
  const totalWeight = mults.reduce((a, b) => a + b, 0);
  const hasWeightGt1 = mults.some((w) => w > 1);

  const expsByDeg = [];
  const expIdxByDeg = [];
  for (let d = 0; d <= maxDegree + 1; d++) {
    const exps = homogeneousExponents(d, 3);
    expsByDeg.push(exps);
    const map = new Map();
    exps.forEach((e, idx) => map.set(e.join(','), idx));
    expIdxByDeg.push(map);
  }

  // Precompute weighted tangency constraint matrix M_k for each degree k >= 0
  // enforcing alpha_h^{m_h} | (alpha_h . theta) for each hyperplane h.
  function homogeneousBasisDA(k) {
    const exps = expsByDeg[k];
    const nMon = exps.length;
    const nCols = 3 * nMon;
    const rows = [];

    for (let h = 0; h < m; h++) {
      const mh = mults[h];
      if (mh <= 0) continue;
      const alpha = normals[h];
      // Pick first nonzero coordinate p to eliminate x_p
      const p = alpha.findIndex((v) => v !== 0);
      if (p < 0) continue;
      const ap = new Frac(BigInt(alpha[p]), 1n);

      if (mh > k) {
        // alpha_h^{m_h} | (alpha_h . theta) for deg-k theta <=> alpha_h . theta == 0
        for (let mi = 0; mi < nMon; mi++) {
          const row = new Array(nCols).fill(Frac.ZERO);
          for (let comp = 0; comp < 3; comp++) {
            if (alpha[comp] !== 0) {
              row[comp * nMon + mi] = new Frac(BigInt(alpha[comp]), 1n);
            }
          }
          rows.push(row);
        }
        continue;
      }

      const ct = Frac.ONE.div(ap);
      const others = [0, 1, 2].filter((idx) => idx !== p);
      const ratio0 = new Frac(BigInt(-alpha[others[0]]), 1n).div(ap);
      const ratio1 = new Frac(BigInt(-alpha[others[1]]), 1n).div(ap);

      // Substituting x_p = ct*t + ratio0*x_{o0} + ratio1*x_{o1}
      // Precompute powers of ct and Pascal row powers for (ratio0*x0 + ratio1*x1)^d
      const ctPows = [Frac.ONE];
      for (let s = 1; s < mh && s <= k; s++) ctPows.push(ctPows[s - 1].mul(ct));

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

      const sMax = Math.min(mh - 1, k);
      for (let s = 0; s <= sMax; s++) {
        const eqRows = Array.from({ length: k - s + 1 }, () => new Array(nCols).fill(Frac.ZERO));
        for (let comp = 0; comp < 3; comp++) {
          if (alpha[comp] === 0) continue;
          const acomp = new Frac(BigInt(alpha[comp]), 1n);
          for (let mi = 0; mi < nMon; mi++) {
            const e = exps[mi];
            const ep = e[p];
            if (ep < s) continue;
            const e0 = e[others[0]];
            const rem = ep - s;
            let combS = 1n;
            for (let t = 1; t <= s; t++) combS = (combS * BigInt(ep - t + 1)) / BigInt(t);
            const tFactor = acomp.mul(new Frac(combS, 1n)).mul(ctPows[s]);
            const powCoeffs = binomPow[rem];
            const col = comp * nMon + mi;
            for (let r = 0; r <= rem; r++) {
              const idxOut = e0 + r; // in 0..k-s
              eqRows[idxOut][col] = eqRows[idxOut][col].add(tFactor.mul(powCoeffs[r]));
            }
          }
        }
        for (const row of eqRows) {
          if (row.some((v) => !v.isZero())) rows.push(row);
        }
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

  // Degree 0 basis (constant derivations in D(A, m)_0, e.g. when rank < 3)
  let prevBasis = homogeneousBasisDA(0);
  const minimal = [];
  for (const v of prevBasis) {
    minimal.push({ degree: 0, vec: v, polys: vecToPolys(v, 0) });
  }

  for (let k = 1; totalWeight && k <= maxDegree; k++) {
    const curBasis = homogeneousBasisDA(k);
    const nCols = 3 * expsByDeg[k].length;

    // Submodule generated by D(A, m)_{k-1}
    const genRows = [];
    for (const pv of prevBasis) {
      for (let varIdx = 0; varIdx < 3; varIdx++) {
        genRows.push(shiftVec(pv, k - 1, varIdx));
      }
    }
    const { pivots, rrefRows } = rationalRREF(genRows, nCols);

    // Put Euler field (x, y, z) first at k=1 only for unweighted arrangements (m_h <= 1)
    let euler;
    if (k === 1 && !hasWeightGt1) {
      const idxX = expIdxByDeg[1].get('1,0,0');
      const idxY = expIdxByDeg[1].get('0,1,0');
      const idxZ = expIdxByDeg[1].get('0,0,1');
      const nMon1 = expsByDeg[1].length;
      euler = new Array(nCols).fill(Frac.ZERO);
      euler[0 * nMon1 + idxX] = Frac.ONE;
      euler[1 * nMon1 + idxY] = Frac.ONE;
      euler[2 * nMon1 + idxZ] = Frac.ONE;
    }

    // Extend the row basis in place. Each appended row vanishes at all
    // preceding pivots, so we only need one pass per candidate.
    for (const cand of euler ? [euler, ...curBasis] : curBasis) {
      if (pivots.length === curBasis.length) break;
      const row = cand.slice();
      for (let i = 0; i < pivots.length; i++) {
        const factor = row[pivots[i]];
        if (factor.isZero()) continue;
        for (let j = pivots[i]; j < nCols; j++) {
          if (!rrefRows[i][j].isZero()) row[j] = row[j].sub(factor.mul(rrefRows[i][j]));
        }
      }
      const pivot = row.findIndex(v => !v.isZero());
      if (pivot < 0) continue;
      pivots.push(pivot);
      rrefRows.push(row.map(v => v.isZero() ? v : v.div(row[pivot])));
      minimal.push({ degree: k, vec: cand, polys: vecToPolys(cand, k), isEuler: cand === euler });
    }

    prevBasis = curBasis;
    if (minimal.length === 3 && minimal.reduce((s, g) => s + g.degree, 0) === totalWeight &&
        saitoDiagnostic3D(normals, minimal, mults).isFree) break;
  }

  // In non-essential arrangements there are also constant generators.
  minimal.sort((a, b) => Number(!!b.isEuler) - Number(!!a.isEuler));
  return minimal;
}

// A four-row list can still be truncated. If the scaled cofactors span
// every polynomial of some degree as an ideal, some triple is a local
// basis at every nonzero point. The cofactor relation is then primitive,
// the generated module has depth >= 2 at the origin and is saturated.
// The cutoff only limits the certificate, never asserts a negative.
function certifyFour(cofactors) {
  if (cofactors.some(p => p === null)) return false;
  for (let d = 1; d <= 8; d++) {
    const mons = homogeneousExponents(d);
    const rows = [];
    for (const p of cofactors) {
      if (!p.size) continue;
      for (const exp of homogeneousExponents(d - polyDegree(p))) {
        const product = polyMul(p, new Map([[exp.join(','), Frac.ONE]]));
        rows.push(mons.map(e => product.get(e.join(',')) || Frac.ZERO));
      }
    }
    if (rows.length >= mons.length && rationalRREF(rows, mons.length).pivots.length === mons.length) {
      return true;
    }
  }
  return false;
}

export function saitoDiagnostic3D(normals, minimalGens, multiplicities = null) {
  const mults = multiplicities
    ? normals.map((_, i) => Math.max(0, Math.trunc(multiplicities[i] ?? 1)))
    : normals.map(() => 1);
  const totalWeight = mults.reduce((a, b) => a + b, 0);
  const isWeighted = mults.some((w) => w > 1);

  let Q = polyConst(Frac.ONE);
  for (let i = 0; i < normals.length; i++) {
    const w = mults[i];
    if (w <= 0) continue;
    const lin = polyFromLinear(normals[i]);
    for (let r = 0; r < w; r++) {
      Q = polyMul(Q, lin);
    }
  }
  const degrees = minimalGens.map((g) => g.degree);
  const sumDeg = degrees.reduce((a, b) => a + b, 0);

  if (minimalGens.length === 3 && sumDeg === totalWeight) {
    const M = minimalGens.map((g) => g.polys);
    const det = polyDet3x3(M);
    const quotient = polyDivExact(det, Q);
    const isUnit = quotient !== null && polyDegree(quotient) === 0 && quotient.size > 0;
    return {
      classification: isUnit ? 'free' : 'undetermined',
      isFree: isUnit,
      isSpog: false,
      isWeighted,
      totalWeight,
      degrees,
      sumDeg,
      detQuotient: quotient ? polyToString(quotient) : null,
      scaledMinors: null,
      Q,
      isUnit,
    };
  }

  if (minimalGens.length === 4 && sumDeg >= totalWeight) {
    const cofactors = [];
    for (let omit = 0; omit < 4; omit++) {
      const sub = minimalGens.filter((_, idx) => idx !== omit).map((g) => g.polys);
      let det = polyDet3x3(sub);
      if (omit % 2 === 1) det = polyAdd(new Map(), det, -1);
      cofactors.push(polyDivExact(det, Q));
    }
    const isSpog = cofactors.some(p => p && polyDegree(p) === 1) && certifyFour(cofactors);
    return {
      classification: isSpog ? 'spog' : 'nonfree',
      isFree: false,
      isSpog,
      isWeighted,
      totalWeight,
      degrees,
      sumDeg,
      detQuotient: null,
      scaledMinors: cofactors.map(p => p ? polyToString(p) : '?'),
      Q,
      isUnit: false,
    };
  }

  return {
    classification: minimalGens.length <= 3 ? 'undetermined' : 'nonfree',
    isFree: false,
    isSpog: false,
    isWeighted,
    totalWeight,
    degrees,
    sumDeg,
    detQuotient: null,
    scaledMinors: null,
    Q,
    isUnit: false,
  };
}
