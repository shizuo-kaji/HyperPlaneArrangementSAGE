// Numerical linear algebra (column-scaled SVD / QR / least squares / nullspace)
// and Block Leave-One-Out CV score matching degree_selection.py.

// Thin Jacobi SVD for m x n (m >= n) returning { U, S, V } with U (m x n), S (n), V (n x n)
// Or when m < n, computes SVD on A^T and transposes.
export function svd(A, m, n) {
  if (m === 0 || n === 0) {
    return { U: new Float64Array(0), S: new Float64Array(0), V: new Float64Array(0), m, n };
  }
  if (m < n) {
    const AT = new Float64Array(n * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        AT[j * m + i] = A[i * n + j];
      }
    }
    const res = svd(AT, n, m);
    return { U: res.V, S: res.S, V: res.U, m, n };
  }

  // Copy A into B (m x n), V = I_n
  const B = new Float64Array(A);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1.0;

  // One-sided Jacobi SVD on columns of B
  const eps = 1e-15;
  const maxSweeps = 40;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let converged = true;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let app = 0, aqq = 0, apq = 0;
        for (let i = 0; i < m; i++) {
          const bp = B[i * n + p];
          const bq = B[i * n + q];
          app += bp * bp;
          aqq += bq * bq;
          apq += bp * bq;
        }
        const scale = Math.sqrt(app * aqq);
        if (scale > 0 && Math.abs(apq) > eps * scale) {
          converged = false;
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          for (let i = 0; i < m; i++) {
            const bp = B[i * n + p];
            const bq = B[i * n + q];
            B[i * n + p] = c * bp - s * bq;
            B[i * n + q] = s * bp + c * bq;
          }
          for (let i = 0; i < n; i++) {
            const vp = V[i * n + p];
            const vq = V[i * n + q];
            V[i * n + p] = c * vp - s * vq;
            V[i * n + q] = s * vp + c * vq;
          }
        }
      }
    }
    if (converged) break;
  }

  const S = new Float64Array(n);
  const U = new Float64Array(m * n);
  const order = Array.from({ length: n }, (_, i) => i);
  const norms = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let ss = 0;
    for (let i = 0; i < m; i++) ss += B[i * n + j] * B[i * n + j];
    norms[j] = Math.sqrt(ss);
  }
  order.sort((a, b) => norms[b] - norms[a]);

  const Vsorted = new Float64Array(n * n);
  for (let newJ = 0; newJ < n; newJ++) {
    const oldJ = order[newJ];
    const sig = norms[oldJ];
    S[newJ] = sig;
    if (sig > 1e-30) {
      for (let i = 0; i < m; i++) U[i * n + newJ] = B[i * n + oldJ] / sig;
    }
    for (let i = 0; i < n; i++) Vsorted[i * n + newJ] = V[i * n + oldJ];
  }

  return { U, S, V: Vsorted, m, n };
}

// Orthonormal basis of the right nullspace of C (m x n) via pivoted Householder QR on C^T.
// Returns { Z: Float64Array(n x dim), dim }. Runs in a single O(m n^2) pass (<25 ms at n=360).
export function nullspace(C, m, n, rcond = 1e-10) {
  if (n === 0) return { Z: new Float64Array(0), dim: 0 };
  if (m === 0) {
    const Z = new Float64Array(n * n);
    for (let i = 0; i < n; i++) Z[i * n + i] = 1.0;
    return { Z, dim: n };
  }

  // Row-normalize C and transpose into A (n rows x m cols)
  const A = new Float64Array(n * m);
  for (let i = 0; i < m; i++) {
    let rowNorm = 0;
    for (let j = 0; j < n; j++) {
      const v = C[i * n + j];
      rowNorm += v * v;
    }
    rowNorm = Math.sqrt(rowNorm);
    if (rowNorm > 1e-30) {
      for (let j = 0; j < n; j++) A[j * m + i] = C[i * n + j] / rowNorm;
    }
  }

  // Track column norms of A (which correspond to normalized rows of C)
  const colNormSq = new Float64Array(m);
  for (let col = 0; col < m; col++) {
    let s = 0;
    for (let row = 0; row < n; row++) {
      const v = A[row * m + col];
      s += v * v;
    }
    colNormSq[col] = s;
  }

  // Q stored as n x n (initially identity)
  const Q = new Float64Array(n * n);
  for (let i = 0; i < n; i++) Q[i * n + i] = 1.0;

  let rank = 0;
  let maxNorm = 0;
  const maxRank = Math.min(n, m);

  for (let k = 0; k < maxRank; k++) {
    // Pivot column with largest remaining norm
    let bestCol = k;
    let bestSq = -1;
    for (let col = k; col < m; col++) {
      if (colNormSq[col] > bestSq) {
        bestSq = colNormSq[col];
        bestCol = col;
      }
    }
    const norm = bestSq > 0 ? Math.sqrt(bestSq) : 0;
    if (k === 0) maxNorm = norm;
    if (norm <= Math.max(m, n) * rcond * (maxNorm || 1.0)) break;

    if (bestCol !== k) {
      for (let row = 0; row < n; row++) {
        const tmp = A[row * m + k];
        A[row * m + k] = A[row * m + bestCol];
        A[row * m + bestCol] = tmp;
      }
      colNormSq[bestCol] = colNormSq[k];
      colNormSq[k] = bestSq;
    }

    // Householder vector on A[k:n, k]
    let xNormSq = 0;
    for (let row = k; row < n; row++) {
      const v = A[row * m + k];
      xNormSq += v * v;
    }
    const xNorm = Math.sqrt(xNormSq);
    if (xNorm <= Math.max(m, n) * rcond * (maxNorm || 1.0)) break;

    const x0 = A[k * m + k];
    const alpha = x0 >= 0 ? -xNorm : xNorm;
    const v0 = x0 - alpha;
    // Normalize Householder vector v such that v[0] = 1, beta = 2 / ||v||^2
    let vNormSq = 1.0;
    const v = new Float64Array(n - k);
    v[0] = 1.0;
    for (let row = k + 1; row < n; row++) {
      const val = A[row * m + k] / v0;
      v[row - k] = val;
      vNormSq += val * val;
    }
    const beta = 2.0 / vNormSq;

    // Apply (I - beta v v^T) to remaining columns of A[k:n, k:m]
    for (let col = k; col < m; col++) {
      let dot = 0;
      for (let idx = 0; idx < n - k; idx++) dot += v[idx] * A[(k + idx) * m + col];
      const scale = beta * dot;
      for (let idx = 0; idx < n - k; idx++) A[(k + idx) * m + col] -= scale * v[idx];
    }

    // Update remaining column norms exactly for numerical stability
    for (let col = k + 1; col < m; col++) {
      let s = 0;
      for (let row = k + 1; row < n; row++) {
        const val = A[row * m + col];
        s += val * val;
      }
      colNormSq[col] = s;
    }

    // Accumulate Q <- Q * (I - beta v v^T) on columns k:n
    for (let row = 0; row < n; row++) {
      let dot = 0;
      for (let idx = 0; idx < n - k; idx++) dot += Q[row * n + (k + idx)] * v[idx];
      const scale = beta * dot;
      for (let idx = 0; idx < n - k; idx++) Q[row * n + (k + idx)] -= scale * v[idx];
    }

    rank++;
  }

  const dim = n - rank;
  const Z = new Float64Array(n * dim);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < dim; c++) {
      Z[i * dim + c] = Q[i * n + (rank + c)];
    }
  }
  return { Z, dim };
}

// Column-scaled least squares min ||A c - b||_2, returns { c, S, rank, U, V, scales }
export function leastSquares(A, b, m, n, rcond = 1e-12) {
  if (n === 0) return { c: new Float64Array(0), rank: 0, sMax: 0, sMin: 0 };
  const scales = new Float64Array(n);
  const As = new Float64Array(m * n);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += A[i * n + j] * A[i * n + j];
    s = Math.sqrt(s);
    scales[j] = s > 1e-30 ? s : 1.0;
    for (let i = 0; i < m; i++) As[i * n + j] = A[i * n + j] / scales[j];
  }
  const { U, S, V } = svd(As, m, n);
  const r = S.length; // min(m, n)
  const tol = Math.max(m, n) * rcond * (S[0] || 1.0);
  let rank = 0;
  const utb = new Float64Array(r);
  for (let k = 0; k < r; k++) {
    if (S[k] > tol) {
      rank++;
      let dot = 0;
      for (let i = 0; i < m; i++) dot += U[i * r + k] * b[i];
      utb[k] = dot / S[k];
    }
  }
  const c = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let acc = 0;
    for (let k = 0; k < r; k++) acc += V[j * r + k] * utb[k];
    c[j] = acc / scales[j];
  }
  return { c, rank, sMax: S[0] || 0, sMin: r > 0 ? S[r - 1] : 0, U, S, V, scales };
}

// Minimum-norm SVD fit min ||c||_2 subject to min ||A c - b||_2 WITHOUT column rescaling.
// Because coefficients use bounding-box shifted-Legendre normalization, ||c||_2 measures coefficient norm.
// Optional sRef supplies an unprojected row scale so pure constraint-projection roundoff is treated as zero.
// Returns { c0, rank, nullity, kernelBasis (n x nullity), rmse, residualNorm, sMax }.
export function minNormFit(A, b, m, n, rcond = 1e-10, sRef = 0) {
  if (n === 0) {
    let rss = 0;
    for (let i = 0; i < m; i++) rss += b[i] * b[i];
    return {
      c0: new Float64Array(0),
      rank: 0,
      nullity: 0,
      kernelBasis: new Float64Array(0),
      rmse: m > 0 ? Math.sqrt(rss / m) : 0,
      residualNorm: Math.sqrt(rss),
      sMax: 0,
    };
  }
  if (m === 0) {
    const I = new Float64Array(n * n);
    for (let i = 0; i < n; i++) I[i * n + i] = 1.0;
    return {
      c0: new Float64Array(n),
      rank: 0,
      nullity: n,
      kernelBasis: I,
      rmse: 0,
      residualNorm: 0,
      sMax: 0,
    };
  }

  const { U, S, V } = svd(A, m, n);
  const r = S.length; // min(m, n)
  const sMax = S[0] || 0;
  const effScale = Math.max(sMax, sRef || 0, 1.0);
  const tol = Math.max(m, n) * rcond * effScale;
  let rank = 0;
  const utb = new Float64Array(r);
  for (let k = 0; k < r; k++) {
    if (S[k] > tol) {
      rank++;
      let dot = 0;
      for (let i = 0; i < m; i++) dot += U[i * r + k] * b[i];
      utb[k] = dot / S[k];
    }
  }
  const c0 = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let acc = 0;
    for (let k = 0; k < r; k++) acc += V[j * r + k] * utb[k];
    c0[j] = acc;
  }

  let rss = 0;
  for (let i = 0; i < m; i++) {
    let pred = 0;
    for (let j = 0; j < n; j++) pred += A[i * n + j] * c0[j];
    const d = pred - b[i];
    rss += d * d;
  }
  const residualNorm = Math.sqrt(rss);
  const rmse = Math.sqrt(rss / m);
  const nullity = n - rank;

  // Build kernelBasis from the exact same singular subspace retained above.
  let kernelBasis = new Float64Array(0);
  if (nullity > 0) {
    kernelBasis = new Float64Array(n * nullity);
    // V has shape n x r; if r < n, augment with orthogonal complement via nullspace fallback.
    if (r === n) {
      for (let col = 0; col < nullity; col++) {
        const vk = rank + col;
        let bestAbs = -1;
        let sign = 1;
        for (let row = 0; row < n; row++) {
          const val = V[row * r + vk];
          kernelBasis[row * nullity + col] = val;
          if (Math.abs(val) > bestAbs) {
            bestAbs = Math.abs(val);
            sign = val < 0 ? -1 : 1;
          }
        }
        if (sign < 0) {
          for (let row = 0; row < n; row++) kernelBasis[row * nullity + col] *= -1;
        }
      }
      return { c0, rank, nullity, kernelBasis, rmse, residualNorm, sMax };
    }
    const ns = nullspace(A, m, n, sRef > sMax ? rcond * (sRef / Math.max(sMax, 1e-30)) : rcond);
    kernelBasis = ns.Z;
    const cols = ns.dim;
    for (let col = 0; col < cols; col++) {
      let bestAbs = -1;
      let sign = 1;
      for (let row = 0; row < n; row++) {
        const val = kernelBasis[row * cols + col];
        const av = Math.abs(val);
        if (av > bestAbs) {
          bestAbs = av;
          sign = val < 0 ? -1 : 1;
        }
      }
      if (sign < 0) {
        for (let row = 0; row < n; row++) kernelBasis[row * cols + col] *= -1;
      }
    }
    return { c0, rank: n - cols, nullity: cols, kernelBasis, rmse, residualNorm, sMax };
  }

  return { c0, rank, nullity: 0, kernelBasis, rmse, residualNorm, sMax };
}

// Matrix multiply C (m x k) = A (m x n) * B (n x k)
export function matMul(A, B, m, n, k) {
  const C = new Float64Array(m * k);
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < n; p++) {
      const a = A[i * n + p];
      if (a === 0) continue;
      for (let j = 0; j < k; j++) {
        C[i * k + j] += a * B[p * k + j];
      }
    }
  }
  return C;
}

export function matVec(A, x, m, n) {
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += A[i * n + j] * x[j];
    y[i] = s;
  }
  return y;
}

// Block leave-one-out CV score (degree_selection.py):
// For each site i (block of d rows), compute e_i = (I_d - H_ii)^{-1} (b_i - (A c)_i), return mean ||e_i||^2
export function blockLooScore(A, b, numSites, d, dim) {
  if (dim === 0 || dim >= numSites * d) return Infinity;
  const m = numSites * d;
  const ls = leastSquares(A, b, m, dim);
  if (ls.rank < dim) return Infinity;
  const pred = matVec(A, ls.c, m, dim);
  const { U, S } = ls;
  const tol = Math.max(m, dim) * 1e-12 * (S[0] || 1.0);
  // H = Q Q^T where columns of Q are active columns of U (m x dim)
  const activeCols = [];
  for (let k = 0; k < S.length; k++) {
    if (S[k] > tol) activeCols.push(k);
  }
  const r = S.length;

  let mse = 0;
  for (let site = 0; site < numSites; site++) {
    const base = site * d;
    // Build M = I_d - H_{site, site} (d x d, d is 2 or 3)
    const M = Array.from({ length: d }, (_, a) => new Array(d).fill(0));
    const res = new Array(d).fill(0);
    for (let a = 0; a < d; a++) {
      M[a][a] = 1.0;
      res[a] = b[base + a] - pred[base + a];
      for (let bb = 0; bb < d; bb++) {
        let h = 0;
        for (const k of activeCols) {
          h += U[(base + a) * r + k] * U[(base + bb) * r + k];
        }
        M[a][bb] -= h;
      }
    }
    // Solve d x d linear system M e = res (d = 2 or 3)
    let e;
    if (d === 2) {
      const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
      if (Math.abs(det) < 1e-11) return Infinity;
      e = [
        (M[1][1] * res[0] - M[0][1] * res[1]) / det,
        (-M[1][0] * res[0] + M[0][0] * res[1]) / det,
      ];
    } else if (d === 3) {
      const e0 = solve3x3(M, res);
      if (!e0) return Infinity;
      e = e0;
    } else {
      return Infinity;
    }
    for (let a = 0; a < d; a++) mse += e[a] * e[a];
  }
  return mse / numSites;
}

function solve3x3(M, b) {
  const [a, e, i] = [M[0][0], M[0][1], M[0][2]];
  const [d, f, g] = [M[1][0], M[1][1], M[1][2]];
  const [h, j, k] = [M[2][0], M[2][1], M[2][2]];
  const A00 = f * k - g * j, A01 = -(d * k - g * h), A02 = d * j - f * h;
  const det = a * A00 + e * A01 + i * A02;
  if (Math.abs(det) < 1e-11) return null;
  const x0 = (b[0] * A00 + b[1] * (j * i - e * k) + b[2] * (e * g - i * f)) / det;
  const x1 = (b[0] * A01 + b[1] * (a * k - i * h) + b[2] * (i * d - a * g)) / det;
  const x2 = (b[0] * A02 + b[1] * (e * h - a * j) + b[2] * (a * f - e * d)) / det;
  return [x0, x1, x2];
}
