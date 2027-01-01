"""Comparison methods for velocity reconstruction.

Two families that carry the divergence constraint without using the wall
geometry of :mod:`~hyperplane_arrangements.polyhedral_domain`:

* matrix-valued Gaussian kernels whose columns are divergence-free
  (Narcowich and Ward), fitted by ridge regression, optionally with the normal
  velocity penalized at boundary collocation points;
* planar stream-function finite elements ``u = (d_y psi, -d_x psi)`` with
  ``psi`` continuous and cubic on each triangle, regularized by a `C^0`
  interior-penalty form of the `H^2` seminorm (Brenner and Sung).

Both are independent of Sage.  Rows of velocity matrices are ordered by point,
then component.
"""
from __future__ import annotations

import numpy as np

__all__ = ['DivergenceFreeGaussian', 'P3StreamSpace', 'divergence_free_gaussian']


def divergence_free_gaussian(X, Y, shape):
    r"""Block matrix `[\Phi(x_i - y_j)]` of shape ``(len(X) d, len(Y) d)``.

    `\Phi(x) = (\nabla\nabla^{\mathsf T} - \Delta I)\exp(-\beta^2\|x\|^2)` with
    `\beta` = ``shape``.  Every column is a divergence-free field of `x`.
    """
    X, Y = np.atleast_2d(np.asarray(X, dtype=float)), np.atleast_2d(np.asarray(Y, dtype=float))
    d = X.shape[1]
    D = X[:, None, :] - Y[None, :, :]
    r2 = np.sum(D ** 2, axis=2)
    eye = np.eye(d)
    K = 4 * shape ** 4 * (D[..., :, None] * D[..., None, :] - r2[..., None, None] * eye)
    K = (K + 2 * shape ** 2 * (d - 1) * eye) * np.exp(-shape ** 2 * r2)[..., None, None]
    return K.transpose(0, 2, 1, 3).reshape(len(X) * d, len(Y) * d)


class DivergenceFreeGaussian:
    r"""Regression with the divergence-free Gaussian kernel centred at the sites.

    The model is `\xi(x) = \sum_s \Phi(x - x_s) c_s` with one coefficient
    vector `c_s \in \mathbf R^d` per site.  ``gram`` is the matrix
    `G_{st} = \Phi(x_s - x_t)` and ``diagonal`` the value `\Phi_{qq}(0)`,
    the natural unit for a ridge parameter.
    """

    def __init__(self, sites, shape):
        self.sites = np.atleast_2d(np.asarray(sites, dtype=float))
        self.shape = float(shape)
        self.d = self.sites.shape[1]
        self.diagonal = 2 * self.shape ** 2 * (self.d - 1)
        self.gram = divergence_free_gaussian(self.sites, self.sites, self.shape)
        self._eigen = None
        self._normal_equations = None

    def velocity_matrix(self, points):
        """Velocity at the points as a matrix acting on the coefficients."""
        return divergence_free_gaussian(points, self.sites, self.shape)

    def normal_matrix(self, points, normals):
        """Normal velocity at the points for the given unit normals."""
        values = self.velocity_matrix(points).reshape(len(points), self.d, -1)
        return np.einsum('nqj,nq->nj', values, np.asarray(normals, dtype=float))

    def curl_matrix(self, points):
        """Planar curl ``d u_2/dx - d u_1/dy`` at the points."""
        if self.d != 2:
            raise NotImplementedError('the scalar curl is planar')
        X = np.atleast_2d(np.asarray(points, dtype=float))
        D = X[:, None, :] - self.sites[None, :, :]
        r2 = np.sum(D ** 2, axis=2)
        # curl Phi(.) c = -curl(g(|x|^2) c) with Delta exp(-beta^2 |x|^2) = g(|x|^2)
        dg = (8 * self.shape ** 4 - 4 * self.shape ** 6 * r2) * np.exp(-self.shape ** 2 * r2)
        out = np.empty((len(X), len(self.sites), 2))
        out[..., 0] = 2 * dg * D[..., 1]
        out[..., 1] = -2 * dg * D[..., 0]
        return out.reshape(len(X), 2 * len(self.sites))

    def velocity(self, coefficients):
        """The field with the given coefficients, as a function of an ``(N, d)`` array."""
        coefficients = np.asarray(coefficients, dtype=float)
        return lambda points: (self.velocity_matrix(points) @ coefficients).reshape(len(points), self.d)

    def fit(self, targets, ridge):
        r"""Coefficients of `(G + \lambda I)c = b` for every column of ``targets``.

        ``ridge`` is `\lambda > 0`.  The symmetric eigendecomposition of `G` is
        computed once and reused for every ridge parameter.
        """
        if ridge <= 0:
            raise ValueError('the ridge parameter must be positive')
        if self._eigen is None:
            self._eigen = np.linalg.eigh(self.gram)
        w, V = self._eigen
        projected = V.T @ np.asarray(targets, dtype=float)
        weights = np.maximum(w, 0) + ridge
        return V @ (projected / (weights[:, None] if projected.ndim == 2 else weights))

    def fit_boundary_penalized(self, targets, ridge, weight, normal_rows, normal_targets=None,
                               jitter=1e-12):
        r"""Minimize `\|Gc-b\|^2 + \mu\|Cc-g\|^2 + \lambda c^{\mathsf T}Gc`.

        ``normal_rows`` is the matrix `C` of :meth:`normal_matrix` at the
        collocation points, ``normal_targets`` the prescribed normal velocity
        `g` there (zero by default), ``weight`` is `\mu` and ``ridge`` is
        `\lambda \ge 0`.  ``jitter`` times the identity is added to the normal
        equations.  Raises :exc:`numpy.linalg.LinAlgError` if they are singular.
        """
        G, C = self.gram, np.asarray(normal_rows, dtype=float)
        B = np.asarray(targets, dtype=float)
        if (
            self._normal_equations is None
            or self._normal_equations[0].shape != C.shape
            or not np.array_equal(self._normal_equations[0], C)
        ):
            self._normal_equations = (C.copy(), G.T @ G, C.T @ C)
        _, GtG, CtC = self._normal_equations
        rhs = G.T @ B
        if normal_targets is not None:
            g = np.asarray(normal_targets, dtype=float)
            rhs = rhs + weight * (C.T @ (g[:, None] if rhs.ndim == 2 else g))
        M = GtG + weight * CtC + ridge * G + jitter * np.eye(G.shape[0])
        return np.linalg.solve(M, rhs)


# ---------------------------------------------------------------------------
# stream-function finite elements
# ---------------------------------------------------------------------------
# P3 Lagrange nodes on the reference triangle: vertices, two nodes per edge in
# the directions v0->v1, v1->v2, v2->v0, and the centroid.
_NODES = np.array([
    [0, 0], [1, 0], [0, 1],
    [1 / 3, 0], [2 / 3, 0],
    [2 / 3, 1 / 3], [1 / 3, 2 / 3],
    [0, 2 / 3], [0, 1 / 3],
    [1 / 3, 1 / 3],
])
_EDGE_NODES = {0: (0, 1, (3, 4)), 1: (1, 2, (5, 6)), 2: (2, 0, (7, 8))}
_MONOS = [(a, b) for a in range(4) for b in range(4 - a)]
_COEF = np.linalg.inv(np.array([[x ** a * y ** b for a, b in _MONOS] for x, y in _NODES]))


def _reference_derivatives(xi, eta):
    """Gradients and Hessians of the ten reference basis functions at the points."""
    n = len(xi)
    G = np.zeros((n, 10, 2))
    H = np.zeros((n, 10, 2, 2))
    for m, (a, b) in enumerate(_MONOS):
        c = _COEF[m]
        if a >= 1:
            G[:, :, 0] += np.outer(a * xi ** (a - 1) * eta ** b, c)
        if b >= 1:
            G[:, :, 1] += np.outer(b * xi ** a * eta ** (b - 1), c)
        if a >= 2:
            H[:, :, 0, 0] += np.outer(a * (a - 1) * xi ** (a - 2) * eta ** b, c)
        if b >= 2:
            H[:, :, 1, 1] += np.outer(b * (b - 1) * xi ** a * eta ** (b - 2), c)
        if a >= 1 and b >= 1:
            v = np.outer(a * b * xi ** (a - 1) * eta ** (b - 1), c)
            H[:, :, 0, 1] += v
            H[:, :, 1, 0] += v
    return G, H


class P3StreamSpace:
    r"""Velocities `\nabla^\perp\psi` with `\psi` continuous and cubic on each triangle.

    INPUT:

    - ``nodes``, ``triangles`` -- a conforming triangulation.
    - ``boundary_psi`` -- maps an array of boundary points to the prescribed
      values of `\psi`.  They fix the normal velocity on the boundary, exactly
      when the data are cubic along each boundary edge.

    The velocity is piecewise quadratic and exactly divergence-free, with a
    continuous normal component across every edge.  The free unknowns are the
    values of `\psi` at the interior Lagrange nodes.
    """

    def __init__(self, nodes, triangles, boundary_psi):
        from matplotlib.tri import Triangulation

        self.nodes = np.asarray(nodes, dtype=float)
        self.tris = np.asarray(triangles, dtype=int)
        nv = len(self.nodes)
        owners = {}
        for ti, t in enumerate(self.tris):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                owners.setdefault((min(a, b), max(a, b)), []).append(ti)
        self.owners = owners
        edge_index = {edge: i for i, edge in enumerate(sorted(owners))}
        ne = len(edge_index)
        self.ndof = nv + 2 * ne + len(self.tris)
        self.dofs = np.zeros((len(self.tris), 10), dtype=int)
        coords = np.zeros((self.ndof, 2))
        coords[:nv] = self.nodes
        self.J = np.zeros((len(self.tris), 2, 2))
        for ti, t in enumerate(self.tris):
            v = self.nodes[t]
            self.J[ti] = np.column_stack((v[1] - v[0], v[2] - v[0]))
            self.dofs[ti, :3] = t
            for i, j, (n1, n2) in _EDGE_NODES.values():
                a, b = t[i], t[j]
                base = nv + 2 * edge_index[(min(a, b), max(a, b))]
                first, second = (base, base + 1) if a < b else (base + 1, base)
                self.dofs[ti, n1], self.dofs[ti, n2] = first, second
            self.dofs[ti, 9] = nv + 2 * ne + ti
            for loc in range(3, 10):
                coords[self.dofs[ti, loc]] = v[0] + self.J[ti] @ _NODES[loc]
        self.Jinv = np.linalg.inv(self.J)
        self.area = 0.5 * np.abs(np.linalg.det(self.J))
        boundary = set()
        for edge, ts in owners.items():
            if len(ts) == 1:
                base = nv + 2 * edge_index[edge]
                boundary.update([edge[0], edge[1], base, base + 1])
        self.bdofs = np.array(sorted(boundary), dtype=int)
        self.free = np.setdiff1d(np.arange(self.ndof), self.bdofs)
        self.psi_D = np.zeros(self.ndof)
        self.psi_D[self.bdofs] = boundary_psi(coords[self.bdofs])
        self.coords = coords
        self._finder = Triangulation(self.nodes[:, 0], self.nodes[:, 1], self.tris).get_trifinder()

    @property
    def dim(self):
        """Number of free stream-function values."""
        return len(self.free)

    def _local(self, points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        tri = self._finder(pts[:, 0], pts[:, 1])
        # The finder can miss points on the outer boundary; move them inward.
        missed = tri < 0
        if np.any(missed):
            centre = self.nodes.mean(axis=0)
            nudged = pts[missed] + 1e-9 * (centre - pts[missed])
            tri[missed] = self._finder(nudged[:, 0], nudged[:, 1])
        if np.any(tri < 0):
            raise ValueError('point outside the mesh')
        v0 = self.nodes[self.tris[tri, 0]]
        return tri, np.einsum('nij,nj->ni', self.Jinv[tri], pts - v0)

    def velocity_matrix(self, points):
        """Sparse velocity matrix acting on all nodal values of the stream function."""
        import scipy.sparse as sp

        tri, ref = self._local(points)
        G, _ = _reference_derivatives(ref[:, 0], ref[:, 1])
        grad = np.einsum('nji,nlj->nli', self.Jinv[tri], G)     # J^{-T} grad_ref
        n = len(tri)
        cols = self.dofs[tri].ravel()
        rows = np.repeat(2 * np.arange(n), 10)
        data = np.concatenate([grad[:, :, 1].ravel(), -grad[:, :, 0].ravel()])
        return sp.csr_matrix((data, (np.concatenate([rows, rows + 1]),
                                     np.concatenate([cols, cols]))),
                             shape=(2 * n, self.ndof))

    def regularizer(self, sigma=10.0):
        r"""Matrix of `\sum_T\|D^2\psi\|_T^2 + \sum_e(\sigma/h_e)\|[\partial_n\psi]\|_e^2`."""
        import scipy.sparse as sp

        I, J, V = [], [], []

        def add(dofs, local):
            I.append(np.repeat(dofs, len(dofs)))
            J.append(np.tile(dofs, len(dofs)))
            V.append(local.ravel())
        q = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
        _, Hq = _reference_derivatives(q[:, 0], q[:, 1])
        for ti in range(len(self.tris)):
            Ji = self.Jinv[ti]
            Hx = np.einsum('ai,qlab,bj->qlij', Ji, Hq, Ji)       # J^{-T} H J^{-1}
            flat = Hx.reshape(3, 10, 4)
            add(self.dofs[ti], (self.area[ti] / 3) * np.einsum('qlk,qmk->lm', flat, flat))
        g = np.array([0.5 - np.sqrt(0.15), 0.5, 0.5 + np.sqrt(0.15)])
        w = np.array([5, 8, 5]) / 18
        for (a, b), ts in self.owners.items():
            if len(ts) != 2:
                continue
            pa, pb = self.nodes[a], self.nodes[b]
            tangent = (pb - pa) / np.linalg.norm(pb - pa)
            normal = np.array([tangent[1], -tangent[0]])
            pts = pa + g[:, None] * (pb - pa)
            dofs = np.union1d(self.dofs[ts[0]], self.dofs[ts[1]])
            position = {dof: i for i, dof in enumerate(dofs)}
            jump = np.zeros((3, len(dofs)))
            for sign, ti in ((1.0, ts[0]), (-1.0, ts[1])):
                ref = (self.Jinv[ti] @ (pts - self.nodes[self.tris[ti, 0]]).T).T
                Gq, _ = _reference_derivatives(ref[:, 0], ref[:, 1])
                dn = np.einsum('i,ji,qlj->ql', normal, self.Jinv[ti], Gq)
                for loc, dof in enumerate(self.dofs[ti]):
                    jump[:, position[dof]] += sign * dn[:, loc]
            # (sigma / h_e) int_e [d_n psi]^2, where int_e = h_e sum_q w_q
            add(dofs, sigma * np.einsum('q,qi,qj->ij', w, jump, jump))
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))),
                             shape=(self.ndof, self.ndof))

    def fit(self, sites, targets, weights, sigma=10.0):
        r"""Penalized least-squares fits for several regularization weights.

        Minimizes `\sum_s\|u(x_s)-u_s\|^2 + \lambda R(\psi)` over the free
        values, with `R` from :meth:`regularizer`, for each `\lambda` in
        ``weights`` and each column of ``targets``.  Returns a dict mapping
        `\lambda` to the free coefficients, one column per target column.
        """
        import scipy.sparse.linalg as spla

        if getattr(self, '_regularizer_sigma', None) != sigma:
            self._regularizer, self._regularizer_sigma = self.regularizer(sigma), sigma
        R = self._regularizer
        A = self.velocity_matrix(sites)
        free, D = self.free, self.psi_D
        Af = A[:, free]
        B = np.asarray(targets, dtype=float)
        rhs = Af.T @ (B - (A @ D)[:, None])
        Rff, RfD = R[free][:, free], R[free] @ D
        AtA = (Af.T @ Af).tocsc()
        return {lam: spla.splu((AtA + lam * Rff).tocsc()).solve(np.asarray(rhs - lam * RfD[:, None]))
                for lam in weights}

    def evaluate(self, points, coefficients):
        """Velocities at the points, rows (point, component), one column per fit."""
        L = self.velocity_matrix(points)
        return L[:, self.free] @ coefficients + (L @ self.psi_D)[:, None]
