"""Locally scaled Legendre coordinates for fitting on bounded planar cells."""

from math import comb
from operator import index

import numpy as np
from numpy.polynomial.legendre import legder, legval, legvander
from scipy.linalg import svd

from .fit import FitReport, _observation_blocks, _solve_design


def _nodes(vertices, count, *, chebyshev=False):
    if len(vertices) == 1:
        return vertices
    t = ((1 - np.cos(np.pi * (np.arange(count) + 0.5) / count)) / 2
         if chebyshev else np.linspace(0.0, 1.0, count))
    return vertices[0] + t[:, None] * (vertices[1] - vertices[0])


class LocalLegendreField:
    """Planar polynomial pieces stored in the coordinates used for the fit."""

    def __init__(self, complex_, degree):
        if complex_.d != 2 or any(not cell.polyhedron.is_compact() for cell in complex_.cells):
            raise ValueError('local Legendre fitting requires bounded planar polygons')
        self.complex = complex_
        self.degree = index(degree)
        if self.degree < 0:
            raise ValueError('degree must be nonnegative')
        powers = [(i, j) for i in range(self.degree + 1) for j in range(self.degree - i + 1)]
        self._i, self._j = np.asarray(powers).T
        self.coefficients = np.zeros((len(complex_.cells), 2, len(powers)))
        self._centres, self._scales, self._exterior = [], [], []
        for c, cell in enumerate(complex_.cells):
            vertices = cell.polyhedron.vertices_list()
            coordinates = np.asarray(vertices, dtype=float)
            lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
            self._centres.append((hi + lo) / 2)
            self._scales.append((hi - lo) / 2)
            for i in cell.exterior:
                a, b, offset = cell.facets.row(i)
                edge = np.asarray([p for p in vertices if a*p[0] + b*p[1] + offset == 0],
                                  dtype=float)
                normal = np.asarray([a, b], dtype=float)
                self._exterior.append((c, edge, normal / np.linalg.norm(normal)))
        self._interfaces = [(c, d, np.asarray(face.vertices_list(), dtype=float))
                            for c, d, face in complex_.interior_faces()]

    def basis_values(self, cell, points, derivative=(0, 0)):
        """Local Legendre basis (or its indicated derivative) at a batch of points."""
        scaled = (np.asarray(points, dtype=float) - self._centres[cell]) / self._scales[cell]
        tables = []
        for axis, order in enumerate(derivative):
            if order == 0:
                values = legvander(scaled[:, axis], self.degree)
            elif order > self.degree:
                values = np.zeros((len(points), self.degree + 1))
            else:
                polys = legder(np.eye(self.degree + 1), m=order)
                values = legval(scaled[:, axis], polys).T / self._scales[cell][axis]**order
            tables.append(values)
        return tables[0][:, self._i] * tables[1][:, self._j]

    def evaluate(self, points, derivative=(0, 0), *, cell=None):
        """Evaluate the velocity or a partial derivative; outside values are NaN.

        Set cell to select a one-sided derivative on an interface.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        derivative = tuple(index(o) for o in derivative)
        if len(derivative) != 2 or min(derivative) < 0:
            raise ValueError('derivative must contain two nonnegative orders')
        if cell is None:
            owner = self.complex.cells_containing(pts)
        else:
            cell = index(cell)
            if not 0 <= cell < len(self.complex.cells):
                raise ValueError('invalid cell index')
            owner = np.array([cell if cell in self.complex.incident_cells(p) else -1 for p in pts])
        out = np.full((len(pts), 2), np.nan)
        for c in np.unique(owner[owner >= 0]):
            mask = owner == c
            out[mask] = self.basis_values(c, pts[mask], derivative) @ self.coefficients[c].T
        return out

    def vorticity(self, points, *, cell=None):
        """Evaluate scalar vorticity ``dv/dx - du/dy``."""
        return (self.evaluate(points, (1, 0), cell=cell)[:, 1]
                - self.evaluate(points, (0, 1), cell=cell)[:, 0])

    def divergence(self, points, *, cell=None):
        """Evaluate divergence ``du/dx + dv/dy``."""
        return (self.evaluate(points, (1, 0), cell=cell)[:, 0]
                + self.evaluate(points, (0, 1), cell=cell)[:, 1])

    def _owners(self, points, cells):
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        owner = (self.complex.cells_containing(pts) if cells is None
                 else np.broadcast_to(np.asarray(cells, dtype=int), (len(pts),)))
        if np.any(owner < 0) or np.any(owner >= len(self.complex.cells)):
            raise ValueError('every point needs a cell of the decomposition')
        return pts, owner

    def velocity_matrix(self, points, cells=None):
        """Velocity at the points as a matrix acting on the flattened coefficients.

        Rows are ordered by point, then component; columns follow
        ``coefficients.ravel()``.  ``cells`` selects the piece used at each
        point; by default it is a cell containing the point.
        """
        pts, owner = self._owners(points, cells)
        out = np.zeros((len(pts), 2, *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            values = self.basis_values(c, pts[mask])
            for q in range(2):
                out[mask, q, c, q] = values
        return out.reshape(2 * len(pts), self.coefficients.size)

    def curl_matrix(self, points, cells=None):
        """Planar curl ``d u_2/dx - d u_1/dy`` at the points, one row per point."""
        pts, owner = self._owners(points, cells)
        out = np.zeros((len(pts), *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            out[mask, c, 1] = self.basis_values(c, pts[mask], (1, 0))
            out[mask, c, 0] = -self.basis_values(c, pts[mask], (0, 1))
        return out.reshape(len(pts), self.coefficients.size)

    def divergence_matrix(self, points, cells=None):
        """Divergence ``d u_1/dx + d u_2/dy`` at the points, one row per point."""
        pts, owner = self._owners(points, cells)
        out = np.zeros((len(pts), *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            out[mask, c, 0] = self.basis_values(c, pts[mask], (1, 0))
            out[mask, c, 1] = self.basis_values(c, pts[mask], (0, 1))
        return out.reshape(len(pts), self.coefficients.size)

    def normal_matrix(self, points, normals, cells=None):
        """Normal velocity at the points for the given unit normals."""
        pts, owner = self._owners(points, cells)
        normals = np.asarray(normals, dtype=float)
        out = np.zeros((len(pts), *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            values = self.basis_values(c, pts[mask])
            for q in range(2):
                out[mask, c, q] = values * normals[mask, q:q + 1]
        return out.reshape(len(pts), self.coefficients.size)

    def boundary_nodes(self, samples_per_facet=40):
        """Points, outward unit normals and owning cells on the exterior edges.

        These are the equally spaced nodes used by :meth:`boundary_leakage`.
        """
        points, normals, owners = [], [], []
        for c, edge, normal in self._exterior:
            nodes = _nodes(edge, samples_per_facet)
            points.append(nodes)
            normals.append(np.repeat(normal[None, :], len(nodes), axis=0))
            owners.append(np.full(len(nodes), c))
        return np.vstack(points), np.vstack(normals), np.concatenate(owners)

    def boundary_leakage(self, samples_per_facet=40):
        """Maximum absolute normal velocity sampled per exterior edge."""
        return np.array([np.max(np.abs(self.basis_values(c, _nodes(edge, samples_per_facet))
                                       @ self.coefficients[c].T @ normal))
                         for c, edge, normal in self._exterior])

    def smoothness_profile(self, max_order=3, samples_per_face=25):
        """Maximum component jump for each derivative order through max_order."""
        profile = np.zeros(index(max_order) + 1)
        for c, d, face in self._interfaces:
            pts = _nodes(face, samples_per_face)
            for order in range(len(profile)):
                for a in range(order + 1):
                    alpha = (a, order - a)
                    jump = (self.basis_values(c, pts, alpha) @ self.coefficients[c].T
                            - self.basis_values(d, pts, alpha) @ self.coefficients[d].T)
                    profile[order] = max(profile[order], np.max(np.abs(jump)))
        return profile

    def constraint_matrix(self, smoothness, *, tangency=True):
        """Rows enforcing exterior tangency and interface matching through this order.

        With ``tangency=False`` only the matching rows are returned. Their
        kernel is the space of piecewise fields with no condition on the walls.
        """
        width = self.coefficients.size
        blocks = []
        def block(count):
            return np.zeros((count, *self.coefficients.shape))

        for c, edge, normal in (self._exterior if tangency else ()):
            pts = _nodes(edge, self.degree + 1, chebyshev=True)
            rows = block(len(pts))
            rows[:, c] = self.basis_values(c, pts)[:, None, :] * normal[None, :, None]
            blocks.append(rows.reshape(len(pts), width))

        for c, d, face in self._interfaces:
            for order in range(min(smoothness, self.degree) + 1):
                pts = _nodes(face, self.degree - order + 1, chebyshev=True)
                # On an edge the normal derivative determines the remaining
                # Taylor coefficient along the edge. At a vertex retain the
                # entire derivative tensor at this order.
                if len(face) == 2:
                    tangent = face[1] - face[0]
                    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
                    weights = [[(a, comb(order, a) * normal[0]**a * normal[1]**(order-a))
                                for a in range(order + 1)]]
                else:
                    weights = [[(a, 1)] for a in range(order + 1)]
                for terms in weights:
                    left = sum(w * self.basis_values(c, pts, (a, order-a)) for a, w in terms)
                    right = sum(w * self.basis_values(d, pts, (a, order-a)) for a, w in terms)
                    for q in range(2):
                        rows = block(len(pts))
                        rows[:, c, q], rows[:, d, q] = left, -right
                        blocks.append(rows.reshape(len(pts), width))

        if not blocks:
            return np.zeros((0, width))
        constraints = np.vstack(blocks)
        return constraints / np.linalg.norm(constraints, axis=1)[:, None]


def _monomial_to_legendre(degree):
    """Rational matrix ``C`` with ``t^i = sum_n C[i, n] P_n(t)``."""
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ

    rows = [[QQ(1)] + [QQ(0)] * degree]
    if degree >= 1:
        rows.append([QQ(0), QQ(1)] + [QQ(0)] * (degree - 1))
    for n in range(1, degree):
        # (n + 1) P_{n+1} = (2n + 1) t P_n - n P_{n-1}
        following = [QQ(0)] * (degree + 1)
        for i in range(degree):
            following[i + 1] += QQ(2 * n + 1) * rows[n][i] / (n + 1)
        for i in range(degree + 1):
            following[i] -= QQ(n) * rows[n - 1][i] / (n + 1)
        rows.append(following)
    return matrix(QQ, rows).inverse()


def _axis_map(degree, centre, scale, to_legendre):
    """``G[p, n]``: coefficient of ``P_n(t)`` in ``x^p`` for ``x = centre + scale t``."""
    from sage.arith.misc import binomial
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ

    shift = matrix(QQ, degree + 1, degree + 1)
    for p in range(degree + 1):
        for i in range(p + 1):
            shift[p, i] = binomial(p, i) * centre ** (p - i) * scale ** i
    return shift * to_legendre


def _divergence_kernel(basis, cells):
    """Exact combinations of piecewise fields with zero divergence on every cell."""
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ

    columns = []
    for field in basis:
        terms = {}
        for c in range(cells):
            x, y = field[c][0].parent().gens()[:2]
            divergence = field[c][0].derivative(x) + field[c][1].derivative(y)
            for exps, coeff in divergence.dict().items():
                terms[(c, *(int(e) for e in exps))] = coeff
        columns.append(terms)
    keys = sorted({key for terms in columns for key in terms})
    index = {key: i for i, key in enumerate(keys)}
    D = matrix(QQ, len(keys), len(columns), sparse=True)
    for j, terms in enumerate(columns):
        for key, coeff in terms.items():
            D[index[key], j] = coeff
    if D.nrows() == 0:
        return matrix.identity(QQ, len(columns))
    return D.right_kernel_matrix()


def exact_legendre_basis(complex_, degree, *, smoothness=0, constraint=None,
                         method='syzygy', prec=256):
    """Orthonormal basis of the exact model space in local Legendre coordinates.

    The space of ``complex_.basis(degree, method=method, smoothness=smoothness)``
    is computed over the rationals, optionally restricted by ``constraint``
    (such as ``'divergence-free'``, ``'curl-free'``, ``'harmonic'``, or a
    callable).  Each exact field is rewritten in the scaled Legendre coordinates
    of :class:`LocalLegendreField`, and the exact coefficient rows are replaced
    by an orthonormal basis of their span
    (:func:`~hyperplane_arrangements.coefficient_model.orthonormal_rowspace`).

    Returns ``(Z, dimension)``.  The columns of ``Z`` are coefficient vectors in
    the layout of ``LocalLegendreField.coefficients.ravel()``, so
    ``field.velocity_matrix(points) @ Z`` is a design matrix of the space.
    """
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ

    from .coefficient_model import orthonormal_rowspace

    degree, smoothness = index(degree), index(smoothness)
    if complex_.d != 2 or any(not cell.polyhedron.is_compact() for cell in complex_.cells):
        raise ValueError('local Legendre coordinates require bounded planar polygons')
    powers = [(i, j) for i in range(degree + 1) for j in range(degree - i + 1)]
    width = len(complex_.cells) * 2 * len(powers)
    if constraint in (None, 'tangential', 'divergence-free'):
        basis = complex_.basis(degree, method=method, smoothness=smoothness)
    else:
        basis = complex_.basis(degree, method=method, smoothness=smoothness, constraint=constraint)
    if not basis:
        return np.zeros((width, 0)), 0

    to_legendre = _monomial_to_legendre(degree)
    maps = []
    for cell in complex_.cells:
        vertices = [[QQ(x) for x in v] for v in cell.polyhedron.vertices_list()]
        lo = [min(v[a] for v in vertices) for a in range(2)]
        hi = [max(v[a] for v in vertices) for a in range(2)]
        maps.append([_axis_map(degree, (lo[a] + hi[a]) / 2, (hi[a] - lo[a]) / 2, to_legendre)
                     for a in range(2)])
    rows = []
    for field in basis:
        coefficients = []
        for c, (Gx, Gy) in enumerate(maps):
            for q in range(2):
                monomial = matrix(QQ, degree + 1, degree + 1)
                for exps, coeff in field[c][q].dict().items():
                    if any(int(e) for e in exps[2:]):
                        raise ValueError('the homogenizing variable must not occur')
                    monomial[int(exps[0]), int(exps[1])] += coeff
                legendre = Gx.transpose() * monomial * Gy
                coefficients.extend(legendre[i, j] for i, j in powers)
        rows.append(coefficients)
    M = matrix(QQ, rows)
    if constraint == 'divergence-free':
        kernel = _divergence_kernel(basis, len(complex_.cells))
        if kernel.nrows() == 0:
            return np.zeros((width, 0)), 0
        M = kernel * M
    return orthonormal_rowspace(M, prec), M.nrows()


def fit_legendre(complex_, data, degree, *, smoothness=0):
    """Fit velocities in local Legendre coordinates on bounded planar polygons.

    Each wall trace and each normal derivative trace is evaluated at enough
    Chebyshev nodes to determine its polynomial. The numerical nullity of the
    resulting constraint matrix is checked against the exact model dimension.
    The minimum-norm fit uses an orthonormal basis of that kernel. Returns a
    FitReport with the fitted field and numerical design ranks.
    """
    smoothness = index(smoothness)
    if smoothness < 0:
        raise ValueError('smoothness must be nonnegative')
    field = LocalLegendreField(complex_, degree)
    observations, target, _ = _observation_blocks(complex_, data, smoothness, ())
    constraints = field.constraint_matrix(smoothness)
    _, singular, vh = svd(constraints, full_matrices=constraints.shape[0] < constraints.shape[1])
    tolerance = np.finfo(float).eps * max(constraints.shape) * singular[0]
    rank = np.count_nonzero(singular > tolerance)
    kernel = vh[rank:].T
    dimension = complex_.dimension(degree, smoothness=smoothness)
    if kernel.shape[1] != dimension:
        raise np.linalg.LinAlgError(f'numerical constraint nullity {kernel.shape[1]} '
                                    f'differs from exact dimension {dimension}')

    local_kernel = kernel.reshape(*field.coefficients.shape, dimension)
    design = np.empty((len(target), dimension))
    for (cell, _), group in observations.items():
        starts, points = zip(*group)
        basis = field.basis_values(cell, np.asarray(points, dtype=float))
        for q in range(2):
            design[np.asarray(starts) + q] = basis @ local_kernel[cell, q]
    coefficients, _, rank, augmented = _solve_design(design, target, False)
    field.coefficients[:] = (kernel @ coefficients).reshape(field.coefficients.shape)
    # Compute the residual in the returned local coordinates as well.
    residual = 0.0
    targets_by_site = np.asarray(target, dtype=float).reshape(-1, 2)
    for (cell, _), group in observations.items():
        starts, points = zip(*group)
        values = field.basis_values(cell, np.asarray(points, dtype=float)) @ field.coefficients[cell].T
        observed = targets_by_site[np.asarray(starts) // 2]
        residual += float(np.sum((values - observed)**2))
    return FitReport(degree, dimension, rank, augmented, residual, field, False)
