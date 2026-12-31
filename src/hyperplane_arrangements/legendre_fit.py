"""Locally scaled Legendre coordinates for fitting on bounded planar cells."""

from collections.abc import Mapping
from copy import copy
from math import comb
from operator import index

import numpy as np
from numpy.polynomial.legendre import legder, legval, legvander
from scipy.linalg import svd

from .fit import FitReport, InterpolationData, _observation_blocks


def _planar_points(points):
    """Normalize a single site or a batch, including the empty batch."""
    pts = np.asarray(points, dtype=float)
    if pts.shape == (0,):
        return pts.reshape(0, 2)
    pts = np.atleast_2d(pts)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError('expected planar points with two coordinates')
    return pts


def _nodes(vertices, count, *, chebyshev=False):
    if len(vertices) == 1:
        return vertices
    t = ((1 - np.cos(np.pi * (np.arange(count) + 0.5) / count)) / 2
         if chebyshev else np.linspace(0.0, 1.0, count))
    return vertices[0] + t[:, None] * (vertices[1] - vertices[0])


class LocalLegendreField:
    r"""
    Planar polynomial pieces stored in the coordinates used for the fit.

    INPUT:

    - ``complex_`` -- a complex of bounded planar polygons

    - ``degree`` -- nonnegative polynomial degree

    OUTPUT: A field with initially zero coefficients indexed by piece, velocity
    component and polynomial basis index.

    EXAMPLES::

        sage: from hyperplane_arrangements import LocalLegendreField, l_shape
        sage: F = LocalLegendreField(l_shape(), 1)
        sage: F.coefficients.shape
        (3, 2, 3)
    """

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
        r"""
        Local Legendre basis (or its indicated derivative) at a batch of points.

        INPUT:

        - ``cell`` -- piece index

        - ``points`` -- planar evaluation points, one per row

        - ``derivative`` -- two nonnegative derivative orders (default: ``(0,
          0)``)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.basis_values(0, [(0,0)]).shape
            (1, 3)
        """
        derivative = tuple(index(o) for o in derivative)
        if len(derivative) != 2 or min(derivative) < 0:
            raise ValueError('derivative must contain two nonnegative orders')
        scaled = (_planar_points(points) - self._centres[cell]) / self._scales[cell]
        tables = []
        for axis, order in enumerate(derivative):
            if order == 0:
                values = legvander(scaled[:, axis], self.degree)
            elif order > self.degree:
                values = np.zeros((len(scaled), self.degree + 1))
            else:
                polys = legder(np.eye(self.degree + 1), m=order)
                values = legval(scaled[:, axis], polys).T / self._scales[cell][axis]**order
            tables.append(values)
        return tables[0][:, self._i] * tables[1][:, self._j]

    def evaluate(self, points, derivative=(0, 0), *, cell=None):
        r"""
        Evaluate the velocity or a partial derivative; outside values are NaN.

        Set cell to select a one-sided derivative on an interface.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``derivative`` -- two nonnegative derivative orders (default: ``(0,
          0)``)

        - ``cell`` -- piece index for a one-sided value (default: use point
          location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.evaluate([(0,0)]).tolist()
            [[0.0, 0.0]]
        """
        pts = _planar_points(points)
        derivative = tuple(index(o) for o in derivative)
        if len(derivative) != 2 or min(derivative) < 0:
            raise ValueError('derivative must contain two nonnegative orders')
        if cell is None:
            owner = self.complex.cells_containing(pts)
        else:
            cell = index(cell)
            if not 0 <= cell < len(self.complex.cells):
                raise ValueError('invalid cell index')
            owner = np.where(self.complex._cell_slack(cell, pts) <= 1e-9, cell, -1)
        out = np.full((len(pts), 2), np.nan)
        for c in np.unique(owner[owner >= 0]):
            mask = owner == c
            out[mask] = self.basis_values(c, pts[mask], derivative) @ self.coefficients[c].T
        return out

    def vorticity(self, points, *, cell=None):
        r"""
        Evaluate scalar vorticity ``dv/dx - du/dy``.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``cell`` -- piece index for a one-sided value (default: use point
          location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.vorticity([(0,0)]).tolist()
            [0.0]
        """
        return (self.evaluate(points, (1, 0), cell=cell)[:, 1]
                - self.evaluate(points, (0, 1), cell=cell)[:, 0])

    def divergence(self, points, *, cell=None):
        r"""
        Evaluate divergence ``du/dx + dv/dy``.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``cell`` -- piece index for a one-sided value (default: use point
          location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.divergence([(0,0)]).tolist()
            [0.0]
        """
        return (self.evaluate(points, (1, 0), cell=cell)[:, 0]
                + self.evaluate(points, (0, 1), cell=cell)[:, 1])

    def _owners(self, points, cells):
        pts = _planar_points(points)
        owner = (self.complex.cells_containing(pts) if cells is None
                 else np.broadcast_to(np.asarray(cells, dtype=int), (len(pts),)))
        if np.any(owner < 0) or np.any(owner >= len(self.complex.cells)):
            raise ValueError('every point needs a cell of the decomposition')
        return pts, owner

    def velocity_matrix(self, points, cells=None):
        r"""
        Velocity at the points as a matrix acting on the flattened coefficients.

        Rows are ordered by point, then component; columns follow
        ``coefficients.ravel()``.  ``cells`` selects the piece used at each
        point; by default it is a cell containing the point.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``cells`` -- piece indices (default: use point location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.velocity_matrix([(0,0)]).shape
            (2, 18)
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
        r"""
        Planar curl ``d u_2/dx - d u_1/dy`` at the points, one row per point.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``cells`` -- piece indices (default: use point location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.curl_matrix([(0,0)]).shape
            (1, 18)
        """
        pts, owner = self._owners(points, cells)
        out = np.zeros((len(pts), *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            out[mask, c, 1] = self.basis_values(c, pts[mask], (1, 0))
            out[mask, c, 0] = -self.basis_values(c, pts[mask], (0, 1))
        return out.reshape(len(pts), self.coefficients.size)

    def divergence_matrix(self, points, cells=None):
        r"""
        Divergence ``d u_1/dx + d u_2/dy`` at the points, one row per point.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``cells`` -- piece indices (default: use point location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.divergence_matrix([(0,0)]).shape
            (1, 18)
        """
        pts, owner = self._owners(points, cells)
        out = np.zeros((len(pts), *self.coefficients.shape))
        for c in np.unique(owner):
            mask = owner == c
            out[mask, c, 0] = self.basis_values(c, pts[mask], (1, 0))
            out[mask, c, 1] = self.basis_values(c, pts[mask], (0, 1))
        return out.reshape(len(pts), self.coefficients.size)

    def normal_matrix(self, points, normals, cells=None):
        r"""
        Normal velocity at the points for the given unit normals.

        INPUT:

        - ``points`` -- planar evaluation points, one per row

        - ``normals`` -- one unit normal per point

        - ``cells`` -- piece indices (default: use point location)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.normal_matrix([(0,0)], [(1,0)]).shape
            (1, 18)
        """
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
        r"""
        Points, outward unit normals and owning cells on the exterior edges.

        These are the equally spaced nodes used by :meth:`boundary_leakage`.

        INPUT:

        - ``samples_per_facet`` -- number of points on each exterior edge
          (default: 40)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.boundary_nodes(2)[0].shape
            (16, 2)
        """
        points, normals, owners = [], [], []
        for c, edge, normal in self._exterior:
            nodes = _nodes(edge, samples_per_facet)
            points.append(nodes)
            normals.append(np.repeat(normal[None, :], len(nodes), axis=0))
            owners.append(np.full(len(nodes), c))
        return np.vstack(points), np.vstack(normals), np.concatenate(owners)

    def boundary_leakage(self, samples_per_facet=40):
        r"""
        Maximum absolute normal velocity sampled per exterior edge.

        INPUT:

        - ``samples_per_facet`` -- number of points on each exterior edge
          (default: 40)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.boundary_leakage().shape
            (8,)
        """
        return np.array([np.max(np.abs(self.basis_values(c, _nodes(edge, samples_per_facet))
                                       @ self.coefficients[c].T @ normal))
                         for c, edge, normal in self._exterior])

    def smoothness_profile(self, max_order=3, samples_per_face=25):
        r"""
        Maximum component jump for each derivative order through max_order.

        INPUT:

        - ``max_order`` -- highest derivative order (default: 3)

        - ``samples_per_face`` -- number of samples per interface (default: 25)

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.smoothness_profile(2).tolist()
            [0.0, 0.0, 0.0]
        """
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

    def _differential_rows(self, constraint):
        """Impose a polynomial identity by equating local Legendre coefficients."""
        if constraint in (None, 'tangential'):
            return
        if constraint not in ('divergence-free', 'curl-free', 'harmonic'):
            raise ValueError("expected 'tangential', 'divergence-free', 'curl-free' or 'harmonic'")
        order = 2 if constraint == 'harmonic' else 1
        if self.degree < order:
            return
        # D[a, b] is the P_a coefficient of the indicated derivative of P_b.
        # In a tensor product the exponent of the untouched axis is fixed.
        D = legder(np.eye(self.degree + 1), m=order)
        keep = self._i + self._j <= self.degree - order
        i, j = self._i[keep, None], self._j[keep, None]
        dx = D[i, self._i] * (j == self._j)
        dy = D[j, self._j] * (i == self._i)
        for cell, (sx, sy) in enumerate(self._scales):
            X, Y = dx / sx**order, dy / sy**order
            if constraint == 'harmonic':
                for q in range(2):
                    rows = np.zeros((len(i), *self.coefficients.shape))
                    rows[:, cell, q] = X + Y
                    yield rows.reshape(len(i), -1)
            else:
                rows = np.zeros((len(i), *self.coefficients.shape))
                if constraint == 'divergence-free':
                    rows[:, cell, 0], rows[:, cell, 1] = X, Y
                else:
                    rows[:, cell, 0], rows[:, cell, 1] = -Y, X
                yield rows.reshape(len(i), -1)

    def constraint_matrix(self, smoothness, *, tangency=True, constraint=None):
        r"""
        Rows enforcing exterior tangency and interface matching through this order.

        With ``tangency=False`` the boundary rows are omitted. Optional
        differential identities are imposed on each cell by comparing
        Legendre coefficients.

        INPUT:

        - ``smoothness`` -- order of matching derivatives

        - ``tangency`` -- enforce zero normal velocity on the boundary (default:
          ``True``)

        - ``constraint`` -- ``None`` (default) or ``'tangential'`` for no
          differential restriction, or ``'divergence-free'``, ``'curl-free'``
          or ``'harmonic'``

        EXAMPLES::

            sage: from hyperplane_arrangements import LocalLegendreField, l_shape
            sage: F = LocalLegendreField(l_shape(), 1)
            sage: F.constraint_matrix(0).shape
            (26, 18)
        """
        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be nonnegative')
        width = self.coefficients.size
        blocks = list(self._differential_rows(constraint))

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


def _orthonormal_blocks(M, prec):
    """Split the exact support graph before forming high-precision projectors."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .coefficient_model import orthonormal_rowspace

    # Rows from distinct components use disjoint coefficient coordinates.
    # For example, tangency on rectangular cells decouples u from v.
    n, width = M.dimensions()
    entries = np.asarray(M.nonzero_positions(), dtype=np.intp)
    graph = coo_matrix((np.ones(len(entries), dtype=bool),
                        (entries[:, 0], n + entries[:, 1])), shape=(n + width, n + width))
    _, labels = connected_components(graph, directed=False)
    blocks = np.unique(labels[:n])
    if len(blocks) == 1:
        return orthonormal_rowspace(M, prec)
    Z = np.zeros((width, n))
    for block in blocks:
        rows = np.flatnonzero(labels[:n] == block)
        columns = np.flatnonzero(labels[n:] == block)
        part = M.matrix_from_rows_and_columns(rows.tolist(), columns.tolist())
        Z[np.ix_(columns, rows)] = orthonormal_rowspace(part, prec)
    return Z


def exact_legendre_basis(complex_, degree, *, smoothness=0, constraint=None,
                         method='syzygy', prec=256):
    r"""
    Orthonormal basis of the exact model space in local Legendre coordinates.

    The space of ``complex_.basis(degree, method=method, smoothness=smoothness)``
    is computed over the rationals, optionally restricted by ``constraint``
    (such as ``'divergence-free'``, ``'curl-free'``, ``'harmonic'``, or a
    callable).  Each exact field is rewritten in the scaled Legendre coordinates
    of :class:`LocalLegendreField`, and the exact coefficient rows are replaced
    by an orthonormal basis of their span. Disjoint sets of coefficient
    coordinates are orthonormalized separately by
    :func:`~hyperplane_arrangements.coefficient_model.orthonormal_rowspace`
    when the support graph splits. Column orientations can differ between
    basis constructions.

    Returns ``(Z, dimension)``.  The columns of ``Z`` are coefficient vectors in
    the layout of ``LocalLegendreField.coefficients.ravel()``, so
    ``field.velocity_matrix(points) @ Z`` is a design matrix of the space.

    INPUT:

    - ``complex_`` -- a complex of bounded planar polygons

    - ``degree`` -- nonnegative polynomial degree

    - ``smoothness`` -- order of matching derivatives (default: 0)

    - ``constraint`` -- differential constraint (default: ``None``)

    - ``method`` -- exact basis construction (default: ``'syzygy'``)

    - ``prec`` -- precision in bits for orthonormalization (default: 256)

    EXAMPLES::

        sage: from hyperplane_arrangements import l_shape
        sage: from hyperplane_arrangements.legendre_fit import exact_legendre_basis
        sage: Z, d = exact_legendre_basis(l_shape(), 2)
        sage: Z.shape, d
        ((36, 6), 6)
    """
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ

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
    zero_block = [QQ.zero()] * len(powers)
    for field in basis:
        coefficients = []
        for c, (Gx, Gy) in enumerate(maps):
            for q in range(2):
                if not field[c][q]:
                    coefficients.extend(zero_block)
                    continue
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
    return _orthonormal_blocks(M, prec), M.nrows()


def _constraint_kernel(field, smoothness, constraint):
    """Compute the numerical kernel and independently check its exact dimension."""
    rows = field.constraint_matrix(smoothness, constraint=constraint)
    _, singular, vh = svd(rows, full_matrices=rows.shape[0] < rows.shape[1])
    tolerance = np.finfo(float).eps * max(rows.shape) * singular.max(initial=0)
    rank = np.count_nonzero(singular > tolerance)
    kernel = vh[rank:].T
    dimension = field.complex.dimension(field.degree, smoothness=smoothness,
                                        constraint=constraint)
    if kernel.shape[1] != dimension:
        raise np.linalg.LinAlgError(f'numerical constraint nullity {kernel.shape[1]} '
                                    f'differs from exact dimension {dimension}')
    return kernel


class LegendreFitPlan:
    r"""
    Reuse a minimum-norm least-squares factorization at fixed observation sites.

    INPUT:

    - ``complex_`` -- a complex of bounded planar polygons

    - ``points`` -- `n` velocity sites, in observation order, including repeats

    - ``degree`` -- nonnegative total degree bound on each cell

    - ``smoothness`` -- matching order (default: `0`)

    - ``constraint`` -- ``None`` (default), ``'tangential'``, ``'divergence-free'``,
      ``'curl-free'`` or ``'harmonic'``

    - ``vorticity_points`` -- `m` planar curl sites (default: empty)

    - ``vorticity_cells`` -- one cell index or ``None`` per curl site
      (default: all ``None``). A side is required on a `C^0` interface.

    OUTPUT:

    A reusable plan with the exact model ``dimension`` and the numerical
    observation ``rank``. The numerical constraint nullity must equal the
    exact dimension. The observation matrix is factored once by a thin
    singular value decomposition. Each fit returns independent coefficients
    in a :class:`LocalLegendreField`.

    EXAMPLES::

        sage: from hyperplane_arrangements import LegendreFitPlan, l_shape
        sage: plan = LegendreFitPlan(l_shape(), [(1, 1/2)], 2)
        sage: plan.dimension, plan.rank
        (6, 2)
        sage: r = plan.fit([(1, 0)])
        sage: r.interpolates, r.exact
        (True, False)
    """

    def __init__(self, complex_, points, degree, *, smoothness=0, constraint=None,
                 vorticity_points=(), vorticity_cells=None):
        self.degree = index(degree)
        self.smoothness = index(smoothness)
        if self.smoothness < 0:
            raise ValueError('smoothness must be nonnegative')
        self._field = LocalLegendreField(complex_, self.degree)
        points = list(points)
        curls = list(vorticity_points)
        self._n, self._m = len(points), len(curls)
        sides = [None] * self._m if vorticity_cells is None else list(vorticity_cells)
        if len(sides) != self._m:
            raise ValueError('each vorticity point must have one cell index or None')
        # Use the same exact incidence and one-sided trace rules as ordinary fits.
        data = InterpolationData(points, [(0, 0)] * self._n)
        observations, _, _ = _observation_blocks(
            complex_, data, self.smoothness, ((p, 0, c) for p, c in zip(curls, sides)))
        kernel = _constraint_kernel(self._field, self.smoothness, constraint)
        self.dimension = kernel.shape[1]
        local = kernel.reshape(*self._field.coefficients.shape, self.dimension)
        design = np.empty((2 * self._n + self._m, self.dimension), order='F')
        self._blocks = []
        scale = 0.0
        for (cell, kind), group in observations.items():
            starts, sites = zip(*group)
            rows = np.asarray(starts)
            if kind == 'velocity':
                A = self._field.basis_values(cell, sites)
                B = None
                for q in range(2):
                    design[rows + q] = A @ local[cell, q]
            else:
                A = -self._field.basis_values(cell, sites, (0, 1))
                B = self._field.basis_values(cell, sites, (1, 0))
                if constraint == 'curl-free':
                    # This observation is identically zero on the model.
                    # Projecting numerically would amplify kernel roundoff
                    # by the inverse cell diameter. Keep the actual
                    # derivative rows for measuring the returned field's SSE.
                    design[rows] = 0
                    self._blocks.append((cell, rows, A, B))
                    continue
                design[rows] = A @ local[cell, 0] + B @ local[cell, 1]
            self._blocks.append((cell, rows, A, B))
            scale = max(scale, np.linalg.norm(A, axis=1).max())
            if B is not None:
                scale = max(scale, np.linalg.norm(B, axis=1).max())

        if design.size:
            U, singular, vh = svd(design, full_matrices=False, overwrite_a=True)
        else:
            U, singular, vh = design[:, :0], np.empty(0), design[:0, :]
        self._cutoff = np.finfo(float).eps * max(design.shape)
        # A corner velocity can vanish on the whole model. Do not invert
        # roundoff in the projected rows.
        tolerance = max(self._cutoff * singular.max(initial=0),
                        np.finfo(float).eps * kernel.shape[0] * scale)
        self.rank = int(np.count_nonzero(singular > tolerance))
        self._singular = singular[:self.rank]
        self._left = U if self.rank == U.shape[1] else U[:, :self.rank].copy()
        self._right = kernel @ vh[:self.rank].T

    def fit(self, velocities, *, vorticity=()):
        r"""
        Fit one observation vector at the sites of this plan.

        INPUT:

        - ``velocities`` -- an `n` by `2` array of planar velocities

        - ``vorticity`` -- `m` scalar curl values (default: empty)

        OUTPUT:

        A numerical :class:`~hyperplane_arrangements.fit.FitReport`.

        EXAMPLES::

            sage: from hyperplane_arrangements import LegendreFitPlan, l_shape
            sage: plan = LegendreFitPlan(l_shape(), [(1, 1/2)], 2)
            sage: plan.fit([(1, 0)]).residual < 1e-20
            True
        """
        return self.fit_many([velocities], vorticity=[vorticity])[0]

    def fit_many(self, velocities, *, vorticity=()):
        r"""
        Fit several data sets together, in the supplied order.

        INPUT:

        - ``velocities`` -- array of shape `(b,n,2)` for `b` sets of velocities

        - ``vorticity`` -- array of shape `(b,m)` (default: empty)

        OUTPUT:

        A list of `b` numerical :class:`~hyperplane_arrangements.fit.FitReport`
        objects. The residual is the sum of squared errors in both kinds
        of observation, evaluated using the returned local coefficients.

        EXAMPLES::

            sage: from hyperplane_arrangements import LegendreFitPlan, l_shape
            sage: plan = LegendreFitPlan(l_shape(), [(1, 1/2)], 2)
            sage: fits = plan.fit_many([[(1, 0)], [(0, 1)]])
            sage: [r.interpolates for r in fits]
            [True, True]
        """
        velocities = np.asarray(velocities, dtype=float)
        curls = np.asarray(vorticity, dtype=float)
        if velocities.ndim == 2 and velocities.shape[1] == self._n == 0:
            velocities = velocities.reshape(len(velocities), 0, 2)
        if velocities.ndim != 3 or velocities.shape[1:] != (self._n, 2):
            raise ValueError(f'expected velocities of shape (batch, {self._n}, 2)')
        batch = len(velocities)
        if curls.shape == (0,) and self._m == 0:
            curls = np.empty((batch, 0))
        if curls.shape != (batch, self._m):
            raise ValueError(f'expected vorticity of shape (batch, {self._m})')
        targets = np.hstack((velocities.reshape(batch, 2 * self._n), curls)).T
        if not np.isfinite(targets).all():
            raise ValueError('observation values must be finite')
        projected = self._left.T @ targets
        weights = projected / self._singular[:, None]
        coefficients = (self._right @ weights).reshape(*self._field.coefficients.shape, batch)
        error = -targets
        for cell, rows, A, B in self._blocks:
            u, v = coefficients[cell]
            if B is None:
                error[rows] += A @ u
                error[rows + 1] += A @ v
            else:
                error[rows] += A @ u + B @ v
        norms = np.linalg.norm(error, axis=0)
        scales = np.linalg.norm(targets, axis=0) + (
            self._singular.max(initial=0) * np.linalg.norm(weights, axis=0))
        # Test membership in the observation space before converting back
        # to local coefficients. Near a corner large cancelling terms in
        # the reconstructed field can swamp the consistency tolerance.
        # The reported SSE still measures the field actually returned.
        distances = np.linalg.norm(targets - self._left @ projected, axis=0)
        inconsistent = (self.rank < len(targets)) & (distances > self._cutoff * scales)
        reports = []
        for j in range(batch):
            field = copy(self._field)
            field.coefficients = coefficients[..., j].copy()
            reports.append(FitReport(self.degree, self.dimension, self.rank,
                                     self.rank + int(inconsistent[j]), float(norms[j]**2),
                                     field, False))
        return reports


def fit_legendre(complex_, data, degree, *, smoothness=0, constraint=None, vorticity=()):
    r"""
    Fit velocities and planar curl in local Legendre coordinates.

    Each wall trace and normal derivative trace is evaluated at enough
    Chebyshev nodes to determine its polynomial. Differential identities
    are imposed in coefficient space. The numerical constraint nullity is
    checked against the exact dimension before fitting.

    INPUT:

    - ``complex_`` -- a complex of bounded planar polygons

    - ``degree`` -- nonnegative polynomial degree

    - ``data`` -- point and velocity pairs or an observation object

    - ``smoothness`` -- order of matching derivatives (default: 0)

    - ``constraint`` -- ``None`` (default), ``'tangential'``, ``'divergence-free'``,
      ``'curl-free'`` or ``'harmonic'``

    - ``vorticity`` -- mapping or iterable of ``(point, omega)`` or
      ``(point, omega, cell)`` observations (default: empty)

    OUTPUT:

    A numerical :class:`~hyperplane_arrangements.fit.FitReport`. For several
    observations at the same sites use :class:`LegendreFitPlan`.

    EXAMPLES::

        sage: from hyperplane_arrangements import l_shape
        sage: from hyperplane_arrangements.legendre_fit import fit_legendre
        sage: result = fit_legendre(l_shape(), [((0,0),(0,0))], 2)
        sage: result.dimension
        6
    """
    data = InterpolationData.from_pairs(data)
    observations = vorticity.items() if isinstance(vorticity, Mapping) else vorticity
    points, values, cells = [], [], []
    for row in observations:
        if len(row) not in (2, 3):
            raise ValueError('expected (point, vorticity) or (point, vorticity, cell)')
        points.append(row[0])
        values.append(row[1])
        cells.append(row[2] if len(row) == 3 else None)
    plan = LegendreFitPlan(complex_, data.points, degree, smoothness=smoothness,
                           constraint=constraint, vorticity_points=points, vorticity_cells=cells)
    return plan.fit(data.velocities, vorticity=values)
