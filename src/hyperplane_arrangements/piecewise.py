r"""
Piecewise polynomial vector fields on polyhedral complexes

Decompose a domain into convex cells `P_c` meeting face to face.
A velocity may cross an interior facet. On every exterior facet
it must be tangent. Let `V_{c,k}` be the local space of such
fields of degree at most `k`. If cell `c` has no exterior facets,
all polynomial fields of this degree are allowed.

For a pair of cells with common face `F_{cc'}` let `I(F_{cc'})`
denote the ideal of its affine hull. The matching map for
continuous piecewise fields is

.. MATH::

    \Gamma_k:\bigoplus_c V_{c,k}\longrightarrow
    \bigoplus_{c<c'}[(R/I(F_{cc'}))_{\leq k}]^d,\qquad
    (\xi_c)_c\mapsto(\xi_c-\xi_{c'}\bmod I(F_{cc'}))_{c<c'}.

The sum on the right uses all nonempty faces, including shared
vertices. :meth:`PolyhedralComplex.basis` constructs the kernel.
For `C^r` matching in characteristic zero, replace each ideal by its
`(r+1)`-st power, as in :meth:`PolyhedralComplex.gluing_matrix`.

EXAMPLES:

At the midpoint of an interior edge of an L-shaped domain there
are two incident cells. A horizontal velocity can cross that edge::

    sage: from hyperplane_arrangements import l_shape
    sage: X = l_shape()
    sage: p = (1, 1/2)
    sage: X.incident_cells(p), X.is_compatible([(p, (1, 0))])
    ((0, 1), True)
    sage: r = X.fit([(p, (1, 0))], 2)
    sage: r.row()
    (2, 6, 2, 2)
    sage: r.field.interface_mismatch() < 1e-10
    True

Increasing the order of matching shrinks this space::

    sage: [X.dimension(2, smoothness=r) for r in (0, 1)]
    [6, 2]

.. SEEALSO::

    :mod:`hyperplane_arrangements.polyhedral_domain`,
    :mod:`hyperplane_arrangements.fit`
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from operator import index
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sage.matrix.constructor import matrix, zero_matrix
from sage.misc.cachefunc import cached_method
from sage.modules.free_module_element import vector
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.infinity import infinity
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .polyhedral_domain import (
    ConvexPolyhedralDomain,
    _sample_facet,
    _to_field,
)
from .field_tools import _rng, coefficient_table, evaluate_terms, monomial_exponents as _monomial_exponents
from .fit import (FitReport, InterpolationData, _exact_scalar_in_field, _fit_basis, _is_exact_scalar,
                  _project_velocity, _velocity_residual_floor)
from .vector_field import VectorField, VectorFieldModule
from ._piecewise_linear import matching_kernel, matching_nullity

__all__ = [
    'PolyhedralComplex',
    'PiecewiseField',
    'l_shape',
    'square_annulus',
    'irregular_annulus',
    'plus_shape',
]


# ----------------------------------------------------------------------------
@dataclass
class _Cell:
    """One convex cell, split into its exterior and interior facets."""

    index: int
    polyhedron: object                     # a Sage Polyhedron
    facets: object                         # all facet rows, m x (d+1)
    exterior: Tuple[int, ...]
    domain: ConvexPolyhedralDomain         # the exterior facets only

    def vertices(self) -> List[Tuple[float, ...]]:
        return [tuple(float(c) for c in v) for v in self.polyhedron.vertices_list()]


class PiecewiseField(SageObject):
    r"""
    A sequence of polynomial fields indexed by the cells of a complex.

    INPUT:

    - ``complex_`` -- a :class:`PolyhedralComplex`

    - ``fields`` -- one vector field per cell, in cell order

    Indexing retrieves the local field. The constructor stores the given
    pieces without checking their traces. Use :meth:`PolyhedralComplex.basis`
    or :meth:`PolyhedralComplex.fit` to enforce the matching conditions.
    :meth:`interface_mismatch` measures the jumps of a given field.

    EXAMPLES::

        sage: from hyperplane_arrangements import l_shape
        sage: X = l_shape()
        sage: g = X.basis(2)[0]
        sage: len(g), len(g[0])
        (3, 2)
        sage: g.interface_mismatch() < 1e-12
        True
    """

    __hash__ = object.__hash__

    def __init__(self, complex_: 'PolyhedralComplex', fields: Sequence[VectorField]):
        self.complex = complex_
        self.fields = list(fields)
        if len(self.fields) != len(complex_.cells) or any(len(g) != complex_.d for g in self.fields):
            raise ValueError('expected one spatial vector field per cell')
        # A constant VectorField can have ZZ or a scalar field as its ring.
        # Give it the spatial variables needed for derivative evaluation.
        for c, g in enumerate(self.fields):
            S = complex_.cells[c].domain.S
            if g.S is not S and len(g) and not hasattr(g[0], 'monomial_coefficients'):
                self.fields[c] = VectorField(g.v, S)

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, item):
        return self.fields[item]

    def __iter__(self):
        return iter(self.fields)

    def evaluate(self, points) -> np.ndarray:
        r"""
        Evaluate the velocity at one point or an array of ``points``.

        OUTPUT:

        A NumPy array of shape `(n,d)`. Points outside the domain give
        ``nan`` in every component. At an interface use one incident
        cell as in :meth:`PolyhedralComplex.cells_containing`. The value
        is independent of this choice for continuous fields.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2)[0]
            sage: import numpy as np
            sage: u = g.evaluate([(1/2, 1/2), (3/2, 3/2)])
            sage: u.shape, np.isnan(u).all(axis=1).tolist()
            ((2, 2), [False, True])
        """
        return self._batch(points, lambda local, d: local, width=self.complex.d)

    def evaluate_exact(self, point, *, cell=None):
        r"""
        Evaluate a velocity at a single site over the coefficient field.

        INPUT:

        - ``point`` -- a point in the complex. Floating inputs are lifted
          using their binary values.

        - ``cell`` -- optional index of an incident cell. By default all
          incident traces must agree at the site.

        OUTPUT:

        A list of the exact velocity components. Raise ``ValueError`` for
        points outside the complex or incompatible traces.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: p = (1, 1/2)
            sage: f = X.lagrange_interpolant([(p, (1, 0))], local=True)
            sage: f.evaluate_exact(p)
            [1, 0]
        """
        X = self.complex
        if not X.K.is_exact():
            raise ValueError('exact evaluation requires an exact coefficient field')
        p = tuple(_exact_scalar_in_field(value, X.K) for value in point)
        incident = X.incident_cells(p)
        if not incident:
            raise ValueError('point is outside the complex')
        if cell is not None:
            cell = index(cell)
            if cell not in incident:
                raise ValueError('cell does not contain the point')
            incident = (cell,)
        value = None
        for c in incident:
            domain = X.cells[c].domain
            if not domain._has_exact_coefficients(self[c]):
                raise ValueError('exact evaluation requires exact coefficients')
            trace = domain.evaluate_exact(self[c], p)
            if value is not None and value != trace:
                raise ValueError('the traces disagree here, specify a cell')
            value = trace
        return value

    def _batch(self, points, select, cell=None, *, width=1) -> np.ndarray:
        d = self.complex.d
        pts = self.complex._points_array(points)
        if cell is None:
            owner = self.complex.cells_containing(pts)
        else:
            cell = index(cell)
            if not 0 <= cell < len(self.fields):
                raise ValueError('cell index is outside the complex')
            owner = np.where(self.complex._cell_slack(cell, pts) <= 1e-9, cell, -1)
        out = np.full((pts.shape[0], width), np.nan, dtype=float)
        for c in range(len(self.fields)):
            mask = owner == c
            if not mask.any():
                continue
            block = pts[mask]
            for q, polynomial in enumerate(select(self.fields[c], d)):
                out[mask, q] = evaluate_terms(coefficient_table(polynomial, d), block)
        return out

    def interface_orders(self):
        r"""
        Return the exact order of matching at each nonempty shared face.

        OUTPUT:

        A dictionary indexed by pairs of cell indices. The value is `-1`
        for a discontinuity, `r` for agreement through order `r` but not
        `r+1`, and ``+Infinity`` for identical polynomial pieces.

        ALGORITHM:

        Use coordinates on the affine hull of the face completed by
        transverse variables. The least transverse degree of a nonzero
        term in the jump is its order of vanishing. This also handles
        contacts at vertices and unbounded faces. The coefficient field
        and the fields must be exact and of characteristic zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import PolyhedralComplex, PiecewiseField, VectorField
            sage: X = PolyhedralComplex([[(0,), (1,)], [(1,), (2,)]])
            sage: P = X.cells[0].domain
            sage: x, = P.x
            sage: f = PiecewiseField(X, [VectorField([(x-1)^3], P.S), VectorField([0], P.S)])
            sage: f.interface_orders()
            {(0, 1): 2}
        """
        X = self.complex
        if not X.K.is_exact() or X.K.characteristic() or any(
                not ConvexPolyhedralDomain._has_exact_coefficients(g) for g in self):
            raise ValueError('interface orders require exact coefficients in characteristic zero')
        S = X.cells[0].domain.S
        pieces = self._chart_pieces()
        orders = {}
        for c, other, face in X.interior_faces():
            jump = [u - v for u, v in zip(pieces[c], pieces[other])]
            order = infinity
            if any(jump):
                origin, directions = X._affine_hull(face)
                r = len(directions)
                # Use an invertible frame on the entire ambient space.
                # The final cone coordinate is always specialized to one.
                t = S.gens()[:X.d]
                images = [S(origin[q]) + sum(w[q]*t[i] for i, w in enumerate(directions))
                          for q in range(X.d)]
                for i, axis in enumerate(X._transverse_axes(directions)):
                    images[axis] += t[r+i]
                phi = S.hom(images + [S.one()], S)
                for component in jump:
                    for e in phi(component).monomial_coefficients():
                        order = min(order, sum(e[r:X.d]) - 1)
            orders[c, other] = order
        return orders

    def _chart_pieces(self):
        """Identify spatial variables by position, including for custom bases."""
        S = self.complex.cells[0].domain.S
        pieces = []
        for field in self:
            if field.S is S:
                pieces.append(field)
            else:
                if field.S.ngens() not in (self.complex.d, self.complex.d + 1):
                    raise ValueError('expected spatial variables and an optional cone coordinate')
                variables = S.gens()[:field.S.ngens()]
                pieces.append([f(*variables) for f in field])
        return pieces

    def is_smooth(self, order=0) -> bool:
        r"""
        Test exactly whether all pieces agree through the given order.

        Use :meth:`interface_orders` to locate any failure. Disconnected
        cells impose no matching conditions.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: all(f.is_smooth(1) for f in X.basis(2, smoothness=1))
            True
        """
        order = index(order)
        if order < 0:
            raise ValueError('order must be nonnegative')
        return all(r >= order for r in self.interface_orders().values())

    def interface_mismatch(self, samples_per_face: int = 40, seed=None,
                           order: int = 0) -> float:
        r"""
        Return the largest sampled jump across a shared face.

        For ``order=0`` compare values. For positive ``order`` compare
        all partial derivatives of that order. For details on sampling,
        including ``samples_per_face`` and ``seed``, see
        :meth:`PolyhedralComplex.interface_mismatch`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: p = (1, 1/2)
            sage: obs = [(p, 2, 0), (p, -2, 1)]
            sage: g = X.fit([], 2, vorticity=obs).field
            sage: g.interface_mismatch() < 1e-10
            True
            sage: g.interface_mismatch(order=1) > 1
            True
        """
        return self.complex.interface_mismatch(self, samples_per_face, seed=seed, order=order)

    def smoothness_profile(self, max_order: int = 3, samples_per_face: int = 25,
                           seed=None) -> List[float]:
        r"""
        Return sampled jumps in orders zero through ``max_order``.

        Use ``samples_per_face`` and ``seed`` as in
        :meth:`interface_mismatch`. Vanishing sampled jumps are a
        diagnostic. A polynomial field may be smoother than the matching
        order required of its basis.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2, smoothness=1)[0]
            sage: jumps = g.smoothness_profile(max_order=2)
            sage: len(jumps), max(jumps[:2]) < 1e-10
            (3, True)
        """
        max_order = index(max_order)
        if max_order < 0:
            raise ValueError('max_order must be nonnegative')
        return [self.interface_mismatch(samples_per_face, seed=seed, order=r)
                for r in range(max_order + 1)]

    def vorticity(self, points, *, cell=None) -> np.ndarray:
        r"""
        Evaluate the planar scalar vorticity `v_x-u_y` at ``points``.

        The result is a one-dimensional NumPy array. At a `C^0`
        interface derivatives may have different traces. Specify ``cell``
        to use its trace, with ``nan`` outside that cell. The default
        chooses a cell as in :meth:`evaluate`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: p = (1, 1/2)
            sage: obs = [(p, 2, 0), (p, -2, 1)]
            sage: g = X.fit([], 2, vorticity=obs).field
            sage: w = [float(g.vorticity(p, cell=i)[0]) for i in (0, 1)]
            sage: max(abs(w[0] - 2), abs(w[1] + 2)) < 1e-10
            True
        """
        if self.complex.d != 2:
            raise NotImplementedError('scalar vorticity is planar only')
        return self._batch(points, lambda local, _d: [local.curl()], cell=cell)[:, 0]

    def divergence(self, points, *, cell=None) -> np.ndarray:
        r"""
        Evaluate cellwise divergence at ``points``.

        Return a one-dimensional NumPy array. The optional ``cell``
        index selects a one-sided trace as in :meth:`vorticity`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(3, constraint='divergence-free')[0]
            sage: g.divergence([(1/2, 1/2), (1, 1/2)]).tolist()
            [0.0, 0.0]
        """
        return self._batch(points, lambda local, _d: [local.divergence()], cell=cell)[:, 0]

    def boundary_leakage(self, samples_per_facet: int = 120, seed=None) -> np.ndarray:
        r"""
        Sample the absolute normal velocity on every exterior facet.

        The arguments ``samples_per_facet`` and ``seed`` are passed to
        :meth:`PolyhedralComplex.boundary_leakage`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2)[0]
            sage: leak = g.boundary_leakage(samples_per_facet=5)
            sage: len(leak), bool(leak.max() < 1e-10)
            (40, True)
        """
        return self.complex.boundary_leakage(self, samples_per_facet, seed=seed)

    def _repr_(self) -> str:
        """Describe the cells and the polynomial degrees of their fields."""
        degrees = [int(f.degree()) if any(c != 0 for c in f) else -1 for f in self.fields]
        return f'Piecewise field on {len(self.fields)} cells, local degrees {degrees}'


# ----------------------------------------------------------------------------
class PolyhedralComplex(SageObject):
    r"""
    A face-to-face decomposition into full-dimensional convex cells.

    INPUT:

    - ``cells`` -- nonempty iterable of vertex lists, Sage polyhedra
      or their interiors in the same ambient space. Matching and
      boundary observations use their closures.

    - ``base_field`` -- coefficient field (default: ``QQ``). An exact
      field preserves the ranks of the matching equations.

    Cell indices start at zero in input order. Each pair of cells must
    be disjoint or meet along a full face of each. An intersection of
    dimension `d-1` makes the corresponding facets interior. Every
    other facet carries a tangency condition. Shared faces of any
    dimension impose matching conditions.

    EXAMPLES::

        sage: from hyperplane_arrangements import PolyhedralComplex
        sage: lower = [(0, 0), (1, 0), (0, 1)]
        sage: upper = [(1, 0), (1, 1), (0, 1)]
        sage: X = PolyhedralComplex([lower, upper])
        sage: len(X.exterior_facets()), X.incident_cells((1/2, 1/2))
        (4, (0, 1))

    TESTS::

        sage: from hyperplane_arrangements import PolyhedralComplex
        sage: triangle = [(0, 0), (1, 0), (0, 1)]
        sage: PolyhedralComplex([triangle, triangle])
        Traceback (most recent call last):
        ...
        ValueError: cells 0 and 1 have overlapping interiors
    """

    __hash__ = object.__hash__

    def __init__(self, cells, *, base_field=QQ):
        from sage.geometry.polyhedron.constructor import Polyhedron

        self.K = base_field
        polyhedra = []
        for cell in cells:
            if hasattr(cell, 'closure'):
                cell = cell.closure()
            if hasattr(cell, 'Hrepresentation'):
                polyhedra.append(cell)
            else:
                polyhedra.append(Polyhedron(vertices=[[_to_field(c, base_field) for c in v]
                                                      for v in cell], base_ring=base_field))
        if not polyhedra:
            raise ValueError('a decomposition needs at least one cell')
        dims = {p.ambient_dim() for p in polyhedra}
        if len(dims) != 1:
            raise ValueError('all cells must live in the same ambient space')
        self.d = dims.pop()
        for p in polyhedra:
            if p.dim() != self.d:
                raise ValueError('every cell must be full-dimensional')

        self._faces = []
        self._interfaces = []
        interior = [set() for _ in polyhedra]
        for c, c2 in itertools.combinations(range(len(polyhedra)), 2):
            left, right = polyhedra[c], polyhedra[c2]
            shared = left.intersection(right)
            if shared.is_empty():
                continue
            if shared.dim() == self.d:
                raise ValueError(f'cells {c} and {c2} have overlapping interiors')
            point = shared.representative_point()
            active = self._face_facets(left, right, point)
            active2 = self._face_facets(right, left, point)
            self._faces.append((c, c2, shared))
            if shared.dim() == self.d - 1:
                i, = active
                j, = active2
                interior[c].add(i)
                interior[c2].add(j)
                self._interfaces.append((c, c2, i, j))

        self.cells: List[_Cell] = []
        facet_rows = [self._facet_rows(p) for p in polyhedra]
        for c, (poly, rows) in enumerate(zip(polyhedra, facet_rows)):
            exterior = tuple(i for i in range(rows.nrows()) if i not in interior[c])
            if exterior:
                domain = ConvexPolyhedralDomain([list(rows.row(i)) for i in exterior],
                                                base_field=base_field)
            else:
                domain = ConvexPolyhedralDomain.whole_space(self.d, base_field=base_field)
            domain._vertices = [] if poly.n_lines() else [tuple(v) for v in poly.vertices_list()]
            self.cells.append(_Cell(c, poly, rows, exterior, domain))

        self._basis_cache: Dict[Tuple[int, str, int, Optional[str]], List[PiecewiseField]] = {}
        self._dimension_cache = {}
        # Float copies of the facet rows.  ``cell_containing`` is called once per
        # plotted grid point, and converting Sage rationals inside that loop was
        # costing more than every polynomial evaluation put together.
        self._facet_normals = [
            np.asarray([[float(cell.facets[i, q]) for q in range(self.d)]
                        for i in range(cell.facets.nrows())], dtype=float)
            for cell in self.cells]
        self._facet_offsets = [
            np.asarray([float(cell.facets[i, self.d])
                        for i in range(cell.facets.nrows())], dtype=float)
            for cell in self.cells]

    # -- construction helpers ---------------------------------------------
    def _facet_rows(self, polyhedron):
        r"""Facet rows `(\alpha, \ell)` with `\langle\alpha,x\rangle+\ell \le 0` inside.

        Sage writes its inequalities as `b + \langle a, x\rangle \ge 0`, so the
        sign is flipped to match the convention of
        :class:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain`.
        """
        rows = []
        for ieq in polyhedron.inequalities_list():
            offset, normal = ieq[0], ieq[1:]
            rows.append([-self.K(c) for c in normal] + [-self.K(offset)])
        return matrix(self.K, len(rows), self.d + 1, rows)

    @staticmethod
    def _face_facets(own, other, point):
        """Facet indices through a relative interior point of the intersection."""
        facets = own.inequalities()
        active = [i for i, facet in enumerate(facets) if facet.eval(point) == 0]
        # The intersection must be the entire face cut out by these equations.
        # Test its generators, including directions at infinity for unbounded cells.
        for generator in own.Vrepresentation():
            if all(facets[i].eval(generator) == 0 for i in active):
                if not all(facet.contains(generator) for facet in other.inequalities()):
                    raise ValueError('cells must meet face-to-face')
        return active

    # -- the local and global model spaces ---------------------------------
    @cached_method
    def homogeneous_generators(self, smoothness: int = 0) -> VectorFieldModule:
        r"""
        Compute homogeneous generators for all matching equations at once.

        INPUT:

        - ``smoothness`` -- nonnegative matching order (default: `0`)

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`
        with `d` spatial components per cell in cell order and a common
        cone ring with homogenizing variable last.

        The Singular computation is cached. Extract individual degrees
        with ``method='global-syzygy'`` in :meth:`basis`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: G = X.homogeneous_generators()
            sage: G.degrees()
            [2, 2, 2, 2, 2, 2]
            sage: len(X.basis(3, method='global-syzygy'))
            18
        """
        from ._graded_piecewise import homogeneous_generators

        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        return homogeneous_generators(self, smoothness)

    def local_basis(self, degree: int, method: str = 'restriction', *,
                    constraint=None) -> List[VectorFieldModule]:
        r"""
        Return one basis of exterior-tangent fields per cell.

        The degree bound and ``constraint`` are those of
        :meth:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain.basis`.
        The default method uses facet restrictions. Both ``'syzygy'`` and
        ``'global-syzygy'`` select the local syzygy basis here. Matching
        along shared faces is imposed separately by :meth:`gluing_matrix`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: bases = X.local_basis(3, constraint='divergence-free')
            sage: [len(B) for B in bases]
            [6, 3, 3]
        """
        degree = index(degree)
        local_method = 'syzygy' if method == 'global-syzygy' else method
        return [cell.domain.basis(degree, constraint=constraint or 'tangential', method=local_method)
                for cell in self.cells]

    def local_dimensions(self, degree: int, method: str = 'restriction', *,
                         constraint=None) -> List[int]:
        r"""
        Return the dimensions of the local spaces before matching.

        The arguments are those of :meth:`local_basis`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.local_dimensions(3)
            [12, 9, 9]
        """
        return [len(b) for b in self.local_basis(degree, method=method, constraint=constraint)]

    def gluing_matrix(self, degree: int, method: str = 'restriction', smoothness: int = 0,
                      *, constraint=None, sparse=False):
        r"""
        Return the matrix `\Gamma_k` of matching conditions.

        INPUT:

        - ``degree`` -- total degree bound `k`

        - ``method``, ``constraint`` -- options for :meth:`local_basis`

        - ``smoothness`` -- nonnegative integer `r` (default: `0`).
          Require all derivatives through order `r` to agree.

        - ``sparse`` -- boolean (default: ``False``). Store only nonzero
          entries. This is useful for inspecting large decompositions.

        OUTPUT:

        A matrix over the coefficient field. Columns follow the local bases
        in cell order. Each pair of incident cells contributes a row block
        for its shared face. With `r=0` a shared vertex contributes one
        row per component, and a facet contributes `\binom{k+d-1}{d-1}`
        per component.

        ALGORITHM:

        Parametrize the affine hull of each face and compare polynomial
        coefficients there. For higher matching orders, take transverse
        derivatives through order `r` before restricting. Tangential
        derivatives follow from equality of the traces as polynomials.
        Across a facet `h=0` this tests divisibility of each jump by
        `h^{r+1}` in characteristic zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: M = X.gluing_matrix(3)
            sage: M.dimensions(), M.rank(), M.right_kernel().dimension()
            ((18, 30), 12, 18)
            sage: X.gluing_matrix(3, smoothness=1).rank()
            22
        """
        degree = index(degree)
        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        bases = self.local_basis(degree, method=method, constraint=constraint)
        return self._glue(bases, degree, smoothness, sparse=sparse)

    def _glue(self, bases, k, smoothness, *, sparse=False):
        offsets = list(itertools.accumulate(map(len, bases), initial=0))
        total = offsets[-1]
        if total == 0:
            return zero_matrix(self.K, 0, 0, sparse=sparse)
        # Only two cells contribute to any face. Avoid allocating a matrix
        # of full global width for every block before stacking them.
        entries = {}
        row = 0
        for c, other, face in self._faces:
            locations = defaultdict(list)
            for cell, sign in ((c, 1), (other, -1)):
                for j, field in enumerate(bases[cell], offsets[cell]):
                    for q, component in enumerate(field):
                        if component:
                            locations[component].append((j, q, sign))
            row = self._trace_entries(face, k, smoothness, locations, entries, row)
        return matrix(self.K, row, total, entries, sparse=sparse)

    def _trace_entries(self, face, k, smoothness, locations, entries, offset):
        r"""Append one pair of trace blocks, preserving derivative row order.

        Each distinct scalar polynomial is pulled back just once per
        transverse derivative, even when it occurs in multiple columns
        or on both sides. A derivative of order `j` has degree at most
        `k-j` in the tangent coordinates, including at a point (`r=0`).
        """
        origin, directions = self._affine_hull(face)
        r = len(directions)
        # The tangential directions are in row echelon form. Unit vectors at
        # the nonpivot coordinates complete them to an affine coordinate frame.
        transverse = self._transverse_axes(directions)
        orders = _monomial_exponents(min(smoothness, k), len(transverse))
        indices = {j: {e: i for i, e in enumerate(_monomial_exponents(k - j, r))}
                   for j in range(min(smoothness, k) + 1)}
        if not locations:
            return offset + self.d * sum(len(indices[sum(alpha)]) for alpha in orders)

        S = next(iter(locations)).parent()
        T = PolynomialRing(self.K, 't', max(r, 1))
        t = T.gens()
        images = []
        for q in range(self.d):
            image = T(origin[q])
            for j in range(r):
                image += T(directions[j][q]) * t[j]
            images.append(image)
        images.append(T.one())          # the homogenising variable goes to 1
        phi = S.hom(images, T)

        spatial = S.gens()[:self.d]
        for alpha in orders:
            row_index = indices[sum(alpha)]
            derivatives = [spatial[axis] for axis, order in zip(transverse, alpha)
                           for _ in range(order)]
            for component, positions in locations.items():
                for variable in derivatives:
                    component = component.derivative(variable)
                if not component:
                    continue
                for exps, coeff in phi(component).monomial_coefficients().items():
                    i = offset + row_index[tuple(exps[:r])] * self.d
                    for j, q, sign in positions:
                        entries[i + q, j] = coeff if sign == 1 else -coeff
            offset += self.d * len(row_index)
        return offset

    def _transverse_axes(self, directions):
        pivots = {next(q for q, value in enumerate(w) if value) for w in directions}
        return [q for q in range(self.d) if q not in pivots]

    @cached_method
    def _affine_hull(self, face):
        """A base point and a basis of the direction space of ``aff(face)``."""
        vertices = [vector(self.K, [self.K(c) for c in v]) for v in face.vertices_list()]
        rays = [vector(self.K, [self.K(c) for c in v]) for v in face.rays_list()]
        lines = [vector(self.K, [self.K(c) for c in v]) for v in face.lines_list()]
        if not vertices:
            raise ValueError('a shared face with no vertex is not supported')
        origin = vertices[0]
        spanning = [v - origin for v in vertices[1:]] + rays + lines
        if not spanning:
            return origin, []
        M = matrix(self.K, spanning)
        basis = [row for row in M.row_space().basis()]
        return origin, basis

    def basis(self, degree: int, method: str = 'restriction', smoothness: int = 0, *,
              constraint=None) -> List[PiecewiseField]:
        r"""
        Construct a basis of piecewise fields tangent to the exterior.

        INPUT:

        - ``degree`` -- total degree bound on each piece

        - ``method`` -- ``'restriction'`` (default) or ``'syzygy'`` uses
          the right kernel of :meth:`gluing_matrix`. The alternative
          ``'global-syzygy'`` takes a graded component of the module from
          :meth:`homogeneous_generators`.

        - ``smoothness`` -- nonnegative matching order (default: `0`,
          continuity of the values)

        - ``constraint`` -- optional cellwise differential constraint
          as in :meth:`local_basis`. Use a local method when specifying
          a differential constraint.

        OUTPUT: a list of :class:`PiecewiseField` objects

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: B = X.basis(3, smoothness=1)
            sage: len(B)
            8
            sage: all(g.interface_mismatch(5, order=1) < 1e-10 for g in B)
            True
            sage: len(X.basis(3, constraint='divergence-free'))
            1
        """
        degree = index(degree)
        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        key = (degree, method, smoothness, constraint)
        # A user-supplied operator can depend on mutable parameters.
        cached = None if callable(constraint) else self._basis_cache.get(key)
        if cached is not None:
            return cached
        if method == 'global-syzygy':
            from ._graded_piecewise import affine_component

            if constraint is not None and constraint not in ('tangential',):
                raise ValueError("use method='syzygy' or 'restriction' for differential constraints")
            out = affine_component(self, self.homogeneous_generators(smoothness), degree)
            self._basis_cache[key] = out
            return out
        bases = self.local_basis(degree, method=method, constraint=constraint)
        gluing = self._glue(bases, degree, smoothness)
        columns = [(c, g) for c, base in enumerate(bases) for g in base]
        rings = [cell.domain.S for cell in self.cells]
        out = []
        for row in matching_kernel(gluing):
            components = [[S.zero()] * self.d for S in rings]
            for j, coeff in row.items():
                c, g = columns[j]
                for q, polynomial in enumerate(g):
                    if polynomial:
                        components[c][q] += coeff * polynomial
            fields = [VectorField(vector(S, values), S)
                      for S, values in zip(rings, components)]
            out.append(PiecewiseField(self, fields))
        if not callable(constraint):
            self._basis_cache[key] = out
            self._dimension_cache[key] = len(out)
        return out

    def dimension(self, degree: int, method: str = 'restriction', smoothness: int = 0,
                  *, constraint=None) -> int:
        r"""
        Return the dimension of the model specified by :meth:`basis`.

        For local constructions, subtract the rank of the gluing matrix
        from the sum of the local dimensions. For the global construction,
        count the fields in the graded component.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.dimension(3), X.dimension(3, smoothness=1)
            (18, 8)
        """
        degree = index(degree)
        if method == 'global-syzygy':
            return len(self.basis(degree, method, smoothness, constraint=constraint))
        key = (degree, method, index(smoothness), constraint)
        if not callable(constraint) and key in self._dimension_cache:
            return self._dimension_cache[key]
        gluing = self.gluing_matrix(degree, method=method, smoothness=smoothness,
                                    constraint=constraint)
        result = int(matching_nullity(gluing))
        if not callable(constraint):
            self._dimension_cache[key] = result
        return result

    def cross_check(self, degree: int, *, smoothness: int = 0) -> bool:
        r"""
        Check the two local constructions at a fixed degree and matching order.

        Compare basis sizes with :meth:`dimension`. For every basis field
        test exterior tangency and matching on every common face by
        exact polynomial identities.

        OUTPUT: ``True`` on success. A failed check raises
        :exc:`AssertionError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.cross_check(2, smoothness=1)
            True
        """
        degree = index(degree)
        smoothness = index(smoothness)
        by_restriction = self.basis(degree, method='restriction', smoothness=smoothness)
        by_syzygy = self.basis(degree, method='syzygy', smoothness=smoothness)
        # Recompute the rank independently of the dimensions cached by basis().
        gluing = self.gluing_matrix(degree, smoothness=smoothness)
        expected = gluing.ncols() - gluing.rank()
        assert len(by_restriction) == len(by_syzygy) == expected
        for field in (*by_restriction, *by_syzygy):
            for c, cell in enumerate(self.cells):
                assert cell.domain.is_tangential(field[c])
            assert field.is_smooth(smoothness)
        return True

    # -- geometry ----------------------------------------------------------
    def incident_cells(self, point) -> Tuple[int, ...]:
        r"""
        Return the indices of all cell closures containing ``point``.

        Use exact inequalities for exact coordinates, and the tolerance
        of :meth:`cells_containing` for floating-point coordinates.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.incident_cells((1, 1)), X.incident_cells((3/2, 3/2))
            ((0, 1, 2), ())
        """
        point = tuple(point)
        if len(point) != self.d:
            raise ValueError(f'expected {self.d} coordinates')
        if not all(_is_exact_scalar(v) for v in point):
            p = np.asarray([point], dtype=float)
            return tuple(c for c in range(len(self.cells)) if self._cell_slack(c, p)[0] <= 1e-9)
        return tuple(cell.index for cell in self.cells if cell.polyhedron.contains(point))

    def _cell_slack(self, c, points):
        normals, offsets = self._facet_normals[c], self._facet_offsets[c]
        if normals.size == 0:
            return np.full(len(points), -1.0)
        return (points @ normals.T + offsets).max(axis=1)

    def cell_containing(self, point) -> Optional[int]:
        r"""
        Return one cell index for ``point`` or ``None`` outside the domain.

        Exact points use the first incident cell in input order. For all
        possible choices use :meth:`incident_cells`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.cell_containing((1, 1/2))
            0
            sage: X.cell_containing((2, 2)) is None
            True
        """
        point = tuple(point)
        if all(_is_exact_scalar(v) for v in point):
            owners = self.incident_cells(point)
            return owners[0] if owners else None
        owner = self.cells_containing([point])[0]
        return None if owner < 0 else int(owner)

    def _points_array(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1 and not pts.size:
            return np.empty((0, self.d))
        pts = np.atleast_2d(pts)
        if pts.ndim != 2 or pts.shape[1] != self.d:
            raise ValueError(f'expected points with {self.d} coordinates')
        return pts

    def cells_containing(self, points) -> np.ndarray:
        r"""
        Return a NumPy array of cell indices, with `-1` outside the domain.

        Batch lookup uses floating-point arithmetic. A cell is a candidate
        if its largest facet value is at most `10^{-9}`. Choose the cell
        with the smallest such maximum, breaking ties in input order.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.cells_containing([(1/2, 1/2), (3/2, 1/2), (2, 2)]).tolist()
            [0, 1, -1]
        """
        pts = self._points_array(points)
        best = np.full(pts.shape[0], -1, dtype=int)
        best_slack = np.full(pts.shape[0], np.inf, dtype=float)
        for c in range(len(self.cells)):
            slack = self._cell_slack(c, pts)
            take = (slack <= 1e-9) & (slack < best_slack)
            best[take] = c
            best_slack[take] = slack[take]
        return best

    def contains(self, point) -> bool:
        r"""
        Return whether ``point`` belongs to at least one cell closure.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.contains((1, 1)), X.contains((3/2, 3/2))
            (True, False)
        """
        return self.cell_containing(point) is not None

    def exterior_facets(self) -> List[Tuple[int, int]]:
        r"""
        List the pairs ``(cell, facet)`` on the exterior boundary.

        The facet index refers to the full set of facets of that cell.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: len(X.exterior_facets())
            8
        """
        return [(c, i) for c, cell in enumerate(self.cells) for i in cell.exterior]

    def interior_faces(self) -> List[Tuple[int, int, object]]:
        r"""
        List triples ``(i, j, face)`` for all nonempty pairwise intersections.

        The entry ``face`` is the Sage polyhedron common to cells ``i`` and
        ``j``. The list includes shared vertices and lower-dimensional faces.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: [(i, j, F.dim()) for i, j, F in X.interior_faces()]
            [(0, 1, 1), (0, 2, 1), (1, 2, 0)]
        """
        return list(self._faces)

    # -- fitting -----------------------------------------------------------
    def fit(self, data, degree: int, *, method: str = 'restriction', smoothness: int = 0,
            basis: Optional[Sequence[PiecewiseField]] = None, exact_ranks: bool = True,
            constraint=None, vorticity=()) -> FitReport:
        r"""
        Fit a piecewise polynomial field by least squares.

        INPUT:

        - ``data`` -- velocities as accepted by
          :meth:`~hyperplane_arrangements.fit.InterpolationData.from_pairs`.
          Use ``[]`` to fit only vorticity.

        - ``degree`` -- total degree bound on each piece

        - ``method``, ``smoothness``, ``constraint`` -- trial space options
          as in :meth:`basis`

        - ``basis`` -- optional prescribed sequence of piecewise fields.
          Its matching order must agree with ``smoothness``. Supply either
          a basis or a differential constraint.

        - ``exact_ranks`` -- boolean (default: ``True``). Use exact ranks
          when the inputs and the coefficient field permit it.

        - ``vorticity`` -- optional planar observations ``(point, omega)``
          or ``(point, omega, cell)``. At a shared point with ``smoothness=0``
          specify the cell for each one-sided trace.

        OUTPUT:

        A :class:`~hyperplane_arrangements.fit.FitReport` with a fitted
        :class:`PiecewiseField`. Each velocity contributes one vector of
        errors even at an interface. Each vorticity contributes one scalar
        error. Coefficients are computed by numerical least squares.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: r = X.fit(data, 2)
            sage: r.row(), r.exact, r.interpolates
            ((2, 6, 2, 2), True, True)
            sage: p = (1, 1/2)
            sage: obs = [(p, 2, 0), (p, -2, 1)]
            sage: g = X.fit([], 2, vorticity=obs).field
            sage: w = [float(g.vorticity(p, cell=i)[0]) for i in (0, 1)]
            sage: max(abs(w[0] - 2), abs(w[1] + 2)) < 1e-10
            True

        TESTS::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.fit([], 2, vorticity=[((1, 1/2), 2)])
            Traceback (most recent call last):
            ...
            ValueError: a vorticity observation ... needs a cell index
        """
        degree = index(degree)
        if basis is not None and constraint is not None:
            raise ValueError('supply either a basis or a differential constraint')
        model = (self.basis(degree, method=method, smoothness=smoothness, constraint=constraint)
                 if basis is None else list(basis))
        return _fit_basis(self, data, degree, model, smoothness=smoothness,
                          vorticity=vorticity, exact_ranks=exact_ranks)

    def fit_table(self, data, scenarios: Iterable[Tuple[int, int]], *,
                  method: str = 'restriction', smoothness: int = 0,
                  constraint=None) -> List[FitReport]:
        r"""
        Return the reports for a sequence of prefix fits.

        For each ``(degree, n)`` in ``scenarios`` apply :meth:`fit` to
        the first ``n`` velocities in ``data``. The method, smoothness
        and constraint are shared across all scenarios.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: [r.row() for r in X.fit_table(data, [(1, 1), (2, 1)])]
            [(1, 0, 0, 1), (2, 6, 2, 2)]
        """
        data = InterpolationData.from_pairs(data)
        return [self.fit(data[:n], deg, method=method, smoothness=smoothness, constraint=constraint)
                for deg, n in scenarios]

    def fit_legendre(self, data, degree, *, smoothness=0, constraint=None, vorticity=()):
        r"""
        Fit velocities and vorticities on planar cells in local Legendre coordinates.

        INPUT:

        - ``data`` -- velocity observations as in :meth:`fit`

        - ``degree`` -- total degree bound on each piece

        - ``smoothness`` -- nonnegative matching order (default: `0`)

        - ``constraint`` -- ``None``, ``'tangential'``, ``'divergence-free'``,
          ``'curl-free'`` or ``'harmonic'``

        - ``vorticity`` -- optional curl observations as in :meth:`fit`.
          Specify a cell for a one-sided measurement on an interface.

        OUTPUT:

        A :class:`~hyperplane_arrangements.fit.FitReport` with numerical
        ranks and a field in local Legendre coordinates. The numerical
        nullity of the constraint matrix is checked against the exact
        dimension before fitting. For repeated measurements at fixed sites
        use :class:`~hyperplane_arrangements.legendre_fit.LegendreFitPlan`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: r = X.fit_legendre(data, 2)
            sage: r.dimension, r.exact, r.residual < 1e-12
            (6, False, True)
        """
        from .legendre_fit import fit_legendre
        return fit_legendre(self, data, degree, smoothness=smoothness,
                            constraint=constraint, vorticity=vorticity)

    def select_degree(self, data, degrees, *, method='restriction', smoothness=0,
                      constraint=None):
        r"""
        Select a degree by leaving out one complete velocity at a time.

        The arguments ``data`` and ``degrees`` specify velocity observations
        and candidate degrees. The options ``method``, ``smoothness`` and
        ``constraint`` are those of :meth:`basis`.

        OUTPUT:

        A pair ``(best_degree, scores)``. The dictionary gives the root
        mean square norm of the held-out errors. A deletion losing full
        column rank gives an infinite score. Ties favor the smallest degree.
        If all scores are infinite, a :exc:`ValueError` is raised.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: k, scores = X.select_degree(data, [0, 1, 2])
            sage: k, scores[0] == scores[1], scores[2] == float('inf')
            (0, True, True)
        """
        from .degree_selection import select_degree
        return select_degree(self, data, degrees, method=method, smoothness=smoothness,
                             constraint=constraint)

    def fit_to_tolerance(self, data, tolerance, *, method='restriction', smoothness=0,
                         constraint=None, max_degree=None, exact=None):
        r"""
        Find the least degree meeting a bound on total squared velocity error.

        The options ``method``, ``smoothness`` and ``constraint`` specify
        the trial spaces as in :meth:`basis`. The arguments ``data``,
        ``tolerance``, ``max_degree`` and ``exact`` have the same meaning as
        in :meth:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain.fit_to_tolerance`.

        OUTPUT:

        A :class:`~hyperplane_arrangements.fit.FitReport` at the first
        successful degree. If no degree through the cutoff suffices,
        raise :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: X.fit_to_tolerance(data, 0).row()
            (2, 6, 2, 2)
        """
        from .degree_selection import fit_to_tolerance
        return fit_to_tolerance(self, data, tolerance, method=method, smoothness=smoothness,
                                constraint=constraint, max_degree=max_degree, exact=exact)

    # -- evaluation and diagnostics ---------------------------------------
    def evaluate(self, field: PiecewiseField, points) -> np.ndarray:
        r"""
        Return velocities of a piecewise field at ``points``.

        See :meth:`PiecewiseField.evaluate` for point selection and output
        shape.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2)[0]
            sage: X.evaluate(g, (1, 1/2)).shape
            (1, 2)
        """
        return field.evaluate(points)

    def evaluate_exact(self, field: PiecewiseField, point, *, cell=None):
        r"""
        Return the exact velocity at one site.

        See :meth:`PiecewiseField.evaluate_exact` for one-sided traces.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: f = X.lagrange_interpolant([((1, 1/2), (0, 1))])
            sage: X.evaluate_exact(f, (1, 1/2), cell=1)
            [0, 1]
        """
        if not isinstance(field, PiecewiseField) or field.complex is not self:
            raise ValueError('expected a piecewise polynomial field on this complex')
        return field.evaluate_exact(point, cell=cell)

    def vorticity(self, field: PiecewiseField, points, *, cell=None) -> np.ndarray:
        r"""
        Return planar vorticities at ``points``.

        Select a one-sided trace with ``cell`` as in
        :meth:`PiecewiseField.vorticity`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: p = (1, 1/2)
            sage: obs = [(p, 2, 0), (p, -2, 1)]
            sage: g = X.fit([], 2, vorticity=obs).field
            sage: abs(float(X.vorticity(g, p, cell=1)[0]) + 2) < 1e-10
            True
        """
        return field.vorticity(points, cell=cell)

    def divergence(self, field: PiecewiseField, points, *, cell=None) -> np.ndarray:
        r"""
        Return cellwise divergence at ``points``.

        Select a one-sided trace with ``cell`` as in
        :meth:`PiecewiseField.divergence`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(3, constraint='divergence-free')[0]
            sage: X.divergence(g, (1, 1/2), cell=1).tolist()
            [0.0]
        """
        return field.divergence(points, cell=cell)

    def is_compatible(self, data, tolerance: float = 0.0) -> bool:
        r"""
        Test tangency of each velocity to the incident exterior walls.

        INPUT:

        - ``data`` -- velocity observations as in :meth:`fit`

        - ``tolerance`` -- absolute tolerance for normal pairings
          (default: `0`)

        OUTPUT:

        A boolean. Values at repeated sites are tested separately.
        A point outside the complex raises :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.is_compatible([((1, 1/2), (1, 0))])
            True
            sage: X.is_compatible([((1, 1), (1, 0))])
            False
        """
        for point, velocity in InterpolationData.from_pairs(data):
            cells = self.incident_cells(point)
            if not cells:
                raise ValueError(f'sample point {point} is outside the domain')
            if len(velocity) != self.d:
                raise ValueError(f'expected {self.d} velocity components')
            for c in cells:
                domain = self.cells[c].domain
                for i in domain.active_facets(point):
                    row = domain.facets.row(i)
                    pairing = sum(row[q] * _to_field(velocity[q], self.K) for q in range(self.d))
                    if tolerance:
                        if abs(float(pairing)) > tolerance:
                            return False
                    elif pairing != 0:
                        return False
        return True

    def project_to_tangent_space(self, point, velocity) -> np.ndarray:
        r"""
        Project ``velocity`` onto the tangent space at ``point``.

        Return a one-dimensional NumPy array of floats. The projection
        accounts for exterior walls from all incident cells.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.project_to_tangent_space((1, 1), (3, 4)).tolist()
            [0.0, 0.0]
        """
        return _project_velocity(self.tangent_space(point), velocity)

    def sample_boundary(self, samples_per_facet: int = 120, seed=None) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Sample the exterior boundary of all cells.

        Choose ``samples_per_facet`` and the optional ``seed`` as in
        :meth:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain.sample_boundary`.

        OUTPUT:

        A pair of NumPy arrays containing boundary points and corresponding
        outward unit normals, one row per sample.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: points, normals = X.sample_boundary(samples_per_facet=4)
            sage: points.shape, normals.shape
            ((32, 2), (32, 2))
        """
        rng = _rng(seed)
        pts_list, normals_list = [], []
        for cell in self.cells:
            if not cell.exterior:
                continue
            pts, norms = cell.domain.sample_boundary(samples_per_facet, seed=rng)
            if len(pts):
                pts_list.append(pts)
                normals_list.append(norms)
        if not pts_list:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        return np.vstack(pts_list), np.vstack(normals_list)

    # -- diagnostics -------------------------------------------------------
    def residual_floor(self, data, *, exact=False):
        r"""
        Return the minimum total squared velocity error over all degrees.

        At each site in ``data`` project its mean velocity onto the
        common tangent space. Sum the squared errors relative to these
        projections, counting every observation at repeated sites.
        Set ``exact=True`` for arithmetic over the exact coefficient field.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: X.residual_floor([((1, 1), (3, 4))], exact=True)
            25
        """
        return _velocity_residual_floor(self, data, exact=exact)

    def interface_mismatch(self, field: PiecewiseField, samples_per_face: int = 40,
                           seed=None, order: int = 0) -> float:
        r"""
        Return the largest sampled jump of a piecewise field as a float.

        INPUT:

        - ``field`` -- a :class:`PiecewiseField` on this complex

        - ``samples_per_face`` -- number of samples on each shared face
          (default: `40`). A shared vertex is tested once for a positive
          count.

        - ``seed`` -- optional random seed for faces of dimension at least two

        - ``order`` -- nonnegative derivative order (default: `0`)

        At each sample take the Euclidean norm of the jumps in all
        components and all partial derivatives of exactly the given order.
        Order zero compares values. A jump above the imposed order can
        reveal a loss of smoothness at that interface.

        On an unbounded face sample a bounded hull containing its vertices
        and unit parameter steps along each ray and line. For a certificate
        on the entire face use :meth:`PiecewiseField.interface_orders`.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2, smoothness=1)[0]
            sage: X.interface_mismatch(g, order=1) < 1e-10
            True
        """
        rng = _rng(seed)
        count, order = index(samples_per_face), index(order)
        if count < 0 or order < 0:
            raise ValueError('sample count and derivative order must be nonnegative')
        if not count or not self._faces or all(g.degree() < order for g in field):
            return 0.0
        partials = tuple(itertools.combinations_with_replacement(range(self.d), order))
        pieces = field._chart_pieces()
        worst = 0.0
        for c, other, face in self._faces:
            vertices = [tuple(v) for v in face.vertices_list()]
            if not face.is_compact():
                # The sole vertex of a ray would miss every jump vanishing
                # at its endpoint. Sample a bounded part spanning the face.
                origin = vector(vertices[0])
                vertices.extend(tuple(origin + vector(w)) for w in face.rays_list())
                for w in face.lines_list():
                    vertices.extend([tuple(origin + vector(w)), tuple(origin - vector(w))])
            samples = _sample_facet(np.asarray(vertices, dtype=float), count, rng, endpoint=True)
            squared = np.zeros(len(samples))
            spatial = self.cells[c].domain.x
            for left, right in zip(pieces[c], pieces[other]):
                jump = left - right
                if not jump:
                    continue
                for axes in partials:
                    part = jump
                    for q in axes:
                        part = part.derivative(spatial[q])
                    if part:
                        values = evaluate_terms(coefficient_table(part, self.d), samples)
                        squared += values * values
            worst = max(worst, float(squared.max()))
        return float(np.sqrt(worst))

    def boundary_leakage(self, field: PiecewiseField, samples_per_facet: int = 120,
                         seed=None) -> np.ndarray:
        r"""
        Return absolute normal velocities on the exterior facets.

        Evaluate the corresponding local piece of ``field`` on each facet.
        The optional ``samples_per_facet`` and ``seed`` control sampling
        as in :meth:`sample_boundary`. The output is a one-dimensional
        NumPy array.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: g = X.basis(2)[0]
            sage: X.boundary_leakage(g, samples_per_facet=5).shape
            (40,)
        """
        rng = _rng(seed)
        values = []
        for c, cell in enumerate(self.cells):
            if not cell.exterior:
                continue
            leak = cell.domain.boundary_leakage(field.fields[c], samples_per_facet,
                                                seed=rng)
            values.append(leak)
        return np.concatenate(values) if values else np.zeros(0)

    def tangent_space(self, point):
        r"""
        Return a row basis for the admissible velocities at ``point``.

        Only exterior facets contribute normal constraints. At a point
        shared by multiple cells the constraints from every incident cell
        are imposed together.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: points = [(1, 1/2), (1, 0), (1, 1)]
            sage: [X.tangent_space(p).nrows() for p in points]
            [2, 1, 0]
        """
        from ._interpolation import common_tangent_space
        return common_tangent_space(self, point)

    def interpolation_degree_bound(self, data, *, smoothness: int = 0,
                                   divergence_free: bool = False, local: bool = False) -> int:
        r"""
        Bound the degree required by :meth:`lagrange_interpolant`.

        INPUT:

        - ``data`` -- velocity observations at distinct sites

        - ``smoothness`` -- nonnegative matching order `r` (default: `0`)

        - ``divergence_free`` -- boolean (default: ``False``). Use the
          construction with zero divergence in dimension at least two.

        - ``local`` -- boolean (default: ``False``). Count only sites
          sharing a closed cell with the site under consideration when
          bounding its cardinal polynomial.

        For each site the construction uses the patch of cells containing
        it. Its degree accounts for the cardinal polynomial, exterior
        factors and a power of each matching factor on the patch boundary.
        The exponent is `r+1`, or `r+2` with zero divergence. A contact of
        lower dimension can require an additional matching factor.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: [X.interpolation_degree_bound(data, smoothness=r)
            ....:  for r in range(3)]
            [6, 7, 8]
        """
        from ._interpolation import degree_bound
        return degree_bound(self, data, smoothness, divergence_free, local=local)

    def lagrange_interpolant(self, data, direction=None, *, smoothness: int = 0,
                             divergence_free: bool = False, local: bool = False) -> PiecewiseField:
        r"""
        Interpolate compatible velocities by a piecewise polynomial field.

        INPUT:

        - ``data`` -- tangential velocities at distinct sites in the
          complex, with all coordinates in the coefficient field

        - ``direction`` -- optional vector separating the projected sites.
          By default a separating direction is chosen.

        - ``smoothness`` -- nonnegative matching order (default: `0`)

        - ``divergence_free`` -- boolean (default: ``False``). Impose
          vanishing divergence on each cell in dimension at least two.

        - ``local`` -- boolean (default: ``False``). Separate only pairs
          of sites in a common closed cell. This also relaxes the condition
          on ``direction``. Use the same option for the degree bound.

        OUTPUT:

        A :class:`PiecewiseField` of degree at most the bound given by
        :meth:`interpolation_degree_bound`.
        Each site's term is supported on the cells containing that site.
        Powers of affine factors on the patch boundary match its derivatives
        to those of the zero field on neighboring cells.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: data = [((1, 1/2), (1, 0))]
            sage: g = X.lagrange_interpolant(data, smoothness=1,
            ....:                            divergence_free=True)
            sage: all(f.divergence() == 0 for f in g)
            True
            sage: g.interface_mismatch(5, order=1) < 1e-9
            True
        """
        from ._interpolation import lagrange_interpolant
        return lagrange_interpolant(self, data, direction, smoothness, divergence_free, local=local)

    def exterior_outline(self) -> List[np.ndarray]:
        r"""
        Return a list of planar boundary segments for plotting.

        Each segment is a NumPy array with two endpoints. For a domain
        with holes the list includes their boundaries.

        EXAMPLES::

            sage: from hyperplane_arrangements import square_annulus
            sage: edges = square_annulus().exterior_outline()
            sage: len(edges), edges[0].shape
            (16, (2, 2))
        """
        if self.d != 2:
            raise NotImplementedError('outlines are planar only')
        segments = []
        for c, i in self.exterior_facets():
            cell = self.cells[c]
            row = cell.facets.row(i)
            on = [v for v in cell.polyhedron.vertices_list()
                  if sum(row[q] * self.K(v[q]) for q in range(self.d)) + row[self.d] == 0]
            if len(on) == 2:
                segments.append(np.asarray([[float(x) for x in p] for p in on], dtype=float))
        return segments

    def interior_outline(self) -> List[np.ndarray]:
        r"""
        Return the planar interface segments as a list of NumPy arrays.

        A contact at a single vertex contributes no segment.

        EXAMPLES::

            sage: from hyperplane_arrangements import l_shape
            sage: X = l_shape()
            sage: len(X.interior_faces()), len(X.interior_outline())
            (3, 2)
        """
        if self.d != 2:
            raise NotImplementedError('outlines are planar only')
        segments = []
        for _, _, face in self._faces:
            verts = face.vertices_list()
            if len(verts) == 2:
                segments.append(np.asarray([[float(x) for x in p] for p in verts], dtype=float))
        return segments

    # -- display -----------------------------------------------------------
    def _repr_(self) -> str:
        """Describe the cells, boundary facets and shared faces."""
        exterior = sum(len(c.exterior) for c in self.cells)
        return (f'Polyhedral complex in R^{self.d}: {len(self.cells)} cells, '
                f'{exterior} exterior facets, {len(self._faces)} shared faces')


# ----------------------------------------------------------------------------
def l_shape(base_field=QQ) -> PolyhedralComplex:
    r"""
    Return the L-shaped domain made of three unit squares.

    The cells in order are `[0,1]^2`, `[1,2]\times[0,1]` and
    `[0,1]\times[1,2]`. The last two cells share only the vertex
    `(1,1)`. The coefficient field ``base_field`` defaults to ``QQ``.

    EXAMPLES::

        sage: from hyperplane_arrangements import l_shape
        sage: X = l_shape()
        sage: X.local_dimensions(3), X.gluing_matrix(3).rank(), X.dimension(3)
        ([12, 9, 9], 12, 18)
    """
    squares = [
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
        [(0, 1), (1, 1), (1, 2), (0, 2)],
    ]
    return PolyhedralComplex(squares, base_field=base_field)


def _unit_square(i, j):
    return [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]


def square_annulus(base_field=QQ) -> PolyhedralComplex:
    r"""
    Return the square annulus `[0,3]^2\setminus(1,2)^2`.

    The eight remaining cells of a `3\times3` grid impose tangency
    on the outer square and on the boundary of the hole. Four pairs
    of cells meet only at a corner of the hole. The coefficient field
    ``base_field`` defaults to ``QQ``.

    EXAMPLES::

        sage: from hyperplane_arrangements import square_annulus
        sage: X = square_annulus()
        sage: len(X.cells), len(X.exterior_facets()), len(X.interior_faces())
        (8, 16, 12)
        sage: X.contains((3/2, 3/2)), X.contains((1, 3/2))
        (False, True)
    """
    cells = [_unit_square(i, j) for j in range(3) for i in range(3) if (i, j) != (1, 1)]
    return PolyhedralComplex(cells, base_field=base_field)


def irregular_annulus(base_field=QQ) -> PolyhedralComplex:
    r"""
    Return a hexagonal ring divided into six quadrilaterals.

    The outer vertices in cyclic order are

    .. MATH::

        (0,1),\ (3,-1),\ (7,2),\ (6,6),\ (2,7),\ (-1,4).

    The inner vertices in corresponding order are

    .. MATH::

        (2,\tfrac94),\ (3,\tfrac32),\ (4,\tfrac52),\
        (4,4),\ (\tfrac52,5),\ (\tfrac32,\tfrac72).

    Each cell joins corresponding outer and inner edges. The two
    exterior edges in that cell have different directions. All shared
    faces are edges. The coefficient field ``base_field`` defaults to
    ``QQ``.

    EXAMPLES::

        sage: from hyperplane_arrangements import irregular_annulus
        sage: X = irregular_annulus()
        sage: len(X.exterior_facets()), len(X.interior_faces())
        (12, 6)
        sage: X.local_dimensions(2)
        [6, 6, 6, 6, 6, 6]
    """
    outer = [(0, 1), (3, -1), (7, 2), (6, 6), (2, 7), (-1, 4)]
    hole = [(2, QQ(9) / 4), (3, QQ(3) / 2), (4, QQ(5) / 2), (4, 4),
            (QQ(5) / 2, 5), (QQ(3) / 2, QQ(7) / 2)]
    cells = [[outer[i], outer[(i + 1) % 6], hole[(i + 1) % 6], hole[i]]
             for i in range(6)]
    return PolyhedralComplex(cells, base_field=base_field)


def plus_shape(base_field=QQ) -> PolyhedralComplex:
    r"""
    Return the central square `[1,2]^2` with four unit square arms.

    Cell zero shares every facet with an arm. Its local model is the
    full polynomial space. The coefficient field ``base_field`` defaults
    to ``QQ``.

    EXAMPLES::

        sage: from hyperplane_arrangements import plus_shape
        sage: X = plus_shape()
        sage: X.local_dimensions(2)
        [12, 4, 4, 4, 4]
        sage: X.cells[0].exterior
        ()
    """
    cells = [_unit_square(1, 1), _unit_square(0, 1), _unit_square(2, 1),
             _unit_square(1, 0), _unit_square(1, 2)]
    return PolyhedralComplex(cells, base_field=base_field)
