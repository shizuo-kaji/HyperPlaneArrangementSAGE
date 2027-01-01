r"""
Boundary-tangent polynomial fields on a convex polyhedron

Write `R=K[x_1,\ldots,x_d]` and let `P` be the domain defined by
`h_i(x)=\langle\alpha_i,x\rangle+\ell_i\leq 0`. The space in
degree at most `k` is

.. MATH::

    \mathrm{Poly}_\partial(P)_{\leq k}
    = \{\xi\in R_{\leq k}^d:
       h_i\mid \langle\alpha_i,\xi\rangle\ \text{for every }i\}.

:meth:`ConvexPolyhedralDomain.basis` gives two constructions.
The restriction method takes the kernel of a matrix over `K` at
a single degree. The syzygy method homogenizes the supporting
hyperplanes, adds the hyperplane at infinity and computes generators
that can be reused across degrees. Projection along the Euler field
recovers affine fields with `d` components. Their polynomials live in
the ring of the cone and omit its last variable.

EXAMPLES:

On a triangle, three independent quadratic fields satisfy the boundary
conditions. Only one dimension remains after imposing zero divergence::

    sage: from hyperplane_arrangements import ConvexPolyhedralDomain
    sage: vertices = [(0, 0), (1, 0), (0, 1)]
    sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
    sage: P.dimension(2), P.dimension(2, constraint='divergence-free')
    (3, 1)
    sage: g = P.stream_function_basis(2)[0]
    sage: P.is_tangential(g), g.divergence() == 0
    (True, True)

A velocity prescribed at the centroid can be interpolated by several
quadratic fields. The augmented rank tests existence while the kernel
dimension gives the number of free coefficients::

    sage: r = P.fit([((1/3, 1/3), (1, 0))], 2)
    sage: r.exact, r.interpolates, r.dimension - r.rank
    (True, True, 1)

.. SEEALSO::

    :mod:`hyperplane_arrangements.fit`,
    :mod:`hyperplane_arrangements.piecewise`
"""

from __future__ import annotations

from fractions import Fraction
from operator import index
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sage.functions.other import binomial
from sage.matrix.constructor import matrix, zero_matrix
from sage.modules.free_module_element import vector
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .arrangement import HyperplaneArrangement
from ._piecewise_linear import matching_kernel
from .fit import (FitReport, InterpolationData, _exact_scalar_in_field, _fit_basis,
                  _project_velocity, _velocity_residual_floor)
from .field_tools import (
    coefficient_table, evaluate_affine_field, evaluate_terms,
    monomial_exponents as _monomial_exponents,
)
from .vector_field import VectorField, VectorFieldModule

__all__ = [
    'ConvexPolyhedralDomain',
]


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _to_field(value, base_field, max_denominator=10 ** 6):
    """Coerce ``value`` into ``base_field``, rationalising floats if needed."""
    if hasattr(value, 'parent'):
        try:
            return base_field(value)
        except (TypeError, ValueError):
            pass
    if base_field is QQ and isinstance(value, (float, np.floating)):
        frac = Fraction(float(value)).limit_denominator(max_denominator)
        return QQ(frac.numerator) / QQ(frac.denominator)
    return base_field(value)


class ConvexPolyhedralDomain(SageObject):
    r"""
    A full-dimensional convex polyhedron with oriented facet inequalities.

    INPUT:

    - ``facets`` -- matrix or iterable of rows
      `(\alpha_{i,1},\ldots,\alpha_{i,d},\ell_i)` defining
      `h_i(x)=\langle\alpha_i,x\rangle+\ell_i\leq 0`.
      Use nonzero normals and distinct supporting hyperplanes.
      Each row contributes a tangency condition.

    - ``base_field`` -- coefficient field (default: ``QQ``)

    Facet indices follow the order of the rows, starting at zero. Reversing
    a row exchanges the two half-spaces and preserves its tangency equation.
    Unbounded polyhedra are allowed. Use :meth:`whole_space` when there
    are no facets.

    The attributes ``d``, ``m`` and ``facets`` give the spatial dimension,
    the number of inequalities and their coefficient matrix. The associated
    central arrangement is ``arrangement``. Its polynomial ring ``S`` has
    the spatial variables ``x`` followed by the homogenizing variable ``x0``.

    EXAMPLES::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0), (1, 1, -1)])
        sage: P
        Convex polyhedral domain in R^2 with 3 facets
        sage: P.active_facets((1, 0))
        (1, 2)
        sage: [P.dimension(k) for k in range(5)]
        [0, 0, 3, 8, 15]

    TESTS::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: ConvexPolyhedralDomain([(0, 0, -1)])
        Traceback (most recent call last):
        ...
        ValueError: facet 0 has zero normal vector
    """

    __hash__ = object.__hash__

    def __init__(self, facets, *, base_field=QQ, _dim=None):
        rows = [list(r) for r in facets]
        if rows:
            width = len(rows[0])
            if any(len(r) != width for r in rows):
                raise ValueError('every facet row must have the same length')
            if width < 2:
                raise ValueError('a facet row needs at least one normal entry and an offset')
            self.d = width - 1
        else:
            if _dim is None:
                raise ValueError('an empty facet list needs an explicit dimension: '
                                 'pass ``_dim=d``')
            self.d = int(_dim)

        self.K = base_field
        coerced = [[_to_field(c, base_field) for c in r] for r in rows]
        for i, r in enumerate(coerced):
            if all(c == 0 for c in r[:self.d]):
                raise ValueError(f'facet {i} has zero normal vector')
        self.facets = matrix(base_field, len(coerced), self.d + 1, coerced) \
            if coerced else matrix(base_field, 0, self.d + 1)
        self.facets.set_immutable()
        self.m = self.facets.nrows()

        # The cone: the homogenised facets together with x_0 = 0, in the
        # convention of HyperplaneArrangement (the homogenising variable is the
        # *last* ring generator).
        normals = self.facets[:, :self.d]
        offsets = [(-row[-1],) for row in self.facets.rows()]
        self.arrangement = HyperplaneArrangement.cone(normals, offsets, base_field=base_field)
        if self.arrangement.num_planes != self.m + 1:
            raise ValueError('each facet must have a distinct supporting hyperplane')
        self.S = self.arrangement.S
        #: the spatial ring variables ``x_1, ..., x_d`` of the paper
        self.x = self.S.gens()[:self.d]
        #: the homogenising variable ``x_0`` of the paper
        self.x0 = self.S.gens()[self.d]

        self._basis_cache: Dict[Tuple[int, str], VectorFieldModule] = {}

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_vertices(cls, vertices, *, base_field=QQ, max_denominator=10 ** 6):
        r"""
        Construct a domain from the convex hull of a point set.

        INPUT:

        - ``vertices`` -- coordinate tuples spanning the ambient space
          affinely. Repeated points and interior points are allowed.

        - ``base_field`` -- coefficient field (default: ``QQ``)

        - ``max_denominator`` -- denominator bound (default: `10^6`) for
          rationalizing Python and NumPy floats over ``QQ``

        OUTPUT: a :class:`ConvexPolyhedralDomain`

        Sage determines the extreme points and supporting inequalities.
        Facet indices follow the order of Sage's inequalities. To prescribe
        an order, supply oriented facet rows to the constructor.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (1/3, 1/3), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: sorted(P.vertices(exact=True))
            [(0, 0), (0, 1), (1, 0)]
        """
        rows, points = _hull_facets(vertices, base_field, max_denominator)
        domain = cls(rows, base_field=base_field)
        domain._vertices = points
        return domain

    @classmethod
    def whole_space(cls, d: int, *, base_field=QQ):
        r"""
        Return `\RR^d` with no tangency constraints.

        INPUT:

        - ``d`` -- spatial dimension

        - ``base_field`` -- coefficient field (default: ``QQ``)

        A cell with no exterior facets in a piecewise decomposition has
        this local model. Even at degree zero there are `d` independent
        constant directions.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(3)
            sage: P.m, P.dimension(0), P.dimension(2)
            (0, 3, 30)
        """
        return cls([], base_field=base_field, _dim=d)

    # -- basic geometry ----------------------------------------------------
    def facet_polynomial(self, i: int):
        r"""
        Return the affine polynomial `h_i` in the cone ring ``S``.

        The zero-based index ``i`` selects a row of ``facets``.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: P.facet_polynomial(1) == -P.x[1]
            True
        """
        row = self.facets.row(i)
        return sum(row[q] * self.x[q] for q in range(self.d)) + row[self.d]

    def facet_polynomials(self) -> List:
        r"""
        Return the list of affine polynomials in facet order.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: P.facet_polynomials() == [-x for x in P.x]
            True
        """
        return [self.facet_polynomial(i) for i in range(self.m)]

    def facet_product(self):
        r"""
        Return `B=\prod_i h_i`, with empty product `1`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: P.facet_product() == prod(P.x)
            True
            sage: ConvexPolyhedralDomain.whole_space(2).facet_product()
            1
        """
        out = self.S.one()
        for i in range(self.m):
            out *= self.facet_polynomial(i)
        return out

    def evaluate_facets(self, point) -> List:
        r"""
        Return the values of all affine facet polynomials at ``point``.

        Rational coordinates give exact values over ``QQ``. Use these
        values to distinguish strict inequalities from equalities.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: P.evaluate_facets((2/3, 0))
            [-2/3, 0]
        """
        coords = []
        for c in point:
            try:
                coords.append(_exact_scalar_in_field(c, self.K))
            except (TypeError, ValueError):
                # Algebraic sites may live in a real extension of the facet field.
                coords.append(c)
        if len(coords) != self.d:
            raise ValueError(f'point has {len(coords)} coordinates, expected {self.d}')
        out = []
        for i in range(self.m):
            row = self.facets.row(i)
            out.append(sum(row[q] * coords[q] for q in range(self.d)) + row[self.d])
        return out

    def contains(self, point, strict: bool = False) -> bool:
        r"""
        Return whether ``point`` belongs to the domain.

        Set ``strict=True`` to require `h_i(x)<0` for every facet.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: P.contains((0, 3)), P.contains((0, 3), strict=True)
            (True, False)
        """
        values = self.evaluate_facets(point)
        return all(v < 0 for v in values) if strict else all(v <= 0 for v in values)

    def active_facets(self, point) -> Tuple[int, ...]:
        r"""
        Return the indices of supporting hyperplanes through ``point``.

        This tests equalities only. Use :meth:`contains` to check
        membership in the domain.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: P.active_facets((0, 1)), P.active_facets((1, 1))
            ((0,), ())
        """
        return tuple(i for i, v in enumerate(self.evaluate_facets(point)) if v == 0)

    def tangent_space(self, point):
        r"""
        Return a matrix whose rows form a basis of admissible velocities.

        At a point `p` of the domain these velocities form the linear space
        `T_p=\bigcap_{i:h_i(p)=0}\alpha_i^\perp`. It is the whole space
        in the interior and the zero space at a vertex.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0), (0, -1, 0)])
            sage: points = [(1, 1), (1, 0), (0, 0)]
            sage: [P.tangent_space(p).nrows() for p in points]
            [2, 1, 0]
        """
        active = self.active_facets(point)
        if not active:
            return matrix.identity(self.K, self.d)
        normals = matrix(self.K, [list(self.facets.row(i))[:self.d] for i in active])
        return normals.right_kernel().matrix()

    def project_to_tangent_space(self, point, velocity):
        r"""
        Project ``velocity`` orthogonally onto the tangent space at ``point``.

        OUTPUT: a one-dimensional NumPy array of floats

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: P.project_to_tangent_space((0, 2), (3, 4)).tolist()
            [0.0, 4.0]
        """
        return _project_velocity(self.tangent_space(point), velocity)

    # -- the model spaces --------------------------------------------------
    def monomials(self, degree: int) -> List:
        r"""
        List the spatial monomials of total degree at most ``degree``.

        Their order determines the column blocks of :meth:`boundary_matrix`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: P.monomials(2)
            [1, x1, x0, x1^2, x0*x1, x0^2]
        """
        degree = index(degree)
        return [self._monomial(e) for e in _monomial_exponents(degree, self.d)]

    def _monomial(self, exps: Sequence[int]):
        out = self.S.one()
        for q, e in enumerate(exps):
            if e:
                out *= self.x[q] ** int(e)
        return out

    def ambient_dimension(self, degree: int) -> int:
        r"""
        Return the dimension `d\binom{k+d}{d}` before imposing tangency.

        Here `k` is the degree bound ``degree``. A negative bound gives zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: P.ambient_dimension(2), P.dimension(2)
            (12, 3)
        """
        degree = index(degree)
        if degree < 0:
            return 0
        return int(self.d * binomial(degree + self.d, self.d))

    def boundary_matrix(self, degree: int):
        r"""
        Return the matrix `B_k` of normal traces on all facets.

        INPUT:

        - ``degree`` -- total degree bound `k`

        OUTPUT:

        A matrix over the coefficient field with
        `m\binom{k+d-1}{d-1}` rows and `d\binom{k+d}{d}` columns for
        `k\geq 0`. Its right kernel represents the tangential fields.
        Columns follow :meth:`monomials` with the component index
        varying fastest.

        ALGORITHM:

        For each `h_i` eliminate a spatial coordinate with nonzero
        normal coefficient. Expand the restriction of
        `\langle\alpha_i,\xi\rangle` in the remaining `d-1` variables.
        The coefficients form the row block of facet `i`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: B = P.boundary_matrix(2)
            sage: B.dimensions(), B.rank(), B.right_kernel().dimension()
            ((9, 12), 9, 3)
            sage: plane = ConvexPolyhedralDomain.whole_space(2)
            sage: plane.boundary_matrix(2).dimensions()
            (0, 12)
        """
        degree = index(degree)
        if degree < 0:
            return zero_matrix(self.K, 0, 0)
        column_exps = _monomial_exponents(degree, self.d)
        n_cols = len(column_exps) * self.d
        if self.m == 0:
            return zero_matrix(self.K, 0, n_cols)

        row_index = {e: j for j, e in enumerate(_monomial_exponents(degree, self.d - 1))}
        height = len(row_index)
        out = zero_matrix(self.K, height * self.m, n_cols)
        for i, row in enumerate(self.facets):
            pivot = next(q for q in range(self.d) if row[q])
            keep = [q for q in range(self.d) if q != pivot]
            normal = [(q, row[q]) for q in range(self.d) if row[q]]
            affine = -(sum(row[q]*self.x[q] for q in keep) + row[self.d]) / row[pivot]
            # Only the pivot variable changes. Its k+1 powers suffice for
            # every column: the other factors just shift exponent tuples.
            powers = []
            f = self.S.one()
            for order in range(degree + 1):
                if order:
                    f *= affine
                powers.append([(tuple(e[q] for q in keep), a)
                               for e, a in f.monomial_coefficients().items()])
            for j, e in enumerate(column_exps):
                for shift, a in powers[e[pivot]]:
                    key = tuple(e[q] + s for q, s in zip(keep, shift))
                    r = i * height + row_index[key]
                    for q, b in normal:
                        out[r, j * self.d + q] = a * b
        return out

    def dimension(self, degree: int, method: str = 'restriction', *, constraint=None) -> int:
        r"""
        Return the dimension of the tangential fields up to ``degree``.

        INPUT:

        - ``degree`` -- total degree bound `k`

        - ``method`` -- ``'restriction'`` (default) uses the nullity of
          :meth:`boundary_matrix`. The alternatives ``'syzygy'`` and
          ``'resolution'`` count a basis and use a graded free resolution,
          respectively.

        - ``constraint`` -- optional differential constraint as in
          :meth:`basis`. The resolution computes only the full tangential
          dimension.

        OUTPUT: an integer

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: methods = ['restriction', 'syzygy', 'resolution']
            sage: [P.dimension(3, method=m) for m in methods]
            [8, 8, 8]
            sage: P.dimension(3, constraint='divergence-free')
            3
        """
        degree = index(degree)
        if degree < 0:
            return 0
        if constraint not in (None, 'tangential'):
            if method == 'resolution':
                raise ValueError("the resolution gives the full tangential dimension")
            return len(self.basis(degree, method=method, constraint=constraint))
        if method == 'restriction':
            B = self.boundary_matrix(degree)
            return self.ambient_dimension(degree) - (B.rank() if B.nrows() else 0)
        if method == 'resolution':
            if self.m == 0:
                return self.ambient_dimension(degree)
            return int(self.arrangement.tangential_dimension(degree))
        if method == 'syzygy':
            return len(self.basis(degree, method='syzygy'))
        raise ValueError(f'unknown method {method!r}')

    def _tangential_basis(self, degree: int, method: str = 'restriction') -> VectorFieldModule:
        r"""A basis of `\mathrm{Poly}_\partial(\mathcal P)_{\le degree}`."""
        degree = index(degree)
        cached = self._basis_cache.get((degree, method))
        if cached is not None:
            return cached
        if degree < 0:
            out = VectorFieldModule([])
        elif method == 'restriction':
            out = self._basis_by_restriction(degree)
        elif method == 'syzygy':
            out = self._basis_by_syzygy(degree)
        else:
            raise ValueError(f"unknown method {method!r}; use 'restriction' or 'syzygy'")
        self._basis_cache[(degree, method)] = out
        return out

    def _basis_by_restriction(self, degree: int) -> VectorFieldModule:
        column_exps = _monomial_exponents(degree, self.d)
        monomials = [self._monomial(e) for e in column_exps]
        if self.m == 0:
            gens = []
            for monomial in monomials:
                for q in range(self.d):
                    comps = [self.S.zero()] * self.d
                    comps[q] = monomial
                    gens.append(VectorField(vector(self.S, comps), self.S))
            return VectorFieldModule(gens)

        B = self.boundary_matrix(degree)
        gens = []
        for row in matching_kernel(B):
            comps = [self.S.zero()] * self.d
            for col, coefficient in row.items():
                j, q = divmod(col, self.d)
                comps[q] += coefficient * monomials[j]
            gens.append(VectorField(vector(self.S, comps), self.S))
        return VectorFieldModule(gens)

    def _basis_by_syzygy(self, degree: int) -> VectorFieldModule:
        generators = self.arrangement.tangential_generators()
        graded = generators.graded_component(degree)
        if len(graded) == 0:
            return VectorFieldModule([])
        return graded.affine_basis()

    def cross_check(self, degree: int) -> bool:
        r"""
        Check the three dimension calculations at ``degree``.

        The two bases must have the same size as the resolution predicts,
        and each field must pass :meth:`is_tangential`.

        OUTPUT: ``True`` on success. A failed check raises
        :exc:`AssertionError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: P.cross_check(2)
            True
        """
        degree = index(degree)
        by_restriction = self.basis(degree, method='restriction')
        by_syzygy = self.basis(degree, method='syzygy')
        n_r, n_s = len(by_restriction), len(by_syzygy)
        assert n_r == n_s, (
            f'degree {degree}: restriction gives dimension {n_r}, syzygies give {n_s}')
        if n_r:
            # Every syzygy-route field must satisfy the exact divisibility test.
            for g in by_syzygy:
                assert self.is_tangential(g), (
                    f'degree {degree}: a syzygy-route basis field is not tangential')
            for g in by_restriction:
                assert self.is_tangential(g), (
                    f'degree {degree}: a restriction-route basis field is not tangential')
        by_resolution = self.dimension(degree, method='resolution')
        assert n_r == by_resolution, (
            f'degree {degree}: basis size {n_r} but the resolution predicts {by_resolution}')
        return True

    def is_tangential(self, field, tolerance: Optional[float] = None) -> bool:
        r"""
        Test the divisibility condition on every supporting hyperplane.

        INPUT:

        - ``field`` -- polynomial field in the spatial variables

        - ``tolerance`` -- optional upper bound on :meth:`tangency_defect`.
          By default, exact coefficients use exact divisibility and
          inexact coefficients use a tolerance of `10^{-6}`.

        OUTPUT: a boolean

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: x, y = P.x
            sage: P.is_tangential([x, y]), P.is_tangential([y, x])
            (True, False)
        """
        if tolerance is None and self._has_exact_coefficients(field):
            components = list(field)[:self.d]
            for i in range(self.m):
                h = self.facet_polynomial(i)
                row = self.facets.row(i)
                normal_component = sum(row[q] * components[q] for q in range(self.d))
                if normal_component == 0:
                    continue
                if normal_component % h != 0:
                    return False
            return True
        return self.tangency_defect(field) <= (1e-6 if tolerance is None else tolerance)

    def tangency_defect(self, field) -> float:
        r"""
        Return the largest relative tangency error of ``field``.

        Write `g_i=\langle\alpha_i,\xi\rangle`. For each nonzero `g_i`
        divide the largest absolute coefficient of `g_i\bmod h_i` by
        that of `g_i`. Return the maximum as a float, taking an empty
        maximum to be zero.

        With ``base_field=QQ`` the division is performed after lifting
        floating-point coefficients to the rational polynomial ring.
        This measures a polynomial identity along the whole supporting
        hyperplane. See also :meth:`boundary_leakage` for a sampling test.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: x, y = P.x
            sage: P.tangency_defect([2*x + 1, y])
            0.5
        """
        components = [self._lift_to_exact(c) for c in list(field)[:self.d]]
        worst = 0.0
        for i in range(self.m):
            h = self.facet_polynomial(i)
            row = self.facets.row(i)
            normal_component = sum(row[q] * components[q] for q in range(self.d))
            if normal_component == 0:
                continue
            scale = max((abs(float(c)) for c in normal_component.coefficients()), default=0.0)
            remainder = max((abs(float(c)) for c in (normal_component % h).coefficients()),
                            default=0.0)
            worst = max(worst, remainder / scale if scale else remainder)
        return worst

    def _lift_to_exact(self, component):
        """Re-read a polynomial with inexact coefficients over the base field.

        A double is a rational, so the lift is lossless, and it is what makes
        the division in :meth:`tangency_defect` trustworthy: polynomial
        remainder over ``RDF`` cancels leading terms in floating point and
        reports garbage.
        """
        try:
            if component.parent().base_ring().is_exact():
                return component
        except (AttributeError, TypeError):
            return component
        return self.S({exps: self.K(c)
                       for exps, c in component.monomial_coefficients().items()})

    @staticmethod
    def _has_exact_coefficients(field) -> bool:
        for component in field:
            parent = getattr(component, 'parent', None)
            if parent is None:
                continue
            try:
                if not parent().base_ring().is_exact():
                    return False
            except (AttributeError, TypeError):
                return False
        return True

    # -- Proposition: exact interpolation and the degree bound -------------
    def is_compatible(self, data: 'InterpolationData', tolerance: float = 0.0) -> bool:
        r"""
        Test each prescribed velocity against the active facet normals.

        INPUT:

        - ``data`` -- velocity observations in the domain, as accepted by
          :meth:`~hyperplane_arrangements.fit.InterpolationData.from_pairs`

        - ``tolerance`` -- absolute tolerance on each normal pairing
          (default: `0`, exact for rational data over ``QQ``)

        OUTPUT:

        A boolean. For distinct sites, compatibility is sufficient for
        interpolation in some degree. At a repeated site the test checks
        tangency of each velocity separately. :meth:`residual_floor` also
        accounts for disagreement between the velocities.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: P.is_compatible([((0, 1), (0, 2))])
            True
            sage: P.is_compatible([((0, 1), (1, 2))])
            False
        """
        for point, velocity in InterpolationData.from_pairs(data):
            active = self.active_facets(point)
            for i in active:
                row = self.facets.row(i)
                pairing = sum(row[q] * _to_field(velocity[q], self.K) for q in range(self.d))
                if tolerance:
                    if abs(float(pairing)) > tolerance:
                        return False
                elif pairing != 0:
                    return False
        return True

    def residual_floor(self, data: 'InterpolationData', *, exact=False):
        r"""
        Return the minimum velocity sum of squared errors over all degrees.

        INPUT:

        - ``data`` -- velocity observations, possibly at repeated sites

        - ``exact`` -- boolean (default: ``False``). Compute over the
          exact coefficient field if requested, otherwise in double precision.

        ALGORITHM:

        At each distinct site project the mean velocity onto the tangent
        space. Sum the squared distances from the observations to their
        projected means. Interpolation of these means realizes this bound.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain([(-1, 0, 0)])
            sage: data = [((0, 0), (3, 1)), ((0, 0), (0, 3))]
            sage: P.residual_floor(data, exact=True)
            11
        """
        return _velocity_residual_floor(self, data, exact=exact)

    def interpolation_degree_bound(self, data: 'InterpolationData', *,
                                   divergence_free: bool = False) -> int:
        r"""
        Bound the degree of :meth:`lagrange_interpolant`.

        INPUT:

        - ``data`` -- observations at distinct sites in the domain

        - ``divergence_free`` -- boolean (default: ``False``). Use the
          divergence-free construction in dimension at least two.

        OUTPUT:

        For `n>0` sites return `n-1+\max_s |J_s|`, where `J_s` indexes
        the supporting hyperplanes missing site `s`. Add `n-1` for the
        divergence-free construction. Empty data give zero. This bound
        depends on the sites alone.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: data = [((1/2, 0), (1, 0)), ((1/3, 1/3), (1, 1))]
            sage: P.interpolation_degree_bound(data)
            4
            sage: P.interpolation_degree_bound(data, divergence_free=True)
            5
        """
        from ._interpolation import degree_bound
        return degree_bound(self, data, 0, divergence_free)

    def lagrange_interpolant(self, data: 'InterpolationData', direction=None, *,
                             divergence_free: bool = False) -> VectorField:
        r"""
        Interpolate compatible velocity data by a tangential polynomial field.

        INPUT:

        - ``data`` -- velocities at distinct sites in the domain, with
          coordinates and velocities in its coefficient field

        - ``direction`` -- optional vector giving distinct scalar projections
          of the sites. By default a separating direction is chosen.

        - ``divergence_free`` -- boolean (default: ``False``). Require zero
          divergence in dimension at least two.

        OUTPUT: a :class:`~hyperplane_arrangements.vector_field.VectorField`

        ALGORITHM:

        Multiply each univariate cardinal polynomial in the projected
        coordinate by normalized factors of the walls missing the site.
        For zero divergence, square the cardinal and take the row-wise
        divergence of a skew-symmetric matrix potential. Both constructions
        satisfy :meth:`interpolation_degree_bound`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: p = (1/2, 0)
            sage: data = [(p, (2, 0))]
            sage: g = P.lagrange_interpolant(data, divergence_free=True)
            sage: P.evaluate_exact(g, p)
            [2, 0]
            sage: P.is_tangential(g), g.divergence() == 0
            (True, True)

        TESTS::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: P.lagrange_interpolant([((1, 1), (0, 1))]*2)
            Traceback (most recent call last):
            ...
            ValueError: sample points must be distinct
        """
        from ._interpolation import lagrange_interpolant
        return lagrange_interpolant(self, data, direction, 0, divergence_free)

    # -- fitting -----------------------------------------------------------
    def fit(self, data, degree: int, *, method: str = 'restriction',
            basis: Optional[VectorFieldModule] = None, constraint=None,
            exact_ranks: bool = True, vorticity=()) -> FitReport:
        r"""
        Fit a boundary-tangent polynomial field by least squares.

        INPUT:

        - ``data`` -- velocities as accepted by
          :meth:`~hyperplane_arrangements.fit.InterpolationData.from_pairs`.
          Use ``[]`` for vorticity alone.

        - ``degree`` -- total degree bound

        - ``method`` -- basis construction (default: ``'restriction'``)

        - ``basis`` -- optional prescribed basis in place of :meth:`basis`.
          Its degree and tangency are the caller's responsibility.

        - ``constraint`` -- optional differential constraint as in
          :meth:`basis`. Supply either a constraint or an explicit basis.

        - ``exact_ranks`` -- boolean (default: ``True``). Compute both
          ranks exactly when the inputs and coefficient field permit it.

        - ``vorticity`` -- optional planar observations ``(point, omega)``,
          with `\omega=v_x-u_y`. A mapping is also accepted.

        OUTPUT:

        A :class:`~hyperplane_arrangements.fit.FitReport` with the fitted
        field, sum of squared errors and rank diagnostics. The coefficients
        come from a numerical minimum-norm least-squares solve. For exact
        interpolation at unrestricted degree see :meth:`lagrange_interpolant`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: data = [((1/3, 1/3), (1, 0))]
            sage: r = P.fit(data, 2)
            sage: r.row(), r.exact
            ((2, 3, 2, 2), True)
            sage: P.tangency_defect(r.field) < 1e-10
            True
            sage: P.fit([], 2, vorticity=[((1/3, 1/3), 1)]).interpolates
            True
        """
        degree = index(degree)
        if basis is not None and constraint is not None:
            raise ValueError('supply either a basis or a differential constraint')
        model = self.basis(degree, method=method, constraint=constraint) if basis is None else list(basis)
        return _fit_basis(self, data, degree, model, vorticity=vorticity, exact_ranks=exact_ranks)

    def select_degree(self, data, degrees, *, method='restriction', constraint=None):
        r"""
        Select a degree by leaving out one velocity observation at a time.

        For each candidate in ``degrees`` compute the root mean square norm
        of held-out errors on ``data``. Each deletion removes all components
        of one velocity. The options ``method`` and ``constraint`` select
        the trial spaces as in :meth:`basis`.

        OUTPUT:

        A pair ``(best_degree, scores)``. The dictionary assigns infinity
        when a deletion loses full column rank. The smallest minimizer wins
        ties. If all scores are infinite, a :exc:`ValueError` is raised.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: data = [((0, 0), (1, 2)), ((1, 0), (1, 2))]
            sage: k, scores = P.select_degree(data, [0, 1])
            sage: k, sorted(scores)
            (0, [0, 1])
        """
        from .degree_selection import select_degree

        return select_degree(self, data, degrees, method=method, constraint=constraint)

    def fit_to_tolerance(self, data, tolerance, *, method='restriction', constraint=None,
                         max_degree=None, exact=None):
        r"""
        Find the least degree attaining a prescribed sum of squared errors.

        INPUT:

        - ``data`` -- velocity observations, possibly at repeated sites

        - ``tolerance`` -- finite nonnegative upper bound on the total
          squared error

        - ``method``, ``constraint`` -- trial space options as in :meth:`basis`

        - ``max_degree`` -- optional inclusive cutoff. Required for general
          differential constraints. The tangential and divergence-free
          models have a constructive bound.

        - ``exact`` -- optional boolean. By default use exact arithmetic
          for exact data over an exact field. Zero tolerance requests
          exact tests whenever possible. With ``exact=True``, binary
          measurements are lifted to their represented rational values.

        OUTPUT:

        A :class:`~hyperplane_arrangements.fit.FitReport`. A tolerance below
        :meth:`residual_floor` or unattained by the cutoff raises
        :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: data = [((1/3, 1/3), (1, 0))]
            sage: r = P.fit_to_tolerance(data, 0)
            sage: r.degree, r.residual, r.exact
            (2, 0, True)
        """
        from .degree_selection import fit_to_tolerance
        return fit_to_tolerance(self, data, tolerance, method=method, constraint=constraint,
                                max_degree=max_degree, exact=exact)

    def fit_table(self, data, scenarios: Iterable[Tuple[int, int]], *,
                  method: str = 'restriction', constraint=None) -> List[FitReport]:
        r"""
        Fit prefixes of ``data`` in several degrees.

        For each ``(degree, n)`` in ``scenarios`` apply :meth:`fit` to
        the first ``n`` velocities, using the same ``method`` and
        ``constraint``. Return the reports in scenario order.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: data = [((1/3, 1/3), (1, 0))]
            sage: [r.row() for r in P.fit_table(data, [(1, 1), (2, 1)])]
            [(1, 0, 0, 1), (2, 3, 2, 2)]
        """
        data = InterpolationData.from_pairs(data)
        return [self.fit(data[:n], deg, method=method, constraint=constraint) for deg, n in scenarios]

    # -- differential constraints -----------------------------------------
    def basis(self, degree: int, method: str = 'restriction', *, constraint=None) -> VectorFieldModule:
        r"""
        Return a basis of tangential fields of bounded total degree.

        INPUT:

        - ``degree`` -- degree bound on each component

        - ``method`` -- ``'restriction'`` (default) uses the right kernel
          of :meth:`boundary_matrix`. With ``'syzygy'``, use the graded
          logarithmic module of the cone.

        - ``constraint`` -- ``None`` (default) or ``'tangential'`` for the
          full model. Choose ``'divergence-free'``, ``'curl-free'`` (planar)
          or ``'harmonic'`` for a differential kernel. A callable may
          specify a linear operator returning a polynomial or vector field.

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`
        whose elements form a vector space basis over the coefficient field.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: B = P.basis(2)
            sage: len(B), all(P.is_tangential(g) for g in B)
            (3, True)
            sage: D = P.basis(2, constraint=lambda f: f.divergence())
            sage: len(D)
            1
        """
        degree = index(degree)
        base = self._tangential_basis(degree, method=method)
        if callable(constraint):
            return base.differential_kernel(constraint)
        if constraint in (None, 'tangential'):
            return base
        if constraint == 'divergence-free':
            return base.divergence_free()
        if constraint == 'curl-free':
            if self.d != 2:
                raise NotImplementedError('the scalar curl constraint is planar only')
            return base.curl_free()
        if constraint == 'harmonic':
            return base.harmonic()
        raise ValueError(f'unknown constraint {constraint!r}')

    def stream_function_basis(self, degree: int) -> VectorFieldModule:
        r"""
        Construct the planar divergence-free basis using stream functions.

        INPUT:

        - ``degree`` -- bound `k` on the degree of the vector field

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`
        of tangential fields with zero divergence.

        ALGORITHM:

        For a convex polygon with `m` edges let `B=\prod_i h_i`. Apply
        `\nabla^\perp\psi=(\partial_y\psi,-\partial_x\psi)` to the
        potentials `Bp` with `p` a monomial of degree at most `k+1-m`.
        On the whole plane omit the constant potential. On a strip, add
        a field along the strip to allow different constant potential
        traces on the two edges.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: B = P.stream_function_basis(3)
            sage: len(B), all(g.divergence() == 0 for g in B)
            (3, True)
            sage: P.dimension(3, constraint='divergence-free') == len(B)
            True
        """
        if self.d != 2:
            raise NotImplementedError('the stream-function construction is planar only')
        degree = index(degree)
        B = self.facet_product()
        top = degree + 1 - self.m
        potentials = [B * self._monomial(e) for e in _monomial_exponents(top, 2)
                      if self.m or any(e)]
        modes = self._parallel_trace_modes(degree)
        if modes:
            h = self.facet_polynomial(0)
            potentials.extend(h ** j for j in range(1, modes + 1))
        x, y = self.x
        return VectorFieldModule([
            VectorField(vector(self.S, [psi.derivative(y), -psi.derivative(x)]), self.S)
            for psi in potentials
        ])

    def _parallel_trace_modes(self, degree):
        """Independent nonconstant potential traces on distinct parallel walls."""
        if self.m < 2 or self.facets[:, :2].rank() != 1:
            return 0
        return min(max(degree + 1, 0), self.m - 1)

    def curl_free_kernel_field(self) -> VectorField:
        r"""
        Return a tangential gradient invisible to vorticity observations.

        For `B=\prod_i h_i`, the field `\nabla(B^2)` vanishes on the
        boundary. It gives a kernel direction for every planar vorticity
        fit containing that field. With `m>0` facets its degree over
        `\QQ` is `2m-1`. A domain with no facets raises :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: g = P.curl_free_kernel_field()
            sage: g.degree(), g.curl() == 0, P.is_tangential(g)
            (5, True, True)
        """
        if self.m == 0:
            raise ValueError('a domain with no facets has B = 1 and no such field')
        square = self.facet_product() ** 2
        return VectorField(vector(self.S, [square.derivative(self.x[q])
                                           for q in range(self.d)]), self.S)

    def stream_function_dimension(self, degree: int) -> int:
        r"""
        Count the fields in :meth:`stream_function_basis` at ``degree``.

        For a polygon with `m` edges this is `\binom{k+3-m}{2}` for
        `k\geq m-1` and zero for smaller `k`. The plane and strips
        also have constant fields.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: strip = ConvexPolyhedralDomain([(-1, 0, 0), (1, 0, -1)])
            sage: strip.stream_function_dimension(0)
            1
            sage: plane = ConvexPolyhedralDomain.whole_space(2)
            sage: plane.stream_function_dimension(0)
            2
        """
        if self.d != 2:
            raise NotImplementedError('the stream-function construction is planar only')
        degree = index(degree)
        if degree < 0:
            return 0
        r = degree + 3 - self.m
        products = int(binomial(r, 2)) if r >= 2 else 0
        return products - int(self.m == 0) + self._parallel_trace_modes(degree)

    # -- boundary diagnostics ---------------------------------------------
    def boundary_leakage(self, field, samples_per_facet: int = 120, seed=None) -> np.ndarray:
        r"""
        Return sampled absolute normal velocities of ``field``.

        The one-dimensional NumPy array contains `|\xi\cdot n|` at
        the points of :meth:`sample_boundary`, which accepts the same
        ``samples_per_facet`` and ``seed``. For a divisibility test
        on the entire boundary use :meth:`is_tangential`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: g = P.stream_function_basis(2)[0]
            sage: leak = P.boundary_leakage(g, samples_per_facet=5)
            sage: len(leak), bool(leak.max() < 1e-12)
            (15, True)
        """
        points, normals = self.sample_boundary(samples_per_facet, seed=seed)
        if len(points) == 0:
            return np.zeros(0, dtype=float)
        velocities = self.evaluate(field, points)
        return np.abs(np.einsum('ij,ij->i', velocities, normals))

    def sample_boundary(self, samples_per_facet: int = 120, seed=None):
        r"""
        Sample the boundary of a bounded polyhedron.

        INPUT:

        - ``samples_per_facet`` -- number of samples per facet (default:
          `120`). An isolated vertex is returned once for a positive count.

        - ``seed`` -- optional random seed for higher-dimensional faces

        OUTPUT:

        Two NumPy arrays of shape `(n,d)` containing points and outward
        unit normals. Segment samples are equally spaced. On larger
        facets use random convex combinations of the vertices.
        Facets with fewer than `d` vertices are skipped.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: points, normals = P.sample_boundary(4)
            sage: points.shape, normals.shape
            ((12, 2), (12, 2))
        """
        from .field_tools import _rng

        if self.m == 0:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        rng = _rng(seed)
        vertices = self.vertices(exact=True)
        points, normals = [], []
        for row in self.facets.rows():
            on_facet = [v for v in vertices if self._vertex_on_facet(v, row)]
            if len(on_facet) < self.d:
                continue
            # Scaling in the coefficient field also handles large integer normals.
            scale = max(abs(c) for c in row[:-1])
            normal = np.asarray([float(c / scale) for c in row[:-1]])
            unit = normal / np.linalg.norm(normal)
            samples = _sample_facet(np.asarray(on_facet, dtype=float), samples_per_facet, rng)
            points.extend(samples)
            normals.extend([unit] * len(samples))
        if not points:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        return np.asarray(points, dtype=float), np.asarray(normals, dtype=float)

    def _vertex_on_facet(self, vertex, row):
        terms = [a * x for a, x in zip(row[:-1], vertex)]
        value = sum(terms, row[-1])
        if self.K.is_exact():
            return value == 0
        # Account only for rounding in the dot product on an inexact domain.
        scale = sum(map(abs, terms), abs(row[-1]))
        return abs(value) <= (self.d + 1) * np.finfo(float).eps * scale

    def vertices(self, *, exact=False) -> List[Tuple]:
        r"""
        Return the extreme points as a list of coordinate tuples.

        By default coordinates are floats. Set ``exact=True`` to retain
        coordinates over the base field. A polyhedron containing a line
        has no extreme points.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: vertices = [(0, 0), (1, 0), (0, 1/3)]
            sage: P = ConvexPolyhedralDomain.from_vertices(vertices)
            sage: (0, 1/3) in P.vertices(exact=True)
            True
            sage: ConvexPolyhedralDomain.whole_space(2).vertices()
            []
        """
        if not hasattr(self, '_vertices'):
            from sage.geometry.polyhedron.constructor import Polyhedron

            ieqs = [[-row[-1], *(-a for a in row[:-1])] for row in self.facets.rows()]
            if ieqs:
                hull = Polyhedron(ieqs=ieqs, base_ring=self.K)
                # Sage includes lineality representatives in its V-description.
                # A polyhedron containing a line has no extreme points.
                vertices = [] if hull.n_lines() else [tuple(v) for v in hull.vertices()]
            else:
                vertices = []
            if self.d == 2 and len(vertices) > 2:
                centre = [sum(c) / len(vertices) for c in zip(*vertices)]
                vertices.sort(key=lambda p: np.arctan2(float(p[1] - centre[1]),
                                                       float(p[0] - centre[0])))
            elif self.d > 2:
                # Preserve input facet order for seeds on ordinary simple polytopes.
                rows = self.facets.rows()
                vertices.sort(key=lambda v: tuple(i for i, row in enumerate(rows)
                                                  if self._vertex_on_facet(v, row)))
            self._vertices = vertices
        if exact:
            return list(self._vertices)
        return [tuple(float(c) for c in v) for v in self._vertices]

    def _evaluate_float(self, field, point) -> np.ndarray:
        return evaluate_affine_field(field, point, self.x, self.x0)

    def evaluate_exact(self, field, point) -> List:
        r"""
        Return the values of the components of ``field`` at ``point``.

        The result is a list over the coefficient field. A cone coordinate,
        if present, is set to one.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: x, y = P.x
            sage: P.evaluate_exact([x+y, x*y], (1/2, 1/3))
            [5/6, 1/6]
        """
        if len(point) != self.d:
            raise ValueError(f'expected {self.d} coordinates per point')
        coordinates = tuple(_exact_scalar_in_field(c, self.K) for c in point)
        chart = coordinates + (self.K.one(),)
        components = list(field)[:self.d]
        if len(components) != self.d:
            raise ValueError(f'expected {self.d} field components')
        if all(hasattr(c, 'monomial_coefficients') for c in components):
            return [self.K(c(*chart[:c.parent().ngens()])) for c in components]
        substitution = dict(zip((*self.x, self.x0), chart))
        return [self.K(c.subs(substitution)) for c in components]

    def evaluate(self, field, points) -> np.ndarray:
        r"""
        Evaluate ``field`` at one point or an array of ``points``.

        OUTPUT:

        A floating-point NumPy array with one row per point and one
        column per component. Evaluation uses the polynomial extension
        outside the domain.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: x, y = P.x
            sage: P.evaluate([x+y, x*y], [(1, 2), (0, 3)]).tolist()
            [[3.0, 2.0], [3.0, 0.0]]
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1 and not pts.size:
            return np.zeros((0, self.d))
        pts = np.atleast_2d(pts)
        if pts.ndim != 2 or pts.shape[1] != self.d:
            raise ValueError(f'expected points with {self.d} coordinates')
        if not len(pts):
            return np.zeros((0, self.d))
        components = list(field)[:self.d]
        if len(components) != self.d:
            raise ValueError(f'expected {self.d} field components')
        if not all(hasattr(c, 'monomial_coefficients') for c in components):
            return np.array([self._evaluate_float(components, p) for p in pts])
        tables = [coefficient_table(c, self.d) for c in components]
        return np.column_stack([evaluate_terms(t, pts) for t in tables])

    def _evaluate_scalar(self, polynomial, points, n_spatial: int) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1 and not pts.size:
            return np.zeros(0, dtype=float)
        pts = np.atleast_2d(pts)
        if pts.ndim != 2 or pts.shape[1] != n_spatial:
            raise ValueError(f'expected points with {n_spatial} coordinates')
        if not len(pts):
            return np.zeros(0, dtype=float)
        if hasattr(polynomial, 'monomial_coefficients'):
            return evaluate_terms(coefficient_table(polynomial, n_spatial), pts)
        if hasattr(polynomial, 'subs'):
            vars_ = self.x[:n_spatial]
            return np.asarray([float(polynomial.subs({**{vars_[q]: p[q] for q in range(n_spatial)},
                                                       self.x0: 1})) for p in pts], dtype=float)
        return np.full(len(pts), float(polynomial), dtype=float)

    def vorticity(self, field, points) -> np.ndarray:
        r"""
        Evaluate `v_x-u_y` for a planar field `(u,v)`.

        Return a one-dimensional NumPy array with one value per point.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: x, y = P.x
            sage: P.vorticity([-y, x], [(0, 0), (1, 0)]).tolist()
            [2.0, 2.0]
        """
        if self.d != 2:
            raise NotImplementedError('scalar vorticity is planar only')
        vf = field if isinstance(field, VectorField) else VectorField(list(field)[:self.d], self.S)
        return self._evaluate_scalar(vf.curl(), points, 2)

    def divergence(self, field, points) -> np.ndarray:
        r"""
        Evaluate the divergence of ``field`` at ``points``.

        Return a one-dimensional NumPy array with one value per point.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: x, y = P.x
            sage: P.divergence([x^2, y], [(0, 0), (1, 0)]).tolist()
            [1.0, 3.0]
        """
        vf = field if isinstance(field, VectorField) else VectorField(list(field)[:self.d], self.S)
        return self._evaluate_scalar(vf.divergence(), points, self.d)

    # -- display -----------------------------------------------------------
    def _repr_(self) -> str:
        """Describe the ambient dimension and number of facets."""
        return (f'Convex polyhedral domain in R^{self.d} with {self.m} facet'
                f'{"" if self.m == 1 else "s"}')


# ----------------------------------------------------------------------------
# module-level helpers
# ----------------------------------------------------------------------------
def _hull_facets(vertices, base_field, max_denominator):
    """Supporting outward inequalities and distinct extreme points in input order."""
    from sage.geometry.polyhedron.constructor import Polyhedron

    points = [tuple(_to_field(c, base_field, max_denominator) for c in v) for v in vertices]
    if not points or not points[0] or any(len(p) != len(points[0]) for p in points):
        raise ValueError('vertices must be nonempty coordinate tuples of one dimension')
    d = len(points[0])
    if len(points) <= d:
        raise ValueError(f'need at least {d + 1} vertices in dimension {d}')
    if d == 1:
        lo, hi = min(p[0] for p in points), max(p[0] for p in points)
        if lo == hi:
            raise ValueError('an interval needs two distinct endpoints')
        return [[-1, lo], [1, -hi]], [(lo,), (hi,)]

    # Compute the hull exactly, lifting inexact inputs by their actual binary values.
    ring = base_field if base_field.is_exact() else QQ
    coords = points if ring is base_field else [
        tuple(_exact_scalar_in_field(x, ring) for x in p) for p in points]
    hull = Polyhedron(vertices=coords, base_ring=ring)
    if hull.dim() != d:
        raise ValueError('convex hull construction failed; check for degeneracy')
    extreme_coordinates = {tuple(v) for v in hull.vertices()}
    rows = []
    for h in hull.inequalities():
        row = [-a for a in h[1:]] + [-h[0]]
        if ring is not base_field:
            # A primitive integer normal for binary data can be enormous.
            scale = max(abs(a) for a in row[:-1])
            row = [base_field(a / scale) for a in row]
        rows.append(row)
    extremes = list(dict.fromkeys(p for p, c in zip(points, coords) if c in extreme_coordinates))
    return rows, extremes


def _sample_facet(facet_vertices: np.ndarray, count: int, rng,
                  endpoint: bool = False) -> np.ndarray:
    """Sample ``count`` points from the convex hull of ``facet_vertices``.

    A single vertex is returned as is; a segment is sampled at equally spaced
    points (including its far end when ``endpoint`` is true); anything larger
    by Dirichlet weights on the vertices.  ``count`` is coerced: under the Sage
    kernel an integer literal is a Sage ``Integer``, which NumPy's ``dirichlet``
    will not take as a size.
    """
    count = int(count)
    if count < 0:
        raise ValueError("sample count must be nonnegative")
    if count == 0:
        return facet_vertices[:0].copy()
    if facet_vertices.shape[0] == 1:
        return facet_vertices.copy()
    if facet_vertices.shape[0] == 2:
        ts = np.linspace(0.0, 1.0, count, endpoint=endpoint)
        return np.outer(1 - ts, facet_vertices[0]) + np.outer(ts, facet_vertices[1])
    weights = rng.dirichlet(np.ones(facet_vertices.shape[0]), size=count)
    return weights @ facet_vertices
