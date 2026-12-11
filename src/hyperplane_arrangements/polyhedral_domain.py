r"""Tangential polynomial vector fields on a convex polyhedral domain.

This module is the affine, application-facing layer over
:mod:`~hyperplane_arrangements.arrangement`.  Where
:class:`~hyperplane_arrangements.arrangement.HyperplaneArrangement` speaks about
a *central* arrangement and its graded module `D(Q)`, this module speaks about a
full-dimensional convex polyhedron

.. math::

    \mathcal P = \{x \in \mathbf R^d : h_i(x) \le 0,\ 1 \le i \le m\},
    \qquad h_i(x) = \langle \alpha_i, x\rangle + \ell_i,

and about the space of polynomial vector fields of bounded degree that satisfy
the no-penetration boundary condition **identically**,

.. math::

    \mathrm{Poly}_\partial(\mathcal P)_{\le k}
    = \{\xi \in R_{\le k}^d : h_i \mid \xi[h_i],\ 1 \le i \le m\},
    \qquad \xi[h] = \langle \nabla h, \xi\rangle .

Two independent constructions of that space are provided, and they are expected
to agree:

``method='restriction'``
    The fixed-degree construction: build the matrix `B_k` of facet restrictions
    and take its kernel.  Cheap when a single degree is wanted, and it needs no
    Groebner basis at all.

``method='syzygy'``
    The reusable construction: homogenise the facet equations, adjoin `x_0 = 0`,
    take Jacobian syzygies of the resulting central arrangement, and project
    along the Euler field.  The generators are computed once and reused at every
    degree.

The two routes are different enough -- linear algebra over the base field versus
a graded module computation -- that :meth:`ConvexPolyhedralDomain.cross_check`
is a genuine test of both.

Affine vector fields are returned in the convention already used by
:mod:`~hyperplane_arrangements.vector_field` and
:mod:`~hyperplane_arrangements.field_tools`: a :class:`VectorField` with `d`
components, each a polynomial in the ambient ring ``S`` of the cone that does
not involve the homogenising variable ``S.gens()[-1]``.  They can therefore be
passed straight to ``fit``, ``divergence_free()``, ``field.evaluate(points)`` and
friends.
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

from .arrangement import HyperplaneArrangement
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


class ConvexPolyhedralDomain:
    r"""A full-dimensional convex polyhedron and its tangential field spaces.

    INPUT:

    - ``facets`` -- an `m \times (d+1)` matrix whose row `i` is
      `(\alpha_{i,1}, \ldots, \alpha_{i,d}, \ell_i)`, encoding the inequality
      `\langle \alpha_i, x\rangle + \ell_i \le 0`.  The sign matters only for
      :meth:`contains`; the tangency conditions see the zero set alone.
    - ``base_field`` -- the field the facet data live in (default: ``QQ``).

    The empty arrangement `m = 0` (that is, `\mathcal P = \mathbf R^d`) is
    allowed and gives the unconstrained space `R_{\le k}^d`; so is an unbounded
    polyhedron.  Neither needs to be a polytope.

    EXAMPLES:

    The triangle `x \le 0`, `y \le 0`, `x + y + 1 \ge 0` of the paper::

        sage: from hyperplane_arrangements.polyhedral_domain import ConvexPolyhedralDomain
        sage: P = ConvexPolyhedralDomain.from_vertices([(0, 0), (-1, 0), (0, -1)])
        sage: [P.dimension(k) for k in range(5)]
        [0, 0, 3, 8, 15]
    """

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
        """Build the domain as the convex hull of ``vertices``.

        Over QQ, floating-point coordinates are rationalised with the given
        denominator bound. Sage computes the extreme points and supporting
        inequalities over the coefficient field, preserving small rational
        features. Facets follow Sage’s inequality order, with ``h_i <= 0`` on the hull.
        """
        rows, points = _hull_facets(vertices, base_field, max_denominator)
        domain = cls(rows, base_field=base_field)
        domain._vertices = points
        return domain

    @classmethod
    def whole_space(cls, d: int, *, base_field=QQ):
        """The degenerate domain `\\mathcal P = \\mathbf R^d` with no facets.

        Used for the cells of a decomposition that touch no exterior facet
        (Section 8 of the paper), where the local model is all of `R_{\\le k}^d`.
        """
        return cls([], base_field=base_field, _dim=d)

    # -- basic geometry ----------------------------------------------------
    def facet_polynomial(self, i: int):
        """The affine facet equation `h_i` as a polynomial in ``self.S``."""
        row = self.facets.row(i)
        return sum(row[q] * self.x[q] for q in range(self.d)) + row[self.d]

    def facet_polynomials(self) -> List:
        """All `h_i`, in the order of :attr:`facets`."""
        return [self.facet_polynomial(i) for i in range(self.m)]

    def facet_product(self):
        """`B = \\prod_i h_i`, the affine defining polynomial of the boundary."""
        out = self.S.one()
        for i in range(self.m):
            out *= self.facet_polynomial(i)
        return out

    def evaluate_facets(self, point) -> List:
        """The vector `(h_1(x), \\ldots, h_m(x))` at ``point``, exactly."""
        coords = []
        for c in point:
            try:
                coords.append(_to_field(c, self.K))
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
        """Whether ``point`` lies in `\\mathcal P` (or its interior)."""
        values = self.evaluate_facets(point)
        return all(v < 0 for v in values) if strict else all(v <= 0 for v in values)

    def active_facets(self, point) -> Tuple[int, ...]:
        """Indices of the facets whose supporting hyperplane contains ``point``."""
        return tuple(i for i, v in enumerate(self.evaluate_facets(point)) if v == 0)

    def tangent_space(self, point):
        r"""A matrix whose rows span `T_x = \bigcap_{i : h_i(x) = 0} \alpha_i^\perp`.

        This is the space of velocities admissible at ``point``: all of
        `\mathbf R^d` in the interior, a hyperplane on the relative interior of a
        facet, and `\{0\}` at a vertex.
        """
        active = self.active_facets(point)
        if not active:
            return matrix.identity(self.K, self.d)
        normals = matrix(self.K, [list(self.facets.row(i))[:self.d] for i in active])
        return normals.right_kernel().matrix()

    def project_to_tangent_space(self, point, velocity):
        """Orthogonal projection of ``velocity`` onto `T_x`, as a float array."""
        return _project_velocity(self.tangent_space(point), velocity)

    # -- the model spaces --------------------------------------------------
    def monomials(self, degree: int) -> List:
        """The monomials of `R_{\\le degree}` in the spatial variables."""
        degree = index(degree)
        return [self._monomial(e) for e in _monomial_exponents(degree, self.d)]

    def _monomial(self, exps: Sequence[int]):
        out = self.S.one()
        for q, e in enumerate(exps):
            if e:
                out *= self.x[q] ** int(e)
        return out

    def ambient_dimension(self, degree: int) -> int:
        """`\\dim R_{\\le degree}^d = d\\binom{degree+d}{d}`, the unconstrained model size."""
        degree = index(degree)
        if degree < 0:
            return 0
        return int(self.d * binomial(degree + self.d, self.d))

    def boundary_matrix(self, degree: int):
        r"""The matrix of `B_k : R_{\le k}^d \to \bigoplus_i (R/(h_i))_{\le k}`.

        Columns are indexed by ``(monomial, component)`` pairs in the order of
        :meth:`monomials`, with the component index varying fastest; the row
        block of facet `i` is indexed by the monomials of degree at most `k` in
        the `d-1` coordinates that survive on `H_i`.  Its shape is therefore
        `m\binom{k+d-1}{d-1} \times d\binom{k+d}{d}`, exactly as in the paper,
        and

        .. math:: \mathrm{Poly}_\partial(\mathcal P)_{\le k} = \ker B_k .
        """
        degree = index(degree)
        if degree < 0:
            return zero_matrix(self.K, 0, 0)
        column_exps = _monomial_exponents(degree, self.d)
        n_cols = len(column_exps) * self.d
        if self.m == 0:
            return zero_matrix(self.K, 0, n_cols)

        blocks = []
        for i in range(self.m):
            blocks.append(self._facet_restriction_block(i, degree, column_exps))
        n_rows = sum(b.nrows() for b in blocks)
        out = zero_matrix(self.K, n_rows, n_cols)
        offset = 0
        for b in blocks:
            out.set_block(offset, 0, b)
            offset += b.nrows()
        return out

    def _facet_restriction_block(self, i: int, k: int, column_exps):
        r"""Rows of `B_k` contributed by facet `i`.

        The restriction to `H_i` is realised by eliminating one spatial
        coordinate: choose `t` with `\alpha_{i,t} \ne 0` and substitute
        `x_t = -(\sum_{q \ne t} \alpha_{i,q} x_q + \ell_i)/\alpha_{i,t}`.  The
        image is a polynomial in the remaining `d-1` variables, whose
        coefficients are the rows.
        """
        row = self.facets.row(i)
        pivot = next(q for q in range(self.d) if row[q] != 0)
        keep = [q for q in range(self.d) if q != pivot]
        substitution = {
            self.x[pivot]: -(sum(row[q] * self.x[q] for q in keep) + row[self.d]) / row[pivot]
        }
        row_exps = _monomial_exponents(k, self.d - 1)
        row_index = {e: idx for idx, e in enumerate(row_exps)}

        block = zero_matrix(self.K, len(row_exps), len(column_exps) * self.d)
        # Cache the restriction of each monomial: it is shared by all d components.
        restricted = {}
        for j, exps in enumerate(column_exps):
            monomial = self._monomial(exps)
            key = tuple(exps)
            if key not in restricted:
                restricted[key] = self._coefficients_in(monomial.subs(substitution), keep, row_index)
            coeffs = restricted[key]
            for q in range(self.d):
                alpha = row[q]
                if alpha == 0:
                    continue
                col = j * self.d + q
                for r, c in coeffs.items():
                    block[r, col] += alpha * c
        return block

    def _coefficients_in(self, polynomial, keep: Sequence[int], row_index) -> Dict[int, object]:
        """Coefficients of ``polynomial`` indexed by exponents in ``keep``."""
        out: Dict[int, object] = {}
        if polynomial == 0:
            return out
        for exps, coeff in polynomial.monomial_coefficients().items():
            reduced = tuple(int(exps[q]) for q in keep)
            idx = row_index[reduced]
            out[idx] = out.get(idx, self.K.zero()) + coeff
        return {r: c for r, c in out.items() if c != 0}

    def dimension(self, degree: int, method: str = 'restriction', *, constraint=None) -> int:
        r"""`\dim \mathrm{Poly}_\partial(\mathcal P)_{\le degree}`.

        ``method='restriction'`` uses `d\binom{k+d}{d} - \operatorname{rank} B_k`;
        ``method='resolution'`` reads it off a graded free resolution of the
        syzygy module, which is the alternating sum of the paper; ``'syzygy'``
        counts an explicit basis.  All three must agree.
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
        kernel = B.right_kernel().matrix()
        gens = []
        for row in kernel.rows():
            comps = [self.S.zero()] * self.d
            for j, monomial in enumerate(monomials):
                for q in range(self.d):
                    c = row[j * self.d + q]
                    if c:
                        comps[q] += c * monomial
            gens.append(VectorField(vector(self.S, comps), self.S))
        return VectorFieldModule(gens)

    def _basis_by_syzygy(self, degree: int) -> VectorFieldModule:
        generators = self.arrangement.tangential_generators()
        graded = generators.graded_component(degree)
        if len(graded) == 0:
            return VectorFieldModule([])
        return graded.affine_basis()

    def cross_check(self, degree: int) -> bool:
        """Assert that the two constructions give the same space at ``degree``.

        Returns ``True``; raises :exc:`AssertionError` with the offending
        dimensions otherwise.  This is the practical test that the Euler
        projection, the syzygy coordinates and the facet restrictions all line
        up, and it is cheap enough to run inside a notebook.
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
        r"""Test `h_i \mid \xi[h_i]` for every facet.

        By the identity lemma this is equivalent to `\xi` being tangent to the
        whole boundary, not merely to finitely many sampled boundary points --
        which is exactly the guarantee sampled leakage cannot give.

        Over an exact coefficient ring the test is exact, and that is the test
        to trust.  A **numerically** fitted field is a different matter:
        :meth:`fit` returns coefficients over
        ``RDF``, so the remainder is a small nonzero polynomial and an exact
        test would answer ``False`` for a field that is tangential to machine
        precision.  For an inexact ring :meth:`tangency_defect` is compared
        against ``tolerance`` instead.

        The default ``1e-6`` is loose on purpose.  The defect is relative, but a
        high-degree basis built from a product of facet equations is badly
        enough conditioned that honest round-off reaches `10^{-8}`; a genuinely
        non-tangential fit lands many orders of magnitude above that, so the
        margin is wide even with a loose threshold.  Prefer reporting
        :meth:`tangency_defect` itself over the boolean for a fitted field.

        Passing an explicit ``tolerance`` applies it in both cases.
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
        r"""How far the field is from tangential, relative to its own size.

        For each facet, the sup-norm of the coefficients of the remainder
        `\xi[h_i] \bmod h_i`, divided by the sup-norm of the coefficients of
        `\xi[h_i]` itself; the largest ratio is returned.  Zero exactly when the
        field is tangential.

        The ratio, rather than the bare remainder, is what makes the number
        usable.  A basis built from a product of facet equations carries
        coefficients of order `10^{12}` on a domain of diameter 2, so an
        absolute remainder of `10^3` is round-off there and a gross violation
        elsewhere.

        Unlike sampled leakage this is a statement about the whole facet, and
        unlike :meth:`is_tangential` it is a number, so it can be reported for a
        numerically fitted field.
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
        r"""Whether every prescribed velocity is admissible: `u_s \in T_{x_s}`.

        This is necessary and sufficient for exact interpolation by *some*
        tangential polynomial field, at any degree.  With rational data and
        ``tolerance = 0`` the test is exact.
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
        r"""`\sum_s \|u_s - u_s^\top\|^2`, the exact minimum of the fitting error.

        At repeated sites the best common velocity is the orthogonal projection
        of the site mean onto the common tangent space. Pass ``exact=True`` for
        arithmetic over the exact coefficient field.
        """
        return _velocity_residual_floor(self, data, exact=exact)

    def interpolation_degree_bound(self, data: 'InterpolationData', *,
                                   divergence_free: bool = False) -> int:
        r"""Constructive degree bound for distinct sites in the cell closure.

        The bound is `n - 1 + \max_s |J_s|`, where `J_s` indexes the facets
        missing site `s`. For the divergence-free construction add `n-1`.
        """
        from ._interpolation import degree_bound
        return degree_bound(self, data, 0, divergence_free)

    def lagrange_interpolant(self, data: 'InterpolationData', direction=None, *,
                             divergence_free: bool = False) -> VectorField:
        r"""Construct an exact tangential interpolant for compatible, distinct sites.

        Each cardinal polynomial is multiplied by the normalized product of
        facets missing its site. With ``divergence_free=True`` (`d \ge 2`),
        the squared cardinal and a skew-symmetric matrix potential give a
        divergence-free field. Both constructions satisfy
        :meth:`interpolation_degree_bound`. An optional projection direction
        must give distinct scalar coordinates at the sites.
        """
        from ._interpolation import lagrange_interpolant
        return lagrange_interpolant(self, data, direction, 0, divergence_free)

    # -- fitting -----------------------------------------------------------
    def fit(self, data, degree: int, *, method: str = 'restriction',
            basis: Optional[VectorFieldModule] = None, constraint=None,
            exact_ranks: bool = True, vorticity=()) -> FitReport:
        r"""Least-squares fit at ``degree``, with exact rank diagnostics.

        Solves `\min_c \|Ac - b\|^2` over the model space and reports
        `\dim`, `\operatorname{rank} A` and `\operatorname{rank}[A\ b]`.  The
        ranks answer the two questions the residual alone cannot: whether exact
        interpolation is possible (`\operatorname{rank} A = \operatorname{rank}[A\ b]`)
        and whether the minimiser is unique (`\operatorname{rank} A = \dim`).

        ``basis`` fits inside a prescribed subspace instead -- for instance the
        divergence-free or harmonic subspace of the tangential model. A named
        differential subspace may also be selected directly via ``constraint``.
        Planar scalar curl observations are pairs ``(point, omega)`` passed in
        ``vorticity``. To fit curl alone, pass an empty velocity dataset.
        """
        degree = index(degree)
        if basis is not None and constraint is not None:
            raise ValueError('supply either a basis or a differential constraint')
        model = self.basis(degree, method=method, constraint=constraint) if basis is None else list(basis)
        return _fit_basis(self, data, degree, model, vorticity=vorticity, exact_ranks=exact_ranks)

    def select_degree(self, data, degrees, *, method='restriction', constraint=None):
        """Return (best degree, scores) by leaving out one velocity observation at a time."""
        from .degree_selection import select_degree

        return select_degree(self, data, degrees, method=method, constraint=constraint)

    def fit_to_tolerance(self, data, tolerance, *, method='restriction', constraint=None,
                         max_degree=None, exact=None):
        """Fit at the least degree attaining the requested velocity SSE."""
        from .degree_selection import fit_to_tolerance
        return fit_to_tolerance(self, data, tolerance, method=method, constraint=constraint,
                                max_degree=max_degree, exact=exact)

    def fit_table(self, data, scenarios: Iterable[Tuple[int, int]], *,
                  method: str = 'restriction', constraint=None) -> List[FitReport]:
        """One :class:`FitReport` per ``(degree, number of observations)`` pair.

        Reproduces the paper's rank tables in one call.
        """
        data = InterpolationData.from_pairs(data)
        return [self.fit(data[:n], deg, method=method, constraint=constraint) for deg, n in scenarios]

    # -- differential constraints -----------------------------------------
    def basis(self, degree: int, method: str = 'restriction', *, constraint=None) -> VectorFieldModule:
        """A basis of the tangential fields annihilated by a differential operator.

        ``constraint`` is one of ``'tangential'``, ``'divergence-free'``,
        ``'curl-free'`` (planar only) or ``'harmonic'``.  These are vector
        spaces, not `R`-submodules, so the result is a basis rather than a
        generating set. A callable may also specify a linear operator returning
        a scalar polynomial or a VectorField of polynomial components.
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
        r"""The planar divergence-free tangential fields, built directly.

        For a convex polygon with `m` edges and `B = \prod_i h_i`, the map
        `p \mapsto \nabla^\perp(Bp)` is an isomorphism from `R_{\le k+1-m}` onto
        the divergence-free tangential fields of degree at most `k`, where
        `\nabla^\perp \psi = (\partial_2\psi, -\partial_1\psi)`.  Hence the
        dimension is `\binom{k+3-m}{2}`.

        The product formula applies when the boundary is connected. On the
        whole plane constants in the potential give the zero field. On a
        strip the potential can take different constants on its two edges,
        supplying one additional constant field along the strip.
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
        r"""`\nabla(B^2)` with `B = \prod_i h_i`: the explicit vorticity ambiguity.

        Vorticity data determine a field only up to a curl-free one, and this is
        a concrete witness that the ambiguity is not empty *inside the tangential
        model*: for `m \ge 1` the field `\nabla(B^2)` is nonzero, curl-free,
        tangential, and vanishes identically on the boundary, so it is invisible
        to any vorticity objective. Its degree is `2m - 1`, which is the degree
        from which a vorticity fit on this domain has a global kernel direction.

        Raises :exc:`ValueError` on a domain with no facets, where `B = 1`.
        """
        if self.m == 0:
            raise ValueError('a domain with no facets has B = 1 and no such field')
        square = self.facet_product() ** 2
        return VectorField(vector(self.S, [square.derivative(self.x[q])
                                           for q in range(self.d)]), self.S)

    def stream_function_dimension(self, degree: int) -> int:
        """Dimension of the stream-function basis, including the plane and strips."""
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
        r"""Sampled `|\xi \cdot n|` on the boundary.

        A tangential field leaks only at the level of floating-point error, so
        this is the numerical counterpart of the exact test
        :meth:`is_tangential`.  For `d = 2` the samples are equally spaced along
        each edge; for `d \ge 3` they are random convex combinations of the
        vertices on each facet.
        """
        points, normals = self.sample_boundary(samples_per_facet, seed=seed)
        if len(points) == 0:
            return np.zeros(0, dtype=float)
        velocities = self.evaluate(field, points)
        return np.abs(np.einsum('ij,ij->i', velocities, normals))

    def sample_boundary(self, samples_per_facet: int = 120, seed=None):
        """Boundary sample points with their outward unit normals."""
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
        """Extreme points, as floats by default or as coefficient-field coordinates.

        Use ``exact=True`` to retain rational distinctions below floating-point
        precision. A nonpointed polyhedron has no extreme points.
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
        """Evaluate an affine field at ``point`` over the base field."""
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
        """Evaluate an affine field at one point or at many."""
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
        """Evaluate scalar vorticity ``dv/dx - du/dy`` of a planar field at ``points``."""
        if self.d != 2:
            raise NotImplementedError('scalar vorticity is planar only')
        vf = field if isinstance(field, VectorField) else VectorField(list(field)[:self.d], self.S)
        return self._evaluate_scalar(vf.curl(), points, 2)

    def divergence(self, field, points) -> np.ndarray:
        """Evaluate divergence of ``field`` at ``points``."""
        vf = field if isinstance(field, VectorField) else VectorField(list(field)[:self.d], self.S)
        return self._evaluate_scalar(vf.divergence(), points, self.d)

    # -- display -----------------------------------------------------------
    def _repr_(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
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
