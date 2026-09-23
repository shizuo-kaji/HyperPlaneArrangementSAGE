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
passed straight to ``fit``, ``divergence_free()``, ``evaluate_planar_field`` and
friends.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sage.functions.other import binomial
from sage.matrix.constructor import matrix, zero_matrix
from sage.modules.free_module_element import vector
from sage.rings.rational_field import QQ

from .arrangement import HyperplaneArrangement
from .field_tools import evaluate_affine_field, monomial_exponents as _monomial_exponents
from .vector_field import VectorField, VectorFieldModule

__all__ = [
    'ConvexPolyhedralDomain',
    'InterpolationData',
    'FitReport',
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


def coefficient_table(polynomial, n_spatial: int) -> List[Tuple[float, Tuple[int, ...]]]:
    """``[(coefficient, spatial exponents)]`` for fast repeated evaluation.

    The homogenising variable is dropped, which is the same as setting it to 1:
    an affine field never involves it with a positive exponent.
    """
    terms = []
    for exps, coefficient in polynomial.monomial_coefficients().items():
        terms.append((float(coefficient), tuple(int(e) for e in exps[:n_spatial])))
    return terms


def evaluate_terms(terms, points: np.ndarray) -> np.ndarray:
    """Evaluate a :func:`coefficient_table` on an ``(N, d)`` array of points.

    Substituting through Sage once per point dominates the cost as soon as a
    notebook evaluates a field on a plotting grid -- tens of thousands of calls
    into the symbolic layer for a polynomial with a handful of terms.  Reading
    the coefficients out once and evaluating with NumPy turns that into a few
    array operations per term.
    """
    out = np.zeros(points.shape[0], dtype=float)
    for coefficient, exps in terms:
        term = np.full(points.shape[0], coefficient, dtype=float)
        for q, e in enumerate(exps):
            if e:
                term = term * points[:, q] ** e
        out += term
    return out


# ----------------------------------------------------------------------------
# data containers
# ----------------------------------------------------------------------------
@dataclass
class InterpolationData:
    """Observations ``(x_s, u_s)`` with the bookkeeping the paper's tables need.

    ``points`` and ``velocities`` are kept as exact base-field matrices when the
    input is rational, so that ranks are exact rather than thresholded.
    """

    points: List[Tuple]
    velocities: List[Tuple]

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self):
        return iter(zip(self.points, self.velocities))

    def head(self, n: int) -> 'InterpolationData':
        """The first ``n`` observations, as used by the paper's rank tables."""
        return InterpolationData(self.points[:n], self.velocities[:n])

    def as_dict(self) -> Dict[Tuple, Tuple]:
        """The ``{point: velocity}`` mapping that :func:`fit_vf` consumes."""
        return {tuple(float(c) for c in p): tuple(float(c) for c in u)
                for p, u in zip(self.points, self.velocities)}


@dataclass
class FitReport:
    """The outcome of a bounded-degree fit, with exact rank diagnostics.

    Attributes
    ----------
    degree, dimension
        The degree bound ``k`` and ``dim Poly_d(P)_{<=k}``.
    rank, augmented_rank
        Ranks of the evaluation matrix ``A`` and of ``[A | b]``.  Exact
        (rational) whenever the data and the basis are rational.
    interpolates
        ``rank == augmented_rank``: the data lie in the image of the evaluation
        map, so the minimum of the fitting error is exactly zero.
    unique
        ``rank == dimension``: the evaluation map is injective on the model, so
        the minimiser is unique.
    residual
        The numerical sum of squared errors of the returned field, or ``None``
        when only the ranks were requested.
    """

    degree: int
    dimension: int
    rank: int
    augmented_rank: int
    residual: Optional[float] = None
    field: Optional[VectorField] = None
    exact: bool = True

    @property
    def interpolates(self) -> bool:
        return self.rank == self.augmented_rank

    @property
    def unique(self) -> bool:
        return self.rank == self.dimension

    def _repr_(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        bits = [
            f'degree {self.degree}',
            f'dim {self.dimension}',
            f'rank A {self.rank}',
            f'rank [A|b] {self.augmented_rank}',
            'interpolates' if self.interpolates else 'no exact interpolation',
        ]
        if self.residual is not None:
            bits.append(f'residual {self.residual:.3e}')
        if not self.exact:
            bits.append('(numerical ranks)')
        return 'FitReport(' + ', '.join(bits) + ')'

    def row(self) -> Tuple[int, int, int, int]:
        """``(k, dim, rank A, rank [A|b])`` -- one row of the paper's tables."""
        return (self.degree, self.dimension, self.rank, self.augmented_rank)


# ----------------------------------------------------------------------------
# the domain
# ----------------------------------------------------------------------------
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
        sage: [P.dimension_of_model(k) for k in range(5)]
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
        self.m = self.facets.nrows()

        # The cone: the homogenised facets together with x_0 = 0, in the
        # convention of HyperplaneArrangement (the homogenising variable is the
        # *last* ring generator).
        cone_rows = [[base_field(0)] * self.d + [base_field(1)]]
        cone_rows.extend([list(r) for r in self.facets.rows()])
        self.arrangement = HyperplaneArrangement(matrix(base_field, cone_rows))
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

        The vertices are rationalised first and each facet equation is then
        solved for **exactly** from the vertices lying on it, rather than being
        read off scipy's unit-length hull normals.  That matters in practice:
        rationalising a normalised float normal produces coefficients with
        six-digit denominators, and the Groebner computation behind
        ``method='syzygy'`` is very sensitive to their size.  Solving exactly
        recovers the small integer equations one would write by hand.

        Unlike :meth:`HyperplaneArrangement._matrix_from_vertices`, the sign of
        each facet equation is kept, so ``h_i <= 0`` really does cut out the
        hull and :meth:`contains` is meaningful.
        """
        from scipy.spatial import ConvexHull, QhullError

        pts = np.asarray([[float(c) for c in v] for v in vertices], dtype=float)
        if pts.ndim != 2:
            raise ValueError('``vertices`` must be a list of coordinate tuples')
        d = pts.shape[1]
        if pts.shape[0] <= d:
            raise ValueError(f'need at least {d + 1} vertices in dimension {d}')
        try:
            hull = ConvexHull(pts)
        except QhullError as exc:
            raise ValueError('convex hull construction failed; check for degeneracy') from exc

        exact = [[_to_field(c, base_field, max_denominator) for c in v] for v in vertices]
        centroid = [sum(v[q] for v in exact) / len(exact) for q in range(d)]

        rows, seen = [], set()
        for simplex in hull.simplices:
            row = _hyperplane_through(([exact[int(i)] for i in simplex]), base_field, d)
            if row is None:
                continue
            value = sum(row[q] * centroid[q] for q in range(d)) + row[d]
            if value == 0:
                continue
            if value > 0:
                row = [-c for c in row]
            row = _clear_denominators(row, base_field)
            key = tuple(row)
            if key not in seen:
                seen.add(key)
                rows.append(row)
        domain = cls(rows, base_field=base_field)
        domain._vertices = [tuple(v) for v in exact]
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
        coords = [_to_field(c, self.K) for c in point]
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
        basis = np.asarray([[float(c) for c in row] for row in self.tangent_space(point)],
                           dtype=float)
        u = np.asarray([float(c) for c in velocity], dtype=float)
        if basis.size == 0:
            return np.zeros_like(u)
        q, _ = np.linalg.qr(basis.T)
        return q @ (q.T @ u)

    # -- the model spaces --------------------------------------------------
    def monomials(self, k: int) -> List:
        """The monomials of `R_{\\le k}` in the spatial variables."""
        return [self._monomial(e) for e in _monomial_exponents(k, self.d)]

    def _monomial(self, exps: Sequence[int]):
        out = self.S.one()
        for q, e in enumerate(exps):
            if e:
                out *= self.x[q] ** int(e)
        return out

    def ambient_dimension(self, k: int) -> int:
        """`\\dim R_{\\le k}^d = d\\binom{k+d}{d}`, the unconstrained model size."""
        if k < 0:
            return 0
        return int(self.d * binomial(k + self.d, self.d))

    def boundary_matrix(self, k: int):
        r"""The matrix of `B_k : R_{\le k}^d \to \bigoplus_i (R/(h_i))_{\le k}`.

        Columns are indexed by ``(monomial, component)`` pairs in the order of
        :meth:`monomials`, with the component index varying fastest; the row
        block of facet `i` is indexed by the monomials of degree at most `k` in
        the `d-1` coordinates that survive on `H_i`.  Its shape is therefore
        `m\binom{k+d-1}{d-1} \times d\binom{k+d}{d}`, exactly as in the paper,
        and

        .. math:: \mathrm{Poly}_\partial(\mathcal P)_{\le k} = \ker B_k .
        """
        if k < 0:
            return zero_matrix(self.K, 0, 0)
        column_exps = _monomial_exponents(k, self.d)
        n_cols = len(column_exps) * self.d
        if self.m == 0:
            return zero_matrix(self.K, 0, n_cols)

        blocks = []
        for i in range(self.m):
            blocks.append(self._facet_restriction_block(i, k, column_exps))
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

    def dimension_of_model(self, k: int, method: str = 'restriction') -> int:
        r"""`\dim \mathrm{Poly}_\partial(\mathcal P)_{\le k}`.

        ``method='restriction'`` uses `d\binom{k+d}{d} - \operatorname{rank} B_k`;
        ``method='resolution'`` reads it off a graded free resolution of the
        syzygy module, which is the alternating sum of the paper; ``'syzygy'``
        counts an explicit basis.  All three must agree.
        """
        if k < 0:
            return 0
        if method == 'restriction':
            B = self.boundary_matrix(k)
            return self.ambient_dimension(k) - (B.rank() if B.nrows() else 0)
        if method == 'resolution':
            if self.m == 0:
                return self.ambient_dimension(k)
            return int(self.arrangement.vf_dimension(k))
        if method == 'syzygy':
            return len(self.tangential_basis(k, method='syzygy'))
        raise ValueError(f'unknown method {method!r}')

    def tangential_basis(self, k: int, method: str = 'restriction') -> VectorFieldModule:
        r"""A basis of `\mathrm{Poly}_\partial(\mathcal P)_{\le k}`.

        The returned fields have `d` components in ``self.S``, free of the
        homogenising variable, so they can be handed directly to
        :func:`~hyperplane_arrangements.fit.fit_vf`,
        :meth:`VectorFieldModule.divergence_free` and the ``field_tools``
        evaluators.

        ``method='restriction'`` (default) takes `\ker B_k` and is independent of
        any Groebner computation.  ``method='syzygy'`` goes through the graded
        module `K(Q)` of Jacobian syzygies and the Euler projection
        `(\mathcal T_k g)_q = g_q(1, x) - x_q g_0(1, x)`; its generators are
        computed once and reused at every degree.
        """
        cached = self._basis_cache.get((k, method))
        if cached is not None:
            return cached
        if k < 0:
            out = VectorFieldModule([])
        elif method == 'restriction':
            out = self._basis_by_restriction(k)
        elif method == 'syzygy':
            out = self._basis_by_syzygy(k)
        else:
            raise ValueError(f"unknown method {method!r}; use 'restriction' or 'syzygy'")
        self._basis_cache[(k, method)] = out
        return out

    def _basis_by_restriction(self, k: int) -> VectorFieldModule:
        column_exps = _monomial_exponents(k, self.d)
        monomials = [self._monomial(e) for e in column_exps]
        if self.m == 0:
            gens = []
            for monomial in monomials:
                for q in range(self.d):
                    comps = [self.S.zero()] * self.d
                    comps[q] = monomial
                    gens.append(VectorField(vector(self.S, comps), self.S))
            return VectorFieldModule(gens)

        B = self.boundary_matrix(k)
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

    def _basis_by_syzygy(self, k: int) -> VectorFieldModule:
        generators = self.arrangement.tangential_generators()
        graded = generators.graded_component(k)
        if len(graded) == 0:
            return VectorFieldModule([])
        return graded.affine_basis()

    def cross_check(self, k: int) -> bool:
        """Assert that the two constructions give the same space at degree ``k``.

        Returns ``True``; raises :exc:`AssertionError` with the offending
        dimensions otherwise.  This is the practical test that the Euler
        projection, the syzygy coordinates and the facet restrictions all line
        up, and it is cheap enough to run inside a notebook.
        """
        by_restriction = self.tangential_basis(k, method='restriction')
        by_syzygy = self.tangential_basis(k, method='syzygy')
        n_r, n_s = len(by_restriction), len(by_syzygy)
        assert n_r == n_s, (
            f'degree {k}: restriction gives dimension {n_r}, syzygies give {n_s}')
        if n_r:
            # Every syzygy-route field must satisfy the exact divisibility test.
            for g in by_syzygy:
                assert self.is_tangential(g), (
                    f'degree {k}: a syzygy-route basis field is not tangential')
            for g in by_restriction:
                assert self.is_tangential(g), (
                    f'degree {k}: a restriction-route basis field is not tangential')
        by_resolution = self.dimension_of_model(k, method='resolution')
        assert n_r == by_resolution, (
            f'degree {k}: basis size {n_r} but the resolution predicts {by_resolution}')
        return True

    def is_tangential(self, field, tolerance: Optional[float] = None) -> bool:
        r"""Test `h_i \mid \xi[h_i]` for every facet.

        By the identity lemma this is equivalent to `\xi` being tangent to the
        whole boundary, not merely to finitely many sampled boundary points --
        which is exactly the guarantee sampled leakage cannot give.

        Over an exact coefficient ring the test is exact, and that is the test
        to trust.  A **numerically** fitted field is a different matter:
        :func:`~hyperplane_arrangements.fit.fit_vf` returns coefficients over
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
        for point, velocity in data:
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

    def residual_floor(self, data: 'InterpolationData') -> float:
        r"""`\sum_s \|u_s - u_s^\top\|^2`, the exact minimum of the fitting error.

        The minimum is over the whole module `\mathrm{Poly}_\partial(\mathcal P)`,
        every degree included, so a fit that does not reach this value is limited
        by its degree rather than by the data.  It is zero precisely when
        :meth:`is_compatible` holds.
        """
        total = 0.0
        for point, velocity in data:
            u = np.asarray([float(c) for c in velocity], dtype=float)
            total += float(np.sum((u - self.project_to_tangent_space(point, u)) ** 2))
        return total

    def interpolation_degree_bound(self, data: 'InterpolationData') -> int:
        r"""The constructive bound `n - 1 + \max_s |J_s|`, where
        `J_s = \{i : h_i(x_s) \ne 0\}`.

        Always at most `n - 1 + m`, and smaller when the samples sit on facets.
        """
        n = len(data)
        if n == 0:
            return 0
        widest = max(self.m - len(self.active_facets(p)) for p in data.points)
        return n - 1 + widest

    def lagrange_interpolant(self, data: 'InterpolationData', direction=None) -> VectorField:
        r"""The explicit tangential interpolant of the constructive proof.

        With `\lambda_s = \langle a, x_s\rangle` pairwise distinct,

        .. math::

            \xi = \sum_s L_s W_s u_s, \qquad
            L_s = \prod_{r \ne s}\frac{\langle a, x\rangle - \lambda_r}{\lambda_s - \lambda_r},
            \qquad W_s = \prod_{i \in J_s} \frac{h_i}{h_i(x_s)} .

        Each summand is tangential -- it vanishes on the facets that miss `x_s`
        and points along a constant admissible direction on the others -- so the
        sum is a certificate that compatible data are interpolable.  The degree
        is at most :meth:`interpolation_degree_bound`.

        ``direction`` overrides the automatic choice of `a`; it must separate the
        sample points.
        """
        if not self.is_compatible(data):
            raise ValueError('the data are not compatible with the boundary: some '
                             'prescribed velocity is not tangent to an incident facet '
                             '(see is_compatible / residual_floor)')
        points = [[_to_field(c, self.K) for c in p] for p in data.points]
        if len({tuple(p) for p in points}) != len(points):
            raise ValueError('sample points must be distinct')

        a = self._separating_direction(points) if direction is None else \
            [_to_field(c, self.K) for c in direction]
        lambdas = [sum(a[q] * p[q] for q in range(self.d)) for p in points]
        if len(set(lambdas)) != len(lambdas):
            raise ValueError('the given direction does not separate the sample points')

        linear = sum(a[q] * self.x[q] for q in range(self.d))
        total = [self.S.zero()] * self.d
        for s, (point, velocity) in enumerate(zip(points, data.velocities)):
            L = self.S.one()
            for r in range(len(points)):
                if r == s:
                    continue
                L *= (linear - lambdas[r]) / (lambdas[s] - lambdas[r])
            W = self.S.one()
            for i in range(self.m):
                value = self.evaluate_facets(point)[i]
                if value != 0:
                    W *= self.facet_polynomial(i) / value
            weight = L * W
            for q in range(self.d):
                u_q = _to_field(velocity[q], self.K)
                if u_q:
                    total[q] += weight * u_q
        return VectorField(vector(self.S, total), self.S)

    def _separating_direction(self, points) -> List:
        """A vector pairing the sample points to pairwise distinct values.

        The excluded directions form finitely many proper hyperplanes, so a short
        search over small integer vectors always succeeds; the coordinate
        directions are tried first to keep the interpolant sparse.
        """
        candidates: List[List] = []
        for q in range(self.d):
            candidates.append([self.K.one() if r == q else self.K.zero()
                               for r in range(self.d)])
        for bound in range(1, 8):
            for combo in itertools.product(range(-bound, bound + 1), repeat=self.d):
                if max(abs(c) for c in combo) != bound:
                    continue
                candidates.append([self.K(c) for c in combo])
        for candidate in candidates:
            values = [sum(candidate[q] * p[q] for q in range(self.d)) for p in points]
            if len(set(values)) == len(values):
                return candidate
        raise RuntimeError('no small integer direction separates the sample points')

    # -- fitting -----------------------------------------------------------
    def fit(self, data, k: int, *, method: str = 'restriction',
            basis: Optional[VectorFieldModule] = None,
            exact_ranks: bool = True, verbose: bool = False) -> FitReport:
        r"""Least-squares fit at degree ``k``, with exact rank diagnostics.

        Solves `\min_c \|Ac - b\|^2` over the model space and reports
        `\dim`, `\operatorname{rank} A` and `\operatorname{rank}[A\ b]`.  The
        ranks answer the two questions the residual alone cannot: whether exact
        interpolation is possible (`\operatorname{rank} A = \operatorname{rank}[A\ b]`)
        and whether the minimiser is unique (`\operatorname{rank} A = \dim`).

        ``basis`` fits inside a prescribed subspace instead -- for instance the
        divergence-free or harmonic subspace of the tangential model.
        """
        from .fit import fit_vf, evaluation_matrix

        data = _as_data(data)
        model = self.tangential_basis(k, method=method) if basis is None else basis
        dimension = len(model)
        if dimension == 0:
            zero = VectorField(vector(self.S, [self.S.zero()] * self.d), self.S)
            residual = float(sum(float(c) ** 2 for u in data.velocities for c in u))
            return FitReport(k, 0, 0, 0 if residual == 0 else 1, residual, zero, True)

        design, rhs, exact = evaluation_matrix(model, data.points, data.velocities,
                                               base_field=self.K, exact=exact_ranks)
        rank = design.rank()
        augmented = design.augment(rhs.column()).rank()

        field, residual = fit_vf(self.arrangement, data.as_dict(), model, verbose=verbose)
        return FitReport(k, dimension, int(rank), int(augmented), float(residual),
                         field, bool(exact))

    def fit_table(self, data, scenarios: Iterable[Tuple[int, int]], *,
                  method: str = 'restriction') -> List[FitReport]:
        """One :class:`FitReport` per ``(degree, number of observations)`` pair.

        Reproduces the paper's rank tables in one call.
        """
        data = _as_data(data)
        return [self.fit(data.head(n), k, method=method) for k, n in scenarios]

    # -- differential constraints -----------------------------------------
    def constrained_basis(self, k: int, constraint: str, *,
                          method: str = 'restriction') -> VectorFieldModule:
        """A basis of the tangential fields annihilated by a differential operator.

        ``constraint`` is one of ``'tangential'``, ``'divergence-free'``,
        ``'curl-free'`` (planar only) or ``'harmonic'``.  These are vector
        spaces, not `R`-submodules, so the result is a basis rather than a
        generating set.
        """
        base = self.tangential_basis(k, method=method)
        key = constraint.lower().replace('_', '-')
        if key in ('tangential', 'none'):
            return base
        if len(base) == 0:
            return base
        if key in ('divergence-free', 'div-free', 'divfree'):
            return base.divergence_free().vector_basis()
        if key in ('curl-free', 'rotation-free', 'rotfree', 'irrotational'):
            if self.d != 2:
                raise NotImplementedError('the scalar curl constraint is planar only')
            return base.curl_free().vector_basis()
        if key == 'harmonic':
            return base.harmonic().vector_basis()
        raise ValueError(f'unknown constraint {constraint!r}')

    def stream_function_basis(self, k: int) -> VectorFieldModule:
        r"""The planar divergence-free tangential fields, built directly.

        For a convex polygon with `m` edges and `B = \prod_i h_i`, the map
        `p \mapsto \nabla^\perp(Bp)` is an isomorphism from `R_{\le k+1-m}` onto
        the divergence-free tangential fields of degree at most `k`, where
        `\nabla^\perp \psi = (\partial_2\psi, -\partial_1\psi)`.  Hence the
        dimension is `\binom{k+3-m}{2}`.

        This is far cheaper than intersecting the kernel of the divergence with
        the tangential model, and it produces the same space; the notebook uses
        it as an independent check on
        :meth:`constrained_basis` with ``'divergence-free'``.
        """
        if self.d != 2:
            raise NotImplementedError('the stream-function construction is planar only')
        top = k + 1 - self.m
        if top < 0:
            return VectorFieldModule([])
        B = self.facet_product()
        x, y = self.x[0], self.x[1]
        gens = []
        for exps in _monomial_exponents(top, 2):
            psi = B * self._monomial(exps)
            gens.append(VectorField(vector(self.S, [psi.derivative(y), -psi.derivative(x)]),
                                    self.S))
        return VectorFieldModule(gens)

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

    def stream_function_dimension(self, k: int) -> int:
        """`\\binom{k+3-m}{2}`, with the zero convention of the paper."""
        if self.d != 2:
            raise NotImplementedError('the stream-function construction is planar only')
        r = k + 3 - self.m
        return int(binomial(r, 2)) if r >= 2 else 0

    # -- boundary diagnostics ---------------------------------------------
    def boundary_leakage(self, field, samples_per_facet: int = 120, seed=None):
        r"""Sampled `|\xi \cdot n|` on the boundary: points, normals, values.

        A tangential field leaks only at the level of floating-point error, so
        this is the numerical counterpart of the exact test
        :meth:`is_tangential`.  For `d = 2` the samples are equally spaced along
        each edge; for `d \ge 3` they are drawn uniformly at random from each
        facet by rejection.
        """
        points, normals = self.sample_boundary(samples_per_facet, seed=seed)
        if len(points) == 0:
            return points, normals, np.zeros(0)
        values = np.array([
            float(np.dot(self._evaluate_float(field, p), n))
            for p, n in zip(points, normals)
        ])
        return points, normals, np.abs(values)

    def sample_boundary(self, samples_per_facet: int = 120, seed=None):
        """Boundary sample points with their outward unit normals."""
        from .field_tools import _rng

        if self.m == 0:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        rng = _rng(seed)
        vertices = self.vertices()
        points, normals = [], []
        for i in range(self.m):
            row = [float(c) for c in self.facets.row(i)]
            normal = np.asarray(row[:self.d], dtype=float)
            norm = np.linalg.norm(normal)
            if norm == 0:
                continue
            unit = normal / norm
            on_facet = [v for v in vertices
                        if abs(float(np.dot(np.asarray(v, dtype=float), normal)) + row[self.d]) < 1e-9]
            if len(on_facet) < self.d:
                continue
            facet_points = _sample_facet(np.asarray(on_facet, dtype=float),
                                         samples_per_facet, rng)
            for p in facet_points:
                points.append(p)
                normals.append(unit)
        if not points:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        return np.asarray(points, dtype=float), np.asarray(normals, dtype=float)

    def vertices(self) -> List[Tuple[float, ...]]:
        """The vertices of `\\mathcal P`, computed from the facets if unknown."""
        cached = getattr(self, '_vertices', None)
        if cached is not None:
            return [tuple(float(c) for c in v) for v in cached]
        found = []
        for combo in itertools.combinations(range(self.m), self.d):
            sub = matrix(self.K, [list(self.facets.row(i))[:self.d] for i in combo])
            if sub.rank() < self.d:
                continue
            rhs = vector(self.K, [-self.facets[i, self.d] for i in combo])
            candidate = sub.solve_right(rhs)
            if self.contains(candidate):
                key = tuple(candidate)
                if key not in {tuple(v) for v in found}:
                    found.append(candidate)
        ordered = [tuple(float(c) for c in v) for v in found]
        if self.d == 2 and len(ordered) > 2:
            centre = np.mean(np.asarray(ordered, dtype=float), axis=0)
            ordered.sort(key=lambda p: float(np.arctan2(p[1] - centre[1], p[0] - centre[0])))
        return ordered

    def _evaluate_float(self, field, point) -> np.ndarray:
        return evaluate_affine_field(field, point, self.x, self.x0)

    def evaluate_exact(self, field, point) -> List:
        """Evaluate an affine field at ``point`` over the base field."""
        substitution = {self.x[q]: _to_field(point[q], self.K) for q in range(self.d)}
        substitution[self.x0] = self.K.one()
        return [self.K(c.subs(substitution)) for c in list(field)[:self.d]]

    def evaluate(self, field, points) -> np.ndarray:
        """Evaluate an affine field at one point or at many."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if pts.shape[0] == 0:
            return np.zeros((0, self.d))
        tables = [coefficient_table(c, self.d) for c in list(field)[:self.d]]
        return np.column_stack([evaluate_terms(t, pts) for t in tables])

    # -- display -----------------------------------------------------------
    def _repr_(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        return (f'Convex polyhedral domain in R^{self.d} with {self.m} facet'
                f'{"" if self.m == 1 else "s"}')


# ----------------------------------------------------------------------------
# module-level helpers
# ----------------------------------------------------------------------------
def _clear_denominators(row, base_field):
    """Scale a facet row to coprime integers, preserving its sign."""
    if base_field is not QQ:
        return row
    from sage.arith.functions import lcm
    from sage.arith.misc import gcd

    scale = 1
    for c in row:
        if c:
            scale = lcm(scale, c.denominator())
    scaled = [c * scale for c in row]
    common = 0
    for c in scaled:
        if c:
            common = abs(c.numerator()) if common == 0 else gcd(common, abs(c.numerator()))
    if common == 0:
        common = 1
    return [QQ(c.numerator() // common) for c in scaled]


def _hyperplane_through(points, base_field, d):
    r"""The exact affine equation `(\alpha, \ell)` of the hyperplane through ``points``.

    Returns ``None`` when the points are affinely dependent, which happens for
    the extra simplices a triangulated facet of a higher-dimensional hull is cut
    into -- those repeat a hyperplane already found, so skipping them is safe.
    """
    rows = [list(p) + [base_field.one()] for p in points]
    kernel = matrix(base_field, rows).right_kernel().matrix()
    if kernel.nrows() != 1:
        return None
    return list(kernel.row(0))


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
    if facet_vertices.shape[0] == 1:
        return facet_vertices.copy()
    if facet_vertices.shape[0] == 2:
        ts = np.linspace(0.0, 1.0, count, endpoint=endpoint)
        return np.outer(1 - ts, facet_vertices[0]) + np.outer(ts, facet_vertices[1])
    weights = rng.dirichlet(np.ones(facet_vertices.shape[0]), size=count)
    return weights @ facet_vertices


def _as_data(data) -> InterpolationData:
    """Accept an :class:`InterpolationData`, a dict, or a list of pairs."""
    if isinstance(data, InterpolationData):
        return data
    if isinstance(data, dict):
        items = list(data.items())
    else:
        items = [tuple(item) for item in data]
    return InterpolationData([tuple(p) for p, _ in items], [tuple(u) for _, u in items])
