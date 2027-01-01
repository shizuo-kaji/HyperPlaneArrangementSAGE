r"""
Central hyperplane arrangements and logarithmic derivations

Let `\mathcal A` be a set of distinct hyperplanes through the origin in
`K^n`. Their defining forms `\alpha_i` are the rows of a coefficient
matrix. The row indices label the hyperplanes throughout the intersection
lattice. For instance, the three lines of a pencil meet at the origin::

    sage: from hyperplane_arrangements import HyperplaneArrangement as HA
    sage: A = HA([[1, 0], [0, 1], [1, -1]])
    sage: A.flat_closure([0, 1])
    (2, (0, 1, 2))
    sage: A.characteristic_polynomial()
    t^2 - 3*t + 2

For `S=K[x_0,\ldots,x_{n-1}]` and nonnegative multiplicities `m_i`, set

.. MATH::

    D(\mathcal A,m) =
    \{ \theta \in \operatorname{Der}_K(S) \mid
       \theta(\alpha_i) \in \alpha_i^{m_i} S \text{ for all } i \}.

Ordinary logarithmic derivations have all `m_i=1`. Coefficient degree
gives the grading. The Euler field generates the degree-one piece of
the pencil above, and a second generator appears in degree two::

    sage: A.degrees()
    [1, 2]
    sage: A.graded_dimension(1), A.graded_dimension(2)
    (1, 3)
    sage: x, y = A.v
    sage: A.is_logarithmic([x*(x-y), 0])
    True

Use :meth:`HyperplaneArrangement.cone` for affine data and
:meth:`HyperplaneArrangement.to_sage` for Sage's native arrangement.
"""
import itertools
import warnings
from operator import index
from copy import copy
from typing import List, Tuple, Union, Optional


from sage.structure.sage_object import SageObject
from sage.misc.cachefunc import cached_method
from sage.misc.lazy_attribute import lazy_attribute
from sage.rings.integer_ring import ZZ
from sage.rings.integer import Integer
from sage.rings.rational_field import QQ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.functions.other import binomial
from sage.libs.singular.function_factory import singular_function, lib as singular_lib
from sage.structure.element import Vector
from sage.structure.sequence import Sequence

from sage.misc.misc_c import prod

from .utils import (
    minbase,
    is_distinct_planes,
    remove_duplicate_planes,
)
from .vector_field import VectorField, VectorFieldModule

singular_lib('presolve.lib')
syz = singular_function("syz")


class HyperplaneArrangement(SageObject):
    r"""
    A central arrangement with a fixed ordering of its hyperplanes.

    INPUT:

    - ``mat`` -- a Sage matrix over a field or a sequence of normal rows.
      Normals must be nonzero and pairwise nonproportional.
    - ``multiplicity`` -- (optional) one nonnegative integer per row.
      Methods with ``weighted=True`` use these orders of divisibility.
    - ``base_field`` -- field for a sequence of rows (default: ``QQ``).
      A Sage matrix supplies its own field.
    - ``coordinate_ring`` -- (optional) polynomial ring over that field
      with one variable per column

    The immutable matrix ``mat`` has ``num_planes`` rows and ``n`` columns.
    The attributes ``K``, ``S`` and ``v`` give the field, coordinate ring and
    tuple of variables. The polynomial ``Q`` uses each defining form once,
    regardless of the multiplicities.

    EXAMPLES::

        sage: from hyperplane_arrangements import HyperplaneArrangement as HA
        sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 3])
        sage: A.Q, A.degrees(), A.degrees(weighted=True)
        (x0*x1, [1, 1], [2, 3])
        sage: A.is_logarithmic(A.euler(), weighted=True)
        False

    Use a matrix with zero rows to retain the ambient dimension::

        sage: B = HA(matrix(QQ, 0, 3))
        sage: B.n, B.Q, B.graded_dimension(0)
        (3, 1, 3)

    TESTS::

        sage: HA([[1, 2], [-2, -4]])
        Traceback (most recent call last):
        ...
        ValueError: the given arrangement contains zero normals or duplicated planes
    """

    def __init__(self, mat, *, multiplicity=None, base_field=QQ, coordinate_ring=None):
        self.mat = copy(mat) if hasattr(mat, 'nrows') else matrix(base_field, mat)
        self.K = self.mat.base_ring()
        if not self.K.is_field():
            raise ValueError("The base ring must be a field.")
        if not is_distinct_planes(self.mat):
            raise ValueError('the given arrangement contains zero normals or duplicated planes')
        self.mat.set_immutable()
        self.num_planes, self.n = self.mat.dimensions()
        self.S = PolynomialRing(self.K, 'x', self.n) if coordinate_ring is None else coordinate_ring
        if self.S.ngens() != self.n or self.S.base_ring() != self.K:
            raise ValueError('coordinate ring must match the field and ambient dimension')
        self.v = self.S.gens()
        self.multiplicity = None if multiplicity is None else [index(m) for m in multiplicity]
        if self.multiplicity is not None and (
                len(self.multiplicity) != self.num_planes or any(m < 0 for m in self.multiplicity)):
            raise ValueError('provide one nonnegative multiplicity per hyperplane')

    @lazy_attribute
    def Q(self):
        r"""
        The reduced defining polynomial, expanded on first use.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0],[0,1]], multiplicity=[2,3])
            sage: A.Q
            x0*x1
        """
        return prod(self.linear_forms(), self.S.one())

    def _repr_(self):
        r"""
        Return a summary without computing the rank or a resolution.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: HA([[1, 0]])
            Central arrangement of 1 hyperplane in dimension 2 over Rational Field
            sage: HA([[1, 0], [0, 1]], multiplicity=[2, 1])
            Central multiarrangement of 2 hyperplanes in dimension 2 over Rational Field
            sage: HA(matrix(QQ, 0, 3))
            Central arrangement of 0 hyperplanes in dimension 3 over Rational Field
        """
        weighted = self.multiplicity is not None and any(m != 1 for m in self.multiplicity)
        kind = "multiarrangement" if weighted else "arrangement"
        noun = "hyperplane" if self.num_planes == 1 else "hyperplanes"
        return (f"Central {kind} of {self.num_planes} {noun} "
                f"in dimension {self.n} over {self.K}")

    @classmethod
    def from_polynomial(cls, polynomial):
        r"""
        Construct an arrangement by factoring a defining polynomial.

        INPUT:

        - ``polynomial`` -- a nonzero scalar times a product of homogeneous
          linear polynomials over a field

        OUTPUT:

        The arrangement with one row per distinct factor. Repeated factors
        supply the multiplicities. The reduced polynomial ``Q`` retains the
        scalar factor and the variable names.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: A = HA.from_polynomial(2*x^2*y*(x-y))
            sage: A.Q == 2*x*y*(x-y)
            True
            sage: sorted(A.multiplicity), A.degrees(weighted=True)
            ([1, 1, 2], [2, 2])

        TESTS::

            sage: HA.from_polynomial(x*(y-1))
            Traceback (most recent call last):
            ...
            ValueError: a central arrangement requires homogeneous linear factors
        """
        ring = polynomial.parent()
        if isinstance(ring, PolynomialRing_generic):
            ring = PolynomialRing(ring.base_ring(), 1, names=ring.variable_names())
            polynomial = ring(polynomial(ring.gen()))
        if not polynomial:
            raise ValueError('the defining polynomial must be nonzero')
        if not ring.base_ring().is_field():
            raise ValueError('the base ring must be a field')
        factors = []
        if not polynomial.is_constant():
            factors = [(polynomial, 1)] if polynomial.degree() == 1 else polynomial.factor()
        rows, powers = [], []
        reduced = polynomial
        for form, power in factors:
            if form.degree() != 1 or form.constant_coefficient() != 0:
                raise ValueError('a central arrangement requires homogeneous linear factors')
            rows.append([form.derivative(x) for x in ring.gens()])
            powers.append(int(power))
            if power > 1:
                reduced //= form**(power - 1)
        normals = matrix(ring.base_ring(), len(rows), ring.ngens(), rows)
        result = cls(normals, coordinate_ring=ring,
                     multiplicity=powers if any(m > 1 for m in powers) else None)
        result.Q = reduced
        return result

    @classmethod
    def cone(cls, normals, offsets_by_dir, *, base_field=QQ):
        r"""
        Homogenize affine hyperplanes and adjoin the hyperplane at infinity.

        INPUT:

        - ``normals`` -- rows `a_i` of affine normal vectors
        - ``offsets_by_dir`` -- one iterable of offsets `c` per row, in the
          given scale of the equation `a_i \cdot x=c`
        - ``base_field`` -- coefficient field (default: ``QQ``)

        OUTPUT:

        A central arrangement with final coordinate `t`. Row zero defines
        `t=0`. The remaining rows `(a_i,-c)` occur in input order, with
        coincident hyperplanes included once. A zero-row matrix specifies
        the dimension of an empty input.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA.cone([[1, 0], [0, 1]], [[0, 1, 1], [0]])
            sage: A.mat
            [ 0  0  1]
            [ 1  0  0]
            [ 1  0 -1]
            [ 0  1  0]
            sage: A.restriction(0).multiplicity
            [2, 1]
        """
        from .affine import _equations
        rows = _equations(normals, offsets_by_dir, base_field)
        infinity = matrix(base_field, [[0] * (rows.ncols() - 1) + [1]])
        return cls(infinity.stack(rows))

    def n_regions(self, base_field=None):
        r"""
        Return the chamber count of a real arrangement.

        INPUT:

        - ``base_field`` -- (optional) characteristic-zero field to use for
          the computation, defaulting to the field of the normals

        ALGORITHM:

        Evaluate `(-1)^n \chi_{\mathcal A}(-1)` by Zaslavsky's formula.
        The chamber interpretation assumes a real realization.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: HA(matrix.identity(QQ, 3)).n_regions()
            8
        """
        K = self.K if base_field is None else base_field
        if K.characteristic() != 0:
            raise TypeError('base field must have characteristic zero')
        if K != self.K and self.num_planes:
            return int(self.to_sage(base_field=K).n_regions())
        return int((-1)**self.n * self.characteristic_polynomial()(-1))

    @cached_method
    def to_sage(self, base_field=None):
        r"""
        Convert the underlying hyperplanes to a native Sage arrangement.

        INPUT:

        - ``base_field`` -- (optional) field to which the normals are coerced

        OUTPUT:

        An element of Sage's ``HyperplaneArrangements`` with the same variable
        names. The conversion forgets multiplicities and issues a warning
        when any multiplicity exceeds one.

        Sage may reorder or normalize the hyperplanes. A native sign vector
        follows the order of ``B.hyperplanes()``. For a real arrangement,
        evaluating ``self.mat`` keeps the original labels and orientations.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, 1]])
            sage: B = A.to_sage()
            sage: B.n_regions() == A.n_regions()
            True
            sage: p = vector(QQ, [1, -2])
            sage: tuple(B.sign_vector(p)) in {tuple(s) for s, face in B.closed_faces()}
            True
            sage: tuple(t.sign() for t in A.mat * p)
            (1, -1, -1)
        """
        if self.multiplicity is not None and any(m > 1 for m in self.multiplicity):
            warnings.warn(
                "This arrangement has multiplicities > 1. "
                "Native Sage HyperplaneArrangements combinatorial methods "
                "may ignore these multiplicities.",
                UserWarning
            )

        from sage.geometry.hyperplane_arrangement.arrangement import HyperplaneArrangements
        K = base_field if base_field is not None else self.K
        Hs = HyperplaneArrangements(K, tuple(str(v) for v in self.v))
        gens = Hs.gens()
        normals = self.mat if K == self.K else self.mat.change_ring(K)
        planes = [sum(a * x for a, x in zip(row, gens) if a) for row in normals.rows()]
        if not planes:
            return Hs()
        return Hs(planes)

    @cached_method
    def poincare_polynomial(self):
        r"""
        Return the Poincaré polynomial `(-x)^n \chi_{\mathcal A}(-1/x)`.

        The result belongs to `\QQ[x]`, independently of the field of the
        arrangement.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: HA([[1, 0], [0, 1], [1, -1]]).poincare_polynomial()
            2*x^2 + 3*x + 1
        """
        chi = self.characteristic_polynomial()
        return PolynomialRing(QQ, 'x')([(-1)**k * chi[self.n - k] for k in range(self.n + 1)])

    @cached_method
    def euler(self):
        r"""
        Return the Euler field `E=\sum_i x_i \partial_{x_i}`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 2, 3]])
            sage: A.euler()
            (x0, x1, x2)
            sage: A.is_logarithmic(A.euler())
            True
        """
        return VectorField(vector(self.v), self.S)

    @cached_method
    def jacobian_ideal(self):
        r"""
        Return the ideal generated by all partial derivatives of ``Q``.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]])
            sage: A.jacobian_ideal() == A.S.ideal(A.v)
            True
        """
        return self.S.ideal([self.Q.derivative(x) for x in self.v])

    def _weights(self, weighted):
        """Snapshot mutable multiplicities before looking up a cached module."""
        if not weighted or self.multiplicity is None:
            return None
        weights = tuple(map(index, self.multiplicity))
        if len(weights) != self.num_planes or any(m < 0 for m in weights):
            raise ValueError("provide one nonnegative multiplicity per hyperplane")
        return weights if any(m != 1 for m in weights) else None

    def minimal_generators(self, *, weighted: bool = False, method: str = 'basis',
                           max_degree: Optional[int] = None) -> VectorFieldModule:
        r"""
        Compute minimal homogeneous generators of the logarithmic module.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the stored
          multiplicities when available.
        - ``method`` -- ``'basis'`` (default), ``'jacobian'``, ``'syzygy'`` or ``'linear'``
        - ``max_degree`` -- (optional) nonnegative inclusive cutoff for
          ``method='linear'``. With a cutoff, higher generators may be missing.

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`.
        For a nonempty ordinary arrangement the default method puts the
        Euler field first. Use :meth:`tangential_generators` for its complement.

        ALGORITHM:

        The default method imposes divisibility along independent normals
        by a change of coordinates. It solves only the remaining conditions
        by syzygies. A certified uniform configuration admits explicit
        product generators. In the ordinary case every generator after
        Euler kills the first defining form.

        The ``'jacobian'`` method uses the partials of the defining
        polynomial. It falls back to the full divisibility system for
        prescribed weights or when the characteristic divides the number
        of hyperplanes. Use ``'syzygy'`` to impose all walls directly.

        The ``'linear'`` method takes successive homogeneous kernels modulo
        multiples of lower-degree generators. Without a cutoff it certifies a
        basis by its determinant or completes the list by direct syzygies.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, -1]])
            sage: A.minimal_generators(method='linear', max_degree=1).degrees()
            [1]
            sage: A.minimal_generators(method='syzygy').degrees()
            [1, 2]
            sage: A.minimal_generators()[0].v == A.euler().v
            True

        TESTS::

            sage: HA([[1, 0], [0, 1]], base_field=GF(2)).degrees()
            [1, 1]
            sage: A.minimal_generators(max_degree=2)
            Traceback (most recent call last):
            ...
            ValueError: max_degree is only supported for method='linear'
        """
        if method not in ('basis', 'jacobian', 'syzygy', 'linear'):
            raise ValueError(f"unknown method {method!r}; use 'basis', 'jacobian', 'syzygy', or 'linear'")
        if max_degree is not None:
            if method != 'linear':
                raise ValueError("max_degree is only supported for method='linear'")
            max_degree = index(max_degree)
            if max_degree < 0:
                raise ValueError('max_degree must be nonnegative')
        weights = self._weights(weighted)
        return self._cached_minimal_generators(weights, method, max_degree)

    @cached_method
    def _cached_minimal_generators(self, weights, method, max_degree):
        if self.n <= 1 and method != 'linear':
            method = 'basis'
        if method == 'basis':
            from ._basis_derivations import basis_generators
            from ._coefficient_descent import descend_arrangement
            descent = descend_arrangement(self)
            if descent is not None:
                B, lift = descent
                gens = basis_generators(B, weights)
                fields = VectorFieldModule(vector(self.S, [lift(f) for f in g]) for g in gens)
                if hasattr(gens, '_uniform_rank'):
                    fields._uniform_rank = gens._uniform_rank
                return fields
            return basis_generators(self, weights)
        if method == 'linear':
            from ._graded_derivations import linear_generators
            return linear_generators(self, max_degree, weights)
        if weights is not None:
            if not any(weights):
                return VectorFieldModule(matrix.identity(self.S, self.n).rows())
            constraints = [(i, alpha**m) for i, (alpha, m) in
                           enumerate(zip(self.linear_forms(), weights)) if m]
            return VectorFieldModule(self._facet_kernel(constraints))
        if method == 'jacobian':
            if not self.num_planes:
                return VectorFieldModule(matrix.identity(self.S, self.n).rows())
            if self.K.characteristic() and self.num_planes % self.K.characteristic() == 0:
                # Euler(Q) = m Q vanishes in this field. Split along a defining
                # hyperplane and compute its horizontal complement directly.
                return self._facet_generators()
            gens = [self.euler()] + [self.euler_complement(u, self.linear_forms()[0])
                                     for u in minbase(self.jacobian_ideal().syzygy_module()) if u]
            return VectorFieldModule(gens)
        if method == 'syzygy':
            if self.num_planes:
                generators = self._facet_generators()
                return VectorFieldModule(sorted(generators, key=lambda g: g.degree()))
            return VectorFieldModule(matrix.identity(self.S, self.n).rows())

    def _facet_generators(self):
        """Euler and generators horizontal along the first wall, in any characteristic."""
        constraints = [(i, form if i else self.S.zero()) for i, form in enumerate(self.linear_forms())]
        return VectorFieldModule([self.euler(), *self._facet_kernel(constraints)])

    def _facet_kernel(self, constraints):
        """Rows v with normal_i · v divisible by the indicated facet power (zero means equality)."""
        indices = [i for i, _ in constraints]
        target = self.S ** len(indices)
        columns = [target(col) for col in self.mat.matrix_from_rows(indices).columns()]
        columns.extend(power * target.gen(j) for j, (_, power) in enumerate(constraints) if power)
        projected = [vector(self.S, rel[:self.n]) for rel in syz(Sequence(columns))]
        return minbase([row for row in projected if row]) if any(projected) else []

    @cached_method
    def tangential_generators(self):
        r"""
        Return the ordinary generators complementary to the Euler field.

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`.
        For an empty arrangement, retain all constant generators.

        For an arrangement built with :meth:`cone`, the complement consists
        of fields killing the final coordinate `t`. Its homogeneous piece of
        degree `k` gives the affine tangent fields of degree at most `k` on
        the chart `t=1`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA.cone([[1, 0], [0, 1]], [[0, 1], [0, 1]])
            sage: G = A.tangential_generators()
            sage: G.degrees(), all(g[-1] == 0 for g in G)
            ([2, 2], True)
            sage: len(G.graded_component(2).affine_basis())
            2
        """
        gens = self.minimal_generators()
        return gens[1:] if self.num_planes else gens

    @cached_method
    def tangential_dimension(self, degree: int):
        r"""
        Return the dimension of the degree-`k` Euler complement.

        INPUT:

        - ``degree`` -- integer coefficient degree `k`

        For a nonempty arrangement this omits the degree-`k` multiples
        of the Euler field. The empty arrangement keeps the entire module.
        See :meth:`graded_dimension` for the full homogeneous piece.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, -1]])
            sage: A.tangential_dimension(2), A.graded_dimension(2)
            (1, 3)
        """
        degree = index(degree)
        if degree < 0:
            return ZZ.zero()
        dim = self.minimal_free_resolution().dimension(degree)
        if self.num_planes and degree:
            dim -= binomial(degree + self.n - 2, self.n - 1)
        return ZZ(dim)

    def degrees(self, *, weighted: bool = False):
        r"""
        Return the sorted degrees of minimal homogeneous generators.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded
          multiplicities if present.

        For a free module these are the exponents. For generator order, read
        ``g.degree()`` on the individual fields in :meth:`minimal_generators`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 0])
            sage: A.degrees(), A.degrees(weighted=True)
            ([1, 1], [0, 2])
        """
        return self.minimal_generators(weighted=weighted).degrees()

    @property
    def is_free(self):
        r"""
        Whether the ordinary logarithmic module is free.

        This property compares the number of minimal generators with the
        ambient dimension. See :meth:`freeness_test` for an alternative that
        also handles prescribed multiplicities.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.is_free, A.addition([1, 1, 1]).is_free
            (True, False)
        """
        return len(self.degrees()) == self.n

    @cached_method
    def linear_forms(self):
        r"""
        Return the defining linear forms in row order.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: HA([[1, 0], [0, 1], [1, -1]]).linear_forms()
            [x0, x1, x0 - x1]
        """
        return [sum(self.mat[i, j]*self.v[j] for j in range(self.n)) for i in range(self.mat.nrows())]

    def is_logarithmic(self, field, *, weighted: bool = False) -> bool:
        r"""
        Test the normal divisibility conditions for a polynomial field.

        INPUT:

        - ``field`` -- a vector field or sequence of `n` coefficients in ``S``
        - ``weighted`` -- boolean (default: ``False``). Use the recorded
          multiplicities if present. A zero weight imposes no condition.

        OUTPUT:

        Whether `\alpha_i^{m_i}` divides `\theta(\alpha_i)` for every row,
        using `m_i=1` in the ordinary case.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 0])
            sage: x, y = A.v
            sage: A.is_logarithmic([x^2, 1]), A.is_logarithmic([x^2, 1], weighted=True)
            (False, True)
        """
        if len(field) != self.n:
            raise ValueError(f'expected {self.n} vector components')
        components = vector(self.S, list(field))
        values = self.mat * components
        from ._coefficient_descent import _algebraic, exact_quotient
        if _algebraic(self.S):
            weights = self._weights(weighted) or (1,) * self.num_planes
            return all(exact_quotient(value, form**m) is not None
                       for form, m, value in zip(self.linear_forms(), weights, values) if m)
        if weighted and self.multiplicity is not None:
            weights = self._weights(True)
            return all((form**m).divides(value)
                       for form, m, value in zip(self.linear_forms(), weights, values) if m)
        return all(form.divides(value) for form, value in zip(self.linear_forms(), values))

    def logarithmic_forms(self, p=1, *, weighted=False):
        r"""
        Return the module `\Omega^p(\mathcal A,m)` of logarithmic forms.

        INPUT:

        - ``p`` -- exterior degree between zero and the ambient dimension
        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        OUTPUT:

        A :class:`~hyperplane_arrangements.log_forms.LogarithmicForms`
        with a common denominator. Coefficient degrees give `dx_i` degree zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0],[0,1],[1,-1]])
            sage: A.logarithmic_forms().degrees()
            [-2, -1]
            sage: A.logarithmic_forms(2).degrees()
            [-3]
        """
        return self._forms(index(p), self._weights(weighted))

    @cached_method
    def _forms(self, p, weights):
        from .log_forms import LogarithmicForms
        return LogarithmicForms(self, p, weighted=weights is not None)

    def minimal_free_resolution(self, *, weighted=False, module='D', p=1):
        r"""
        Resolve a logarithmic module starting with its generators in degree zero.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.
        - ``module`` -- ``'D'`` (derivations, default) or ``'omega'`` (forms)
        - ``p`` -- exterior degree for forms (default: one)

        OUTPUT:

        A :class:`~hyperplane_arrangements.log_resolution.MinimalFreeResolution`.
        Column `j` of ``R.matrix(0)`` is the numerator of generator `j`.
        The columns of ``R.matrix(1)`` are minimal relations on this list.
        See :meth:`free_resolution` for Sage's ambient quotient convention.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
            sage: A.minimal_free_resolution().betti_table()
            ({1: 1, 2: 3}, {3: 1})
            sage: A.minimal_free_resolution(module='omega').betti_table()
            ({-1: 4}, {0: 1})
        """
        if module == 'omega':
            return self.logarithmic_forms(p, weighted=weighted).minimal_free_resolution()
        if module != 'D' or index(p) != 1:
            raise ValueError("choose module='D' with p=1 or module='omega'")
        return self._derivation_resolution(self._weights(weighted))

    @cached_method
    def _derivation_resolution(self, weights):
        from .log_resolution import MinimalFreeResolution
        gens = self._cached_minimal_generators(weights, 'basis', None)
        rows = gens.coefficient_matrix() if self.n else matrix(self.S, 0, 0)
        rank = getattr(gens, '_uniform_rank', None)
        uniform = (self, rank, None) if rank is not None else None
        return MinimalFreeResolution(rows, _uniform=uniform)

    def free_resolution(self, *, weighted=False):
        r"""
        Return a Sage graded resolution of the ambient quotient `S^n/D`.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        The derivation generators appear in homological degree one, with
        the ambient module in degree zero. Constant generators can give
        unit entries in this first map. For a minimal resolution of `D`
        itself use :meth:`minimal_free_resolution`. In ambient dimension
        zero this returns Sage's ordinary zero resolution.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, -1]])
            sage: A.free_resolution().betti(1)
            {1: 1, 2: 1}
        """
        return self._ambient_resolution(self._weights(weighted))

    @cached_method
    def _ambient_resolution(self, weights):
        from .log_resolution import _AmbientResolution
        if not self.n:
            from sage.homology.free_resolution import FreeResolution
            return FreeResolution(matrix(self.S, 0, 0))
        return _AmbientResolution(self._derivation_resolution(weights))

    def euler_complement(self, g, alpha=None):
        r"""
        Subtract the Euler multiple determined by a linear form.

        INPUT:

        - ``g`` -- a Sage coefficient vector of a derivation `\theta`
        - ``alpha`` -- (optional) a nonzero linear form, its normal vector, or
          a coordinate index. The default is the last coordinate.

        OUTPUT:

        The field `\theta-q E`, where `q` is the polynomial quotient of
        `\theta(\alpha)` by `\alpha`. The result kills `\alpha` when the
        division is exact, as for a logarithmic field and a defining form.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]])
            sage: x, y = A.v
            sage: A.euler_complement(vector([x, 2*y]), y)
            (-x0, 0)
        """
        if alpha is None:
            ag = self.v[-1]
        elif isinstance(alpha, (int, Integer)) and not isinstance(alpha, bool):
            ag = self.v[index(alpha)]
        elif isinstance(alpha, (Vector, list, tuple)):
            vec = vector(self.K, alpha)
            if len(vec) != self.n or not vec:
                raise ValueError('alpha must be a nonzero vector of ambient dimension')
            ag = self.euler().v.dot_product(vec)
        elif hasattr(alpha, 'parent') and alpha.parent() is self.S:
            if not alpha or not alpha.is_homogeneous() or alpha.degree() != 1:
                raise ValueError('alpha must be a nonzero homogeneous linear form')
            ag = alpha
        else:
            raise TypeError('alpha must be None, an axis index, a normal vector, or a linear form')
        return VectorField(g - ag(*tuple(g)) // ag * self.euler().v, self.S)

    def restriction(self, ind_or_H):
        r"""
        Restrict the arrangement to a hyperplane `H`.

        INPUT:

        - ``ind_or_H`` -- a zero-based row index or a nonzero ambient normal.
          A normal may also specify a hyperplane outside the arrangement.

        OUTPUT:

        The arrangement `\mathcal A^H` in the coordinates remaining after
        eliminating the first nonzero coordinate of the normal. Equal
        restrictions merge. Their multiplicities count the original rows
        with that restriction, independently of any stored weights.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, -1]])
            sage: A.restriction(0).multiplicity
            [2]
            sage: A.restriction([1, 1]).multiplicity
            [3]
        """
        return self._restriction_data(ind_or_H)[0]

    def _restriction_rows(self, ind_or_H, *, require_member):
        """Eliminate the pivot of H, retaining the input row correspondence."""
        H = self.mat.row(ind_or_H) if isinstance(ind_or_H, (int, Integer)) else vector(self.K, ind_or_H)
        if len(H) != self.n or not H:
            raise ValueError('the restricting hyperplane must have a nonzero ambient normal')
        pivot = next(j for j, value in enumerate(H) if value)
        keep = [j for j in range(self.n) if j != pivot]
        rows = [[H[pivot] * a[j] - a[pivot] * H[j] for j in keep] for a in self.mat.rows()]
        # A defining form vanishes identically on H exactly when its wall is H.
        if require_member and all(any(row) for row in rows):
            raise ValueError('this operation requires a hyperplane in the arrangement')
        return matrix(self.K, self.num_planes, len(keep), rows), H, pivot, keep

    def _restriction_data(self, ind_or_H, *, require_member=False):
        """Return the restriction and the coordinates used to eliminate its pivot."""
        rows, H, pivot, keep = self._restriction_rows(ind_or_H, require_member=require_member)
        restricted, counts = remove_duplicate_planes(rows)
        if self.K is QQ:
            from .chambers import normalize_normal
            rows = [normalize_normal(row) for row in restricted.rows()]
            restricted = matrix(self.K, len(rows), len(keep), rows)
        return HyperplaneArrangement(restricted, multiplicity=counts), H, pivot, keep

    def decone(self, hyperplane=0):
        r"""
        Return the affine arrangement in the chart `h \cdot x=1` over `\QQ`.

        INPUT:

        - ``hyperplane`` -- row index (default: ``0``) or normal `h` defining
          a hyperplane of this arrangement

        OUTPUT:

        A ``SolutionND`` with primitive normal rows in restriction order,
        the offsets grouped by direction, and the exact chamber count.
        Eliminate the first nonzero coordinate of `h`. Rescaling `h` changes
        the offsets. Each hyperplane contributes once, regardless of weight.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA.cone([[1, 0], [0, 1]], [[0, 1], [0, 1]])
            sage: solution = A.decone()
            sage: solution.normals
            ((1, 0), (0, 1))
            sage: solution.regions, A.n_regions()
            (9, 18)
        """
        from .chambers import chamber_count
        from .minimal_region_nd import SolutionND

        normals, offsets = self._affine_chart(hyperplane)
        return SolutionND(chamber_count(normals, offsets), normals, offsets)

    def _affine_chart(self, hyperplane):
        """Substitute H·x=1 and express each remaining equation in primitive scale."""
        from .chambers import _normal_and_scale, as_fraction

        if self.K != QQ:
            raise TypeError("deconing requires rational normals over QQ")
        rows, _, p, _ = self._restriction_rows(hyperplane, require_member=True)
        groups = {}
        for row, b in zip(rows.rows(), self.mat.column(p)):
            if any(row):
                direction, scale = _normal_and_scale(row)
                groups.setdefault(direction, []).append(-as_fraction(b) / scale)
        return tuple(groups), tuple(tuple(sorted(g)) for g in groups.values())

    def search_restriction(self, hyperplane=0, *, method="greedy", **options):
        r"""
        Search for an affine arrangement with the given multirestriction.

        INPUT:

        - ``hyperplane`` -- row index (default: ``0``) or normal vector
        - ``method`` -- ``'greedy'`` (default) or ``'exact'``. The exact search
          requires an actual hyperplane of an arrangement over `\QQ`.
        - ``options`` -- options passed to the selected search, for example
          ``max_seed_radius`` for greedy search or ``max_nodes``, ``max_circuits``
          and ``spectrum`` for exact search

        OUTPUT:

        A ``RestrictionSearchResult`` with the affine solution and its cone.
        The flag ``matches_input`` compares chamber counts. For an exact search,
        ``is_minimal`` records a proof of minimality (``True``), a counterexample
        (``False``), or an undecided result (``None``). Greedy search leaves
        this flag unset.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA.cone([[1, 0], [0, 1]], [[0, 1], [0, 1]])
            sage: result = A.search_restriction(method='exact')
            sage: result.solution.regions, result.is_minimal
            (9, True)
        """
        from .affine import RestrictionSearchResult
        from .minimal_region_nd import SolutionND, search_offset_space, solve_minimal_nd

        if method not in ("greedy", "exact"):
            raise ValueError("method must be 'greedy' or 'exact'")
        certificate = is_minimal = None
        if method == "exact":
            initial = self.decone(hyperplane)
            counts = tuple(map(len, initial.offsets_by_dir))
            certificate = search_offset_space(initial.normals, counts, initial=initial, **options)
            solution = certificate.solution
            if initial.regions > certificate.upper_bound:
                is_minimal = False
            elif initial.regions == certificate.lower_bound:
                is_minimal = True
            matches = initial.regions == solution.regions
        else:
            restriction = self.restriction(hyperplane)
            if restriction.num_planes:
                solution = solve_minimal_nd(restriction.mat.rows(), restriction.multiplicity, **options)
            else:
                solution = SolutionND(1, (), ())
            matches = self.n_regions() == 2 * solution.regions
        normals = solution.normals or matrix(self.K, 0, self.n - 1)
        cone = self.cone(normals, solution.offsets_by_dir, base_field=self.K)
        return RestrictionSearchResult(solution, cone, matches, certificate, is_minimal)

    def localization(self, L):
        r"""
        Return all hyperplanes containing the intersection of the given rows.

        INPUT:

        - ``L`` -- a row index or iterable of row indices

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 0])
            sage: A.localization([0, 1]).linear_forms()
            [x0, x1, x0 + x1]
        """
        _, carriers = self.flat_closure(L)
        return self.subarrangement(carriers)

    def deletion(self, L):
        r"""
        Delete hyperplanes by row index, retaining the ambient coordinates.

        INPUT:

        - ``L`` -- a row index or iterable of row indices

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 3])
            sage: A.deletion(0).multiplicity
            [3]
            sage: A.deletion([0, 1]).mat.dimensions()
            (0, 2)
        """
        removed = set(self._coerce_hyperplane_indices(L))
        return self.subarrangement(i for i in range(self.num_planes) if i not in removed)

    def _coerce_hyperplane_indices(self, subset) -> Tuple[int, ...]:
        """Validate row labels and return the distinct labels in original row order."""
        try:
            indices = (index(subset),)
        except TypeError:
            indices = tuple(index(i) for i in subset)
        if any(i < 0 or i >= self.num_planes for i in indices):
            raise IndexError(f'hyperplane index out of range for {self.num_planes} planes')
        return tuple(sorted(set(indices)))

    def subarrangement(self, indices):
        r"""
        Select rows in their original order, preserving multiplicities.

        INPUT:

        - ``indices`` -- a row index or iterable of indices. Duplicates
          select a hyperplane just once.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.subarrangement([2, 0, 2]).linear_forms()
            [x0, x2]
        """
        rows = self._coerce_hyperplane_indices(indices)
        multiplicity = None if self.multiplicity is None else [self.multiplicity[i] for i in rows]
        return HyperplaneArrangement(self.mat.matrix_from_rows(rows), multiplicity=multiplicity,
                                     coordinate_ring=self.S)

    @cached_method
    def _row_matroid(self):
        """Linear matroid on the original row indices, including their order."""
        from sage.matroids.constructor import Matroid
        return Matroid(matrix=self.mat.transpose(), groundset=range(self.num_planes))

    def flat_closure(self, indices) -> Tuple[int, Tuple[int, ...]]:
        r"""
        Return the rank and all carriers of the flat cut out by the given rows.

        INPUT:

        - ``indices`` -- a row index or iterable of indices

        OUTPUT:

        A pair ``(r, J)``. Here `r` is the codimension of the intersection
        and `J` lists all hyperplanes containing it. Equivalently, their
        normals lie in the span of the given rows.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 0])
            sage: A.flat_closure([0, 1])
            (2, (0, 1, 3))
            sage: A.flat_closure([])
            (0, ())
        """
        rows = self._coerce_hyperplane_indices(indices)
        M = self._row_matroid()
        return M.rank(rows), tuple(sorted(M.closure(rows)))

    def _resolve_closure_rank(self, k: Optional[int]) -> int:
        """Default the closure rank to n - 1 and validate it."""
        if k is None:
            k = max(0, self.n - 1)
        k = index(k)
        if k < 0:
            raise ValueError('k must be a non-negative integer')
        return k

    def constructive_closure(self, subset, *, k: Optional[int] = None) -> Tuple[int, ...]:
        r"""
        Close a subset under the carriers of its rank-`k` flats.

        INPUT:

        - ``subset`` -- a row index or iterable of indices
        - ``k`` -- nonnegative integer (default: `\max(0,n-1)`).
          Specify ``k=2`` for the minimal-region conjecture in every dimension.

        OUTPUT:

        The sorted tuple of the smallest row set containing ``subset`` and
        closed under the following operation. For every intersection `X` of
        codimension `k` determined by the current set, add every hyperplane
        of `\mathcal A` containing `X`.

        EXAMPLES:

        The coordinate forms first yield `x_0+x_1`. This new form and `x_2`
        then yield the fifth form::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([[1, 1, 0], [1, 1, 1]])
            sage: A.constructive_closure([0, 1, 2], k=2)
            (0, 1, 2, 3, 4)
            sage: A.constructive_closure([0, 1], k=2)
            (0, 1, 3)
        """
        k = self._resolve_closure_rank(k)
        rows = self._coerce_hyperplane_indices(subset)
        if k <= 1 or len(rows) < k:
            return rows
        M = self._row_matroid()
        if M.rank(rows) < k:
            return rows
        # Once the set spans at least k dimensions, every independent subset
        # of size < k extends inside it to size k. Hence Sage's k-closure
        # agrees with closure under our rank-exactly-k flats.
        if k == M.rank():
            return tuple(range(self.num_planes))
        return tuple(sorted(M.k_closure(rows, k)))

    def constructively_generates(self, subset, k: Optional[int] = None) -> bool:
        r"""
        Test whether :meth:`constructive_closure` yields every hyperplane.

        INPUT:

        - ``subset`` -- a row index or iterable of indices
        - ``k`` -- rank of the flats used for closure (default: `\max(0,n-1)`)

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 0])
            sage: A.constructively_generates([0, 1, 2], k=2)
            True
        """
        return len(self.constructive_closure(subset, k=k)) == self.num_planes

    def minimal_constructive_subset(self, *, max_size: Optional[int] = None,
                                    k: Optional[int] = None) -> Tuple[int, ...]:
        r"""
        Find a smallest set of rows generating the arrangement by closure.

        INPUT:

        - ``max_size`` -- (optional) inclusive bound on the size of the subset
        - ``k`` -- rank of the flats used for closure (default: `\max(0,n-1)`)

        OUTPUT:

        A tuple of row indices. Raise ``ValueError`` if the size bound
        excludes every generating subset.

        ALGORITHM:

        Every generating subset must span the row matroid. Rows outside
        all rank-`k` flats with more than `k` carriers are mandatory. For
        `1 < k` below the rank, enumerate the remaining choices in increasing
        size. At full rank, a basis suffices when `k>1`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([[1, 1, 0], [1, 1, 1]])
            sage: A.minimal_constructive_subset(k=2)
            (0, 1, 2)
        """
        k = self._resolve_closure_rank(k)
        full_indices = tuple(range(self.num_planes))
        M = self._row_matroid()
        rank = M.rank()
        upper = self.num_planes if max_size is None else min(index(max_size), self.num_planes)
        mandatory = set(full_indices)
        if 1 < k <= rank and upper >= rank:
            if k == rank:
                # The first spanning basis in lexicographic order.
                basis = []
                for i in full_indices:
                    if M.is_independent(basis + [i]):
                        basis.append(i)
                return tuple(basis)
            # Only a rank-k flat with more than k carriers can add a plane.
            # Every carrier outside such flats must be in the initial subset.
            for flat in M.flats(k):
                if len(flat) > k:
                    mandatory.difference_update(flat)

        optional = tuple(i for i in full_indices if i not in mandatory)
        # Every constructive step stays in the linear span of the seed set.
        for size in range(max(rank, len(mandatory)), upper + 1):
            for extra in itertools.combinations(optional, size - len(mandatory)):
                subset = tuple(sorted(mandatory.union(extra)))
                if size == self.num_planes or self.constructively_generates(subset, k=k):
                    return subset

        raise ValueError(f'no constructively generating subset found up to size {upper}.')

    def s_invariant(self, k: Optional[int] = None, max_size: Optional[int] = None) -> int:
        r"""
        Return the minimum size `s_k(\mathcal A)` of a constructive seed.

        INPUT:

        - ``k`` -- rank of the flats used for closure (default: `\max(0,n-1)`)
        - ``max_size`` -- (optional) inclusive size bound passed to
          :meth:`minimal_constructive_subset`

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: A.s_invariant(2), A.s_invariant(3)
            (4, 3)
        """
        return len(self.minimal_constructive_subset(max_size=max_size, k=k))

    def addition(self, mat):
        r"""
        Append one or more hyperplanes with multiplicity one.

        INPUT:

        - ``mat`` -- one normal vector or a matrix of new normal rows

        OUTPUT:

        A new arrangement over the original coordinate ring. All hyperplanes
        in the result must be distinct.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 2])
            sage: A.addition([1, -1]).multiplicity
            [2, 2, 1]
        """
        rows = matrix(self.K, mat)
        multiplicity = None if self.multiplicity is None else self.multiplicity + [1] * rows.nrows()
        return HyperplaneArrangement(self.mat.stack(rows), multiplicity=multiplicity, coordinate_ring=self.S)

    @cached_method
    def intersection_lattice(self):
        r"""
        Return the intersection lattice as a Sage poset of row tuples.

        Each tuple lists all hyperplanes containing the corresponding flat.
        Inclusion of carrier sets gives reverse inclusion of geometric flats.
        The bottom is the ambient space, represented by the empty tuple.
        The top is the intersection of all hyperplanes.

        ALGORITHM:

        Enumerate the flats of the row matroid by rank. At each flat,
        adjoining any carrier in a given cover yields the same closure, so
        only one extension per cover needs to be computed.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, 1]])
            sage: L = A.intersection_lattice()
            sage: L.bottom(), L.top(), L.rank(), L.cardinality()
            ((), (0, 1, 2), 2, 5)
            sage: L.le((0,), (0, 1, 2))
            True
        """
        from sage.combinat.posets.posets import Poset

        M = self._row_matroid()
        ground = M.groundset()
        layer = {()}
        elements, covers = [], []
        while layer:
            next_layer = set()
            for flat in sorted(layer, key=lambda f: (len(f), f)):
                elements.append(flat)
                remaining = set(ground.difference(flat))
                while remaining:
                    i = remaining.pop()
                    extension = M.closure((*flat, i))
                    upper = tuple(sorted(extension))
                    covers.append((flat, upper))
                    next_layer.add(upper)
                    # Every new carrier in the extension generates the same
                    # cover when added to this flat (the matroid exchange axiom).
                    remaining.difference_update(extension)
            layer = next_layer
        return Poset((elements, covers), cover_relations=True)

    def is_tame(self, *, weighted=False):
        r"""
        Test `\operatorname{pd}_S\Omega^p(\mathcal A,m)\le p` for all `p`.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        The extreme modules are free. The others are reflexive, so their
        projective dimensions are at most `n-2` for `n\ge 2`. Stop at the
        first violation. See `Tame arrangements <https://arxiv.org/abs/2504.14902>`_.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: library.generic(4, 6).is_tame()
            True
        """
        return all(self.logarithmic_forms(p, weighted=weighted)
                   .minimal_free_resolution().projective_dimension() <= p
                   for p in range(1, self.n - 2))

    def solomon_terao_polynomial(self, *, weighted=False):
        r"""
        Return the Solomon--Terao polynomial `\psi(\mathcal A,m;t,q)`.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        OUTPUT:

        The polynomial in `\ZZ[t,q]` given by
        `\sum_p H(D^p,q)(t(q-1)-1)^p`. Its specialization at `q=1`
        is `(-1)^n\chi((\mathcal A,m),t)`. This is the convention of
        `Abe, Terao and Wakefield <https://arxiv.org/abs/math/0611742>`_,
        Definitions 2.1 and 2.6.

        ALGORITHM:

        For a free module take the product over the exponents.
        Otherwise, contraction into the volume form identifies the
        coefficient vectors of `D^p` with the numerators of
        `\Omega^{n-p}` up to signed permutation. Shift the latter
        Hilbert numerators up by `|m|` and divide the total by
        `(1-q)^n` exactly.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
            sage: psi = A.solomon_terao_polynomial()
            sage: t = PolynomialRing(ZZ, 't').gen()
            sage: -psi(t, 1) == A.characteristic_polynomial()
            True
        """
        return self._solomon_terao(self._weights(weighted))

    @cached_method
    def _solomon_terao(self, weights):
        ring = PolynomialRing(ZZ, 't,q')
        t, q = ring.gens()
        D = self._derivation_resolution(weights)
        if not D.projective_dimension():
            return prod(((1-q**d) // (1-q) - t*q**d for d in D.shifts(0)), ring.one())
        total = self.num_planes if weights is None else sum(weights)
        result = ring.zero()
        factor = t*(q-1)-1
        for p in range(self.n, -1, -1):
            if p == 1:
                terms = D._numerator
            else:
                R = self._forms(self.n-p, weights).minimal_free_resolution()
                terms = {d+total: c for d, c in R._numerator.items()}
            result = result*factor + sum(c*q**d for d, c in terms.items())
        quotient, remainder = result.quo_rem((1-q)**self.n)
        if remainder:
            raise ArithmeticError("inconsistent Hilbert series in the Solomon-Terao formula")
        return quotient

    def characteristic_polynomial(self, *, weighted=False):
        r"""
        Return the characteristic polynomial `\chi_{\mathcal A}(t)` in `\ZZ[t]`.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). With nonunit orders,
          use the characteristic polynomial of the multiarrangement.
          A zero order deletes a wall.

        The exponents use the ambient dimension `n`. Thus a nonessential
        arrangement of rank `r` contributes a factor `t^{n-r}`.

        ALGORITHM:

        Handle independent normals directly. Over `\QQ`, decone along the
        first row, compute the affine polynomial by deletion and restriction,
        and multiply by `t-1`. Over other fields, use the row matroid.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
            sage: A.characteristic_polynomial()
            t^3 - 3*t^2 + 2*t
            sage: B = HA([[1,0],[0,1],[1,1]], multiplicity=[2,2,2])
            sage: B.characteristic_polynomial(weighted=True)
            t^2 - 6*t + 9
        """
        weights = self._weights(weighted)
        if weights is None:
            return self._ordinary_characteristic_polynomial()
        t = PolynomialRing(ZZ, 't').gen()
        D = self._derivation_resolution(weights)
        if not D.projective_dimension():
            return prod((t - d for d in D.shifts(0)), t.parent().one())
        return t.parent()((-1)**self.n * self._solomon_terao(weights)(t, 1))

    @cached_method
    def _ordinary_characteristic_polynomial(self):
        t = PolynomialRing(ZZ, 't').gen()
        if self.num_planes <= self.n and self.mat.rank() == self.num_planes:
            return t**(self.n - self.num_planes) * (t - 1)**self.num_planes
        if self.K is QQ:
            # Coning multiplies chi by (t-1). In a rational chart the
            # integer deletion-restriction engine works in one less dimension.
            from .chambers import chamber_profile
            normals, groups = self._affine_chart(0)
            profile = chamber_profile(normals, groups, ell=self.n - 1)
            return (t - 1) * t.parent()(list(reversed(profile.coefficients)))
        M = self._row_matroid()
        return t**(self.n - M.rank()) * M.characteristic_polynomial(t)

    @cached_method
    def _spog_relation(self):
        """Select a nonzero linear coefficient of the unique minimal relation."""
        system = self.saito()
        if system.matrix.nrows() != self.n + 1:
            return None
        relation = system.cofactors()
        for i, coefficient in enumerate(relation):
            if coefficient and coefficient.degree() == 1:
                return i, relation
        return None

    def is_spog(self) -> Union[bool, List[int]]:
        r"""
        Test for a strictly plus-one generated arrangement.

        OUTPUT:

        A list of the sorted plus-one exponents followed by the level, or
        ``False``. A positive result requires `n+1` minimal generators and
        a nonzero linear coefficient in their relation.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.is_spog(), A.addition([1, 1, 1]).is_spog()
            (False, [1, 2, 2, 2])
        """
        result = self._spog_relation()
        if result is None:
            return False
        i, _ = result
        degrees = [g.degree() for g in self.minimal_generators()]
        level = degrees.pop(i)
        return sorted(degrees) + [level]

    def level_coeff(self):
        r"""
        Return the relation of a strictly plus-one generated arrangement.

        OUTPUT:

        A pair ``((a, i), terms)`` representing `a g_i = \sum_j b_j g_j`.
        Here `a` is linear, ``terms`` lists the nonzero pairs ``(b_j, j)`` and
        the indices refer to the order in :meth:`minimal_generators`.
        Raise ``ValueError`` when :meth:`is_spog` is false.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: G = A.minimal_generators()
            sage: (a, i), terms = A.level_coeff()
            sage: a*G[i].v == sum(b*G[j].v for b, j in terms)
            True
        """
        result = self._spog_relation()
        if result is None:
            raise ValueError('the given arrangement is not SPOG.')
        i, relation = result
        return (relation[i], i), [(-c, j) for j, c in enumerate(relation) if j != i and c]

    def search_free_addition(self, a_range=range(-10, 10), b_range=range(-10, 10), *, verbose: bool = False):
        r"""
        Search a finite list of normal directions for a free addition.

        INPUT:

        - ``a_range``, ``b_range`` -- iterables of coefficients, each defaulting
          to ``range(-10, 10)``
        - ``verbose`` -- boolean (default: ``False``). Print the outcome.

        OUTPUT:

        In ambient dimension at least three, return the first tested normal
        `(c,a,b,0,\ldots,0)` yielding a free addition, as a list. Here
        `c\in\{0,1\}`. Return ``None`` if the scan finds none.
        See :meth:`free_extensions` for testing arbitrary lists of candidates.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: from contextlib import redirect_stderr
            sage: from io import StringIO
            sage: with redirect_stderr(StringIO()):  # hide the optional progress bar
            ....:     candidate = A.search_free_addition([1], [0])
            sage: candidate
            [1, 1, 0]
        """
        from .notebook import get_tqdm

        b_values = tuple(b_range)
        tqdm = get_tqdm(quiet=True)
        found = None
        for a in tqdm(a_range):
            if found is not None:
                break
            for b in b_values:
                if found is not None:
                    break
                for c in [0, 1]:
                    plane = [c, a, b] + [0]*(self.n - 3)
                    try:
                        B = self.addition(plane)
                    except Exception:
                        # duplicate or otherwise invalid plane; skip it
                        continue
                    if B.is_free:
                        if verbose:
                            print("plane: ", vector(plane), "degrees: ", B.degrees())
                        found = plane
                        break
        if found is None and verbose:
            print("No planes found")
        return found

    # ------------------------------------------------------------------
    # Structural constructions used by the scaled-minor-ideal examples
    # ------------------------------------------------------------------

    def saito(self, generators=None, *, weighted=False):
        r"""
        Test candidate generators for an ordinary or weighted arrangement.

        INPUT:

        - ``generators`` -- (optional) candidate coefficient vectors or fields.
          By default use the minimal generators of the target module.
        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        OUTPUT:

        A :class:`~hyperplane_arrangements.saito.SaitoCriterion` for the
        chosen list and target.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]])
            sage: x, y = A.v
            sage: A.saito([[x, 0], [0, y]]).generates()
            True
        """
        from .saito import SaitoCriterion
        return SaitoCriterion(self, generators, weighted=weighted)

    def product(self, other):
        r"""
        Form the product of two central arrangements over the same field.

        INPUT:

        - ``other`` -- an arrangement over the field of this arrangement

        OUTPUT:

        An arrangement with the block diagonal matrix of the two matrices
        of normals. The input order in each block is preserved. When just
        one factor has weights, the other contributes weights equal to one.

        For coordinate rings `S_a`, `S_b` and `S=S_a\otimes_K S_b` the
        ordinary derivation modules satisfy

        .. MATH::

            D(\mathcal A\times\mathcal B) \cong
            (D(\mathcal A)\otimes_{S_a} S) \oplus
            (D(\mathcal B)\otimes_{S_b} S).

        Consequently the projective dimension is the maximum of those of the
        two factors. The nonfree locus is the union of the pullbacks of
        their nonfree loci.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 2))
            sage: B = HA([[1]], multiplicity=[3])
            sage: C = A.product(B)
            sage: C.mat == matrix.identity(QQ, 3)
            True
            sage: C.multiplicity, C.degrees(weighted=True)
            ([1, 1, 3], [1, 1, 3])
        """
        if self.K != other.K:
            raise ValueError('product requires both arrangements over the same field')
        a, b = self.n, other.n
        rows = [list(r) + [self.K.zero()] * b for r in self.mat.rows()]
        rows += [[self.K.zero()] * a + list(r) for r in other.mat.rows()]
        multiplicity = None
        if self.multiplicity is not None or other.multiplicity is not None:
            multiplicity = (self.multiplicity or [1] * self.num_planes) + (other.multiplicity or [1] * other.num_planes)
        return HyperplaneArrangement(matrix(self.K, len(rows), a + b, rows), multiplicity=multiplicity)

    def localization_at_prime(self, prime):
        r"""
        Return the subarrangement `\mathcal A_{\mathfrak p}` at a prime ideal.

        INPUT:

        - ``prime`` -- a prime ideal of the coordinate ring or an iterable
          of its generators

        OUTPUT:

        The subarrangement consisting of the hyperplanes whose defining
        forms belong to `\mathfrak p`. The other forms become units in
        `S_{\mathfrak p}`, hence
        `D(\mathcal A)_{\mathfrak p}=D(\mathcal A_{\mathfrak p})_{\mathfrak p}`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: x, y, z = A.v
            sage: A.localization_at_prime(A.S.ideal(x, y)).linear_forms()
            [x0, x1]
        """
        P = prime if hasattr(prime, 'gens') else self.S.ideal(list(prime))
        indices = [i for i, L in enumerate(self.linear_forms()) if L in P]
        return self.subarrangement(indices)

    def local_projective_dimension(self, prime, *, weighted=False) -> int:
        r"""
        Return the projective dimension of the localized logarithmic module.

        INPUT:

        - ``prime`` -- a prime ideal of ``S`` or an iterable of its generators
        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        ALGORITHM:

        Compute `\operatorname{pd}_S D(\mathcal A_{\mathfrak p})` using
        :meth:`localization_at_prime`. The resolution can be taken over the
        subring generated by the linear forms in `\mathfrak p`, then extended
        to `S`. Its differentials remain minimal after localization.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.local_projective_dimension(A.v[:2])
            0
        """
        return self.localization_at_prime(prime).projective_dimension(weighted=weighted)

    # ------------------------------------------------------------------
    # Euler restriction
    # ------------------------------------------------------------------

    def euler_restriction(self, ind_or_H, generators=None):
        r"""
        Apply the Euler restriction map to logarithmic derivations.

        INPUT:

        - ``ind_or_H`` -- row index or nonzero normal defining an actual
          hyperplane `H` of this arrangement
        - ``generators`` -- (optional) fields in `D(\mathcal A)`. The default
          is :meth:`minimal_generators`.

        OUTPUT:

        A pair consisting of `\mathcal A^H` and a list of induced fields
        over its coordinate ring in the given generator order.

        ALGORITHM:

        For `H=\ker(\alpha_H)` the condition
        `\theta(\alpha_H)\in(\alpha_H)` makes `\theta` descend to
        `S/(\alpha_H)`. Choose the first nonzero entry `h_p` of the normal,
        discard component `p` and substitute

        .. MATH::

            x_p=-\frac{1}{h_p}\sum_{j\ne p} h_j x_j

        in every remaining coefficient. This uses the coordinates of
        :meth:`restriction`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: B, fields = A.euler_restriction(3, [A.euler()])
            sage: fields[0].v == B.euler().v
            True

        TESTS::

            sage: A.euler_restriction(3, [[1, 0, 0]])
            Traceback (most recent call last):
            ...
            ValueError: generator 0 is not logarithmic for this arrangement
        """
        AH, h, piv, keep = self._restriction_data(ind_or_H, require_member=True)
        y = AH.S.gens()
        image = [None] * self.n
        for idx, j in enumerate(keep):
            image[j] = y[idx]
        image[piv] = -sum(AH.K(h[j]) * y[idx] for idx, j in enumerate(keep)) / AH.K(h[piv])

        gens = self.minimal_generators() if generators is None else generators
        restricted = []
        for i, g in enumerate(gens):
            f = vector(self.S, list(g))
            if generators is not None and not self.is_logarithmic(f):
                raise ValueError(f'generator {i} is not logarithmic for this arrangement')
            restricted.append(
                VectorField(vector(AH.S, [AH.S(f[j](*image)) for j in keep]), AH.S)
            )
        return AH, restricted

    def projective_dimension(self, *, weighted=False) -> int:
        r"""
        Return the projective dimension of `D(\mathcal A)` over ``S``.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        Read the length from :meth:`minimal_free_resolution`.
        A free logarithmic module has projective dimension zero
        in this sense. A resolution of length one may have several relations.
        See :meth:`is_spog` for the stronger condition on a single relation.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: HA(matrix.identity(QQ, 3)).projective_dimension()
            0
        """
        return self.minimal_free_resolution(weighted=weighted).projective_dimension()

    def freeness_class(self) -> str:
        r"""
        Return a short classification of the ordinary logarithmic module.

        The result is ``'free'``, ``'SPOG'`` for a strictly plus-one generated
        arrangement, or ``'pd=k'`` for the remaining cases of projective
        dimension `k`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.freeness_class(), A.addition([1, 1, 1]).freeness_class()
            ('free', 'SPOG')
        """
        if self.is_free:
            return 'free'
        if self.is_spog():
            return 'SPOG'
        return f'pd={self.projective_dimension()}'

    def graded_basis(self, degree: int, *, weighted: bool = False, method='linear') -> VectorFieldModule:
        r"""
        Compute a basis for one homogeneous piece of logarithmic derivations.

        INPUT:

        - ``degree`` -- integer coefficient degree `k`
        - ``weighted`` -- boolean (default: ``False``). Use the stored weights
          if available.
        - ``method`` -- ``'linear'`` (default) or ``'resolution'``

        OUTPUT:

        A :class:`~hyperplane_arrangements.vector_field.VectorFieldModule`
        whose fields form a basis over `K`. A negative degree gives an
        empty basis.

        ALGORITHM:

        The default method imposes normal divisibility directly on
        homogeneous coefficients and takes the kernel over `K`.
        With ``'resolution'``, compute standard monomials modulo the
        relations. Reuse the leading module in subsequent degrees.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 0])
            sage: G = A.graded_basis(2, weighted=True)
            sage: len(G), all(A.is_logarithmic(g, weighted=True) for g in G)
            (4, True)
        """
        if method == 'resolution':
            R = self.minimal_free_resolution(weighted=weighted)
            return VectorFieldModule(R.graded_basis(degree).rows())
        if method != 'linear':
            raise ValueError("use 'linear' or 'resolution'")
        from ._graded_derivations import graded_piece
        return graded_piece(self, index(degree), weighted, dimension_only=False)

    def graded_dimension(self, degree: int, *, weighted: bool = False, method='auto') -> int:
        r"""
        Compute a homogeneous dimension without constructing basis fields.

        INPUT:

        - ``degree`` -- integer coefficient degree
        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.

        - ``method`` -- ``'auto'`` (default) reuses a cached resolution.
          It also selects a resolution for a large monomial space.
          Use ``'linear'`` for the direct restriction equations or
          ``'resolution'`` for the alternating sum of shifts.

        OUTPUT:

        The length of :meth:`graded_basis` with the same arguments.
        For independent active normals the dimension follows by counting
        monomials after a coordinate change.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1]], multiplicity=[2, 0])
            sage: [A.graded_dimension(k, weighted=True) for k in range(4)]
            [1, 2, 4, 6]
        """
        from ._graded_derivations import graded_piece
        if method not in ('auto', 'linear', 'resolution'):
            raise ValueError("use 'auto', 'linear' or 'resolution'")
        k = index(degree)
        if k < 0 or not self.n:
            return 0
        weights = self._weights(weighted)
        if method == 'auto':
            from math import comb
            # The trace method constructs one column per scalar monomial
            # and component. Avoid that allocation for large degrees.
            if (self._derivation_resolution.is_in_cache(weights)
                    or (k and self.n * comb(k+self.n-1, self.n-1) > 2048
                        and k >= max(weights or (1,)))):
                method = 'resolution'
        if method == 'resolution':
            return self._derivation_resolution(weights).dimension(k)
        return graded_piece(self, k, weighted, dimension_only=True)

    # ------------------------------------------------------------------
    # Fast non-Euler derivations, freeness testing, and realization spaces
    # ------------------------------------------------------------------

    def non_euler_basis(self, degree: int) -> VectorFieldModule:
        r"""
        Return a basis complementary to the Euler multiples in one degree.

        INPUT:

        - ``degree`` -- integer coefficient degree `k`

        OUTPUT:

        A basis over `K` of a complement of `S_{k-1}E` in `D(\mathcal A)_k`.
        In degree zero this is the space of constant tangent fields.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, -1]])
            sage: len(A.non_euler_basis(1)), len(A.non_euler_basis(2))
            (0, 1)
        """
        from . import freeness
        return freeness.non_euler_basis(self, degree)

    def mdr(self, max_degree=None, *, return_witness: bool = False, essentialize: bool = False):
        r"""
        Find the least degree of a logarithmic field outside the Euler span.

        INPUT:

        - ``max_degree`` -- (optional) inclusive degree bound, defaulting to
          `\max(0,|\mathcal A|-1)`
        - ``return_witness`` -- boolean (default: ``False``). Include one field.
        - ``essentialize`` -- boolean (default: ``False``). Remove the common
          lineality before the search.

        OUTPUT:

        An integer degree or ``None`` if no field is found within the bound.
        With ``return_witness=True`` return ``(degree, field)`` or ``(None, None)``.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0, 0], [0, 1, 0], [1, -1, 0]])
            sage: A.mdr(), A.mdr(essentialize=True)
            (0, 2)
        """
        from . import freeness
        return freeness.mdr(self, max_degree=max_degree, return_witness=return_witness,
                            essentialize=essentialize)

    def rank2_invariants(self) -> dict:
        r"""
        Return rank-two incidences and numerical invariants.

        OUTPUT:

        A dictionary including the carrier tuples ``flats2``, their size
        histogram ``mult_counts``, the value ``c2``, and the incidence signature
        ``wl2_signature``. The entry ``chern_exponents`` gives a pair of
        nonnegative integral Chern roots in rank three when available.
        These numbers alone do not certify freeness.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 0])
            sage: A.rank2_invariants()['mult_counts']
            {2: 3, 3: 1}
        """
        from . import freeness
        return freeness.rank2_invariants(self)

    def freeness_test(self, *, weighted: bool = False, use_mod_filter: bool = True) -> dict:
        r"""
        Test freeness and determine exponents over an exact field.

        INPUT:

        - ``weighted`` -- boolean (default: ``False``). Use the recorded weights.
        - ``use_mod_filter`` -- boolean (default: ``True``). Allow a modular
          full-rank certificate when applicable.

        OUTPUT:

        A dictionary containing ``is_free``, ``exponents`` and ``method``.
        For a nonfree arrangement ``exponents`` is ``None``.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3))
            sage: A.freeness_test()['exponents']
            [1, 1, 1]
            sage: A.addition([1, 1, 1]).freeness_test()['is_free']
            False
        """
        from . import freeness
        return freeness.freeness_test(self, weighted=weighted, use_mod_filter=use_mod_filter)

    def join_candidates(self, *, min_multiplicity: int = 3):
        r"""
        Find new projective lines joining pairs of multiple points.

        INPUT:

        - ``min_multiplicity`` -- minimum number of incident lines at each
          endpoint (default: ``3``)

        OUTPUT:

        For an essential arrangement in dimension three, a list of distinct
        normal vectors for joins absent from the arrangement.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: len(A.join_candidates()), len(A.join_candidates(min_multiplicity=2))
            (0, 3)
        """
        from . import freeness
        return freeness.join_candidates(self, min_multiplicity=min_multiplicity)

    def free_extensions(self, candidates=None, *, min_multiplicity: int = 3,
                        use_mod_filter: bool = True):
        r"""
        Test candidate hyperplanes for free additions.

        INPUT:

        - ``candidates`` -- (optional) iterable of normals, defaulting to
          the output of :meth:`join_candidates`
        - ``min_multiplicity`` -- threshold for automatic joins (default: ``3``)
        - ``use_mod_filter`` -- boolean passed to :meth:`freeness_test`
          (default: ``True``)

        OUTPUT:

        A list of pairs ``(normal, exponents)`` for the free additions found.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: A.free_extensions([[1, 1, 0]])
            [((1, 1, 0), [1, 2, 2])]
        """
        from . import freeness
        return freeness.free_extensions(self, candidates=candidates,
                                        min_multiplicity=min_multiplicity,
                                        use_mod_filter=use_mod_filter)

    def realization_tangent_dimension(self) -> int:
        r"""
        Return the tangent dimension modulo projective transformations.

        For an arrangement in ambient dimension three, subtract the dimension
        of the projective orbit from the nullity of the incidence Jacobian.
        This accounts for a positive-dimensional stabilizer.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: A.realization_tangent_dimension()
            0
        """
        from . import realization
        return realization.realization_tangent_dimension(self)

    def realization_space(self, **kwargs) -> dict:
        r"""
        Construct a compact rank-three realization chart over `\QQ`.

        INPUT:

        - ``kwargs`` -- options for
          :func:`~hyperplane_arrangements.realization.realization_space`,
          including ``max_frames``, ``max_params``, ``max_deg`` and ``decompose``

        OUTPUT:

        A dictionary describing the search status, parameters and conditions
        of the chart. This construction uses a projective frame. For a chart
        in arbitrary rank or without a frame, see :meth:`lattice_realization_space`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA(matrix.identity(QQ, 3)).addition([1, 1, 1])
            sage: A.realization_space()['n_params']
            0
        """
        from . import realization
        return realization.realization_space(self, **kwargs)

    def lattice_realization_space(self, **kwargs):
        r"""
        Construct the marked projective realization space in any rank.

        INPUT:

        - ``kwargs`` -- options for
          :class:`~hyperplane_arrangements.lattice_realization.RealizationSpace`,
          including ``order``, ``basis``, ``base_field`` and ``simplify``

        OUTPUT:

        A realization space for the underlying row matroid. Its points
        identify invertible coordinate changes and individual row scalings.
        The marking keeps the row labels.

        EXAMPLES:

        Four distinct points of the projective line have one parameter.
        The real parameter avoids two finite values::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, 1], [1, -1]])
            sage: S = A.lattice_realization_space()
            sage: S.dimension(), S.number_of_connected_components(field='real')
            (1, 3)
            sage: S.coordinates(S.specialize(2))
            (2,)
        """
        from .lattice_realization import RealizationSpace
        return RealizationSpace(self, **kwargs)

    def lattice_isotopy(self, other, **kwargs):
        r"""
        Seek a deformation preserving the intersection lattice.

        INPUT:

        - ``other`` -- target arrangement of the same ambient dimension
        - ``kwargs`` -- options for
          :func:`~hyperplane_arrangements.isotopy.lattice_isotopy`.
          By default use complex coefficients and fix the row labels.
          Set ``field='real'`` for a real path or ``permutation='auto'``
          to allow relabeling.

        OUTPUT:

        An isotopy result whose ``isotopic`` entry is ``True`` for a certified
        path, ``False`` for a proved obstruction and ``None`` when undecided.
        For a certified path, ``result.path.at(s)`` gives the arrangement at
        exact time `0 \leq s \leq 1`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement as HA
            sage: A = HA([[1, 0], [0, 1], [1, 1], [1, -1]])
            sage: B = A.lattice_realization_space().specialize(2)
            sage: A.lattice_isotopy(B, field='real').isotopic
            False
            sage: A.lattice_isotopy(B).isotopic
            True
        """
        from .isotopy import lattice_isotopy
        return lattice_isotopy(self, other, **kwargs)
