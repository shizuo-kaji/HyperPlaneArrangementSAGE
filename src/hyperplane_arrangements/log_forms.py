r"""
Logarithmic differential forms on central multiarrangements

A normal row defines a form `\alpha` in `S=K[x_0,\ldots,x_{n-1}]`.
Write `Q_m=\prod_\alpha \alpha^{m(\alpha)}`. A logarithmic `p`-form
has the form `N/Q_m` with polynomial numerator `N` satisfying

.. MATH::

    d\alpha\wedge N\in\alpha^{m(\alpha)}\Omega_S^{p+1}
    \qquad\text{for every }\alpha.

The coefficients of a numerator are indexed by increasing tuples in
lexicographic order. The grading assigns `dx_i` degree zero. In degree
one the pairing with logarithmic derivations is polynomial, including
for nonfree arrangements.

EXAMPLES::

    sage: from hyperplane_arrangements import HyperplaneArrangement
    sage: A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
    sage: W = A.logarithmic_forms()
    sage: W.degrees()
    [-1, -1, -1, -1]
    sage: W.pairing(A.euler()).base_ring() is A.S
    True
    sage: A.logarithmic_forms(2).degrees()
    [-3, -2, -2, -2]
"""

from itertools import combinations
from math import comb
from operator import index

from sage.libs.singular.function_factory import singular_function
from sage.matrix.constructor import matrix
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.rings.fraction_field_element import FractionFieldElement
from sage.structure.sage_object import SageObject

from ._basis_derivations import _uniform_rows
from ._coefficient_descent import _algebraic, descend_arrangement, exact_quotient
from .utils import minbase


def _wedge(left, right):
    """Multiply two sparse forms given by their increasing index tuples."""
    result = {}
    for I, a in left.items():
        for J, b in right.items():
            if any(i in J for i in I):
                continue
            key = tuple(sorted(I + J))
            sign = (-1)**sum(i > j for i in I for j in J)
            result[key] = result.get(key, 0) + sign * a * b
    return {I: c for I, c in result.items() if c}


def _compound(M, p):
    """Matrix of p-minors, reusing exterior products of common prefixes."""
    if p == 1:
        return M
    S = M.base_ring()
    rows = [{(j,): c for j, c in enumerate(row) if c} for row in M.rows()]
    partial = {(): {(): S.one()}}
    for k in range(1, p + 1):
        partial = {I: _wedge(partial[I[:-1]], rows[I[-1]])
                   for I in combinations(range(M.nrows() - p + k), k)}
    columns = tuple(combinations(range(M.ncols()), p))
    return matrix(S, [[row.get(J, 0) for J in columns] for row in partial.values()])


def _contractions(G, p):
    """Contract (n-p)-vectors of rows of G into the coordinate volume form."""
    n = G.ncols()
    cols = {I: j for j, I in enumerate(combinations(range(n), n - p))}
    W = _compound(G, n - p)
    result = []
    for I in combinations(range(n), p):
        J = tuple(j for j in range(n) if j not in I)
        sign = (-1)**sum(j - k for k, j in enumerate(J))
        result.append(sign * W.column(cols[J]))
    return matrix(G.base_ring(), result).transpose()


def _uniform_numerators(A, p):
    r"""Wedges of dlog generators of an essential uniform arrangement.

    For p <= n-2 take the residue along the last wall. In coordinates
    making this wall z=0, the dz part of the numerator restricted to z=0
    gives a logarithmic (p-1)-form on the restriction. Indeed each wedge
    divisibility restricts, and the restricted linear factors are distinct.
    By induction its generators lift by wedging with dz/z. Subtract the
    lifts and cancel z to reach the deletion. The initial cases are p=0
    and n independent walls. The wedges are independent in degree -p:
    an iterated residue along p chosen walls isolates the corresponding
    wedge, as no other wall contains their intersection.
    """
    forms = A.linear_forms()
    minors = _compound(A.mat, p)
    return matrix(A.S, [row * (A.Q // prod(forms[i] for i in I))
                        for I, row in zip(combinations(range(A.num_planes), p), minors.rows())])


def _constraints(normal, p, positions):
    """Independent coordinates of d(alpha) wedge N in the current frame."""
    pivot = next(j for j, c in enumerate(normal) if c)
    # Every other coordinate follows from d(alpha) wedge d(alpha) = 0.
    for I in combinations(range(len(normal)), p + 1):
        if pivot in I:
            yield [(j, positions[I[:k] + I[k+1:]], (-1)**k * normal[j])
                   for k, j in enumerate(I) if normal[j]]


def _solve(A, p, indices, powers):
    """Absorb independent walls and cancel common factors in the others."""
    S = A.S
    active = [i for i, power in enumerate(powers) if power != 1]
    normals = A.mat.matrix_from_rows(active)
    pivots = normals.pivot_rows()
    frame = normals.matrix_from_rows(pivots)
    frame = frame.stack(matrix.identity(A.K, A.n).matrix_from_rows(frame.nonpivots()))
    factors = [powers[active[i]] for i in pivots]
    factors.extend([S.one()] * (A.n - len(pivots)))
    diagonal = [prod((f for j, f in enumerate(factors) if j not in J), S.one())
                for J in indices]
    rest = [i for i in range(len(active)) if i not in pivots]
    if not rest:
        rows = matrix.diagonal(S, diagonal)
    else:
        others = normals.matrix_from_rows(rest) * frame.inverse()
        positions = {J: j for j, J in enumerate(indices)}
        q = len(indices)
        entries = {}
        count = 0
        for i, normal in zip(rest, others.rows()):
            power = powers[active[i]]
            for equation in _constraints(normal, p, positions):
                # For I of size p+1 the common product outside I is
                # coprime to this wall. Each coefficient left has only
                # one frame power, independent of the ambient dimension.
                for j, k, c in equation:
                    entries[count, k] = c * factors[j]
                entries[count, q + count] = -power
                count += 1
        system = matrix(S, count, q + count, entries, sparse=False)
        syzygies = singular_function('syz')(system)
        # Projection is injective because each extra variable occurs
        # in just one equation, with a nonzero coefficient.
        lifted = [vector(S, [r[j] * d for j, d in enumerate(diagonal)]) for r in syzygies]
        rows = matrix(S, minbase(lifted))
    if frame.is_one():
        return rows
    return rows * _compound(frame, p)


def _coefficients(S, row, size):
    """Coerce a coefficient sequence and check its dimension."""
    result = vector(S, list(row))
    if len(result) != size:
        raise ValueError(f'expected {size} coefficients')
    return result


def _divide(value, denominator):
    """Exact polynomial quotient in the original coordinate ring."""
    quotient = exact_quotient(value, denominator)
    if quotient is None:
        raise ArithmeticError('non-polynomial result for logarithmic inputs')
    return quotient


class LogarithmicForms(SageObject):
    r"""
    The graded module `\Omega^p(\mathcal A,m)` with a common denominator.

    INPUT:

    - ``arrangement`` -- a central hyperplane arrangement
    - ``p`` -- integer from zero to the ambient dimension (default: 1)
    - ``weighted`` -- boolean (default: ``False``). Use the recorded
      multiplicities if available. A zero weight removes the wall.

    The attributes ``indices`` and ``denominator`` give the column order
    and `Q_m`. This object keeps the weights used at construction, even if
    the multiplicity list of the original arrangement changes later.
    Pass polynomial numerator rows to the exterior operations.

    EXAMPLES::

        sage: from hyperplane_arrangements import HyperplaneArrangement
        sage: A = HyperplaneArrangement([[1,0,0], [0,1,0]], multiplicity=[2,3])
        sage: W = A.logarithmic_forms(2, weighted=True)
        sage: W.indices
        ((0, 1), (0, 2), (1, 2))
        sage: W.denominator, W.degrees()
        (x0^2*x1^3, [-5, -3, -2])
        sage: A.logarithmic_forms(0).degrees(), A.logarithmic_forms(3).degrees()
        ([0], [-2])
    """

    __hash__ = object.__hash__

    def __init__(self, arrangement, p=1, *, weighted=False):
        self.arrangement = A = arrangement
        self.p = index(p)
        if not 0 <= self.p <= A.n:
            raise ValueError('form degree must be between zero and the ambient dimension')
        self.indices = tuple(combinations(range(A.n), self.p))
        self._positions = {I: j for j, I in enumerate(self.indices)}
        self._weights = A._weights(weighted)
        self._uniform = None
        if self._weights is None:
            self._powers = tuple(A.linear_forms())
            self.denominator = A.Q
        else:
            self._powers = tuple(a**m for a, m in zip(A.linear_forms(), self._weights))
            self.denominator = prod(self._powers, A.S.one())

    def _repr_(self):
        return f'Logarithmic {self.p}-forms with poles of total order {self.denominator.degree()}'

    def _compute(self):
        A = self.arrangement
        if not self.p:
            return matrix(A.S, [[self.denominator]])
        if self.p == A.n:
            return matrix(A.S, [[1]])
        active = A.num_planes if self._weights is None else sum(m > 0 for m in self._weights)
        if not active:
            return matrix.identity(A.S, len(self.indices))

        descended = descend_arrangement(A)
        if descended is not None:
            B, lift = descended
            B.multiplicity = self._weights
            W = B.logarithmic_forms(self.p, weighted=self._weights is not None)
            result = W.numerators().apply_map(lift, A.S)
            if W._uniform is not None:
                self._uniform = (A, *W._uniform[1:])
            return result

        key = (self._weights, 'basis', None)
        if self.p == A.n - 1:
            gens = A._cached_minimal_generators(*key)
            if hasattr(gens, '_uniform_rank'):
                self._uniform = (A, gens._uniform_rank, None)
            return _contractions(gens.coefficient_matrix(), self.p)
        if self._weights is None and active > A.n and _uniform_rows(A.mat):
            self._uniform = (A, A.n, self.p)
            return _uniform_numerators(A, self.p)
        # A derivation has one constraint per remaining wall. Forms
        # have binomial(n-1,p). Try that smaller kernel first for large
        # systems, or reuse a basis already computed on this arrangement.
        if (A._cached_minimal_generators.is_in_cache(*key)
                or (active - A.n) * comb(A.n - 1, self.p) > 2 * active):
            gens = A._cached_minimal_generators(*key)
            if len(gens) == A.n:
                return _contractions(gens.coefficient_matrix(), self.p)
        return _solve(A, self.p, self.indices, self._powers)

    @cached_method
    def numerators(self):
        r"""
        Return minimal homogeneous generators as polynomial numerator rows.

        OUTPUT:

        An immutable matrix over the coordinate ring. Row `i` divided by
        ``self.denominator`` represents generator `i`. The columns follow
        ``self.indices``.

        ALGORITHM:

        For `p=n-1`, contract the logarithmic derivations into the volume
        form. For an essential ordinary uniform arrangement with more
        than `n` walls and `1\le p\le n-2`, take increasing wedges of
        `d\alpha/\alpha`. A free basis of derivations also gives every
        lower exterior degree by complementary minors.

        Otherwise choose independent walls and complete them to a linear
        coordinate system. In this frame the numerator coefficient `N_J`
        contains every frame power `\alpha_j^{m_j}` with `j\notin J`.
        Remove these products. In the equation for a remaining wall and
        a set `I` of size `p+1`, the common product outside `I` cancels
        because the wall is distinct. Impose these equations in one
        polynomial kernel and restore the products before minimization.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0,0], [0,1,0], [1,1,1]])
            sage: W = A.logarithmic_forms()
            sage: N = W.numerators()
            sage: N.dimensions(), N.is_immutable()
            ((3, 3), True)
            sage: all(W.is_logarithmic(row) for row in N.rows())
            True
        """
        result = self._compute()
        result.set_immutable()
        return result

    @cached_method
    def generators(self):
        r"""
        Return the generator rows over the fraction field.

        OUTPUT: an immutable matrix with columns in ``self.indices`` order

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0], [0,1]])
            sage: W = A.logarithmic_forms()
            sage: W.denominator * W.generators() == W.numerators()
            True
        """
        S = self.arrangement.S
        F = S.fraction_field()
        if _algebraic(S):
            # Avoid the same auxiliary number field in fraction reduction.
            result = self.numerators().apply_map(
                lambda t: FractionFieldElement(F, t, self.denominator, reduce=False), F)
        else:
            result = self.numerators().change_ring(F) / self.denominator
        result.set_immutable()
        return result

    def degrees(self):
        r"""
        Return sorted generator degrees with `\deg(dx_i)=0`.

        OUTPUT: the numerator degrees minus the degree of the denominator

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A = library.type_B(3)
            sage: A.logarithmic_forms().degrees()
            [-5, -3, -1]
        """
        shift = self.denominator.degree()
        return sorted(max(a.degree() for a in row) - shift for row in self.numerators().rows())

    def is_logarithmic(self, numerator):
        r"""
        Test a polynomial numerator by exterior divisibility.

        INPUT:

        - ``numerator`` -- coefficient sequence in ``self.indices`` order

        OUTPUT: whether the form with denominator ``self.denominator`` is
        logarithmic along all active walls

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0], [0,1]], multiplicity=[2,1])
            sage: x, y = A.v
            sage: W = A.logarithmic_forms(weighted=True)
            sage: W.is_logarithmic([y, x^2]), W.is_logarithmic([y, x])
            (True, False)
        """
        row = _coefficients(self.arrangement.S, numerator, len(self.indices))
        return self._contains(row, self.p, self._positions)

    def _contains(self, row, p, positions):
        for normal, power in zip(self.arrangement.mat.rows(), self._powers):
            if power == 1:
                continue
            for terms in _constraints(normal, p, positions):
                if exact_quotient(sum(c * row[k] for _, k, c in terms), power) is None:
                    return False
        return True

    def pairing(self, *derivations):
        r"""
        Evaluate every generator on an ordered tuple of derivations.

        INPUT:

        - ``derivations`` -- exactly `p` logarithmic vector fields or
          their polynomial coefficient vectors

        OUTPUT:

        A vector over the polynomial ring in generator order. Its entries
        are evaluations of the forms, including division by `Q_m`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0], [0,1]])
            sage: x, y = A.v
            sage: A.logarithmic_forms(2).pairing([x,0], [0,y])
            (1)
            sage: W = A.logarithmic_forms()
            sage: W.pairing(A.euler()) == W.generators() * A.euler().v
            True
        """
        if len(derivations) != self.p:
            raise ValueError(f'expected {self.p} derivations')
        A = self.arrangement
        rows = [_coefficients(A.S, g, A.n) for g in derivations]
        for g in rows:
            if any(exact_quotient(t, power) is None for power, t in zip(self._powers, A.mat * g)):
                raise ValueError('expected logarithmic derivations for the chosen multiplicities')
        minors = _compound(matrix(A.S, self.p, A.n, rows), self.p).row(0)
        return vector(A.S, [_divide(t, self.denominator) for t in self.numerators() * minors])

    def _terms(self, numerator, p):
        if not 0 <= p <= self.arrangement.n:
            raise ValueError('form degree must be between zero and the ambient dimension')
        positions = (self._positions if p == self.p else
                     {I: j for j, I in enumerate(combinations(range(self.arrangement.n), p))})
        row = _coefficients(self.arrangement.S, numerator, len(positions))
        if not self._contains(row, p, positions):
            raise ValueError('expected a logarithmic numerator')
        return {I: row[j] for I, j in positions.items() if row[j]}

    def wedge(self, numerator, other, q=1):
        r"""
        Compute an exterior product with the same common denominator.

        INPUT:

        - ``numerator`` -- numerator of a logarithmic `p`-form
        - ``other`` -- numerator of a logarithmic `q`-form with the
          same denominator
        - ``q`` -- exterior degree of the second form (default: 1)

        OUTPUT:

        The numerator vector in degree `p+q`, empty above the ambient
        dimension. At each wall the two numerators are multiples of
        `d\alpha` modulo the wall power, so their exterior product has
        a factor `Q_m`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0], [0,1]], multiplicity=[2,1])
            sage: x, y = A.v
            sage: W = A.logarithmic_forms(weighted=True)
            sage: W.wedge([y,0], [0,x^2])
            (1)
        """
        q = index(q)
        result = _wedge(self._terms(numerator, self.p), self._terms(other, q))
        S = self.arrangement.S
        return vector(S, [_divide(result[I], self.denominator) if I in result else S.zero()
                          for I in combinations(range(self.arrangement.n), self.p + q)])

    def exterior_derivative(self, numerator):
        r"""
        Differentiate a logarithmic form, keeping the common denominator.

        INPUT:

        - ``numerator`` -- a logarithmic numerator in ``self.indices`` order

        OUTPUT:

        The polynomial numerator `dN-(dQ_m\wedge N)/Q_m` of the
        derivative. The vector is empty for a top form.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0], [0,1]])
            sage: x, y = A.v
            sage: W = A.logarithmic_forms()
            sage: W.exterior_derivative([y^2, 0])    # d(y dx/x)
            (-x1)
        """
        terms = self._terms(numerator, self.p)
        A = self.arrangement
        dQ = {(j,): self.denominator.derivative(x) for j, x in enumerate(A.v)}
        correction = _wedge(dQ, terms)
        result = []
        for I in combinations(range(A.n), self.p + 1):
            coefficient = -_divide(correction.get(I, A.S.zero()), self.denominator)
            for k, j in enumerate(I):
                J = I[:k] + I[k+1:]
                if J in terms:
                    coefficient += (-1)**k * terms[J].derivative(A.v[j])
            result.append(coefficient)
        return vector(A.S, result)

    @cached_method
    def minimal_free_resolution(self):
        r"""
        Compute a minimal graded resolution with rational coefficient degrees.

        OUTPUT:

        A graded resolution whose zeroth matrix is the transpose of
        :meth:`numerators`. The shifts include the degree of `1/Q_m`.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
            sage: R = A.logarithmic_forms().minimal_free_resolution()
            sage: R.betti(0), R.betti(1)
            ({-1: 4}, {0: 1})
        """
        from .log_resolution import MinimalFreeResolution
        rows = self.numerators()
        return MinimalFreeResolution(rows, denominator=self.denominator, _uniform=self._uniform)

    def graded_basis(self, degree):
        r"""
        Return a basis of forms in one coefficient degree.

        INPUT:

        - ``degree`` -- integer, possibly negative

        OUTPUT:

        An immutable matrix of numerator rows over the coordinate ring.
        The denominators are all ``self.denominator``.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: W = library.boolean(3).logarithmic_forms()
            sage: W.graded_basis(-1).dimensions()
            (3, 3)
        """
        return self.minimal_free_resolution().graded_basis(degree)

    def graded_dimension(self, degree):
        r"""
        Return the dimension of one graded piece of logarithmic forms.

        INPUT:

        - ``degree`` -- integer coefficient degree, possibly negative

        OUTPUT: the dimension over the ground field

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: W = library.boolean(3).logarithmic_forms()
            sage: [W.graded_dimension(k) for k in range(-2, 1)]
            [0, 3, 9]
        """
        return self.minimal_free_resolution().dimension(degree)
