r"""
Minimal graded resolutions of logarithmic modules

The generators of a module occur in homological degree zero. Matrices
act on column vectors. In particular the first syzygies are the columns
of ``R.matrix(1)``, in the order of the actual generators, including
constant derivations. Degrees of differential forms count only their
coefficients, including the negative shift from the denominator.

EXAMPLES::

    sage: from hyperplane_arrangements import HyperplaneArrangement
    sage: A = HyperplaneArrangement(matrix.identity(QQ, 4).rows() + [(1,1,1,1)])
    sage: R = A.minimal_free_resolution()
    sage: R.betti_table()
    ({1: 1, 2: 6}, {3: 4}, {4: 1})
    sage: R.matrix(0) * R.matrix(1) == 0
    True
    sage: R.matrix(1) * R.matrix(2) == 0
    True
    sage: R.dimension(4) == A.graded_dimension(4, method='linear')
    True
"""

from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import comb
from operator import index

from sage.homology.graded_resolution import GradedFiniteFreeResolution
from sage.libs.singular.function_factory import singular_function
from sage.matrix.constructor import matrix
from sage.misc.cachefunc import cached_method
from sage.misc.lazy_attribute import lazy_attribute
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.laurent_polynomial_ring import LaurentPolynomialRing
from sage.structure.sage_object import SageObject
from sage.structure.sequence import Sequence

from ._coefficient_descent import _algebraic, descend_matrix


def _column_degrees(M, shifts):
    """Compute graded column degrees with the target's actual ordered shifts."""
    degrees = [None] * M.ncols()
    for (i, j), f in M.dict().items():
        degree = shifts[i] + f.degree()
        if degrees[j] is None:
            degrees[j] = degree
        if degree != degrees[j] or not f.is_homogeneous():
            raise ValueError("expected homogeneous columns in the shifted grading")
    if None in degrees:
        raise ValueError("zero column in a minimal presentation")
    return tuple(degrees)


def _relations(M, rank):
    """Resolve the image of M in its given coordinates, one kernel at a time."""
    if M.ncols() == rank:
        return
    S = M.base_ring()
    descent = descend_matrix(M)
    if descent is not None:
        N, lift = descent
        for relation in _relations(N, rank):
            result = relation.apply_map(lift, R=S)
            result.set_immutable()
            yield result
        return
    while M.ncols() > rank:
        rank = M.ncols() - rank
        rows = singular_function('syz')(Sequence(M.dense_matrix().columns()))
        # If the count already equals the rank, every relation is necessary.
        if len(rows) > rank:
            rows = singular_function('minbase')(rows)
        if len(rows) < rank or not all(rows):
            raise ArithmeticError("unexpected syzygy rank")
        width = M.ncols()
        M = matrix(S, rows).transpose()
        if M.nrows() != width:
            raise ArithmeticError("syzygy coordinates do not match the preceding basis")
        M.set_immutable()
        yield M


def _uniform_indices(m, r, p, i):
    """Index the exterior and divided power factors of the i-th module."""
    k = r-2 if p is None else p
    for J in combinations(range(int(p is None), m), k-i):
        for a in combinations_with_replacement(range(m - r), i):
            yield J, a


def _uniform_map(A, r, p, i):
    r"""
    Construct a sparse differential without computing a Gröbner basis.

    Put `V=S^{m-1}` and let `L:S^{m-r}\to V` be the transpose of a
    relation basis of the normals, dropping column zero and multiplying
    row `j` by `\alpha_j`. Use the exterior presentation of
    `\bigwedge^{r-2}\operatorname{coker} L`. The i-th term is
    `\bigwedge^{r-2-i}V` tensored with the i-th divided power of the
    source. Removing one copy of a repeated index has coefficient one,
    also in positive characteristic.

    For dlog products (p supplied), keep all m rows and take exterior
    degree p instead. The same construction applies to the presentation
    of one-forms by the logarithmic differentials of the walls.

    Away from the rank-r center at least m-r of the non-anchor forms
    are units. Every such row minor of L is a unit there by uniformity.
    The complex then splits by choosing a basis adapted to the image
    of L. The augmented product generators span the horizontal module
    and have the correct generic rank. The rank-drop loci thus have
    codimension at least r, enough for the Buchsbaum--Eisenbud exactness
    criterion. All positive differentials have linear entries.
    """
    m = A.num_planes
    first = A.n - r + 1 if p is None and i == 1 else 0   # Euler and the constant fields
    target = {key: j for j, key in enumerate(_uniform_indices(m, r, p, i-1), first)}
    coefficients = A.mat.left_kernel_matrix()
    forms = A.linear_forms()
    entries = {}
    for col, (J, a) in enumerate(_uniform_indices(m, r, p, i)):
        for h in set(a):
            pos = a.index(h)
            b = a[:pos] + a[pos+1:]
            for j in range(int(p is None), m):
                if j in J:
                    continue
                K = tuple(sorted((*J, j)))
                row = target[K, b]
                entries[row, col] = (-1)**K.index(j) * coefficients[h, j] * forms[j]
    k = r-2 if p is None else p
    size = comb(m-int(p is None), k-i) * comb(m-r+i-1, i)
    M = matrix(A.S, len(target) + first, size, entries, sparse=True)
    M.set_immutable()
    return M


class MinimalFreeResolution(SageObject):
    r"""
    The minimal free resolution of a logarithmic module.

    Use ``A.minimal_free_resolution()`` for derivations or
    ``A.logarithmic_forms(p).minimal_free_resolution()`` for forms.
    The generator map has index zero. Its columns are polynomial
    numerators with common denominator ``R.denominator``. Higher
    matrices have polynomial entries and no denominator.

    INPUT:

    - ``rows`` -- a matrix of minimal homogeneous generators of a
      full-rank logarithmic module, one row per generator
    - ``denominator`` -- (optional) common homogeneous denominator
      of those generators, default `1`

    EXAMPLES::

        sage: from hyperplane_arrangements import HyperplaneArrangement
        sage: A = HyperplaneArrangement([[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
        sage: R = A.minimal_free_resolution()
        sage: R
        Minimal graded resolution of rank 3 with Betti numbers (4, 1)
        sage: R.shifts(0), R.shifts(1)
        ((1, 2, 2, 2), (3,))
    """

    def __init__(self, rows, *, denominator=None, _uniform=None):
        self._S = rows.base_ring()
        self.denominator = self._S.one() if denominator is None else self._S(denominator)
        if not self.denominator or not self.denominator.is_homogeneous():
            raise ValueError("the denominator must be nonzero and homogeneous")
        self._augmentation = rows.transpose()
        self._augmentation.set_immutable()
        # A Boolean factor has no positive differentials.
        self._uniform = _uniform if rows.nrows() > rows.ncols() else None

    def _repr_(self):
        return (f"Minimal graded resolution of rank {self._augmentation.nrows()} "
                f"with Betti numbers {tuple(map(len, self._shifts))}")

    @lazy_attribute
    def _maps(self):
        M = self._augmentation
        return (M, *_relations(M, M.nrows()))

    @lazy_attribute
    def _shifts(self):
        M = self._augmentation
        initial = _column_degrees(M, [-self.denominator.degree()] * M.nrows())
        result = [initial]
        if self._uniform is not None:
            # Do not allocate even a sparse matrix for a Betti or Hilbert query.
            A, r, p = self._uniform
            m = A.num_planes
            k = r-2 if p is None else p
            for i in range(1, k+1):
                count = comb(m-int(p is None), k-i) * comb(m-r+i-1, i)
                result.append((initial[-1]+i,) * count)
        else:
            for differential in self._maps[1:]:
                result.append(_column_degrees(differential, result[-1]))
        return tuple(result)

    def projective_dimension(self):
        r"""
        Return the last homological index, with value zero for a free module.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: library.type_B(3).minimal_free_resolution().projective_dimension()
            0
        """
        return len(self._shifts) - 1

    def regularity(self):
        r"""
        Return `\max\{j-i:\beta_{i,j}\ne 0\}`, or minus infinity for zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: library.type_B(3).minimal_free_resolution().regularity()
            5
        """
        from sage.rings.infinity import minus_infinity
        return max((max(row) - i for i, row in enumerate(self._shifts) if row),
                   default=minus_infinity)

    def shifts(self, i):
        r"""
        Return the degrees in basis order in homological degree ``i``.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: R = HyperplaneArrangement([[1,0]]).minimal_free_resolution()
            sage: R.shifts(0), R.shifts(1)
            ((1, 0), ())
        """
        i = index(i)
        if i < 0:
            raise IndexError("homological index must be nonnegative")
        return self._shifts[i] if i < len(self._shifts) else ()

    def betti(self, i, degree=None):
        r"""
        Return the nonzero graded Betti numbers at step ``i`` as a dictionary.

        Specify ``degree`` to read one entry, including zeros.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: R = library.type_B(3).minimal_free_resolution()
            sage: R.betti(0), R.betti(0, 3), R.betti(1, 2)
            ({1: 1, 3: 1, 5: 1}, 1, 0)
        """
        counts = Counter(self.shifts(i))
        if degree is None:
            return dict(sorted(counts.items()))
        return counts[index(degree)]

    def betti_table(self):
        r"""
        Return the graded Betti dictionaries starting with the generators.

        Keys are internal degrees `j` in `\beta_{i,j}`.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, B = library.ziegler_pair()
            sage: B.minimal_free_resolution().betti_table()
            ({1: 1, 5: 1, 6: 3}, {7: 1, 8: 1})
        """
        return tuple(self.betti(i) for i in range(len(self._shifts)))

    @cached_method
    def matrix(self, i):
        r"""
        Return the immutable matrix at step ``i`` in column convention.

        Index zero gives the numerator map. Positive indices give the
        maps `F_i\to F_{i-1}`. Beyond the resolution the source is zero.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, B = library.ziegler_pair()
            sage: R = B.minimal_free_resolution()
            sage: R.matrix(0).transpose() == B.minimal_generators().coefficient_matrix()
            True
            sage: R.matrix(1).dimensions(), R.matrix(2).dimensions()
            ((5, 2), (2, 0))
        """
        i = index(i)
        if i < 0:
            raise IndexError("homological index must be nonnegative")
        if not i:
            return self._augmentation
        if i > self.projective_dimension():
            M = matrix(self._S, len(self.shifts(i-1)), 0)
            M.set_immutable()
            return M
        if self._uniform is not None:
            return _uniform_map(*self._uniform, i)
        return self._maps[i]

    @lazy_attribute
    def _numerator(self):
        counts = Counter()
        for i, shifts in enumerate(self._shifts):
            if i % 2:
                counts.subtract(shifts)
            else:
                counts.update(shifts)
        return {k: v for k, v in counts.items() if v}

    def hilbert_numerator(self, name='t'):
        r"""
        Return the Laurent polynomial `(1-t)^n H(t)` in the variable ``name``.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, B = library.ziegler_pair()
            sage: A.minimal_free_resolution().hilbert_numerator()
            t + 6*t^6 - 4*t^7
        """
        return LaurentPolynomialRing(ZZ, name)(self._numerator)

    def hilbert_series(self, name='t'):
        r"""
        Return the Hilbert series as a rational function of ``name``.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: H = library.type_B(3).minimal_free_resolution().hilbert_series()
            sage: H(2)
            -42
        """
        P = self.hilbert_numerator(name)
        return P / (1 - P.parent().gen())**self._S.ngens()

    def dimension(self, degree):
        r"""
        Return the dimension of the homogeneous piece of degree ``degree``.

        Uses the alternating sum of shifts. Negative degrees are possible
        for forms. No monomial or constraint matrix is allocated.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: R = HyperplaneArrangement([[1,0],[0,1],[1,-1]]).minimal_free_resolution()
            sage: R.dimension(10^6)
            1999999
        """
        k = index(degree)
        n = self._S.ngens()
        if not n:
            return ZZ(self._numerator.get(k, 0))
        return ZZ(sum(c * comb(k - j + n - 1, n - 1)
                      for j, c in self._numerator.items() if j <= k))

    @lazy_attribute
    def _leading_relations(self):
        """Monomial obstructions in each coordinate of the first free module."""
        from ._saito_module import _singular_module
        blocked = [[] for _ in self.shifts(0)]
        if not self.projective_dimension():
            return blocked
        rows = self.matrix(1).transpose()
        descent = descend_matrix(rows)
        if descent is not None:
            rows = descent[0]
        # Local term orders need not give polynomial normal forms.
        S = rows.base_ring()
        if not S.term_order().is_global():
            from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
            S = PolynomialRing(S.base_ring(), S.ngens(), names=S.variable_names())
            rows = matrix(S, rows)
        basis = singular_function('std')(_singular_module(rows))
        for lead in singular_function('lead')(basis):
            j, = lead.nonzero_positions()
            blocked[j].append(tuple(lead[j].exponents()[0]))
        return blocked

    def graded_basis(self, degree):
        r"""
        Return numerator rows forming a basis in coefficient degree ``degree``.

        OUTPUT:

        An immutable matrix over the polynomial ring. Divide by
        ``self.denominator`` to obtain the actual fields or forms.

        ALGORITHM:

        A standard basis of the first relations gives a monomial basis
        of their cokernel. For each generator of degree `d_j`, retain
        just the monomials of degree `k-d_j` outside the leading module.
        This avoids a rank computation on a matrix of expanded products.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement
            sage: A = HyperplaneArrangement([[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
            sage: R = A.minimal_free_resolution()
            sage: R.graded_basis(3).dimensions()
            (14, 3)
        """
        from .utils import homogeneous_exponents, exponent_to_polynomial
        degree = index(degree)
        monomials = {}
        rows = []
        for j, shift in enumerate(self.shifts(0)):
            k = degree - shift
            if k < 0:
                continue
            if k not in monomials:
                exps = homogeneous_exponents(k, self._S.ngens()) if k else [(0,) * self._S.ngens()]
                monomials[k] = [(e, exponent_to_polynomial(e, self._S.gens())
                                 if e else self._S.one()) for e in exps]
            blocked = self._leading_relations[j]
            column = self._augmentation.column(j)
            for exponent, monomial in monomials[k]:
                if not any(all(a >= b for a, b in zip(exponent, lead)) for lead in blocked):
                    rows.append(monomial * column)
        if len(rows) != self.dimension(degree):
            raise ArithmeticError("standard monomials disagree with the Hilbert function")
        M = matrix(self._S, len(rows), self._augmentation.nrows(), rows)
        M.set_immutable()
        return M

    def verify(self):
        r"""
        Check exactness, grading and minimality from the numerator map.

        OUTPUT:

        A boolean. For each map, compute the entire kernel with Singular
        and reduce it by a standard basis of the next image. The input
        generators themselves are assumed to span the intended module.
        Use this independent and potentially expensive check on small cases.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, B = library.ziegler_pair()
            sage: B.minimal_free_resolution().verify()
            True
        """
        from ._saito_module import _singular_module, _standard_basis
        M = self.matrix(0)
        if M.nrows() != sum((-1)**i * len(d) for i, d in enumerate(self._shifts)):
            return False
        if M.ncols() == M.nrows():
            return len(self._shifts) == 1 and (not M.ncols() or bool(M.det()))
        maps = [self.matrix(i) for i in range(len(self._shifts))]
        if _algebraic(self._S):
            # All matrices must use one and the same field embedding.
            flat = matrix(self._S, 1, [f for B in maps for f in B.list()])
            entries, _ = descend_matrix(flat)
            it = iter(entries.list())
            maps = [matrix(entries.base_ring(), *B.dimensions(),
                           [next(it) for _ in range(B.nrows()*B.ncols())]) for B in maps]
        M = maps[0]
        for i, N in enumerate(maps[1:], 1):
            if (M * N or any(f.constant_coefficient() for f in N.dict().values())
                    or _column_degrees(N, self.shifts(i-1)) != self.shifts(i)):
                return False
            syzygies = singular_function('syz')(Sequence(M.dense_matrix().columns()))
            kernel = _singular_module(syzygies, M.base_ring(), M.ncols())
            basis = _standard_basis(_singular_module(N.transpose()))
            if any(singular_function('reduce')(kernel, basis, attributes={basis: {'isSB': 1}})):
                return False
            M = N
        return not any(singular_function('syz')(Sequence(M.dense_matrix().columns())))


class _AmbientResolution(GradedFiniteFreeResolution):
    """Sage's resolution of the quotient by the given derivation columns."""

    def __init__(self, resolution):
        if resolution.denominator != 1:
            raise ValueError("the ambient quotient requires polynomial derivations")
        self._resolution = resolution
        rows = resolution.matrix(0).transpose()
        rows.set_immutable()
        super().__init__(rows)

    @lazy_attribute
    def _maps(self):
        R = self._resolution
        self._res_shifts = [list(d) for d in R._shifts]
        return [R.matrix(i) for i in range(len(self._res_shifts))]
