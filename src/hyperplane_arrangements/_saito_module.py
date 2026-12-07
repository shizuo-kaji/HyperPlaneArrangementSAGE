"""Polynomial modules used as full-rank targets for Saito criteria."""
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

from sage.arith.misc import gcd
from sage.homology.free_resolution import FreeResolution
from sage.libs.singular.function_factory import singular_function
from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.rings.polynomial.multi_polynomial_ring_base import MPolynomialRing_base
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.structure.sequence import Sequence


def _global_polynomial_ring(S):
    """Global polynomial ring for exact Singular membership and height tests."""
    if (not isinstance(S, (MPolynomialRing_base, PolynomialRing_generic))
            or not S.base_ring().is_field() or not S.base_ring().is_exact()):
        raise ValueError('expected a polynomial ring over an exact field')
    # A local term order computes in a localisation, where e.g. 1+x is a unit.
    if isinstance(S, PolynomialRing_generic) or not S.term_order().is_global():
        return PolynomialRing(S.base_ring(), S.ngens(), names=S.variable_names())
    return S


@dataclass(frozen=True)
class _LogarithmicTarget:
    """Divisor, tangency equations and independently computed target generators."""
    divisor: object
    arrangement: object = None
    orders: tuple | None = None

    @classmethod
    def for_arrangement(cls, A, weighted):
        S = _global_polynomial_ring(A.S)
        if S is not A.S:
            # Compute ideal heights in the polynomial ring, even if the input
            # uses a local monomial order for standard-basis calculations.
            original_q = A.Q
            A = type(A)(A.mat, multiplicity=A.multiplicity, coordinate_ring=S)
            A.Q = S(original_q)
        orders = tuple(A.multiplicity) if weighted and A.multiplicity is not None else ()
        if any(m != 1 for m in orders):
            divisor = prod((form**m for form, m in zip(A.linear_forms(), orders)), S.one())
            return cls(divisor, A, orders)
        return cls(A.Q, A)

    @classmethod
    def for_hypersurface(cls, polynomial):
        S = _global_polynomial_ring(getattr(polynomial, 'parent', lambda: None)())
        f = S(polynomial)
        if not f or not gcd([f, *(f.derivative(x) for x in S.gens())]).is_unit():
            raise ValueError('expected a nonzero reduced polynomial with a nonzero differential on each factor')
        return cls(f)

    @property
    def rank(self):
        return self.divisor.parent().ngens()

    @cached_property
    def conditions(self):
        S = self.divisor.parent()
        if self.arrangement is None:
            return ((self.divisor, tuple(self.divisor.derivative(x) for x in S.gens())),)
        A = self.arrangement
        orders = self.orders
        return tuple((form**(orders[i] if orders is not None else 1), normal)
                     for i, (form, normal) in enumerate(zip(A.linear_forms(), A.mat.rows()))
                     if orders is None or orders[i])

    def contains(self, row):
        return all(power.divides(sum(a*b for a, b in zip(normal, row)))
                   for power, normal in self.conditions)

    @cached_property
    def generators(self):
        if self.arrangement is not None:
            A = self.arrangement
            if self.orders is None:
                G = A.minimal_generators()
            else:
                # Use the same orders used for the divisor and membership, even
                # if the caller later edits the arrangement's multiplicity list.
                fixed = type(A)(A.mat, coordinate_ring=A.S, multiplicity=self.orders)
                G = fixed.compute_multi_minimal_generators()
            return tuple(tuple(g) for g in G)
        f = self.divisor
        S = f.parent()
        if f.is_constant():
            return tuple(matrix.identity(S, S.ngens()).rows())
        # Project relations on (df, -f) to the derivation coordinates.
        jacobian = S.ideal([*self.conditions[0][1], -f])
        return tuple(tuple(row[:-1]) for row in jacobian.syzygy_module().rows() if any(row[:-1]))

    @cached_property
    def resolution(self):
        S = self.divisor.parent()
        return FreeResolution(matrix(S, len(self.generators), S.ngens(), self.generators))

    def projective_dimension(self, prime=None):
        if self.arrangement is not None and self.orders is None and self.arrangement.n:
            A = self.arrangement
            return A.projective_dimension() if prime is None else A.local_projective_dimension(prime)
        if self.divisor.parent().ngens() <= 2:
            # Reflexive modules over a regular ring of dimension <= 2 are projective.
            return 0
        return _image_projective_dimension(self.resolution, prime)


class _ReflexiveModuleTarget:
    """A verified reflexive submodule of S^r, embedded by the given rows."""

    arrangement = None

    def __init__(self, generators):
        if not hasattr(generators, 'ncols'):
            raise ValueError('supply the full generator matrix over a polynomial ring')
        S = _global_polynomial_ring(generators.base_ring())
        if not S.ngens():
            raise ValueError('the polynomial ring must have at least one variable')
        self.matrix = matrix(S, generators)
        self.matrix.set_immutable()
        self.rank = self.matrix.ncols()
        if not self.rank or not self.divisor:
            raise ValueError('the target must have positive full column rank')
        if self.matrix.nrows() > self.rank and S.ngens() >= 2:
            self._check_reflexive()

    @cached_property
    def divisor(self):
        """Monic generator of the divisorial hull of the maximal minor ideal."""
        H = self.matrix
        common = H.base_ring().zero()
        for rows in combinations(range(H.nrows()), self.rank):
            minor = H.matrix_from_rows(rows).det()
            if minor:
                common = gcd(common, minor)
                if common.is_unit():
                    return H.base_ring().one()
        return H.base_ring()(common / common.lc()) if common else common

    @cached_property
    def generators(self):
        return tuple(tuple(row) for row in self.matrix.rows())

    @cached_property
    def basis(self):
        return _standard_basis(_singular_module(self.matrix))

    def contains(self, row):
        row_matrix = matrix(self.matrix.base_ring(), 1, self.rank, list(row))
        remainder = singular_function('reduce')(_singular_module(row_matrix), self.basis,
                                                attributes={self.basis: {'isSB': 1}})
        return not any(remainder)

    @cached_property
    def resolution(self):
        return FreeResolution(self.matrix)

    def _check_reflexive(self):
        # The target E = im(d1) is torsion-free. Failure of d_j to
        # split at its generic rank is the locus pd(E_P) >= j-1.
        # Auslander--Buchsbaum therefore identifies Serre's S2 condition
        # with codimension >= j+1 for every such locus, j >= 2.
        for j in range(2, len(self.resolution) + 1):
            differential = self.resolution.matrix(j)
            ideal = differential.base_ring().ideal(differential.minors(differential.rank()))
            if _ideal_height(ideal) < j + 1:
                raise ValueError(f'target is not reflexive: rank-drop locus of differential {j} '
                                 f'has codimension less than {j+1}')

    def projective_dimension(self, prime=None):
        return _image_projective_dimension(self.resolution, prime)


def _ideal_height(ideal):
    """Codimension in the polynomial ring, including the empty locus."""
    return float('inf') if ideal.is_one() else ideal.ring().ngens() - ideal.dimension()


def _image_projective_dimension(resolution, prime=None):
    """Projective dimension of im(d_1), globally or at a prime."""
    # Its i-th syzygy is projective where d_(i+2) splits at generic rank.
    # Testing maximal-rank minors also works for a non-minimal resolution.
    for j in range(2, len(resolution) + 1):
        differential = resolution.matrix(j)
        minors = differential.minors(differential.rank())
        if prime is None:
            splits = differential.base_ring().ideal(minors).is_one()
        else:
            splits = any(m not in prime for m in minors)
        if splits:
            return j - 2
    return max(0, len(resolution) - 1)


def _singular_module(rows, ring=None, dimension=None):
    """Immutable coefficient rows for Singular, including its zero-module convention."""
    if ring is None:
        ring, dimension = rows.base_ring(), rows.ncols()
    ambient = ring ** dimension
    vectors = [ambient(tuple(row)) for row in rows] or [ambient.zero()]
    for row in vectors:
        row.set_immutable()
    return Sequence(vectors, immutable=True)


def _standard_basis(module):
    basis = singular_function('std')(module)
    for row in basis:
        row.set_immutable()
    basis.set_immutable()
    return basis
