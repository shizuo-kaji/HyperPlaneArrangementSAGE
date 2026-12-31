r"""
One-parameter families with a fixed intersection lattice

The roots of the exceptional factors of a :class:`LatticeFamily` are the
poles of the supplied rows and the values where their matroid changes.
Between regular parameters, a complex path can avoid all these roots.

EXAMPLES::

    sage: from hyperplane_arrangements import LatticeFamily
    sage: R.<t> = QQ[]
    sage: F = LatticeFamily([[1, 0], [0, 1], [1, 1], [1, t]])
    sage: F.real_walls()
    (0, 1)
    sage: F.path(-1, 2).height
    1

For a path between two given arrangements, see
:func:`~hyperplane_arrangements.isotopy.lattice_isotopy`.
"""

from dataclasses import dataclass
from itertools import combinations, count
from math import comb
from numbers import Rational
from operator import index

from sage.matrix.constructor import matrix
from sage.rings.fraction_field import FractionField_generic
from sage.rings.polynomial.multi_polynomial_ring_base import MPolynomialRing_base
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.structure.element import parent
from sage.structure.sage_object import SageObject

from .arrangement import HyperplaneArrangement
from .utils import is_distinct_planes


def _exact_scalar(value):
    """Use the smallest of QQ, AA and QQbar containing an exact scalar."""
    if isinstance(value, Rational):
        return QQ(value)
    try:
        z = QQbar(value)
    except (TypeError, ValueError, NotImplementedError) as exc:
        raise ValueError("expected an exact algebraic number") from exc
    if z.imag():
        return z
    try:
        return QQ(z.real())
    except ValueError:
        return z.real()


def _arc(start, end, height, s):
    """Evaluate the arc at a number or a polynomial indeterminate."""
    if height:
        s = s + QQbar.gen() * height * s * (1 - s)
    return start + (end - start) * s


def _parameter_at(start, end, height, s):
    """Return the exact parameter at a real algebraic time in [0, 1]."""
    s = _exact_scalar(s)
    if s.imag() or not 0 <= s <= 1:
        raise ValueError("path time must be real and in [0, 1]")
    return _exact_scalar(_arc(_exact_scalar(start), _exact_scalar(end), height, s))


def _hits_root(poly, start, end, height):
    """Does the open arc contain a root, including a tangency?"""
    if not height and not start.imag() and not end.imag() and poly.base_ring() != QQbar:
        left, right = sorted((start, end))
        return any(left < x < right for x in poly.roots(AA, multiplicities=False))

    # A real time hits a forbidden value iff both projections vanish.
    s = PolynomialRing(QQbar, 's').gen()
    coefficients = poly(_arc(start, end, height, s)).list()
    ring = PolynomialRing(AA, 's')
    real = ring([c.real() for c in coefficients])
    imag = ring([c.imag() for c in coefficients])
    common = real.gcd(imag)
    return any(0 < x < 1 for x in common.roots(AA, multiplicities=False))


def _detour_height(polynomials, start, end, field):
    """Least nonnegative integral arc height, or None for a blocked real path.

    In coordinates sending the endpoints to 0 and 1, the real part is s.
    Each forbidden point therefore rules out at most one height in the open
    interval. The search terminates after at most one more trial than the
    number of distinct roots.
    """
    if field not in ('real', 'complex'):
        raise ValueError("field must be 'real' or 'complex'")
    start, end = _exact_scalar(start), _exact_scalar(end)
    if field == 'real' and (start.imag() or end.imag()):
        raise ValueError("a real path requires real endpoints")
    polynomials = tuple(
        f.univariate_polynomial() if isinstance(parent(f), MPolynomialRing_base)
        and parent(f).ngens() == 1 else f for f in polynomials)
    for p in polynomials:
        if not isinstance(parent(p), PolynomialRing_generic) or p.base_ring() not in (QQ, AA, QQbar):
            raise ValueError("expected univariate polynomials over QQ, AA or QQbar")
        if not p(start) or not p(end):
            raise ValueError("a path endpoint is a forbidden parameter")
    if start == end:
        return 0
    for height in count():
        if not any(_hits_root(p, start, end, height) for p in polynomials if p.degree()):
            return height
        if field == 'real':
            return None


def _parameter_ring(ring):
    if isinstance(ring, FractionField_generic):
        ring = ring.base()
    if (not isinstance(ring, (PolynomialRing_generic, MPolynomialRing_base))
            or ring.ngens() != 1 or ring.base_ring() != QQ):
        raise ValueError("normal entries must belong to QQ, QQ[t] or QQ(t)")
    return ring


def _normal_matrix(rows, parameter):
    """Identify the variable before Sage can silently rename it on conversion."""
    ring = None
    if parameter is not None:
        ring = _parameter_ring(parent(parameter))
        if parameter != ring.gen():
            raise ValueError("parameter must be a univariate generator")
    width = rows.ncols() if hasattr(rows, 'ncols') else None
    rows = [tuple(row) for row in rows]
    if width is None:
        width = len(rows[0]) if rows else 0
    for row in rows:
        if len(row) != width:
            raise ValueError("normal rows must have equal lengths")
        for entry in row:
            if isinstance(entry, Rational):
                continue
            candidate = _parameter_ring(parent(entry))
            if ring is not None and candidate.variable_name() != ring.variable_name():
                raise ValueError("all entries must use the same parameter")
            ring = candidate
    # Realization charts use Sage's multivariate representation even
    # with one variable. Convert only after validating every variable name.
    ring = PolynomialRing(QQ, 't' if ring is None else ring.variable_name())
    return ring.gen(), matrix(ring.fraction_field(), len(rows), width, rows)


def _exceptional_factors(normals, rank, max_minors):
    """Factor poles and the common zeros of the maximal minors of each basis."""
    n, d = normals.dimensions()
    bound = comb(n, rank) * comb(d, rank) if rank else 0
    if bound > index(max_minors):
        raise ValueError(f"up to {bound} minors required, exceeding max_minors={max_minors}")
    if not rank:
        return ()

    # Clearing denominators is reversible away from their zeros. Keep the
    # original row content since a vanishing normal invalidates the family.
    ring = normals.base_ring().base()
    exceptional = set()
    rows = []
    for row in normals:
        denominator = ring.one()
        for x in row:
            denominator = denominator.lcm(x.denominator())
        if denominator.degree():
            exceptional.add(denominator.monic())
        rows.append([x.numerator() * (denominator // x.denominator()) for x in row])
    cleared = matrix(ring, rows)

    # Every generically independent set extends to a basis. Losing its rank
    # loses that basis too. Identically dependent sets cannot gain rank.
    for indices in combinations(range(n), rank):
        divisor = ring.zero()
        for columns in combinations(range(d), rank):
            minor = cleared.matrix_from_rows_and_columns(indices, columns).det()
            divisor = divisor.gcd(minor)
            if divisor.is_one():
                break
        if divisor and divisor.degree():
            exceptional.add(divisor.monic())
    return tuple(sorted({f.monic() for p in exceptional for f, _ in p.factor()}))


class LatticeFamily(SageObject):
    r"""
    A family of ordered normal vectors over `\QQ(t)`.

    INPUT:

    - ``rows`` -- a Sage matrix or rectangular iterable over `\QQ(t)`.
      The rows must be nonzero and pairwise nonproportional over this field.

    - ``parameter`` -- (default: ``None``) a generator of `\QQ[t]` or
      `\QQ(t)`. By default infer the variable from the entries, using
      `t` for constant rows.

    - ``max_minors`` -- (default: 100000) upper bound on the number of
      square submatrices of size equal to the generic rank

    OUTPUT:

    A family with generic rank ``rank`` and a tuple ``bad_factors`` of
    monic irreducible polynomials cutting out the exceptional parameters.

    ALGORITHM:

    Record poles and clear denominators by row. For each basis of rows
    take the gcd of the maximal minors over all column choices. Its roots
    detect exactly the loss of rank for that basis away from the poles.

    EXAMPLES:

    A single minor may vanish while the rows stay independent::

        sage: from hyperplane_arrangements import LatticeFamily
        sage: R.<t> = QQ[]
        sage: F = LatticeFamily([[1, 0, 0], [0, t, 1]])
        sage: F.rank, F.bad_factors
        (2, ())
        sage: LatticeFamily([[1, 0], [1/t, t-1]]).real_walls()
        (0, 1)

    TESTS::

        sage: LatticeFamily([[1, t], [2, 2*t]])
        Traceback (most recent call last):
        ...
        ValueError: generic normals must be nonzero and pairwise nonproportional
    """

    __hash__ = object.__hash__

    def __init__(self, rows, *, parameter=None, max_minors=100_000):
        self.parameter, self._normals = _normal_matrix(rows, parameter)
        if not is_distinct_planes(self._normals):
            raise ValueError("generic normals must be nonzero and pairwise nonproportional")
        self.rank = self._normals.rank()
        self.bad_factors = _exceptional_factors(self._normals, self.rank, max_minors)

    def _repr_(self):
        r"""
        Return a string representation of this family.

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: LatticeFamily([[1, 0], [0, 1]])
            Lattice family of rank 2 on 2 labels with parameter t
        """
        return (f"Lattice family of rank {self.rank} on {self._normals.nrows()} "
                f"labels with parameter {self.parameter}")

    def real_walls(self):
        r"""
        Return all exceptional real parameters in increasing order.

        OUTPUT: a tuple of distinct elements of ``AA``

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: R.<t> = QQ[]
            sage: F = LatticeFamily([[1, 0], [1, (t^2-2)^2]])
            sage: F.real_walls() == (-AA(2).sqrt(), AA(2).sqrt())
            True
        """
        return tuple(sorted(x for p in self.bad_factors for x in p.roots(AA, multiplicities=False)))

    def specialize(self, value):
        r"""
        Evaluate the original ordered rows at a regular parameter.

        INPUT:

        - ``value`` -- an exact algebraic number

        OUTPUT:

        A :class:`~hyperplane_arrangements.arrangement.HyperplaneArrangement`.
        A pole or a change in the row matroid raises :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: R.<t> = QQ[]
            sage: F = LatticeFamily([[1, 0], [1/t, 1]])
            sage: F.specialize(2).mat[1, 0]
            1/2
            sage: F.specialize(0)
            Traceback (most recent call last):
            ...
            ValueError: forbidden parameter: a pole or a change of the indexed matroid
        """
        value = _exact_scalar(value)
        if any(not p(value) for p in self.bad_factors):
            raise ValueError("forbidden parameter: a pole or a change of the indexed matroid")
        return HyperplaneArrangement(self._normals.apply_map(lambda x: x(value), R=parent(value)))

    def path(self, start, end, *, field='complex'):
        r"""
        Construct a path avoiding every exceptional parameter.

        INPUT:

        - ``start``, ``end`` -- regular algebraic parameters

        - ``field`` -- ``'complex'`` (default) or ``'real'``

        OUTPUT:

        A path with methods ``parameter_at(s)`` and ``at(s)`` for
        `0 \le s \le 1`. In the real case the endpoints must be real.
        A separating wall raises :exc:`ValueError`, which only rules out
        a real path within this family.

        ALGORITHM:

        Test the segment, then in the complex case try the parameters
        `a+(b-a)(s+ihs(1-s))` with increasing integer heights `h`.
        A forbidden value eliminates at most one height for `a \ne b`.

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: R.<t> = QQ[]
            sage: F = LatticeFamily([[1, 0], [1, t]])
            sage: F.path(-1, 1).parameter_at(1/2) == QQbar.gen()/2
            True
            sage: F.path(-1, 1, field='real')
            Traceback (most recent call last):
            ...
            ValueError: a real wall separates the endpoints in this family
        """
        start, end = _exact_scalar(start), _exact_scalar(end)
        height = _detour_height(self.bad_factors, start, end, field)
        if height is None:
            raise ValueError("a real wall separates the endpoints in this family")
        return _FamilyPath(self, start, end, height, field)


@dataclass(frozen=True)
class _FamilyPath:
    family: LatticeFamily
    start: object
    end: object
    height: int
    field: str

    def parameter_at(self, s):
        r"""
        Return the exact family parameter at time ``s``.

        INPUT:

        - ``s`` -- a real algebraic number in `[0,1]`

        OUTPUT: the algebraic number `a+(b-a)(s+ihs(1-s))`

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: R.<t> = QQ[]
            sage: F = LatticeFamily([[1, 0], [1, t]])
            sage: F.path(1, 3).parameter_at(1/2)
            2
        """
        return _parameter_at(self.start, self.end, self.height, s)

    def at(self, s):
        r"""
        Return the arrangement at time ``s``.

        INPUT:

        - ``s`` -- a real algebraic number in `[0,1]`

        OUTPUT: the specialization at ``self.parameter_at(s)``

        EXAMPLES::

            sage: from hyperplane_arrangements import LatticeFamily
            sage: R.<t> = QQ[]
            sage: F = LatticeFamily([[1, 0], [1, t]])
            sage: F.path(1, 3).at(1/2).mat
            [1 0]
            [1 2]
        """
        return self.family.specialize(self.parameter_at(s))
