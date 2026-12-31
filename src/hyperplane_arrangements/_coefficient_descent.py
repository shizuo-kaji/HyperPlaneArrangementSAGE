r"""
Exact coefficient fields for polynomial kernels

Singular accepts number fields. A finite system over ``AA`` or ``QQbar``
uses only finitely many algebraic coefficients, so compute it in their
common number field and return its solutions via the chosen embedding.
Extending a field preserves kernels and minimal graded resolutions.
"""

from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.rings.polynomial.multi_polynomial_ring_base import MPolynomialRing_base
from sage.rings.qqbar import AA, QQbar, number_field_elements_from_algebraics


def _field(S, coefficients):
    """Use the given algebraic embeddings, even for real conjugates."""
    name = 'a'
    while name in S.variable_names():
        name += 'a'
    F, values, embedding = number_field_elements_from_algebraics(
        coefficients or [S.base_ring().zero()], name=name, same_field=True, embedded=True)
    T = S.change_ring(F)
    return T, values, T.hom(S.gens(), S, base_map=embedding)


def descend_arrangement(A):
    r"""
    Return a copy over a common number field and its polynomial lift.

    INPUT:

    - ``A`` -- a hyperplane arrangement

    OUTPUT:

    ``None`` outside ``AA`` and ``QQbar``, otherwise a pair ``(B, lift)``.
    The map ``lift`` sends polynomials from ``B.S`` back to ``A.S``.

    EXAMPLES::

        sage: from hyperplane_arrangements import HyperplaneArrangement
        sage: from hyperplane_arrangements._coefficient_descent import descend_arrangement
        sage: A = HyperplaneArrangement([[1, AA(2).sqrt()], [1, 0]], base_field=AA)
        sage: B, lift = descend_arrangement(A)
        sage: lift(B.Q) == A.Q
        True
    """
    if A.K is not AA and A.K is not QQbar:
        return None
    # from_polynomial can retain a scalar outside the field of the normals.
    scale = A.Q.lc() / prod((a.lc() for a in A.linear_forms()), A.K.one())
    T, values, lift = _field(A.S, [*A.mat.list(), scale])
    rows = matrix(T.base_ring(), A.num_planes, A.n, values[:-1])
    B = type(A)(rows, multiplicity=A.multiplicity, coordinate_ring=T)
    B.Q *= values[-1]
    return B, lift


def descend_matrix(M):
    r"""
    Return a polynomial matrix over a common number field and its lift.

    INPUT:

    - ``M`` -- a matrix of polynomials

    OUTPUT:

    ``None`` unless the coefficient field is ``AA`` or ``QQbar``.
    Otherwise return ``(N, lift)`` with the original shape and coordinates.

    EXAMPLES::

        sage: from hyperplane_arrangements._coefficient_descent import descend_matrix
        sage: S.<x,y> = PolynomialRing(QQbar)
        sage: M = matrix(S, [[QQbar(-1).sqrt()*x + y, 0]])
        sage: N, lift = descend_matrix(M)
        sage: N.apply_map(lift, S) == M
        True
    """
    S = M.base_ring()
    if S.base_ring() is not AA and S.base_ring() is not QQbar:
        return None
    entries = {ij: f.dict() for ij, f in M.dict().items()}
    T, values, lift = _field(S, [c for row in entries.values() for c in row.values()])
    it = iter(values)
    converted = {ij: T({ex: next(it) for ex in row}) for ij, row in entries.items()}
    return matrix(T, M.nrows(), M.ncols(), converted, sparse=M.is_sparse()), lift


def _algebraic(S):
    return isinstance(S, MPolynomialRing_base) and S.ngens() > 0 and S.base_ring() in (AA, QQbar)


def exact_quotient(value, denominator):
    r"""
    Return an exact quotient by a nonzero homogeneous polynomial.

    INPUT:

    - ``value``, ``denominator`` -- polynomials in the same ring

    OUTPUT: the polynomial quotient, or ``None`` if division fails

    EXAMPLES::

        sage: from hyperplane_arrangements._coefficient_descent import exact_quotient
        sage: S.<a,b> = PolynomialRing(AA)
        sage: h = a + AA(2).sqrt()*b
        sage: exact_quotient(h*a, h) == a
        True
        sage: exact_quotient(a*b, h) is None
        True
    """
    if not denominator:
        raise ZeroDivisionError("zero denominator")
    if denominator.is_constant():
        # A polynomial ring in zero variables has no Singular backend.
        return value * (~denominator.constant_coefficient())
    S = denominator.parent()
    if _algebraic(S):
        # Sage's internal conversion to a number field can identify a
        # coordinate named 'a' with the field generator. Reduce leading
        # terms in S itself. Divisibility forces each of these steps.
        lead = next(iter(denominator.lm().dict()))
        result = S.zero()
        while value:
            power = next(iter(value.lm().dict()))
            exponent = tuple(i-j for i, j in zip(power, lead))
            if min(exponent) < 0:
                return None
            term = S({exponent: value.lc() / denominator.lc()})
            result += term
            value -= term * denominator
        return result
    quotient, remainder = value.quo_rem(denominator)
    return None if remainder else quotient
