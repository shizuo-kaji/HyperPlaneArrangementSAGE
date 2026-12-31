"""Exact coefficient systems for matching polynomial traces."""

from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.rational_field import QQ


def matching_nullity(A):
    """Compute the dimension of a matching kernel without constructing it."""
    m, n = A.dimensions()
    if not m or not n:
        return n
    if A.base_ring() is not QQ:
        return n - A.rank()

    # A nonzero maximal minor modulo p certifies maximal rank over QQ.
    # Deficient rank (including a bad prime) proves no upper bound. Only
    # reduce when every denominator is a unit. For small systems or small
    # common denominators, Sage's native rank is already inexpensive.
    if min(m, n) >= 64:
        p = 65521
        denominator = A.denominator()
        if (denominator.nbits() > 64 and denominator % p
                and A.change_ring(GF(p)).rank() == min(m, n)):
            return n - min(m, n)
    return n - A.rank()


def matching_kernel(A):
    r"""
    Yield the nonzero entries of the echelon basis of the right kernel.

    For a rational matrix, pivot starting at the last column. Each pivot
    variable is then a linear combination of *earlier* free variables in the
    original order. Setting each free variable in turn to one and the others
    to zero gives the reduced row echelon basis, with no second elimination
    on the often much larger kernel. Keep the entries sparse when assembling
    local fields. The order is that of ``A.right_kernel().matrix()``.
    """
    n = A.ncols()
    if not A.nrows():
        for j in range(n):
            yield {j: A.base_ring().one()}
        return
    if A.base_ring() is not QQ:
        for row in A.right_kernel().matrix().rows():
            yield row.dict()
        return

    reverse = A.matrix_from_columns(list(reversed(range(n))))
    reduced = reverse.echelon_form(algorithm='flint')
    pivots = reduced.pivots()
    pivot_set = set(pivots)
    rows = {j: {n - 1 - j: QQ.one()} for j in reversed(range(n)) if j not in pivot_set}
    for (i, j), value in reduced.dict().items():
        if j in rows:
            rows[j][n - 1 - pivots[i]] = -value
    yield from rows.values()
