"""Exact components of an affine subspace minus rational hyperplanes.

Each nonempty strict sign condition is convex. Work in free coordinates
on the subspace, keeping integer equations a.x = b as in chambers.py.
"""
from bisect import bisect_left
from math import prod

from sage.rings.rational_field import QQ

from .chambers import (
    _clear_denominators, _intersect, _pivot, _primitive, _reduce, _restriction,
    as_fraction, chamber_count,
)


def _linear_slice(ring, equations, open_conditions):
    """Return an echelon basis, free columns and distinct induced walls."""
    if ring.base_ring() != QQ:
        raise ValueError("expected affine linear polynomials over QQ")

    def row(f):
        f = ring(f)
        if f.degree() > 1:
            raise ValueError("expected affine linear polynomials")
        coeffs = [f.monomial_coefficient(x) for x in ring.gens()]
        coeffs.append(-f.constant_coefficient())
        return _clear_denominators(tuple(map(as_fraction, coeffs)))

    basis = ()
    for f in equations:
        basis = _intersect(basis, row(f))
        if basis is None:
            return None
    pivots = {p for p, _ in basis}
    free = tuple(i for i in range(ring.ngens()) if i not in pivots)
    walls = {}
    for f in open_conditions:
        r = _reduce(basis, row(f))
        if not any(r):
            return None
        if any(r[:-1]):
            walls[_primitive(tuple(r[i] for i in free) + (r[-1],))] = None
    return basis, free, tuple(walls)


def _order_cuts(d, walls):
    """Recognize all pairwise differences plus common coordinate cuts."""
    if not d:
        return []
    cuts = [set() for _ in range(d)]
    pairs = 0
    for wall in walls:
        support = [i for i, a in enumerate(wall[:-1]) if a]
        if len(support) == 1:
            i, = support
            cuts[i].add(QQ(wall[-1]) / wall[i])
        elif (len(support) == 2 and wall[-1] == 0
              and wall[support[0]] == -wall[support[1]]):
            pairs += 1
        else:
            return None
    if pairs == d*(d-1)//2 and all(c == cuts[0] for c in cuts):
        return sorted(cuts[0])
    return None


def _order_count(d, cuts):
    # Insert labeled coordinates one by one among the already ordered cuts.
    return prod(range(len(cuts) + 1, len(cuts) + d + 1))


def linear_cell_count(ring, equations, open_conditions):
    """Count without storing representatives or enumerating sign patterns."""
    data = _linear_slice(ring, equations, open_conditions)
    if data is None:
        return 0
    _, free, walls = data
    cuts = _order_cuts(len(free), walls)
    if cuts is not None:
        return _order_count(len(free), cuts)
    return chamber_count([w[:-1] for w in walls], [[w[-1]] for w in walls])


def _order_cells(d, cuts, limit):
    """Rank total orders by their sequence of insertion positions."""
    if _order_count(d, cuts) > limit:
        raise ValueError("real components exceed max_cells")

    def insert(point, ordered):
        if len(point) == d:
            yield point
            return
        for i in range(len(ordered) + 1):
            if not ordered:
                x = QQ.zero()
            elif i == 0:
                x = ordered[0] - 1
            elif i == len(ordered):
                x = ordered[-1] + 1
            else:
                x = (ordered[i-1] + ordered[i]) / 2
            yield from insert((*point, x), [*ordered[:i], x, *ordered[i:]])

    def locate(point):
        ordered = cuts.copy()
        rank = 0
        for x in point:
            i = bisect_left(ordered, x)
            if i < len(ordered) and x == ordered[i]:
                raise ValueError("point lies on a forbidden wall")
            rank = rank * (len(ordered) + 1) + i
            ordered.insert(i, x)
        return rank

    return tuple(insert((), cuts)), locate


def _dot(row, point):
    return sum(a*x for a, x in zip(row, point) if a)


def _signs(walls, point):
    mask = 0
    for i, wall in enumerate(walls):
        v = _dot(wall, point)
        if not v:
            raise ValueError("point lies on a forbidden wall")
        if v > 0:
            mask |= 1 << i
    return mask


def _chambers(d, walls, limit):
    """Map sign masks to homogeneous integer representatives (v, -w), w > 0.

    Upon insertion of H, the chambers cut in two correspond bijectively to
    the chambers of the restriction to H. Their old sign masks identify
    exactly which representatives to replace with two nearby lifts.
    """
    if len(walls) + 1 > limit:
        raise ValueError("real components exceed max_cells")
    cells = {0: (0,)*d + (-1,)}
    for j, wall in enumerate(walls):
        section = _restriction(walls, j, wall)
        traces = _chambers(d-1, section, limit - len(cells))
        p = _pivot(wall)
        tail = wall[:p] + wall[p+1:]
        previous = walls[:j]
        # At an integer lift on H each earlier evaluation is a nonzero
        # integer. After scaling, adding +/-1 in column p preserves its sign.
        scale = 1 + max((abs(w[p]) for w in previous), default=0)
        updated = {}
        for sample in traces.values():
            pivot = -scale * _dot(tail, sample)
            v = tuple(scale * wall[p] * x for x in sample)
            below = v[:p] + (pivot - 1,) + v[p:]
            mask = _signs(previous, below)
            del cells[mask]
            updated[mask] = below
            updated[mask | (1 << j)] = v[:p] + (pivot + 1,) + v[p:]
        for mask, sample in cells.items():
            if _dot(wall, sample) > 0:
                mask |= 1 << j
            updated[mask] = sample
        cells = updated
    return cells


def _free_cells(d, walls, limit):
    cuts = _order_cuts(d, walls)
    if cuts is not None:
        return _order_cells(d, cuts, limit)
    cells = _chambers(d, walls, limit)
    indices = {mask: i for i, mask in enumerate(cells)}
    points = tuple(tuple(QQ(x) / -v[-1] for x in v[:-1]) for v in cells.values())
    return points, lambda point: indices[_signs(walls, (*point, -1))]


def linear_cells(ring, equations, open_conditions, *, max_cells):
    """Return rational representatives and a locator on exact real points."""
    data = _linear_slice(ring, equations, open_conditions)
    if data is None:
        def empty(point):
            raise ValueError("empty realization space")
        return (), empty
    basis, free, walls = data
    points, find = _free_cells(len(free), walls, max_cells)
    d = ring.ngens()

    def lift(point):
        x = [QQ.zero()] * d
        for i, value in zip(free, point):
            x[i] = value
        for p, row in basis:
            x[p] = (QQ(row[-1]) - _dot(row[:-1], x)) / row[p]
        return tuple(x)

    def locate(point):
        if len(point) != d or any(_dot(row[:-1], point) != row[-1] for _, row in basis):
            raise ValueError("point outside the affine subspace")
        return find(tuple(point[i] for i in free))

    if basis:
        points = tuple(map(lift, points))
    return points, locate
