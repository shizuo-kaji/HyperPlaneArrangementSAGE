"""Exact rational geometry for affine hyperplanes written as a·x = c.

Counting uses deletion–restriction on primitive integer equations, terminating
with a planar sweep. The independent flat-poset implementation is also useful
for recovering the actual intersections and checking small examples.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd, lcm
from numbers import Rational, Real
from operator import index
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Normal = tuple[int, ...]
Point = tuple[Fraction, ...]
ZERO, ONE = Fraction(0), Fraction(1)


def as_fraction(value) -> Fraction:
    """Convert an exact scalar, including Fractions wrapping Sage integers."""
    if type(value) is int:
        return Fraction(value)
    if (type(value) is Fraction and type(value.numerator) is int
            and type(value.denominator) is int):
        return value
    # Python 3.14's Fraction also accepts inexact Sage and NumPy scalars
    # exposing as_integer_ratio(). Converting those implicitly changes
    # incidences such as 0.1 + 0.2 = 0.3.
    if isinstance(value, bool) or (isinstance(value, Real) and not isinstance(value, Rational)):
        raise TypeError("expected an exact rational, use Fraction for nonintegral values")
    num, den = getattr(value, "numerator", None), getattr(value, "denominator", None)
    if num is not None and den is not None:
        return Fraction(index(num() if callable(num) else num),
                        index(den() if callable(den) else den))
    return Fraction(value)


def _integer(value, name: str, minimum: int = 0) -> int:
    try:
        result = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if isinstance(value, bool) or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _normal_and_scale(normal):
    """Return a primitive integer normal and the factor relating it to the input."""
    coords = tuple(as_fraction(c) for c in normal)
    denominator = lcm(*(v.denominator for v in coords))
    ints = tuple(v.numerator * (denominator // v.denominator) for v in coords)
    first = next((v for v in ints if v), 0)
    if not first:
        raise ValueError("zero normal is invalid")
    divisor = gcd(*ints) * (1 if first > 0 else -1)
    return tuple(v // divisor for v in ints), Fraction(divisor, denominator)


def normalize_normal(normal) -> Normal:
    """Primitive integer representative of a rational direction, with positive leading entry."""
    return _normal_and_scale(normal)[0]


def merge_normals(normals, max_counts, *, dimension=None):
    """Merge parallel directions in first-occurrence order, adding their multiplicities."""
    multiplicities = {}
    for normal, count in zip(normals, max_counts, strict=True):
        direction = normalize_normal(normal)
        if dimension is None:
            dimension = len(direction)
        if len(direction) != dimension:
            raise ValueError(f"expected normals of dimension {dimension}")
        count = _integer(count, "multiplicity")
        multiplicities[direction] = multiplicities.get(direction, 0) + count
    return list(multiplicities), list(multiplicities.values())


def _equations(normals, offsets_by_dir, dimension, *, deduplicate):
    """Yield the input label, original offset, primitive normal and rescaled offset."""
    if len(normals) != len(offsets_by_dir):
        raise ValueError("normals and offsets_by_dir must have the same length")
    seen = set()
    for i, (normal, offsets) in enumerate(zip(normals, offsets_by_dir)):
        if len(normal) != dimension:
            raise ValueError(f"expected normals of dimension {dimension}")
        direction, scale = _normal_and_scale(normal)
        for supplied in offsets:
            offset = as_fraction(supplied)
            c = offset / scale
            equation = (direction, c)
            if equation in seen:
                if deduplicate:
                    continue
                raise ValueError("duplicate lines are not allowed in a labelled arrangement")
            seen.add(equation)
            yield i, offset, direction, c


def line_intersection(n1, c1, n2, c2):
    """Intersection point of two planar rational equations, or None for parallel normals."""
    a, b = map(as_fraction, n1)
    d, e = map(as_fraction, n2)
    c, f = as_fraction(c1), as_fraction(c2)
    det = a * e - b * d
    return ((c*e - b*f) / det, (a*f - c*d) / det) if det else None


def _line_data(normals, offsets_by_dir, *, deduplicate=False):
    """Index planar lines and clear denominators for integer incidence calculations."""
    entries, equations = [], []
    for i, offset, direction, c in _equations(normals, offsets_by_dir, 2, deduplicate=deduplicate):
        entries.append((i, offset))
        equations.append(_integer_equation(direction, c))
    return entries, equations


def _integer_equation(direction, c):
    """Clear a rational right-hand side for an already primitive direction."""
    if c.denominator == 1:
        return direction + (c.numerator,)
    return tuple(x*c.denominator for x in direction) + (c.numerator,)


def _primitive(row):
    """Canonical integer multiple of a nonzero integer row, up to sign."""
    g = gcd(*row)
    if next(x for x in row if x) < 0:
        g = -g
    return row if g == 1 else tuple(x // g for x in row)


def _point_masks(equations):
    """Incidence masks keyed by primitive projective coordinates of finite crossings."""
    crossings = {}
    for j, (d, e, f) in enumerate(equations):
        for i in range(j):
            a, b, c = equations[i]
            z = a * e - b * d
            if not z:
                continue
            x, y = c * e - b * f, a * f - c * d
            divisor = gcd(x, y, z)
            if z < 0:
                divisor = -divisor
            key = (x // divisor, y // divisor, z // divisor)
            crossings[key] = crossings.get(key, 0) | (1 << i) | (1 << j)
    return tuple(crossings.values())


def intersection_multiplicities(
    normals: Iterable[Normal],
    offsets_by_dir: Iterable[Iterable[Fraction]],
) -> Dict[int, int]:
    r"""Return ``{k: p_k}`` where ``p_k`` is the number of points at which
    exactly ``k`` lines meet (``k >= 2``)."""
    _, equations = _line_data([tuple(row) for row in normals], list(offsets_by_dir),
                              deduplicate=True)
    point_masks = _point_masks(equations)
    return dict(Counter(mask.bit_count() for mask in point_masks))


def _det(a: Normal, b: Normal) -> int:
    return a[0] * b[1] - a[1] * b[0]


def is_B2_type(normals: Iterable[Tuple[int, int]]) -> bool:
    r"""Whether the directions form a ``B_2`` system (``def:B2-type``).

    Uses the integer criterion of ``lem:det-B2``:

    .. math:: \det(\alpha_3,\alpha_1)\det(\alpha_4,\alpha_2)
              + \det(\alpha_3,\alpha_2)\det(\alpha_4,\alpha_1) = 0

    for some splitting of the four directions into an axis pair
    ``{alpha_1, alpha_2}`` and a diagonal pair ``{alpha_3, alpha_4}``.  The
    expression is invariant under swapping the two pairs and under swaps within
    a pair, so only the three unordered partitions need to be tested.  Returns
    ``False`` unless there are exactly four distinct directions (integer-only;
    no division or infinite-slope special cases).
    """
    distinct = tuple(dict.fromkeys(normalize_normal((nx, ny)) for nx, ny in normals))
    if len(distinct) != 4:
        return False
    a, b, c, d = distinct
    for a1, a2, a3, a4 in ((a, b, c, d), (a, c, b, d), (a, d, b, c)):
        if _det(a3, a1) * _det(a4, a2) + _det(a3, a2) * _det(a4, a1) == 0:
            return True
    return False


def _dot(a: Sequence, b: Sequence) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), ZERO)


# --------------------------------------------------------------------------- #
# Exact linear algebra: reduced rows with positive, possibly nonunit pivots
# --------------------------------------------------------------------------- #

_Basis = tuple[tuple[int, tuple[int, ...]], ...]


def _pivot(row):
    return next(i for i, value in enumerate(row) if value)


def _eliminate(row, pivot, p):
    a, b = pivot[p], row[p]
    g = gcd(a, b)
    a, b = a // g, b // g
    return tuple(a*x - b*y for x, y in zip(row, pivot))


def _reduce(basis, row):
    """Eliminate the pivot columns, retaining an integer multiple of the result."""
    for p, pivot in basis:
        if row[p]:
            row = _eliminate(row, pivot, p)
    return row


def _extend(basis: _Basis, reduced: tuple[int, ...]) -> _Basis:
    """Adjoin a nonzero reduced row. Primitive scaling makes the key canonical."""
    p = _pivot(reduced)
    new = _primitive(reduced)
    result = [(q, _primitive(_eliminate(row, new, p))) if row[p] else (q, row)
              for q, row in basis]
    result.insert(sum(q < p for q, _ in basis), (p, new))
    return tuple(result)


def _direction_factors(normals):
    """Split the evaluation map into independent coordinate blocks.

    Row reduction of the transpose preserves the image of x -> (a_i·x)_i.
    Thus offsets stay in their original scale, even for nonessential inputs.
    Each block gives the input indices and the corresponding shorter normals.
    """
    basis = ()
    for column in zip(*normals):
        reduced = _reduce(basis, column)
        if any(reduced):
            basis = _extend(basis, reduced)

    blocks = []
    for _, row in basis:
        support = {j for j, a in enumerate(row) if a}
        columns = [row]
        separate = []
        for indices, other in blocks:
            if support.isdisjoint(indices):
                separate.append((indices, other))
            else:
                support.update(indices)
                columns.extend(other)
        blocks = separate + [(support, columns)]
    for support, columns in blocks:
        indices = tuple(sorted(support))
        yield indices, tuple(tuple(row[i] for row in columns) for i in indices)


def _circuit_relation(normals):
    """Primitive dependency of a minimally dependent set of directions."""
    d, n = len(normals[0]), len(normals)
    basis = ()
    for i, a in enumerate(normals):
        row = a + tuple(int(i == j) for j in range(n))
        reduced = _reduce(basis, row)
        if not any(reduced[:d]):
            return _primitive(reduced[d:])
        basis += ((_pivot(reduced), _primitive(reduced)),)
    raise ValueError("expected a dependent set")


def _intersect(key: _Basis, equation: tuple[int, ...]) -> Optional[_Basis]:
    """Insert an integer equation in the reduced augmented system [N | b]."""
    row = _reduce(key, equation)
    if not any(row[:-1]):
        return None if row[-1] else key
    return _extend(key, row)


def _constant_offset(key, normal):
    """Return the constant value of normal·x on this flat, or None if it varies."""
    # In a reduced system the pivot columns determine the unique possible
    # linear combination of rows for this normal. Clear its denominators once.
    if not key:
        return None
    scale = lcm(*(row[p] for p, row in key if normal[p]))
    terms = [(normal[p] * (scale // row[p]), row) for p, row in key if normal[p]]
    if len(key) < len(normal):
        pivots = {p for p, _ in key}
        for j, x in enumerate(normal):
            if j not in pivots and sum(a*row[j] for a, row in terms) != scale*x:
                return None
    return Fraction(sum(a*row[-1] for a, row in terms), scale)


@dataclass(frozen=True)
class Flat:
    r"""
    A nonempty affine flat in rational coordinates.

    INPUT:

    - ``key`` -- tuple of nonzero rows of the reduced row echelon form
      of `[N\mid b]` for a defining system `Nx=b`

    - ``rank`` -- codimension of the flat

    - ``witness`` -- one point on the flat

    - ``hull`` -- a basis of its direction space

    The flat consists of the translates of ``witness`` by linear
    combinations of the vectors in ``hull``. The key determines the
    flat within its ambient space. Coordinates are Python
    ``fractions.Fraction`` values.

    EXAMPLES:

    The intersection of `x+y=3` with `z=2` is a line::

        sage: import hyperplane_arrangements.chambers as ch
        sage: a = [(1, 1, 0), (0, 0, 1)]
        sage: flats = ch.build_flats(a, [(3,), (2,)])
        sage: line, = [F for F in flats if F.rank == 2]
        sage: tuple(map(QQ, line.witness))
        (3, 0, 2)
        sage: [tuple(map(QQ, v)) for v in line.hull]
        [(-1, 1, 0)]
    """
    key: Tuple[Tuple[Fraction, ...], ...]
    rank: int
    witness: Point
    hull: Tuple[Point, ...]


def _as_flat(basis: _Basis, ell: int) -> Flat:
    pivots = [p for p, _ in basis]
    key = tuple(tuple(Fraction(x, row[p]) for x in row) for p, row in basis)
    witness = [ZERO] * ell
    for p, row in zip(pivots, key):
        witness[p] = row[-1]
    hull = []
    for f in range(ell):
        if f not in pivots:
            direction = [ZERO] * ell
            direction[f] = ONE
            for p, row in zip(pivots, key):
                direction[p] = -row[f]
            hull.append(tuple(direction))
    return Flat(key=key, rank=len(key), witness=tuple(witness), hull=tuple(hull))


def _section_weights(weights, equation):
    """Möbius weights on a new plane, computed from positive-dimensional flats.

    In the subset expansion, intersecting an old flat F with the new plane H
    contributes -mu(F). For F contained in H this cancels its old coefficient.
    Thus overwrite (rather than increment) weights on H using only proper
    cuts. Every old F in H is hit: remove from a basis of F one equation with
    nonzero coefficient in the expression for H and intersect with H instead.
    """
    hits = {}
    dimension = len(equation) - 1
    for key, weight in weights.items():
        if len(key) == dimension:
            continue
        section = _intersect(key, equation)
        if section is not None and section is not key:
            hits[section] = hits.get(section, 0) - weight
    return hits


def _insert_plane(weights, equation):
    """Extend the parent's weights without changing the other DFS branches."""
    return weights | _section_weights(weights, equation)


def _weighted_flats(normals, offsets_by_dir, ell):
    weights = {(): 1}
    positive = {(): 1}
    for _, _, direction, c in _equations(normals, offsets_by_dir, ell, deduplicate=True):
        hits = _section_weights(positive, _integer_equation(direction, c))
        weights.update(hits)
        positive.update((k, w) for k, w in hits.items() if len(k) < ell)
    return weights


def build_flats(normals, offsets_by_dir, ell: Optional[int] = None) -> List[Flat]:
    r"""
    List all nonempty intersections, including the ambient space.

    INPUT:

    - ``normals``, ``offsets_by_dir`` -- rational normals and offsets as
      in :func:`chamber_count`

    - ``ell`` -- optional ambient dimension, inferred from the normals
      when possible and otherwise zero

    OUTPUT:

    A list of :class:`Flat` objects. A flat of rank `r` has codimension
    `r`. Use :func:`mobius_chamber_count` on the complete list to recover
    the number of chambers.

    ALGORITHM:

    Insert one hyperplane at a time. Intersect it with the existing
    positive-dimensional flats and identify equal intersections using
    the reduced row echelon forms of their augmented equation matrices.

    EXAMPLES:

    Three concurrent lines have just one rank-two flat::

        sage: import hyperplane_arrangements.chambers as ch
        sage: normals = [(1, 0), (0, 1), (1, 1)]
        sage: flats = ch.build_flats(normals, [(1,), (2,), (3,)])
        sage: sorted(F.rank for F in flats)
        [0, 1, 1, 1, 2]
        sage: point, = [F for F in flats if F.rank == 2]
        sage: tuple(map(QQ, point.witness))
        (1, 2)
        sage: ch.mobius_chamber_count(flats)
        6
    """
    normals = [tuple(a) for a in normals]
    if ell is None:
        ell = len(normals[0]) if normals else 0
    ell = _integer(ell, "ambient dimension")
    weights = _weighted_flats(normals, list(offsets_by_dir), ell)
    return [_as_flat(key, ell) for key in weights]


def _clear_denominators(row):
    scale = lcm(*(x.denominator for x in row))
    return tuple(x.numerator * (scale // x.denominator) for x in row)


def _carrier_mask(planes, flat):
    """Plane incidence via a point and directions, independently of elimination."""
    point = _clear_denominators(flat.witness + (-ONE,))
    hull = [_clear_denominators(v) for v in flat.hull]
    mask = 0
    for i, row in enumerate(planes):
        if sum(a*x for a, x in zip(row, point)):
            continue
        if all(not sum(a*x for a, x in zip(row[:-1], v)) for v in hull):
            mask |= 1 << i
    return mask


def mobius_chamber_count(flats: Sequence[Flat], ell: Optional[int] = None) -> int:
    r"""
    Count chambers by summing absolute Möbius values over the flats.

    INPUT:

    - ``flats`` -- complete list from :func:`build_flats` in any order,
      including the ambient space exactly once

    - ``ell`` -- optional ambient dimension, inferred from a witness
      point if omitted

    OUTPUT:

    The number of regions, bounded and unbounded. The routine checks
    dimensions and duplicate keys. The caller must supply every flat.

    ALGORITHM:

    Order the flats by reverse inclusion, with minimum `\hat 0=\RR^\ell`.
    Determine incidences by testing which hyperplanes contain each flat's
    witness and direction space. Compute weights one rank at a time and
    apply Zaslavsky's formula `\sum_F|\mu(\hat 0,F)|`.

    EXAMPLES::

        sage: import hyperplane_arrangements.chambers as ch
        sage: normals = [(1, 0), (0, 1), (1, -2)]
        sage: offsets = [(2,), (0, 1), (0, 2)]
        sage: flats = ch.build_flats(normals, offsets)
        sage: ch.mobius_chamber_count(flats[::-1])
        12
        sage: count = ch.chamber_count(normals, offsets)
        sage: count == ch.mobius_chamber_count(flats)
        True

    TESTS::

        sage: import hyperplane_arrangements.chambers as ch
        sage: ch.mobius_chamber_count([])
        Traceback (most recent call last):
        ...
        ValueError: the list of flats must include the ambient space
    """
    flats = tuple(flats)
    if not flats or not any(f.rank == 0 for f in flats):
        raise ValueError("the list of flats must include the ambient space")
    ell = len(flats[0].witness) if ell is None else _integer(ell, "ambient dimension")
    if any(len(f.witness) != ell or f.rank != len(f.key) or len(f.hull) != ell - f.rank
           or any(len(row) != ell + 1 for row in f.key)
           or any(len(v) != ell for v in f.hull) for f in flats):
        raise ValueError("flat dimensions do not match the ambient dimension")
    if len({f.key for f in flats}) != len(flats):
        raise ValueError("duplicate flats")

    planes = [_clear_denominators(f.key[0]) for f in flats if f.rank == 1]
    layers = [set() for _ in range(max(f.rank for f in flats) + 1)]
    for flat in flats:
        if flat.rank >= 2:
            mask = _carrier_mask(planes, flat)
            if mask.bit_count() < flat.rank or mask in layers[flat.rank]:
                raise ValueError("inconsistent flat incidences")
            layers[flat.rank].add(mask)

    # In [ambient,F], fix one atom H. By the coatom form of Weisner's
    # identity, |mu(F)| is the sum of |mu(G)| over the previous rank below
    # F that omit H. A Boolean interval has just one such G and weight 1.
    previous = {1 << i: 1 for i in range(len(planes))}
    total = 1 + len(planes)
    for rank, layer in enumerate(layers[2:], 2):
        current = {}
        for mask in layer:
            if mask.bit_count() == rank:
                current[mask] = 1
            else:
                allowed = mask & (mask - 1)
                current[mask] = sum(w for s, w in previous.items() if s & allowed == s)
        total += sum(current.values())
        previous = current
    return total


@dataclass(frozen=True)
class ChamberProfile:
    r"""
    Characteristic polynomial and chamber counts in the ambient space.

    INPUT:

    - ``coefficients`` -- signed coefficients of `\chi(t)` in descending
      order, starting with the coefficient of `t^\ell` and ending with
      the constant term

    The attribute ``dimension`` is the ambient dimension `\ell`, and
    ``rank`` is the rank `r` of the normals. The number of ``regions`` is
    `(-1)^\ell\chi(-1)`. The number ``relatively_bounded_regions`` is
    `(-1)^r\chi(1)`, counting regions bounded after quotienting by all
    directions parallel to every hyperplane. The attribute
    ``bounded_regions`` counts regions bounded before taking the quotient.

    EXAMPLES:

    Three parallel lines bound two strips. Each becomes a bounded interval
    in the one-dimensional quotient::

        sage: import hyperplane_arrangements.chambers as ch
        sage: p = ch.chamber_profile([(1, 0)], [(0, 1, 2)])
        sage: p.dimension, p.rank, p.coefficients
        (2, 1, (1, -3, 0))
        sage: p.regions, p.bounded_regions, p.relatively_bounded_regions
        (4, 0, 2)
    """
    coefficients: tuple[int, ...]

    @property
    def dimension(self) -> int:
        return len(self.coefficients) - 1

    @property
    def rank(self) -> int:
        return max(i for i, c in enumerate(self.coefficients) if c)

    @property
    def regions(self) -> int:
        return sum(map(abs, self.coefficients))

    @property
    def relatively_bounded_regions(self) -> int:
        return (-1)**self.rank * sum(self.coefficients)

    @property
    def bounded_regions(self) -> int:
        return self.relatively_bounded_regions if self.rank == self.dimension else 0


def _crossing_weight(equations):
    """Sum m-1 over all crossings, storing only points on the current line."""
    weight = 0
    first = 0
    for j, (d, e, f) in enumerate(equations):
        # A whole run of parallel lines has no internal crossings. The
        # determinant also handles different cleared denominators in a run.
        if j and d*equations[j-1][1] != e*equations[j-1][0]:
            first = j
        # The x coordinate separates points on a nonvertical line. On a
        # vertical line use y instead. Reduce fractions only up to sign.
        points = set()
        for i in range(first):
            a, b, c = equations[i]
            z = a*e - b*d
            if z:
                value = c*e - b*f if e else a*f - c*d
                g = gcd(value, z) if z > 0 else -gcd(value, z)
                points.add((value // g, z // g))
        weight += len(points)
    return weight


def _restriction(equations, end, wall):
    """Restrict the prefix before the current parallel family to one wall."""
    p = _pivot(wall)
    a = wall[p]
    tail = wall[:p] + wall[p+1:]
    section = {}
    for i in range(end):
        row = equations[i]
        b = row[p]
        other = row[:p] + row[p+1:]
        if b:
            other = tuple(a*x - b*y for x, y in zip(other, tail))
            if not any(other[:-1]):       # parallel, distinct planes
                continue
            other = _primitive(other)
        section[other] = None            # several planes may leave the same trace
    return tuple(section)


def _multiply(left, right):
    """Multiply polynomials given by their descending coefficients."""
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i+j] += a*b
    return tuple(result)


def _circuit_polynomial(rows, groups):
    """Count consistent full tuples by matching two tables of weighted sums."""
    relation = _circuit_relation(rows)
    scale = lcm(*(c.denominator for group in groups for c in group))
    sums = [Counter({0: 1}), Counter({0: 1})]
    coefficients = (1,)
    ordered = sorted(zip(relation, groups), key=lambda item: -len(item[1]))
    for i, (a, group) in enumerate(ordered):
        coefficients = _multiply(coefficients, (1, -len(group)))
        values = [a*c.numerator*(scale // c.denominator) for c in group]
        side = int(len(sums[0]) > len(sums[1]))
        if i == len(ordered) - 1:
            # Stream the final convolution directly into the other table.
            # In the three-direction case this keeps storage linear even
            # when all pair sums are distinct.
            lookup = sums[1-side].get
            hits = sum(frequency * lookup(-s-v, 0)
                       for s, frequency in sums[side].items() for v in values)
            break
        updated = Counter()
        for s, frequency in sums[side].items():
            for v in values:
                updated[s+v] += frequency
        sums[side] = updated
    # Every proper subfamily is independent. Drop the formal full-family
    # term, then include each consistent full tuple at rank len(rows)-1.
    return coefficients[:-2] + (coefficients[-2] + (-1)**len(rows) * hits,)


def _characteristic(equations, dimension):
    """Descending coefficients via chi(A + H) = chi(A) - chi(A restricted to H)."""
    # Keep the cache local to the computation. Parallel families often give
    # identical sections. Do not retain the whole tree of once-used sections.
    @lru_cache(maxsize=256)
    def visit(rows, d):
        if not rows:
            return (1,) + (0,) * d
        if d == 2:
            return (1, -len(rows), _crossing_weight(rows))
        if d <= 1:
            return (1, -len(rows)) if d else (1,)
        # Avoid exponential recursion on products such as a rotated grid.
        # In low dimension the short direct sweep is cheaper than factoring.
        if d >= 5:
            blocks = list(_direction_factors(tuple(row[:-1] for row in rows)))
            if len(blocks) > 1 or len(blocks[0][1][0]) < d:
                result = (1,)
                for indices, normals in blocks:
                    factor = tuple(_primitive(a + (rows[i][-1],))
                                   for i, a in zip(indices, normals))
                    result = _multiply(result, visit(factor, len(normals[0])))
                return result + (0,) * (d + 1 - len(result))
        coefficients = [1, -len(rows)] + [0] * (d - 1)
        first = 0
        for j in range(1, len(rows)):
            wall = rows[j]
            prev = rows[j-1]
            if prev[:-1] != wall[:-1]:
                p = _pivot(wall)
                if not prev[p] or any(prev[p]*wall[i] != wall[p]*prev[i] for i in range(d)):
                    first = j
            if not first:
                continue
            section = _restriction(rows, first, wall)
            if section:
                for k, value in enumerate(visit(section, d-1)[1:], 2):
                    coefficients[k] -= value
        return tuple(coefficients)

    try:
        return visit(equations, dimension)
    finally:
        visit.cache_clear()


def chamber_profile(normals, offsets_by_dir, *, ell=None) -> ChamberProfile:
    r"""
    Compute the characteristic polynomial and real chamber counts.

    INPUT:

    - ``normals``, ``offsets_by_dir`` -- rational normals and offsets as
      in :func:`chamber_count`. Each equation `a\cdot x=c` uses the
      supplied scale.

    - ``ell`` -- optional ambient dimension. It defaults to the length of
      the first normal, or zero for an empty input.

    OUTPUT:

    A :class:`ChamberProfile` with descending signed coefficients,
    including trailing zeros for nonessential arrangements.

    ALGORITHM:

    Merge coincident hyperplanes. For independent products of parallel
    classes and circuits, multiply the characteristic polynomials of the
    factors. In a circuit, match weighted sums of offsets to count the
    concurrent choices of one plane per direction. The general algorithm
    uses deletion and restriction, counting distinct crossings along
    successive lines in the plane.

    EXAMPLES::

        sage: import hyperplane_arrangements.chambers as ch
        sage: normals = [(1, 0), (0, 1), (1, -2)]
        sage: offsets = [(2,), (0, 1), (0, 2)]
        sage: p = ch.chamber_profile(normals, offsets)
        sage: p.coefficients, p.regions, p.bounded_regions
        ((1, -5, 6), 12, 2)
        sage: ch.chamber_profile([], [], ell=3).coefficients
        (1, 0, 0, 0)
    """
    normals = [tuple(row) for row in normals]
    if ell is None:
        ell = len(normals[0]) if normals else 0
    ell = _integer(ell, "ambient dimension")
    families = {}
    for _, _, row, c in _equations(normals, list(offsets_by_dir), ell, deduplicate=True):
        families.setdefault(row, []).append(c)
    if 2 * len(families) <= 3 * ell:
        # A circuit of distinct directions has rank r >= 2 and therefore
        # at most 3r/2 directions. This covers products of circuits and grids.
        groups = list(families.values())
        result = (1,)
        for ids, rows in _direction_factors(tuple(families)):
            if len(ids) == 1:
                part = (1, -len(groups[ids[0]]))
            elif len(ids) == len(rows[0]) + 1:
                part = _circuit_polynomial(rows, [groups[i] for i in ids])
            else:
                break
            result = _multiply(result, part)
        else:
            return ChamberProfile(result + (0,) * (ell + 1 - len(result)))
    equations = tuple(_integer_equation(row, c) for row, group in families.items() for c in group)
    return ChamberProfile(_characteristic(equations, ell))


def chamber_count(normals, offsets_by_dir) -> int:
    r"""
    Count the regions of a rational affine hyperplane arrangement.

    INPUT:

    - ``normals`` -- iterable of nonzero rational vectors of the same
      length `\ell`

    - ``offsets_by_dir`` -- one iterable of rational offsets per normal.
      The offset `c` for a supplied normal `a` denotes `a\cdot x=c`.
      Negative and nonprimitive normals retain their input scale.

    OUTPUT:

    The number of connected components of the complement in `\RR^\ell`,
    including unbounded regions. Coincident equations count once.
    Use :func:`chamber_profile` for bounded counts and the characteristic
    polynomial.

    EXAMPLES:

    Two vertical lines, two horizontal lines and one diagonal can give
    different counts as the diagonal moves::

        sage: import hyperplane_arrangements.chambers as ch
        sage: a = [(1, 0), (0, 1), (1, -1)]
        sage: [ch.chamber_count(a, [(0, 1), (0, 1), (c,)]) for c in (0, 1, 2)]
        [12, 13, 14]

    Both equations below describe `x=1/2`. Use ``fractions.Fraction`` for
    nonintegral coordinates in a standard Python session::

        sage: ch.chamber_count([(2, 0), (-1, 0)], [(1,), (-1/2,)])
        2

    TESTS::

        sage: import hyperplane_arrangements.chambers as ch
        sage: ch.chamber_count([(1, 0)], [(float(1),)])
        Traceback (most recent call last):
        ...
        TypeError: expected an exact rational, use Fraction ...
    """
    return chamber_profile(normals, offsets_by_dir).regions
