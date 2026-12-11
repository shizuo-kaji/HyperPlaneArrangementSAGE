"""Exact rational geometry for affine hyperplanes written as a·x = c.

The chamber counter uses crossing multiplicities in the plane and the Möbius
function of the intersection flats in other dimensions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from operator import index
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Normal = tuple[int, ...]
Point = tuple[Fraction, ...]
ZERO, ONE = Fraction(0), Fraction(1)


def as_fraction(value) -> Fraction:
    """Convert a Python or Sage rational, including Fractions wrapping Sage integers."""
    if type(value) is Fraction and isinstance(value.numerator, int):
        return value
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
    for i, offset, (a, b), c in _equations(normals, offsets_by_dir, 2, deduplicate=deduplicate):
        entries.append((i, offset))
        equations.append((a*c.denominator, b*c.denominator, c.numerator))
    return entries, equations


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
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> Dict[int, int]:
    r"""Return ``{k: p_k}`` where ``p_k`` is the number of points at which
    exactly ``k`` lines meet (``k >= 2``)."""
    _, equations = _line_data(normals, offsets_by_dir, deduplicate=True)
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
# Exact rational linear algebra: flats as RREF of an augmented system
# --------------------------------------------------------------------------- #

FlatKey = Tuple[Tuple[Fraction, ...], ...]


def _pivot(row):
    return next(i for i, value in enumerate(row) if value)


def _intersect(key: FlatKey, equation: Tuple[Fraction, ...]) -> Optional[FlatKey]:
    """Add one equation to an already reduced system [N | b]."""
    row = list(equation)
    pivots = []
    for existing in key:
        p = _pivot(existing)
        pivots.append(p)
        factor = row[p]
        if factor:
            row = [x - factor*y for x, y in zip(row, existing)]
    p = next((i for i, value in enumerate(row[:-1]) if value), None)
    if p is None:
        return None if row[-1] else key

    new_row = tuple(value / row[p] for value in row)
    result = [tuple(x - existing[p]*y for x, y in zip(existing, new_row))
              if existing[p] else existing for existing in key]
    position = sum(q < p for q in pivots)
    result.insert(position, new_row)
    return tuple(result)


@dataclass(frozen=True)
class Flat:
    """A nonempty affine flat = solution set of ``N x = b``, in canonical form.

    ``key`` is the tuple of RREF rows (each ``length ell + 1``) and is the exact
    de-duplication key: two systems define the same flat iff their keys match.
    ``rank`` is the codimension; ``witness`` is a particular point;
    ``hull`` is a basis of the flat's direction space (so ``dim = ell - rank``).
    """
    key: Tuple[Tuple[Fraction, ...], ...]
    rank: int
    witness: Point
    hull: Tuple[Point, ...]


def _as_flat(key: FlatKey, ell: int) -> Flat:
    pivots = [_pivot(row) for row in key]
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


def _insert_plane(weights, equation):
    """Update the Möbius weights for a single deletion–restriction step.

    In the subset expansion of the characteristic polynomial each old subset
    contributes its old sign at F. Adjoining the new plane contributes the
    opposite sign at its intersection with F, if nonempty. Grouping by flat
    gives its new Möbius weight, including when many intersections coincide.
    """
    updated = weights.copy()
    for key, weight in weights.items():
        section = _intersect(key, equation)
        if section is not None:
            updated[section] = updated.get(section, 0) - weight
    return updated


def _weighted_flats(normals, offsets_by_dir, ell):
    weights = {(): 1}
    for _, _, direction, c in _equations(normals, offsets_by_dir, ell, deduplicate=True):
        equation = (*map(Fraction, direction), c)
        weights = _insert_plane(weights, equation)
    return weights


def build_flats(normals, offsets_by_dir, ell: Optional[int] = None) -> List[Flat]:
    """Enumerate all nonempty flats, including the ambient space, by plane insertion."""
    normals = [tuple(a) for a in normals]
    if ell is None:
        ell = len(normals[0]) if normals else 0
    ell = _integer(ell, "ambient dimension")
    weights = _weighted_flats(normals, list(offsets_by_dir), ell)
    return [_as_flat(key, ell) for key in weights]


def _flat_contains_flat(F: Flat, G: Flat, ell: int) -> bool:
    """``True`` iff ``sol(G) subset sol(F)`` -- every equation of ``F`` holds on ``G``."""
    for row in F.key:
        normal = row[:ell]
        rhs = row[ell]
        if _dot(normal, G.witness) != rhs:
            return False
        for d in G.hull:
            if _dot(normal, d) != 0:
                return False
    return True


def mobius_chamber_count(flats: Sequence[Flat], ell: int) -> int:
    r"""Number of regions via Zaslavsky: ``r = sum_F |mu(0hat, F)|``.

    ``mu`` is the Moebius function of the intersection poset ordered by reverse
    inclusion of solution sets (bottom ``0hat = R^ell``).  Holds for affine
    arrangements; counts bounded and unbounded regions together.
    """
    # Every arrangement flat is an intersection of its containing planes.
    # Hence reverse inclusion is ordinary subset inclusion of the plane IDs.
    planes = [F for F in flats if F.rank == 1]
    signatures = [sum(1 << i for i, H in enumerate(planes) if _flat_contains_flat(H, F, ell))
                  for F in flats]
    order = sorted(range(len(flats)), key=lambda i: flats[i].rank)
    mu = [0] * len(flats)
    for idx in order:
        F = flats[idx]
        if F.rank == 0:
            mu[idx] = 1
            continue
        for j in order:
            if flats[j].rank >= F.rank:
                break
            if signatures[j] & signatures[idx] == signatures[j]:
                mu[idx] -= mu[j]
    return sum(abs(v) for v in mu)


def chamber_count(normals, offsets_by_dir) -> int:
    """Count the chambers cut by rational affine hyperplanes in any dimension.

    Rescalings of the same equation count once. In the plane each crossing of
    multiplicity m contributes m-1 to 1 + the number of lines. Otherwise
    sum the absolute Möbius weights of the intersection flats.
    """
    normals = [tuple(a) for a in normals]
    groups = list(offsets_by_dir)
    dimension = len(normals[0]) if normals else 0
    if dimension == 2:
        _, equations = _line_data(normals, groups, deduplicate=True)
        return 1 + len(equations) + sum(mask.bit_count() - 1 for mask in _point_masks(equations))
    weights = _weighted_flats(normals, groups, dimension)
    return sum(abs(w) for w in weights.values())
