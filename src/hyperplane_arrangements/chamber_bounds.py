"""Closed forms and certified lower bounds for planar arrangements."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb
from operator import index
from typing import Dict, Iterable, Optional, Tuple

from .chambers import Normal, _integer, is_B2_type, normalize_normal


def minchamber_n2(m: Tuple[int, int]) -> int:
    r"""Closed form of ``minchamber(P, m)`` for ``|P| = 2`` (``prop:n=2``):
    ``(a_1 + 1)(a_2 + 1)``."""
    a1, a2 = m
    return (a1 + 1) * (a2 + 1)


def minchamber_n3(m: Iterable[int]) -> int:
    r"""Closed form of ``minchamber(P, m)`` for ``|P| = 3`` (``prop:n=3`` /
    ``eq:1``) with ``a_1 = max``:

    .. math:: (a_1+1)(a_2+a_3+1)
              + \big\lfloor \max(-a_1+a_2+a_3,\,1)^2 / 4 \big\rfloor.
    """
    a1, a2, a3 = sorted(m, reverse=True)
    return (a1 + 1) * (a2 + a3 + 1) + (max(-a1 + a2 + a3, 1) ** 2) // 4


def yoshinaga_bound(d1: int, d2: int) -> int:
    r"""Yoshinaga lower bound ``(1 + d_1)(1 + d_2)`` (``cor:yoshinaga``)."""
    return (1 + d1) * (1 + d2)


def saturation_chamber(a: int, N: int) -> int:
    r"""Chamber count of an ``alpha``-saturated arrangement (``prop:saturated-min``):
    ``(a + 1)(N - a + 1)`` with ``a = m(alpha)``."""
    return (a + 1) * (N - a + 1)


def saturation_lower_bound(N: int, n: int) -> Fraction:
    r"""Lower bound on the saturating multiplicity (``corollary:houwa_lowerbound``):
    ``(N - n + 2) / 2`` (generally a half-integer)."""
    return Fraction(N - n + 2, 2)


# --------- Certified chamber lower bounds ---------


def _bound_multiplicities(m: Iterable[int]) -> Tuple[int, ...]:
    return tuple(_integer(a, "multiplicity", 1) for a in m)


def triple_capacity(a: int, b: int, c: int) -> int:
    r"""Sharp three-direction capacity ``Phi(a,b,c)`` (arguments unordered).

    This bounds the number of concurrent triples in three parallel classes of
    real affine lines; larger intersection points also contribute one triple.
    See ``lem:three-direction-capacity`` in the minimal-region manuscript.
    """
    a, b, c = sorted(_bound_multiplicities((a, b, c)), reverse=True)
    return b * c - max(b + c - a, 1) ** 2 // 4


def ordinary_point_lower_bound(m: Iterable[int]) -> int:
    r"""Universal affine ordinary-point floor ``q(m)`` for real lines.

    Combines affine Melchior with Csima--Sawyer, using Kelly--Moser when
    ``N + 1 == 7``. The ordinary points at infinity (one for each singleton
    direction) are subtracted. Empty/parallel arrangements have no crossings.
    """
    m = _bound_multiplicities(m)
    n, total = len(m), sum(m)
    if n < 2:
        return 0
    h = total + 1
    projective_floor = (3 * h + 6) // 7 if h == 7 else (6 * h + 12) // 13
    return max(0, 3 + total - 2 * n, projective_floor - m.count(1))


def subarrangement_chamber_bound(m: Iterable[int]) -> int:
    """Lower bound from every subarrangement with at most three directions.

    For each nonempty ``I``, use its exact minimum plus
    ``(max(m[i] for i in I) + 1) * sum(m[j] for j not in I)``.
    The empty direction list represents the empty arrangement and returns 1.
    """
    m = _bound_multiplicities(m)
    total, best = sum(m), 1
    for size in range(1, min(3, len(m)) + 1):
        for values in combinations(m, size):
            small = (values[0] + 1 if size == 1 else
                     minchamber_n2(values) if size == 2 else minchamber_n3(values))
            best = max(best, small + (max(values) + 1) * (total - sum(values)))
    return best


def _bound_ceiling(n: int, max_multiplicity: Optional[int]) -> int:
    if max_multiplicity is None:
        return n
    ceiling = _integer(max_multiplicity, "max_multiplicity", 2)
    if ceiling > n:
        raise ValueError("max_multiplicity must be <= the number of directions")
    return ceiling


def ceiling_chamber_bound(m: Iterable[int], max_multiplicity: Optional[int] = None) -> int:
    r"""Return ``1+N+ceil((2*T+(kappa-2)*q(m))/kappa)``.

    A supplied ceiling smaller than the number of directions restricts the
    class of arrangements: this is NOT an unrestricted minimum bound.
    The rounding includes the congruence ``p_2 == T (mod 3)`` when kappa=3.
    """
    m = _bound_multiplicities(m)
    kappa = _bound_ceiling(len(m), max_multiplicity)
    total = sum(m)
    if len(m) < 2:
        return total + 1
    pairs = sum(a * b for a, b in combinations(m, 2))
    numerator = 2 * pairs + (kappa - 2) * ordinary_point_lower_bound(m)
    return 1 + total + (numerator + kappa - 1) // kappa


def _bound_normals(normals, n: int) -> Tuple[Normal, ...]:
    result = []
    for normal in normals:
        normal = tuple(normal)
        if len(normal) != 2 or any(isinstance(x, bool) for x in normal):
            raise ValueError("normals must be integer pairs")
        try:
            result.append(normalize_normal(tuple(index(x) for x in normal)))
        except TypeError as exc:
            raise ValueError("normals must be integer pairs") from exc
    if len(result) != n or len(set(result)) != n:
        raise ValueError("provide one distinct direction per multiplicity (no parallel duplicates)")
    return tuple(result)


def minchamber_four_double(normals: Iterable[Normal]) -> int:
    """Exact minimum for four distinct real directions, two lines each.

    Returns 25 for B2-type directions and 26 otherwise
    (``thm:four-double-minimum``). Integer normals are required, as elsewhere
    in this module; scaling, signs and the input order do not matter.
    """
    return 25 if is_B2_type(_bound_normals(normals, 4)) else 26


@dataclass(frozen=True)
class ChamberLowerBound:
    """Certified bound for the specified real affine arrangement class.

    ``support_counts`` is an optimizer of a *necessary-condition relaxation*,
    not a geometric realization. ``optimal`` certifies that relaxation only.
    On an integer search limit, ``omega_upper_bound`` still bounds ALL integer
    feasible solutions; the incumbent ``omega_feasible`` must not be used in
    its place. The numerical values use only int/Fraction arithmetic.

    ``component_bounds`` separates capacity, ordinary-point, subarrangement,
    and (when known) Yoshinaga/geometric bounds. ``exact_minimum`` is set only
    for an unrestricted class with a known attaining construction.
    """
    multiplicities: Tuple[int, ...]
    max_multiplicity: int
    allowed_supports: Optional[Tuple[Tuple[int, ...], ...]]
    method: str
    lower_bound: int
    component_bounds: Dict[str, int]
    omega_upper_bound: Fraction
    omega_feasible: Fraction
    support_counts: Dict[Tuple[int, ...], Fraction]
    status: str
    nodes: int
    exact_minimum: Optional[int]

    @property
    def is_unconditional(self) -> bool:
        return self.max_multiplicity == len(self.multiplicities) and self.allowed_supports is None

    @property
    def gap_lower_bound(self) -> Optional[int]:
        """Guaranteed *unrestricted* gap, or None if unknown/conditional."""
        y = self.component_bounds.get("yoshinaga")
        if not self.is_unconditional or y is None:
            return None
        return max(0, self.lower_bound - y)


def _packing_lp(rows, rhs, weights, lower, upper):
    """Exact max c*x with A*x<=b, lower<=x<=upper, A,c>=0.

    Shift x=lower+y. Nonnegative A makes a negative residual RHS an exact
    infeasibility certificate; otherwise y=0 and the slack basis are feasible.
    Primal simplex uses Bland's entering/leaving rule to avoid cycling.
    Returns (objective, x), or None for an infeasible branch.
    """
    count = len(weights)
    if any(hi is not None and hi < lo for lo, hi in zip(lower, upper)):
        return None
    residual = [b - sum(a * lo for a, lo in zip(row, lower))
                for row, b in zip(rows, rhs)]
    if any(b < 0 for b in residual):
        return None
    active = [(row, b) for row, b in zip(rows, residual) if any(row)]
    for j, hi in enumerate(upper):
        if hi is not None:
            active.append(([int(k == j) for k in range(count)], hi - lower[j]))
    size = len(active)
    tableau = [list(map(Fraction, row)) +
               [Fraction(i == j) for j in range(size)] + [Fraction(b)]
               for i, (row, b) in enumerate(active)]
    tableau.append([Fraction(-c) for c in weights] + [Fraction(0)] * (size + 1))
    basis = list(range(count, count + size))
    while True:
        column = next((j for j, cost in enumerate(tableau[-1][:-1]) if cost < 0), None)
        if column is None:
            break
        candidates = [i for i in range(size) if tableau[i][column] > 0]
        if not candidates:
            raise RuntimeError("unbounded capacity LP: missing pair constraints")
        pivot = min(candidates, key=lambda i: (tableau[i][-1] / tableau[i][column], basis[i]))
        divisor = tableau[pivot][column]
        tableau[pivot] = [value / divisor for value in tableau[pivot]]
        for i in range(size + 1):
            factor = tableau[i][column]
            if i != pivot and factor:
                tableau[i] = [a - factor * b for a, b in zip(tableau[i], tableau[pivot])]
        basis[pivot] = column
    solution = list(map(Fraction, lower))
    for i, j in enumerate(basis):
        if j < count:
            solution[j] += tableau[i][-1]
    value = tableau[-1][-1] + sum(c * lo for c, lo in zip(weights, lower))
    return value, tuple(solution)


def _packing_integer_bound(rows, rhs, weights, max_nodes):
    """Exact branch-and-bound; pending node bounds survive early termination."""
    count = len(weights)
    lower, upper = (0,) * count, (None,) * count
    # Each variable is bounded by a pair row; this is a safe root bound.
    root_bound = sum(c * min(b // row[j] for row, b in zip(rows, rhs) if row[j])
                     for j, c in enumerate(weights))
    pending = [(lower, upper, root_bound)]
    best, best_x, nodes = 0, tuple(map(Fraction, lower)), 0
    while pending and nodes < max_nodes:
        lo, hi, inherited = pending.pop()
        if inherited <= best:
            continue
        nodes += 1
        solved = _packing_lp(rows, rhs, weights, lo, hi)
        if solved is None:
            continue
        objective, x = solved
        bound = objective.numerator // objective.denominator
        # Downward rounding preserves all nonnegative packing inequalities.
        candidate = tuple(Fraction(v.numerator // v.denominator) for v in x)
        score = sum(c * v for c, v in zip(weights, candidate))
        if score > best:
            best, best_x = int(score), candidate
        if bound <= best:
            continue
        j = next(j for j, v in enumerate(x) if v.denominator != 1)
        floor = x[j].numerator // x[j].denominator
        left_hi = list(hi)
        left_hi[j] = floor
        right_lo = list(lo)
        right_lo[j] = floor + 1
        pending.append((lo, tuple(left_hi), bound))
        pending.append((tuple(right_lo), hi, bound))
    bound = max([best] + [node[2] for node in pending])
    return Fraction(bound), Fraction(best), best_x, nodes, ("optimal" if bound == best else "node_limit")


def chamber_lower_bound(
    multiplicities: Iterable[int], *, normals: Optional[Iterable[Normal]] = None,
    exponents: Optional[Tuple[int, int]] = None,
    max_multiplicity: Optional[int] = None,
    allowed_supports: Optional[Iterable[Iterable[int]]] = None,
    method: str = "integer", max_nodes: int = 1000, max_variables: int = 512,
) -> ChamberLowerBound:
    r"""Certified lower bound for planar real arrangements of fixed directions.

    The direction-capacity LP/IP from ``eq:capacity-chamber-bound`` maximizes
    ``omega = sum(binomial(|S|-1,2)*x_S)``. Pair equations eliminate all x_ij,
    leaving a nonnegative packing model in supports of size >=3, with triple
    capacities, affine Melchior and ordinary-point inequalities. We also add
    ``sum_{|S|>=r} x_S <= 2`` when ``N < 3*r-3`` (three-rich-points lemma).
    All optimization and bounds are exact; no external optimizer is needed.

    Parameters
    ----------
    multiplicities : iterable of positive integers
        One entry per distinct direction, in input order. Empty is allowed.
    normals : optional iterable of integer pairs
        Distinct normal directions in the same order; never merged/reordered.
        Enables the exact four-direction, all-two classification (25/26).
    exponents : optional pair of nonnegative integers
        *Known* exponents of this direction multiarrangement, supplied by the
        caller; their sum is checked, but they are not computed here. For
        all-two multiplicities they are automatically (n,n).
    max_multiplicity : optional int
        Upper bound on affine intersection multiplicity, between 2 and n.
        Values below n give only a bound on that restricted class.
    allowed_supports : optional iterable of index sets
        Exact direction supports allowed for points of multiplicity >=3.
        Indices are zero-based. Unlisted high supports are forbidden; ordinary
        double points are always allowed. None allows all supports up to the
        ceiling; [] permits only double points. This is a class assumption,
        NOT inferred from directions. Never turn it into an unconditional gap.
    method : 'integer' or 'linear'
        Exact branch-and-bound or rational LP relaxation, respectively.
    max_nodes : positive int
        Limit on LP solves in integer mode. A stopped search still returns a
        certified upper bound on omega and sets status='node_limit'.
    max_variables : positive int
        Guard on exponential support enumeration; raises rather than silently
        dropping supports. Default allows all subsets through nine directions.

    Returns
    -------
    ChamberLowerBound
        The maximum of the capacity, ceiling, subarrangement and available
        Yoshinaga/geometric bounds. An optimal relaxation need not be realizable.
    """
    m = _bound_multiplicities(multiplicities)
    n, total = len(m), sum(m)
    kappa = _bound_ceiling(n, max_multiplicity)
    max_nodes = _integer(max_nodes, "max_nodes", 1)
    max_variables = _integer(max_variables, "max_variables", 1)
    if method not in ("linear", "integer"):
        raise ValueError("method must be 'linear' or 'integer'")
    directions = None if normals is None else _bound_normals(normals, n)
    supplied_exponents = None
    if exponents is not None:
        supplied_exponents = tuple(_integer(d, "exponent") for d in exponents)
        if len(supplied_exponents) != 2 or sum(supplied_exponents) != total:
            raise ValueError("exponents must have length 2 and sum to the number of lines")
    known_exponents = (n, n) if n >= 2 and all(a == 2 for a in m) else None
    if known_exponents is not None and supplied_exponents is not None:
        if sorted(supplied_exponents) != list(known_exponents):
            raise ValueError("all-two multiplicities have exponents (n,n)")
    # A single direction has exponents (0,N), including multiplicity two.
    if n < 2:
        known_exponents = (0, total)
        if supplied_exponents is not None and sorted(supplied_exponents) != [0, total]:
            raise ValueError("at most one direction has exponents (0,N)")
    used_exponents = known_exponents or supplied_exponents

    if allowed_supports is None:
        if sum(comb(n, k) for k in range(3, kappa + 1)) > max_variables:
            raise ValueError("too many support variables; increase max_variables explicitly")
        supports = tuple(s for k in range(3, kappa + 1) for s in combinations(range(n), k))
        allowed = None
    else:
        selected = set()
        for s in allowed_supports:
            s = tuple(_integer(i, "support index") for i in s)
            if not 3 <= len(s) <= kappa or len(set(s)) != len(s) or any(i >= n for i in s):
                raise ValueError("supports must have 3..max_multiplicity distinct indices in range(n)")
            selected.add(tuple(sorted(s)))
            if len(selected) > max_variables:
                raise ValueError("too many support variables; increase max_variables explicitly")
        supports = tuple(sorted(selected, key=lambda s: (len(s), s)))
        allowed = supports

    pairs = sum(a * b for a, b in combinations(m, 2))
    support_sets = list(map(frozenset, supports))
    constraints = {}

    def add(row, bound):
        row = tuple(row)
        if any(row):
            constraints[row] = min(bound, constraints.get(row, bound))

    for ij in combinations(range(n), 2):
        add([int(set(ij) <= s) for s in support_sets], m[ij[0]] * m[ij[1]])
    for ijk in combinations(range(n), 3):
        add([int(set(ijk) <= s) for s in support_sets], triple_capacity(*(m[i] for i in ijk)))
    add([comb(len(s), 2) for s in supports], pairs - ordinary_point_lower_bound(m))
    add([comb(len(s), 2) + len(s) - 3 for s in supports], pairs - 3 - total + 2 * n)
    for r in range(3, kappa + 1):
        if total < 3 * r - 3:
            add([int(len(s) >= r) for s in supports], 2)
    rows, rhs = list(constraints), list(constraints.values())
    weights = [comb(len(s) - 1, 2) for s in supports]
    if method == "linear":
        omega, x = _packing_lp(rows, rhs, weights, (0,) * len(supports), (None,) * len(supports))
        feasible, nodes, status = omega, 1, "optimal"
    else:
        omega, feasible, x, nodes, status = _packing_integer_bound(rows, rhs, weights, max_nodes)
    counts = {s: v for s, v in zip(supports, x) if v}
    for i, j in combinations(range(n), 2):
        count = m[i] * m[j] - sum(v for s, v in zip(support_sets, x) if i in s and j in s)
        if count:
            counts[i, j] = Fraction(count)
    components = {
        "capacity": 1 + total + pairs - omega.numerator // omega.denominator,
        "ordinary": ceiling_chamber_bound(m, max_multiplicity),
        "subarrangement": subarrangement_chamber_bound(m),
    }
    if used_exponents is not None:
        components["yoshinaga"] = yoshinaga_bound(*used_exponents)
    exact = None
    if n <= 3:
        exact = subarrangement_chamber_bound(m)
    if n == 4 and m == (2, 2, 2, 2) and directions is not None:
        exact = components["four_double"] = minchamber_four_double(directions)
    if kappa != n or allowed is not None:
        exact = None
    lower_bound = max(components.values())
    if exact is not None and lower_bound > exact:
        raise ValueError("supplied exponents contradict the known minimum")
    return ChamberLowerBound(m, kappa, allowed, method, lower_bound, components,
                             omega, feasible, counts, status, nodes, exact)
