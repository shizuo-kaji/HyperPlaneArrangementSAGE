r"""Minimal-chamber affine hyperplane arrangements in general dimension ``ell``.

This is the general-dimension counterpart of :mod:`minimal_region` (which is
specialised to 2D line arrangements).  It supports the experiment of
``doc/minimumregion_conjecture.tex``:

    Given a central arrangement ``A`` in ``R^{ell+1}`` and a restriction plane
    ``H`` (the doc fixes ``H = {x_0 = 0}``), the restriction ``A^H`` is an
    ``ell``-dimensional central multi-arrangement ``(P, m)``.  ``Arr(P, m)`` is
    the family of affine arrangements in ``R^ell`` realising the directions
    ``P`` with the multiplicities ``m`` and arbitrary parallel offsets.  An
    arrangement ``B in Arr(P, m)`` is *minimal* when its cone ``c(B)`` has the
    fewest chambers.

Since ``chamber(c(B)) = 2 * r(B)`` where ``r(B)`` is the number of regions of
the affine arrangement ``B`` in ``R^ell``, minimising chambers is the same as
minimising ``r(B)``.  A hyperplane of a fixed direction ``alpha in P`` is
exactly ``{x : alpha . x = c}`` for a single scalar offset ``c``, so the search
space has the same shape as the 2D solver -- only the flats and the region
count are now genuinely ``ell``-dimensional.

The exact counting and flat machinery lives in :mod:`chambers`.
The legal-move and finite-pool searches return realized upper bounds.
For small instances, :func:`search_offset_space` can certify the unrestricted
minimum or enumerate all attainable chamber counts over real offsets.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from math import comb, prod
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ._chamber_circuits import _TableLimit, _pool_masks
from ._offset_space import _offset_strata, _two_plane_strata
from .chamber_bounds import restriction_chamber_bound
from .chambers import (
    ZERO, Normal, Point, _circuit_relation, _constant_offset, _direction_factors, _dot, _insert_plane, _integer,
    _integer_equation, _intersect, as_fraction, chamber_count, merge_normals,
)

# Materializing all counts can dominate the incidence search. A single
# result holds at least one entry per family per count. The circuit
# construction also stores a distinct tuple for the largest family.
_SPECTRUM_ENTRIES = 4_000_000


def _rank_normals(normals: Sequence[Normal]) -> int:
    key = ()
    for alpha in normals:
        key = _intersect(key, alpha + (0,))
    return len(key)


# --------------------------------------------------------------------------- #
# Minimal-configuration search
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SolutionND:
    r"""A realized affine arrangement for a fixed direction multiset.

    Attributes:
        regions: the region count ``r(B)`` of this affine arrangement (the cone
            ``c(B)`` then has ``chamber = 2 * regions``).
        normals: the distinct (merged, canonicalised) direction normals.
        offsets_by_dir: offsets of the hyperplanes grouped by direction.
        seed_points: generic seed vertices introduced by the search (diagnostic).
    """
    regions: int
    normals: Tuple[Normal, ...]
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...]
    seed_points: Tuple[Point, ...] = ()


@dataclass(frozen=True)
class OffsetSearch:
    """Bounds over real offsets, with a rational witness for each reported count.

    A minimum search retains one best solution. A spectrum search keeps one
    solution for each count found, in increasing order. Only status 'complete'
    guarantees that no counts are missing. Even a truncated spectrum search
    can certify the minimum if the bounds agree.
    """
    witnesses: tuple[SolutionND, ...]
    lower_bound: int
    nodes: int
    status: str

    @property
    def solution(self) -> SolutionND:
        return self.witnesses[0]

    @property
    def upper_bound(self) -> int:
        return self.solution.regions

    @property
    def exact_minimum(self) -> Optional[int]:
        return self.upper_bound if self.upper_bound == self.lower_bound else None

    @property
    def spectrum(self) -> Optional[tuple[int, ...]]:
        if self.status == "complete":
            return tuple(s.regions for s in self.witnesses)
        return None


def _circuit_witness(relation, counts, *, first_step=1):
    """Shift the first family to make the central sum of contributions zero."""
    middle = (first_step*(counts[0]-1) + sum(m-1 for m in counts[1:])) // 2
    groups = []
    for i, (m, a) in enumerate(zip(counts, relation)):
        values = range(-middle, first_step*m-middle, first_step) if i == 0 else range(m)
        groups.append(tuple(sorted(Fraction(j, a) for j in values)))
    return tuple(groups)


def two_plane_circuit_minima(normals) -> tuple[SolutionND, SolutionND]:
    """Realize the two smallest distinct counts for two planes per direction.

    The rational directions must form a single circuit of size n >= 3.
    In the unique linear relation, sort each pair of offset contributions
    and call their difference its gap. The number of concurrent tuples is
    the frequency of one subset sum of the n positive gaps.

    Equal gaps give binomial frequencies. For two unequal gaps, the four
    partial sums are strictly ordered, giving a chain of length four. The
    maximum frequency is then bounded by the middle coefficient of
    (1+t+t²+t³)(1+t)^(n-2). Gaps 2,1,...,1 attain this bound. It also
    dominates the second distinct binomial frequency. Subtracting it from
    the central binomial coefficient gives the Catalan number C_floor(n/2).
    """
    rows = tuple(normals)
    directions, counts = merge_normals(rows, (2,) * len(rows))
    n = len(directions)
    factors = list(_direction_factors(directions))
    if n < 3 or n != len(rows) or len(factors) != 1 or len(factors[0][1][0]) != n-1:
        raise ValueError("expected distinct directions forming a single circuit")
    directions = tuple(directions)
    relation = _circuit_relation(directions)
    m = n // 2
    minimum = 3**n - 2**n - comb(n, m)
    gap = comb(2*m, m) // (m+1)
    first = _circuit_witness(relation, counts)
    second = _circuit_witness(relation, counts, first_step=2)
    return SolutionND(minimum, directions, first), SolutionND(minimum + gap, directions, second)


def _circuit_interval(normals, counts, lower):
    """Realize every count for a circuit with at most three nonsingletons.

    Use contributions 0,...,a-1 and 0,...,b-1 in two classes and zero in
    the singleton classes. The possible sums have frequencies
    1,2,...,a,...,a,...,2,1 for a <= b. The largest class has k slots.
    The k largest frequencies sum to the circuit capacity, by centering
    a length-k window on the peak (pad with zeros if needed).

    For a smaller target, take the longest prefix of these frequencies
    that fits. A positive remainder r is smaller than the next frequency,
    hence the level r-1 has frequency r and is still unused. Fill any
    unused slots with distinct levels outside the support.
    """
    axis, j, i = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)[:3]
    a, b, k = counts[i], counts[j], counts[axis]
    upper = prod(m + 1 for m in counts) - prod(counts)
    capacity = upper - lower
    # The fixed offset tuples are shared, but each witness needs a new
    # k-tuple. Guard the output size before even building the first one.
    if (capacity + 1) * (k + len(counts)) > _SPECTRUM_ENTRIES:
        raise ValueError("circuit spectrum too large to materialize; use spectrum=False")
    relation = _circuit_relation(normals)
    offsets = [(ZERO,)] * len(counts)
    for h in (i, j):
        offsets[h] = tuple(sorted(Fraction(t, relation[h]) for t in range(counts[h])))

    # Labels t correspond to the contribution -t in the largest family.
    # Precompute the fractions once and sort just the integer labels.
    coeff = relation[axis]
    critical = tuple(Fraction(-t, coeff) for t in range(a+b-1))
    padding = tuple(Fraction(t, coeff) for t in range(1, k+1))
    levels = sorted(((min(t+1, a, a+b-1-t), t) for t in range(a+b-1)), reverse=True)
    chosen, saved = [], 0
    found = {}
    for hits in range(capacity + 1):
        if len(chosen) < len(levels):
            weight, t = levels[len(chosen)]
            if hits == saved + weight:
                chosen.append(t)
                saved = hits
        extra = [hits - saved - 1] if hits > saved else []
        selected = sorted(chosen + extra, reverse=True)
        group = tuple(critical[t] for t in selected) + padding[:k-len(selected)]
        offsets[axis] = group if coeff > 0 else group[::-1]
        found[upper - hits] = tuple(offsets)
    return found


def _search_factor(normals, counts, rank, spectrum, max_nodes, max_circuits, initial):
    """Search one connected factor, with all multiplicities positive."""
    circuit = len(normals) == rank + 1
    if circuit and (not spectrum or sum(m > 1 for m in counts) <= 3):
        lower = restriction_chamber_bound(normals, counts)
        found = (_circuit_interval(normals, counts, lower) if spectrum
                 else {lower: _circuit_witness(_circuit_relation(normals), counts)})
        return found, lower, 0, True
    strata = None
    if spectrum and max_nodes and len(normals) > 1:
        if circuit and max(counts) == 2:
            strata = _two_plane_strata(normals, counts, max_circuits)
        else:
            strata = _offset_strata(normals, counts, max_circuits, spectrum=spectrum)
    lower = restriction_chamber_bound(normals, counts)
    offsets = tuple(tuple(map(Fraction, range(m))) for m in counts)
    if len(normals) == 1:
        return {lower: offsets}, lower, 0, True
    found = {chamber_count(normals, offsets): offsets}
    if circuit:
        found[lower] = _circuit_witness(_circuit_relation(normals), counts)
    if initial is not None and initial != offsets:
        found[chamber_count(normals, initial)] = initial
    best = min(found)
    if best < lower:
        raise ArithmeticError("realization violates the restriction bound")
    if not spectrum:
        found = {best: found[best]}
        if best == lower:
            return found, lower, 0, True
    if max_nodes == 0:
        return found, lower, 0, False

    nodes = 0
    if strata is None:
        strata = _offset_strata(normals, counts, max_circuits, spectrum=spectrum)
    for candidates in strata:
        if nodes == max_nodes:
            return found, lower, nodes, False
        nodes += 1
        for r, realize in candidates:
            if r in found or (not spectrum and r >= best):
                continue
            offsets = realize()
            if chamber_count(normals, offsets) != r or r < lower:
                raise ArithmeticError("inconsistent circuit count, witness or restriction bound")
            if not spectrum:
                found.clear()
            found[r] = offsets
            best = min(best, r)
        if not spectrum and best == lower:
            break
    return found, best, nodes, True


def search_offset_space(
    normals: Iterable[Sequence[int]],
    multiplicities: Iterable[int],
    *,
    spectrum: bool = False,
    max_nodes: int = 100_000,
    max_circuits: int = 4096,
    initial: Optional[SolutionND] = None,
) -> OffsetSearch:
    r"""
    Search for the fewest affine chambers over all real offsets.

    INPUT:

    - ``normals`` -- nonzero rational normal vectors of a common dimension.
      The normals need not span the ambient space.

    - ``multiplicities`` -- one nonnegative integer per normal. Parallel
      families merge by adding their multiplicities in first-occurrence
      order. Within each merged family the offsets must be distinct.

    - ``spectrum`` -- boolean (default: ``False``). If true, search for all
      attainable chamber counts.

    - ``max_nodes`` -- nonnegative bound on the total number of circuit
      strata visited across the independent factors (default: `100000`).
      Direct constructions and matching lower bounds can suffice without
      visiting any nodes.

    - ``max_circuits`` -- positive bound on the incidence equations per
      enumerated factor (default: `4096`). This includes parallel pairs of
      explicit copies and any comparisons of critical levels required by
      a projected family.

    - ``initial`` -- optional ``SolutionND`` using the merged primitive
      normals in the same order. Its chamber count is recomputed.

    OUTPUT:

    An ``OffsetSearch`` record. The attribute ``solution`` gives the best
    rational witness found. Its ``offsets_by_dir`` use the primitive
    normal scale. The attributes ``lower_bound`` and ``upper_bound`` bracket
    the minimum. Their common value is ``exact_minimum`` when they agree,
    otherwise ``exact_minimum`` is ``None``.

    The status is ``'optimal'`` for a certified minimum, ``'complete'`` for
    a certified spectrum or ``'node_limit'`` after an incomplete search.
    Only a complete search returns a tuple in ``spectrum``. In spectrum
    mode, ``witnesses`` gives one arrangement per count found in increasing
    order, including on early termination.

    ALGORITHM:

    Separate independent factors. A circuit is a minimally dependent
    set of directions. Its linear relation gives a linear equation on
    the offsets for a concurrent tuple. The search uses the resulting
    strata of offset space, with lower bounds from
    :func:`~hyperplane_arrangements.chamber_bounds.restriction_chamber_bound`.
    A single stratum can yield several counts when the possible levels
    of a parallel family are optimized separately.

    A circuit with at most three nonsingleton families admits a direct
    construction for its whole spectrum. With `d` doubled families and
    the rest singletons, the circuit spectrum search counts `2^d+d`
    labeled equations against the limit before grouping equal gaps.
    The general search can be exponential. Oversized incidence tables
    or witness collections raise ``ValueError``.

    EXAMPLES:

    With two planes in each of four circuit directions in three-space,
    the spectrum has a gap immediately above the minimum::

        sage: import hyperplane_arrangements.minimal_region_nd as mr
        sage: from hyperplane_arrangements.chambers import chamber_count
        sage: a = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
        sage: result = mr.search_offset_space(a, [2]*4, spectrum=True)
        sage: result.status, result.spectrum
        ('complete', (59, 61, 62, 63, 64, 65))
        sage: all(chamber_count(w.normals, w.offsets_by_dir) == w.regions
        ....:     for w in result.witnesses)
        True

    The circuit bound and its witness suffice for the minimum even
    when the search budget prevents enumeration of the spectrum::

        sage: r = mr.search_offset_space(a, [2]*4, spectrum=True, max_nodes=0)
        sage: r.status, r.exact_minimum, r.spectrum
        ('node_limit', 59, None)

    .. SEEALSO::

        :func:`search_offset_pool` for a prescribed finite set of levels.
    """
    directions, m = merge_normals(normals, multiplicities)
    max_nodes = _integer(max_nodes, "max_nodes")
    max_circuits = _integer(max_circuits, "max_circuits", 1)
    directions = tuple(directions)
    if initial is not None:
        if tuple(initial.normals) != directions:
            raise ValueError("initial must use the merged primitive directions in order")
        initial = tuple(tuple(sorted(map(as_fraction, group))) for group in initial.offsets_by_dir)
        if [len(g) for g in initial] != m or any(len(set(g)) != len(g) for g in initial):
            raise ValueError("initial must have the requested number of distinct offsets per family")
    active = [i for i, size in enumerate(m) if size]
    factors = _direction_factors(tuple(directions[i] for i in active))
    combined = {1: ((),) * len(m)}
    nodes, lower, finished = 0, 1, True
    for indices, projected in factors:
        ids = [active[i] for i in indices]
        rows = tuple(directions[i] for i in ids)
        counts = tuple(m[i] for i in ids)
        seed = None if initial is None else tuple(initial[i] for i in ids)
        found, bound, visited, done = _search_factor(
            rows, counts, len(projected[0]), spectrum, max_nodes - nodes, max_circuits, seed)
        lower *= bound
        nodes += visited
        finished &= done
        extended = {}
        for r, offsets in combined.items():
            for s, group in found.items():
                if r*s not in extended:
                    if spectrum and (len(extended) + 1) * len(m) > _SPECTRUM_ENTRIES:
                        raise ValueError("product spectrum too large to materialize; use spectrum=False")
                    result = list(offsets)
                    for i, values in zip(ids, group):
                        result[i] = values
                    extended[r*s] = tuple(result)
        combined = extended
    witnesses = tuple(SolutionND(r, directions, combined[r]) for r in sorted(combined))
    status = ("complete" if spectrum else "optimal") if finished else "node_limit"
    return OffsetSearch(witnesses, lower, nodes, status)


class GreedyCutAllSolverND:
    r"""Legal-move depth-first search for the minimal region count in ``R^ell``.

    Generalises :class:`minimal_region.GreedyCutAllSolver` to general dimension.
    Starting from the empty arrangement it repeatedly adds a hyperplane of an
    available direction, placing it through an existing flat (a "legal move") or,
    when none remain, through a freshly introduced generic seed vertex.  Every
    reachable configuration is explored; :attr:`best_for_counts` keeps the
    minimum region count seen for each count vector.

    A reached configuration is an upper bound on the unrestricted minimum.
    An explicit seed radius can truncate branches. By default, after trying
    small lattice shells the solver uses a point on the moment curve.

    The directions must span ``R^ell``, so vertices can occur.
    """

    def __init__(
        self,
        normals: Iterable[Sequence[int]],
        max_counts: Iterable[int],
        *,
        max_seed_radius: Optional[int] = None,
    ) -> None:
        normals, max_counts = merge_normals(normals, max_counts)
        if not normals:
            raise ValueError("at least one direction is required")
        self.normals: Tuple[Normal, ...] = tuple(normals)
        self.max_counts: Tuple[int, ...] = tuple(max_counts)
        self.m = len(self.normals)
        self.ell = len(self.normals[0])
        if _rank_normals(self.normals) != self.ell:
            raise ValueError(
                "directions must span R^ell (need a full-rank set of normals); "
                "the problem otherwise degenerates to a lower dimension"
            )
        self.max_seed_radius = (None if max_seed_radius is None
                                else _integer(max_seed_radius, "max_seed_radius"))
        self.origin: Point = tuple([ZERO] * self.ell)
        self.best_for_counts: Dict[
            Tuple[int, ...],
            Tuple[int, Tuple[frozenset, ...], frozenset],
        ] = {}
        self.visited: Set[Tuple] = set()

    def solve_all(self) -> Dict[Tuple[int, ...], SolutionND]:
        """Return a best reached witness for each nonempty count vector."""
        empty = tuple(frozenset() for _ in range(self.m))
        self._dfs(empty, frozenset({self.origin}), {(): 1})
        result: Dict[Tuple[int, ...], SolutionND] = {}
        for counts, (regions, offsets, seeds) in self.best_for_counts.items():
            if all(c == 0 for c in counts):
                continue
            offs_sorted = tuple(tuple(sorted(s)) for s in offsets)
            seed_pts = tuple(sorted(p for p in seeds if p != self.origin))
            result[counts] = SolutionND(int(regions), self.normals, offs_sorted, seed_pts)
        return result

    def _record(self, counts, regions, offsets, seeds) -> None:
        current = self.best_for_counts.get(counts)
        if current is None or regions < current[0]:
            self.best_for_counts[counts] = (regions, offsets, seeds)

    def _dfs(
        self,
        offsets: Tuple[frozenset, ...],
        seeds: frozenset,
        weights: dict,
        added_plane=None,
    ) -> None:
        state_key = (offsets, seeds)
        if state_key in self.visited:
            return
        self.visited.add(state_key)

        if added_plane is not None:
            weights = _insert_plane(weights, added_plane)
        regions = sum(abs(w) for w in weights.values())
        counts = tuple(len(s) for s in offsets)
        self._record(counts, regions, offsets, seeds)

        active = [i for i in range(self.m) if counts[i] < self.max_counts[i]]
        if not active:
            return

        # Candidate offsets: a hyperplane of direction alpha_i is a legal move if
        # it contains an existing flat F (alpha_i constant on F's hull), at offset
        # c = alpha_i . witness(F).  Seed vertices contribute likewise.  The
        # "score" counts the coincidences and is used only for greedy ordering.
        moves: List[Tuple[int, int, Fraction]] = []
        for i in active:
            alpha = self.normals[i]
            cand: Dict[Fraction, int] = {}
            for key in weights:
                # A wall can contribute only an offset already in this family.
                if len(key) < 2:
                    continue
                c = _constant_offset(key, alpha)
                if c is not None:
                    cand[c] = cand.get(c, 0) + 1
            for s in seeds:
                c = _dot(alpha, s)
                cand[c] = cand.get(c, 0) + 1
            for c, score in cand.items():
                if c in offsets[i]:
                    continue
                moves.append((score, i, c))

        if not moves:
            seed = self._next_seed_vertex(offsets, seeds)
            if seed is None or seed in seeds:
                return
            self._dfs(offsets, seeds | frozenset({seed}), weights)
            return

        moves.sort(key=lambda t: -t[0])  # greedy: most coincident placements first
        for _score, i, c in moves:
            new_offsets = list(offsets)
            new_offsets[i] = offsets[i] | frozenset({c})
            self._dfs(tuple(new_offsets), seeds, weights, _integer_equation(self.normals[i], c))

    def _next_seed_vertex(self, offsets, seeds) -> Optional[Point]:
        """A lattice point off every plane, when no legal moves remain."""
        # At this point every active projection of every vertex is already
        # in offsets. Otherwise that projection would have been a legal move.
        def available(pt):
            return pt not in seeds and all(_dot(a, pt) not in values
                                           for a, values in zip(self.normals, offsets))

        limit = self.max_seed_radius
        for radius in range((6 if limit is None else limit) + 1):
            if limit is None and (2*radius + 1)**self.ell > 50_000:
                break
            for pt in self._lattice_shell(radius):
                if available(pt):
                    return pt
        if limit is not None:
            return None
        # Every existing wall excludes at most ell values of t, since its
        # equation on (t,t^2,...,t^ell) is a nonzero polynomial.
        for t in itertools.count(1):
            pt = tuple(Fraction(t**k) for k in range(1, self.ell + 1))
            if available(pt):
                return pt

    def _lattice_shell(self, radius: int) -> Iterable[Point]:
        if radius == 0:
            yield tuple([ZERO] * self.ell)
            return
        rng = range(-radius, radius + 1)
        for coords in itertools.product(rng, repeat=self.ell):
            if max(abs(c) for c in coords) == radius:
                yield tuple(Fraction(c) for c in coords)


def solve_minimal_nd(
    normals: Iterable[Sequence[int]],
    max_counts: Iterable[int],
    **kwargs,
) -> SolutionND:
    r"""Return the best witness reached for the full multiplicity vector.

    Target multiplicities follow the merged, normalised direction order.
    """
    solver = GreedyCutAllSolverND(normals, max_counts, **kwargs)
    if not any(solver.max_counts):
        return SolutionND(1, solver.normals, tuple(() for _ in solver.normals))
    result = solver.solve_all().get(solver.max_counts)
    if result is None:
        raise RuntimeError("solver did not reach the full count vector within max_seed_radius")
    return result


def _offset_search_space(normals, max_counts, pool, max_configs, pin_origin):
    """Validate the pool and bound the enumeration before allocating combinations."""
    normals, max_counts = merge_normals(normals, max_counts)
    max_configs = _integer(max_configs, "max_configs", 1)
    if pool is None:
        pool = range(sum(max_counts) + 1)
    pool = tuple(dict.fromkeys(as_fraction(p) for p in pool))
    if any(count > len(pool) for count in max_counts):
        raise ValueError("pool too small for requested multiplicity")
    pinned = bool(pin_origin and max_counts and max_counts[0] > 0 and ZERO in pool)
    sizes = [comb(len(pool), count) for count in max_counts]
    if pinned:
        sizes[0] = comb(len(pool) - 1, max_counts[0] - 1)
    total = prod(sizes)
    if total > max_configs:
        raise ValueError(
            f"{total} configurations exceed max_configs={max_configs}; "
            "increase max_configs or shrink the instance/pool"
        )
    return tuple(normals), max_counts, pool, pinned, sizes


def _choices(pool, count, pinned):
    if not pinned:
        return list(itertools.combinations(pool, count))
    before_zero = set(pool[:pool.index(ZERO)])
    groups = []
    for rest in itertools.combinations((c for c in pool if c != ZERO), count - 1):
        position = sum(c in before_zero for c in rest)
        groups.append(rest[:position] + (ZERO,) + rest[position:])
    return groups


def _pool_arrangements(normals, choices):
    """Intersect family masks, preserving the order of the Cartesian product."""
    active = [i for i, group in enumerate(choices) if any(group)]
    rows = [normals[i] for i in active]
    if len(rows) <= 1 or (len(rows) <= len(rows[0]) and _rank_normals(rows) == len(rows)):
        for offsets in itertools.product(*choices):
            yield prod(len(group) + 1 for group in offsets), offsets
        return
    # A few direct evaluations cost less than compiling a table for
    # every independent subset and circuit in the union of the pools.
    masks = None
    if prod(map(len, choices)) > max(8, 2*len(rows)):
        try:
            full, masks = _pool_masks(rows, [choices[i] for i in active])
        except _TableLimit:
            # Avoid replacing an oversized table by a stack of complete
            # intersection lattices. Direct counts have bounded caches.
            pass
    if masks is None:
        for offsets in itertools.product(*choices):
            yield chamber_count(normals, offsets), offsets
        return

    offsets = [()] * len(normals)

    def visit(level, remaining):
        i = active[level]
        for group, mask in zip(choices[i], masks[level]):
            offsets[i] = group
            if level + 1 == len(active):
                yield (remaining & mask).bit_count(), tuple(offsets)
            else:
                yield from visit(level + 1, remaining & mask)

    yield from visit(0, full)


def _best_parallel_family(directions, counts, pool, pinned, last, all_minimizers):
    """Eliminate the family with the most choices by exact additivity.

    For a fixed assignment to the other families, two parallel planes never
    cut each other. Thus r(S) = r(empty) + sum_{c in S} [r({c}) - r(empty)].
    Only singleton trials and the baseline are needed. Expand threshold ties
    only for winning prefixes, even when the pool has billions of subsets.
    """
    order = [i for i in range(len(directions)) if i != last]
    rows = [directions[i] for i in order] + [directions[last]]
    options = [_choices(pool, counts[i], pinned and i == 0) for i in order]
    options.append([(c,) for c in pool] + [()])
    k = counts[last]
    required = pool.index(ZERO) if pinned and last == 0 else None
    best = None
    winners = []
    trials = []
    for regions, offsets in _pool_arrangements(rows, options):
        if offsets[-1]:
            trials.append(regions)
            continue
        # The empty trial follows all singletons for the same prefix. Keep
        # the forced zero ahead of the free choices, regardless of its cost.
        order_by_cost = sorted(range(len(pool)), key=lambda i: (i != required, trials[i]))
        score = sum(trials[i] for i in order_by_cost[:k]) - (k - 1)*regions
        if best is None or score < best:
            best = score
            winners.clear()
        if score == best:
            threshold = trials[order_by_cost[k-1]]
            fixed = [i for i in order_by_cost[:k] if i == required or trials[i] < threshold]
            tied = [i for i in order_by_cost if i != required and trials[i] == threshold]
            winners.append((offsets[:-1], fixed, tied))
        trials = []

    def expand():
        for prefix, fixed, tied in winners:
            for tie in itertools.combinations(tied, k - len(fixed)):
                group = tuple(pool[i] for i in sorted((*fixed, *tie)))
                yield prefix[:last] + (group,) + prefix[last:]
                if not all_minimizers:
                    break

    # Restore the Cartesian order even when a middle family was optimized.
    position = {c: i for i, c in enumerate(pool)}

    def original_order(groups):
        return tuple(position[c] for group in groups for c in group)

    solutions = (sorted(expand(), key=original_order) if all_minimizers
                 else [min(expand(), key=original_order)])
    return [SolutionND(best, directions, offsets) for offsets in solutions]


def search_offset_pool(
    normals: Iterable[Sequence[int]],
    max_counts: Iterable[int],
    *,
    pool: Optional[Sequence[Fraction]] = None,
    max_configs: int = 200_000,
    pin_origin: bool = False,
    all_minimizers: bool = False,
) -> List[SolutionND]:
    r"""
    Minimize the number of chambers over a finite pool of rational offsets.

    INPUT:

    - ``normals`` -- nonzero rational vectors in a common dimension

    - ``max_counts`` -- exact nonnegative family sizes. Parallel normals
      merge in first-occurrence order and their sizes add.

    - ``pool`` -- optional sequence of rational levels for each primitive
      normal. Repeated levels are discarded. The default consists of
      the integers from zero through the total number of hyperplanes.

    - ``max_configs`` -- positive bound (default: `200000`) on the number
      of assignments in the Cartesian product of the family choices,
      after any pinning. Exceeding this limit raises ``ValueError``
      before combinations are allocated.

    - ``pin_origin`` -- boolean (default: ``False``). If true and zero is
      available, require the first family to contain zero when its
      multiplicity is positive.

    - ``all_minimizers`` -- boolean (default: ``False``). Return all
      minimizing assignments instead of only the first.

    OUTPUT:

    A list of ``SolutionND`` witnesses in Cartesian product order. Read
    the primitive normals and levels from ``normals`` and ``offsets_by_dir``.
    The attribute ``regions`` gives the minimum under the specified pool
    and pinning conditions. It gives an upper bound for the unrestricted
    minimum computed by :func:`search_offset_space`.

    ALGORITHM:

    Each family selects a subset of the levels. For a large parallel
    family, fixing the other families makes the chamber increments
    of its members additive. Select the smallest increments and expand
    ties only as needed.

    EXAMPLES:

    Pinning the first family at zero can increase the minimum. Translating
    a configuration can move its other offsets out of the pool::

        sage: import hyperplane_arrangements.minimal_region_nd as mr
        sage: a = [(1, 0), (0, 1), (1, -2)]
        sage: m = (1, 2, 2)
        sage: pool = (0, 1, 2)
        sage: best, = mr.search_offset_pool(a, m, pool=pool)
        sage: best.regions, tuple(map(QQ, best.offsets_by_dir[0]))
        (12, (2,))
        sage: pinned, = mr.search_offset_pool(a, m, pool=pool, pin_origin=True)
        sage: pinned.regions
        13

    With one line in each of two independent directions every assignment
    has the same count::

        sage: best = mr.search_offset_pool(a[:2], [1, 1], pool=(0, 1),
        ....:                              all_minimizers=True)
        sage: [w.regions for w in best]
        [4, 4, 4, 4]
    """
    directions, counts, pool, pinned, sizes = _offset_search_space(
        normals, max_counts, pool, max_configs, pin_origin)
    # For small binomials direct bit intersections are cheaper than sorting
    # singleton costs. Never materialize a large final family just to score it.
    if sizes and max(sizes) > 8*(len(pool) + 1):
        return _best_parallel_family(directions, counts, pool, pinned,
                                     sizes.index(max(sizes)), all_minimizers)
    choices = [_choices(pool, m, pinned and i == 0) for i, m in enumerate(counts)]
    winners = []
    for regions, offsets in _pool_arrangements(directions, choices):
        if not winners or regions < winners[0].regions:
            winners = [SolutionND(regions, directions, offsets)]
        elif all_minimizers and regions == winners[0].regions:
            winners.append(SolutionND(regions, directions, offsets))
    return winners
