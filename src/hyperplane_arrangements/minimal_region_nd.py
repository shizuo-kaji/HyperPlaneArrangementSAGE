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
The legal-move search returns a witness; in dimension three and higher its
chamber count is an upper bound on the unrestricted minimum. A bounded
offset-pool search is available for comparison.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from math import comb, prod
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .chambers import (
    ZERO, Normal, Point, _as_flat, _dot, _insert_plane, _intersect,
    as_fraction, merge_normals,
)


def _rank_normals(normals: Sequence[Normal]) -> int:
    key = ()
    for alpha in normals:
        key = _intersect(key, tuple(map(as_fraction, alpha)) + (ZERO,))
    return len(key)


# --------------------------------------------------------------------------- #
# Minimal-configuration search
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SolutionND:
    r"""A minimal-chamber affine arrangement for a fixed direction multiset.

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


class GreedyCutAllSolverND:
    r"""Legal-move depth-first search for the minimal region count in ``R^ell``.

    Generalises :class:`minimal_region.GreedyCutAllSolver` to general dimension.
    Starting from the empty arrangement it repeatedly adds a hyperplane of an
    available direction, placing it through an existing flat (a "legal move") or,
    when none remain, through a freshly introduced generic seed vertex.  Every
    reachable configuration is explored; :attr:`best_for_counts` keeps the
    minimum region count seen for each count vector.

    Optimality note: for ``ell = 2`` the legal-move search is known to reach a
    global minimiser (``conjectures.tex``).  **For ``ell >= 3`` this is a
    heuristic** -- it returns an upper bound on ``minchamber(P, m)``; confirm it
    against :func:`search_offset_pool` on small instances.

    The directions must span ``R^ell``, so vertices can occur.
    """

    def __init__(
        self,
        normals: Iterable[Sequence[int]],
        max_counts: Iterable[int],
        *,
        max_seed_radius: int = 6,
    ) -> None:
        normals, max_counts = merge_normals(normals, max_counts)
        if not normals:
            raise ValueError("at least one direction is required")
        self.normals: Tuple[Normal, ...] = tuple(normals)
        self.max_counts: Tuple[int, ...] = tuple(max_counts)
        self._rational_normals = [tuple(map(Fraction, a)) for a in self.normals]
        self.m = len(self.normals)
        self.ell = len(self.normals[0])
        if _rank_normals(self.normals) != self.ell:
            raise ValueError(
                "directions must span R^ell (need a full-rank set of normals); "
                "the problem otherwise degenerates to a lower dimension"
            )
        self.max_seed_radius = int(max_seed_radius)
        if self.max_seed_radius < 0 or self.max_seed_radius != max_seed_radius:
            raise ValueError("max_seed_radius must be a nonnegative integer")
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
        flats = [_as_flat(key, self.ell) for key in weights]
        moves: List[Tuple[int, int, Fraction]] = []
        for i in active:
            alpha = self.normals[i]
            cand: Dict[Fraction, int] = {}
            for F in flats:
                if all(_dot(alpha, d) == 0 for d in F.hull):
                    c = _dot(alpha, F.witness)
                    cand[c] = cand.get(c, 0) + 1
            for s in seeds:
                c = _dot(alpha, s)
                cand[c] = cand.get(c, 0) + 1
            for c, score in cand.items():
                if c in offsets[i]:
                    continue
                moves.append((score, i, c))

        if not moves:
            seed = self._next_seed_vertex(offsets, flats, seeds, active)
            if seed is None or seed in seeds:
                return
            self._dfs(offsets, seeds | frozenset({seed}), weights)
            return

        moves.sort(key=lambda t: -t[0])  # greedy: most coincident placements first
        for _score, i, c in moves:
            new_offsets = list(offsets)
            new_offsets[i] = offsets[i] | frozenset({c})
            self._dfs(tuple(new_offsets), seeds, weights, self._rational_normals[i] + (c,))

    def _next_seed_vertex(self, offsets, flats, seeds, active) -> Optional[Point]:
        """A generic lattice point off every hyperplane and existing vertex offset."""
        # offsets that would merely re-hit an existing vertex (avoid duplicating moves)
        vertices = [F.witness for F in flats if F.rank == self.ell]
        blocked = {
            i: {_dot(self.normals[i], v) for v in vertices} for i in active
        }
        for radius in range(self.max_seed_radius + 1):
            for pt in self._lattice_shell(radius):
                if pt in seeds:
                    continue
                if any(_dot(self.normals[j], pt) in offsets[j] for j in range(self.m)):
                    continue
                if all(_dot(self.normals[i], pt) not in blocked[i] for i in active):
                    return pt
        return None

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
        raise RuntimeError("solver did not reach the full count vector")
    return result


def _offset_search_space(normals, max_counts, pool, max_configs, pin_origin):
    """Validate the pool and bound the enumeration before allocating combinations."""
    normals, max_counts = merge_normals(normals, max_counts)
    if pool is None:
        pool = range(sum(max_counts) + 1)
    pool = tuple(dict.fromkeys(as_fraction(p) for p in pool))
    if any(count > len(pool) for count in max_counts):
        raise ValueError("pool too small for requested multiplicity")
    pinned = pin_origin and max_counts and max_counts[0] > 0 and ZERO in pool
    sizes = [comb(len(pool), count) for count in max_counts]
    if pinned:
        sizes[0] = comb(len(pool) - 1, max_counts[0] - 1)
    total = prod(sizes)
    if total > max_configs:
        raise ValueError(
            f"{total} configurations exceed max_configs={max_configs}; "
            "increase max_configs or shrink the instance/pool"
        )
    choices = [itertools.combinations(pool, count) for count in max_counts]
    if pinned:
        before_zero = set(pool[:pool.index(ZERO)])
        nonzero = (c for c in pool if c != ZERO)
        def pinned_choices():
            for rest in itertools.combinations(nonzero, max_counts[0] - 1):
                position = sum(c in before_zero for c in rest)
                yield rest[:position] + (ZERO,) + rest[position:]
        choices[0] = pinned_choices()
    return normals, [list(group) for group in choices]


def _pool_arrangements(normals, choices):
    """Reuse prefix lattices when the next pool assignment changes only its tail."""
    normals = [tuple(map(Fraction, normal)) for normal in normals]

    def visit(i, weights, offsets):
        if i == len(normals):
            yield sum(abs(w) for w in weights.values()), tuple(offsets)
            return
        for group in choices[i]:
            extended = weights
            for c in group:
                extended = _insert_plane(extended, normals[i] + (c,))
            offsets.append(group)
            yield from visit(i + 1, extended, offsets)
            offsets.pop()

    yield from visit(0, {(): 1}, [])


def search_offset_pool(
    normals: Iterable[Sequence[int]],
    max_counts: Iterable[int],
    *,
    pool: Optional[Sequence[Fraction]] = None,
    max_configs: int = 200_000,
    pin_origin: bool = False,
    all_minimizers: bool = False,
) -> List[SolutionND]:
    """Find minimizing arrangements on a finite rational offset pool.

    Return a list containing the first minimizing witness, or all tied
    witnesses when ``all_minimizers=True``. Offsets refer to the normalized
    primitive directions. The default pool is 0 through the total number of
    planes. With ``pin_origin=True``, a nonempty first group must use zero
    when zero belongs to the pool. The configuration budget is checked
    before the combinations are allocated.
    """
    normals, choices = _offset_search_space(normals, max_counts, pool, max_configs, pin_origin)
    directions = tuple(normals)
    winners = []
    for regions, offsets in _pool_arrangements(directions, choices):
        if not winners or regions < winners[0].regions:
            winners = [SolutionND(regions, directions, offsets)]
        elif all_minimizers and regions == winners[0].regions:
            winners.append(SolutionND(regions, directions, offsets))
    return winners
