"""Legal-move search and constructive generators for planar arrangements."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
import json
import os
import subprocess
import tempfile

from .chambers import (
    ZERO, Normal, Point, _integer, _line_data, _point_masks, as_fraction,
    intersection_multiplicities, is_B2_type, merge_normals,
)

ORIGIN = (ZERO, ZERO)


@dataclass(frozen=True)
class SolutionConfig:
    """Offsets, chosen seeds and a minimum constructive generating set."""
    offsets_by_dir: tuple[tuple[Fraction, ...], ...]
    seed_points: tuple[Point, ...]
    generators_by_dir: tuple[tuple[Fraction, ...], ...]

    @property
    def generator_size(self):
        return sum(map(len, self.generators_by_dir))


@dataclass(frozen=True)
class Solution(SolutionConfig):
    """One planar minimizer and any additional tied configurations returned by the solver."""
    regions: int
    normals: tuple[Normal, ...]
    alternatives: tuple[SolutionConfig, ...] = ()


class GreedyCutAllSolver:
    r"""Find low-chamber configurations by depth-first search over legal moves.

    The solver starts from a trivial arrangement and incrementally adds lines
    in available directions (up to ``max_counts``). It explores the tree of "legal moves"
    (placing a new line through existing intersection points) and occasionally
    introduces new "seed points" when saturated.
    """
    def __init__(
        self,
        normals: Iterable[Tuple[int, int]],
        max_counts: Iterable[int],
    ) -> None:
        normals, max_counts = merge_normals(normals, max_counts, dimension=2)
        self.normals: Tuple[Normal, ...] = tuple(normals)
        self.max_counts: Tuple[int, ...] = tuple(max_counts)
        self.m = len(self.normals)

        self.best_for_counts: Dict[
            Tuple[int, ...],
            Tuple[int, Tuple[frozenset[Fraction], ...], frozenset[Point]],
        ] = {}
        self.visited: Set[Tuple[Tuple[frozenset[Fraction], ...], frozenset[Point]]] = set()
        self.initial_seed: frozenset[Point] = frozenset({ORIGIN})

        # Hot-loop caches: avoid recomputing repeated rational arithmetic.
        self._dot_cache: Dict[Tuple[int, Point], Fraction] = {}
        self._intersection_cache: Dict[Tuple[int, Fraction, int, Fraction], Optional[Point]] = {}
        self._pair_coeffs: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}
        for i, (a1, b1) in enumerate(self.normals):
            for j in range(i + 1, self.m):
                a2, b2 = self.normals[j]
                det = a1 * b2 - a2 * b1
                self._pair_coeffs[(i, j)] = (a1, b1, a2, b2, det)

    def solve_all(self) -> Dict[Tuple[int, ...], Solution]:
        r"""
        Return the best configurations reached while exploring the supplied caps.

        Intermediate count vectors depend on when a seed is legal. To ask
        about a particular target, pass its counts as the caps.
        """
        empty_lines = tuple(frozenset() for _ in range(self.m))
        self._dfs(empty_lines, self.initial_seed, self.initial_seed, 1)
        result: Dict[Tuple[int, ...], Solution] = {}
        for counts, (regions, lines, seeds) in self.best_for_counts.items():
            if all(c == 0 for c in counts):
                continue
            lines_sorted = tuple(tuple(sorted(s)) for s in lines)
            seed_points = tuple(sorted(p for p in seeds if p not in self.initial_seed))
            generators_by_dir = find_generators(self.normals, lines_sorted)
            result[counts] = Solution(lines_sorted, seed_points, generators_by_dir,
                                      int(regions), self.normals)
        return result

    def _record(
        self,
        counts: Tuple[int, ...],
        regions: int,
        lines: Tuple[frozenset[Fraction], ...],
        seeds: frozenset[Point],
    ) -> None:
        current = self.best_for_counts.get(counts)
        if current is None or regions < current[0]:
            self.best_for_counts[counts] = (regions, lines, seeds)

    def _dot_at(self, i: int, p: Point) -> Fraction:
        key = (i, p)
        if key in self._dot_cache:
            return self._dot_cache[key]
        a, b = self.normals[i]
        x, y = p
        val = a * x + b * y
        self._dot_cache[key] = val
        return val

    def _intersection_at(self, i: int, c: Fraction, j: int, c2: Fraction) -> Optional[Point]:
        if i < j:
            key = (i, c, j, c2)
            ii, jj = i, j
            cc, cc2 = c, c2
        else:
            key = (j, c2, i, c)
            ii, jj = j, i
            cc, cc2 = c2, c

        if key in self._intersection_cache:
            return self._intersection_cache[key]

        a1, b1, a2, b2, det = self._pair_coeffs[(ii, jj)]
        if det == 0:
            self._intersection_cache[key] = None
            return None

        x = Fraction(cc * b2 - cc2 * b1, det)
        y = Fraction(a1 * cc2 - a2 * cc, det)
        pt = (x, y)
        self._intersection_cache[key] = pt
        return pt

    def _next_seed_point(self, lines: Tuple[frozenset[Fraction], ...]) -> Point:
        # Called only after all legal moves have been exhausted. Every
        # intersection and every existing seed already has its projection
        # in lines[i] for each active i; avoiding those lines suffices.
        radius = 0
        while True:
            candidates: List[Point] = []
            if radius == 0:
                candidates.append(ORIGIN)
            else:
                for x in range(-radius, radius + 1):
                    candidates.append((Fraction(x), Fraction(-radius)))
                    candidates.append((Fraction(x), Fraction(radius)))
                for y in range(-radius + 1, radius):
                    candidates.append((Fraction(-radius), Fraction(y)))
                    candidates.append((Fraction(radius), Fraction(y)))

            for candidate in candidates:
                if any(self._dot_at(i, candidate) in lines[i] for i in range(self.m)):
                    continue
                return candidate

            radius += 1

    def _dfs(
        self,
        lines: Tuple[frozenset[Fraction], ...],
        points: frozenset[Point],
        seeds: frozenset[Point],
        regions: int,
    ) -> None:
        state_key = (lines, seeds)
        if state_key in self.visited:
            return
        self.visited.add(state_key)

        counts = tuple(len(s) for s in lines)
        self._record(counts, regions, lines, seeds)

        active_dirs = [i for i in range(self.m) if counts[i] < self.max_counts[i]]
        if not active_dirs:
            return

        moves = []
        has_legal_move = False
        for i in active_dirs:
            candidate_offsets = {self._dot_at(i, p) for p in points} - lines[i]
            if not candidate_offsets:
                continue
            has_legal_move = True
            for c in candidate_offsets:
                child = lines[:i] + (lines[i] | {c},) + lines[i + 1:]
                if (child, seeds) in self.visited:
                    continue
                crossings = frozenset(
                    self._intersection_at(i, c, j, c2)
                    for j, offsets in enumerate(lines) if j != i
                    for c2 in offsets
                )
                moves.append((len(crossings) + 1, child, crossings))
        moves.sort(key=lambda move: move[0])

        if not has_legal_move:
            seed = self._next_seed_point(lines)
            seed_set = frozenset({seed})
            self._dfs(lines, points | seed_set, seeds | seed_set, regions)
            return

        for delta, child, crossings in moves:
            self._dfs(child, points | crossings, seeds, regions + delta)


def _closure_mask(initial_mask: int, point_masks: Tuple[int, ...]) -> int:
    active = initial_mask
    changed = True
    while changed:
        changed = False
        for point_mask in point_masks:
            if (active & point_mask).bit_count() < 2:
                continue
            expanded = active | point_mask
            if expanded != active:
                active = expanded
                changed = True
    return active


def _mask_to_offsets_by_dir(
    mask: int,
    line_entries: Tuple[Tuple[int, Fraction], ...],
    num_dirs: int,
) -> Tuple[Tuple[Fraction, ...], ...]:
    grouped: List[List[Fraction]] = [[] for _ in range(num_dirs)]
    for idx, (i, c) in enumerate(line_entries):
        if mask & (1 << idx):
            grouped[i].append(c)
    return tuple(tuple(group) for group in grouped)


def generate_subarrangement(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
    generators_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> Tuple[Tuple[Fraction, ...], ...]:
    r"""
    Generate a subarrangement from generators.
    """
    if len(normals) != len(offsets_by_dir):
        raise ValueError("normals and offsets_by_dir must have the same length")
    if len(generators_by_dir) != len(offsets_by_dir):
        raise ValueError("generators_by_dir and offsets_by_dir must have the same length")

    line_entries, equations = _line_data(normals, offsets_by_dir)
    index_by_line = {line: j for j, line in enumerate(line_entries)}
    point_masks = [mask for mask in _point_masks(equations) if mask.bit_count() >= 3]
    initial_mask = 0
    for i, offsets in enumerate(generators_by_dir):
        for c in offsets:
            idx = index_by_line.get((i, as_fraction(c)))
            if idx is None:
                raise ValueError("generators_by_dir must be a subset of offsets_by_dir")
            initial_mask |= 1 << idx

    closed_mask = _closure_mask(initial_mask, point_masks)
    return _mask_to_offsets_by_dir(closed_mask, line_entries, len(offsets_by_dir))


def find_generators(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> Tuple[Tuple[Fraction, ...], ...]:
    r"""
    Find generators for the given arrangement.
    """
    if len(normals) != len(offsets_by_dir):
        raise ValueError("normals and offsets_by_dir must have the same length")

    line_entries, equations = _line_data(normals, offsets_by_dir)
    if not line_entries:
        return tuple(tuple() for _ in range(len(offsets_by_dir)))

    point_masks = [mask for mask in _point_masks(equations) if mask.bit_count() >= 3]
    full_mask = (1 << len(line_entries)) - 1
    closure_cache: Dict[int, int] = {}

    def closure(mask: int) -> int:
        r"""
        Compute the closure of the given indices.
        """
        cached = closure_cache.get(mask)
        if cached is not None:
            return cached
        closed_mask = _closure_mask(mask, point_masks)
        closure_cache[mask] = closed_mask
        return closed_mask

    # Breadth-first search on closed subarrangements gives an exact minimal generator set.
    # A line outside every multiple point cannot be added by any closure
    # step; every generating set contains it. Start the search with those
    # lines present, particularly important for grids and simple arrangements.
    mandatory = full_mask
    for point_mask in point_masks:
        mandatory &= ~point_mask
    queue = deque([mandatory])
    parent: Dict[int, Tuple[Optional[int], Optional[int]]] = {mandatory: (None, None)}
    while queue and full_mask not in parent:
        closed = queue.popleft()
        candidates = [
            idx
            for idx in range(len(line_entries))
            if not (closed & (1 << idx))
        ]
        candidates.sort(
            key=lambda idx: (
                -(closure(closed | (1 << idx)) ^ closed).bit_count(),
                idx,
            )
        )
        for idx in candidates:
            next_closed = closure(closed | (1 << idx))
            if next_closed in parent:
                continue
            parent[next_closed] = (closed, idx)
            if next_closed == full_mask:
                break
            queue.append(next_closed)

    if full_mask not in parent:
        raise RuntimeError("failed to find generators")

    chosen_mask = mandatory
    state = full_mask
    while True:
        prev_state, idx = parent[state]
        if prev_state is None or idx is None:
            break
        chosen_mask |= 1 << idx
        state = prev_state
    return _mask_to_offsets_by_dir(chosen_mask, line_entries, len(offsets_by_dir))


def saturated_directions(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> List[int]:
    r"""Indices ``i`` for which the arrangement is *saturated* in direction
    ``normals[i]`` (``def:saturated``): every crossing point lies on one of the
    lines of that direction.

    A direction carrying no line cannot saturate.  When the arrangement has no
    crossing at all the condition is vacuous, so every nonempty direction
    qualifies (the mathematically correct degenerate answer).
    """
    line_entries, equations = _line_data(normals, offsets_by_dir)
    point_masks = _point_masks(equations)
    direction_masks = [0] * len(normals)
    for idx, (direction, _) in enumerate(line_entries):
        direction_masks[direction] |= 1 << idx
    return [i for i, mask in enumerate(direction_masks)
            if mask and all(mask & crossing for crossing in point_masks)]


def s_invariant(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> int:
    r"""The illegal-move number ``s(A)`` = size of a minimum constructive
    generating subset (``prop:s-equals-illegal``).  Equal to
    :attr:`Solution.generator_size` of a :class:`Solution` carrying the same lines.
    """
    return sum(len(offsets) for offsets in find_generators(normals, offsets_by_dir))


def is_quasi_saturated(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> bool:
    r"""Whether the arrangement is *quasi-saturated* (``def:quasi-saturated``):
    four ``B_2`` directions with multiplicities ``(2p, 2p, 1, 1)`` (``p >= 2``)
    and crossing profile ``(p_2, p_3, p_4) = (4(p^2 - p + 1), 4p - 3, 1)``.

    (The ``lem:cutoff`` proof sketch writes ``p_2 = 2``; that counts only the
    diagonal double points.  The full count is ``4(p^2 - p + 1)``.)
    """
    counts = sorted(len(offsets) for offsets in offsets_by_dir)
    if len(counts) != 4:
        return False
    if counts[0] != 1 or counts[1] != 1 or counts[2] != counts[3]:
        return False
    twop = counts[2]
    if twop < 4 or twop % 2 != 0:
        return False
    if not is_B2_type(normals):
        return False
    p = twop // 2
    expected = {2: 4 * (p * p - p + 1), 3: 4 * p - 3, 4: 1}
    return intersection_multiplicities(normals, offsets_by_dir) == expected


def _default_solver_path() -> str:
    """Locate the compiled C++ solver, which sits next to this module.

    ``package_data`` in ``setup.py`` installs it there, and in a source checkout
    (``src/`` on ``sys.path``, or an editable install) this module already lives
    beside the build tree ``cpp/minimal_region/``.
    """
    return str(Path(__file__).resolve().parent / "cpp" / "minimal_region" / "solver")


class CppGreedyCutAllSolver:
    r"""Python wrapper for the high-performance C++ multithreaded minimal-chamber solver.

    Functions identically to :class:`GreedyCutAllSolver` but delegates the DFS to an external
    C++ executable for massive speedups on larger ``(P, m)`` problems (e.g., ``B_2`` with ``p >= 4``).
    """
    def __init__(
        self,
        normals: Iterable[Tuple[int, int]],
        max_counts: Iterable[int],
        threads: int = 1,
        split_depth: int = 0,
        return_all_minimal: bool = False,
        progress: bool = False,
        dedup: str = "hash",
        solver_path: Optional[str] = None
    ) -> None:
        r"""
        Initialize the object.

        Additional options:

        - ``progress`` -- if ``True``, the C++ solver prints a tree-exploration
          progress estimate (percent complete, with ETA) to stderr.
        - ``dedup`` -- deduplication strategy for the search:

          * ``"hash"`` (default): a 128-bit state fingerprint; much faster and
            uses far less memory. The collision probability (~1e-23 per state
            pair) is negligible in practice.
          * ``"exact"``: bit-exact deduplication; slower and more memory-hungry,
            but with a zero chance of (astronomically unlikely) hash collisions.
        """
        self.normals, self.max_counts = merge_normals(normals, max_counts, dimension=2)
        self.threads = _integer(threads, 'threads', 1)
        self.split_depth = _integer(split_depth, 'split_depth')
        self.return_all_minimal = return_all_minimal
        self.progress = bool(progress)
        if dedup not in ("hash", "exact"):
            raise ValueError('dedup must be "hash" or "exact"')
        self.dedup = dedup

        self.solver_path = _default_solver_path() if solver_path is None else solver_path

    def solve_all(self) -> Dict[Tuple[int, ...], Solution]:
        r"""
        Return the best configurations reached while exploring the supplied caps.

        Intermediate count vectors depend on when a seed is legal. To ask
        about a particular target, pass its counts as the caps.
        """
        from .chamber_io import read_json

        if not os.path.exists(self.solver_path) or not os.access(self.solver_path, os.X_OK):
            raise RuntimeError(
                f"C++ solver executable not found or not executable at {self.solver_path}. "
                "Please compile it first or use GreedyCutAllSolver (Python) instead."
            )

        input_data = {
            "normals": self.normals,
            "max_counts": self.max_counts,
            "threads": self.threads,
            "split_depth": self.split_depth,
            "return_all_minimal": self.return_all_minimal,
            "progress": self.progress,
            "dedup": self.dedup
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            in_path = os.path.join(temp_dir, "input.json")
            out_path = os.path.join(temp_dir, "output.json")

            with open(in_path, "w") as f:
                json.dump(input_data, f)

            # Run the solver
            subprocess.run([self.solver_path, in_path, out_path], check=True)

            return read_json(out_path)
