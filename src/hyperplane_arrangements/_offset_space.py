"""Exact traversal of the discriminantal arrangement in labelled offset space.

Each direction circuit gives one linear equation on offsets per choice of
copies. Its vanishing means the chosen planes intersect. Equal offsets in a
parallel class are forbidden. A stratum fixes the set of vanishing equations
and thus the chamber count. When projecting out a large parallel family,
each base stratum fixes a set of possible counts obtained by selecting
critical levels. Every reported count has a rational representative.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, count, islice, product
from math import comb, prod
from operator import add, or_

from ._chamber_circuits import _IndependentSets, _TableLimit
from .chamber_bounds import subset_sum_capacity
from .chambers import ZERO, _circuit_relation, _eliminate, _pivot, _primitive


def _project(row, equation, p):
    """Restrict a linear form to equation=0, with column p now zero."""
    if not row[p]:
        return row
    return _primitive(_eliminate(row, equation, p))


@dataclass(frozen=True)
class _Section:
    """Residual linear forms in their original order, modulo the equations."""
    forms: dict
    forbidden: set
    equations: tuple = ()

    def restrict(self, equation, combine):
        """Merge equal sections by bitwise union or by adding their weights."""
        p = _pivot(equation)
        blocked = {_project(row, equation, p) for row in self.forbidden}
        sections = {}
        for row, (j, value) in self.forms.items():
            if row == equation:
                continue
            trace = _project(row, equation, p)
            if trace in blocked:
                continue
            if trace in sections:
                # The first occurrence has the least original index. Updating
                # its value keeps the dictionary in increasing index order.
                j, old = sections[trace]
                value = combine(old, value)
            sections[trace] = (j, value)
        return _Section(sections, blocked, self.equations + (equation,))

    def coordinates(self, n):
        """A rational point in label order, satisfying exactly the incidences."""
        # All surviving forms are nonzero on the free coordinate space.
        # Choose each coordinate off the finitely many forbidden values
        # determined by forms with this last nonzero coefficient.
        ending = [[] for _ in range(n)]
        for row in (*self.forms, *self.forbidden):
            j = max(i for i, a in enumerate(row) if a)
            ending[j].append(row)
        values = [0] * n
        for j, rows in enumerate(ending):
            excluded = set()
            for row in rows:
                rhs = -sum(a*x for a, x in zip(row, values))
                q, r = divmod(rhs, row[j])
                if not r:
                    excluded.add(q)
            while values[j] in excluded:
                values[j] += 1
        for row in reversed(self.equations):
            p = _pivot(row)
            rhs = -sum(a*x for a, x in zip(row, values))
            values[p] = Fraction(rhs, row[p])
        return tuple(map(Fraction, values))

    def candidates(self, remaining, sizes, sweep, spectrum):
        """Yield counts with deferred construction of each rational witness."""
        if sweep is None:
            yield remaining.bit_count(), lambda: _group(self.coordinates(sum(sizes)), sizes)
        else:
            base = sizes[:sweep.axis] + sizes[sweep.axis+1:]
            values = self.coordinates(1 + sum(base))
            yield from sweep.candidates(values, base, remaining, spectrum)


def _group(values, sizes):
    it = iter(values)
    return tuple(tuple(sorted(islice(it, size))) for size in sizes)


def _discounts(costs, k, spectrum):
    """Achievable sums from at most k distinct exceptional levels."""
    if not spectrum:
        best = sorted(costs, key=costs.get, reverse=True)[:k]
        return {sum(costs[c] for c in best): tuple(best)}
    # For the same saving a shorter subset leaves more slots for later levels.
    states = {0: ()}
    for level, value in costs.items():
        for s, chosen in tuple(states.items()):
            if len(chosen) == k:
                continue
            total = s + value
            if total not in states or len(states[total]) > len(chosen) + 1:
                states[total] = chosen + (level,)
    return states


@dataclass(frozen=True)
class _ParallelSweep:
    """Replace a whole parallel family by one probe, ordered first.

    All circuits involving the probe have it as head. Their tails therefore
    cancel sets of *other* planes, and only when its offset equals a critical
    linear form in the other offsets. A surviving independent set cannot be
    cancelled at two different levels: its intersection would have to lie in
    two disjoint parallel planes. Thus savings from distinct levels add.

    Equalities between the critical levels cut the remaining offset space
    into strata with fixed savings. Generic levels are unlimited. This works
    for real offsets and does not discretize the swept direction.
    """
    axis: int
    size: int
    probe: int
    events: dict

    def candidates(self, values, base, remaining, spectrum):
        masks = {}
        for row, mask in self.events.items():
            level = -sum(a*x for a, x in zip(row[1:], values[1:])) / row[0]
            masks[level] = masks.get(level, 0) | mask
        costs = {c: (mask & remaining).bit_count() for c, mask in masks.items()}
        generic = (self.probe & remaining).bit_count()
        total = remaining.bit_count() + (self.size - 1)*generic
        other = _group(values[1:], base)

        def place(chosen):
            free = (Fraction(j) for j in count() if j not in masks)
            offsets = tuple(sorted((*chosen, *islice(free, self.size - len(chosen)))))
            return other[:self.axis] + (offsets,) + other[self.axis:]

        for saving, chosen in _discounts(costs, self.size, spectrum).items():
            yield total - saving, lambda selected=chosen: place(selected)


def _prepare(normals, sizes, max_circuits, spectrum):
    """Choose between explicit copies and projecting out one large family."""
    axis = sizes.index(max(sizes))
    k = sizes[axis]
    others = sizes[:axis] + sizes[axis+1:]
    if k >= 4 and k >= 2*max(others):
        rows = (normals[axis],) + normals[:axis] + normals[axis+1:]
        reduced = (1,) + others
        table = _IndependentSets(rows, reduced, max_circuits=max_circuits)
        events = sum(prod(reduced[i] for i in c.indices[1:])
                     for c in table.circuits if c.indices[0] == 0)
        # A minimum with enough slots can take *all* critical levels, so
        # their order and coincidences are irrelevant.
        pairs = comb(events, 2) if spectrum or k < events else 0
        if (table.incidences + pairs <= max_circuits
                and pairs <= (k - 1)*events + comb(k, 2)):
            return table, reduced, (axis, k)
    return _IndependentSets(normals, sizes, max_circuits=max_circuits), sizes, None


def _sweep_forms(table, axis, k, forms, labels, forbidden, spectrum):
    """Keep base circuits and compare the offsets determined by probe circuits."""
    events = {row: mask for row, (_, mask) in forms.items() if row[0]}
    for row in events:
        del forms[row]
    if spectrum or k < len(events):
        for left, right in combinations(events, 2):
            row = _primitive(_eliminate(left, right, 0))
            if row in forbidden or row in forms:
                continue
            forms[row] = (len(labels), 0)
            if k < len(events):
                # Compare all remaining levels. These equations can involve
                # two copies in a family, so do not prune by label order.
                labels.append((0, 0))
            # When every level fits, a collision merely merges selectable
            # savings. A generic splitting permits every old sum by selecting
            # all its parts. Avoid unforced collisions in the witness, without
            # descending into those sections (index == len(labels)).
    return _ParallelSweep(axis, k, table.contains[0][0], events)


def _forms(table, groups):
    """Build labelled circuit equations and break symmetry among parallel copies."""
    n = sum(map(len, groups))
    forms = {}
    labels = []
    for circuit, tail in table.broken_circuits():
        killed = table.tail_mask(circuit, tail)
        first = circuit.indices[0]
        for head in range(len(groups[first])):
            row = [0] * n
            used = required = 0
            for i, j, a in zip(circuit.indices, (head, *tail), circuit.coefficients):
                k = groups[i][j]
                row[k] = a
                used |= 1 << k
                if j:
                    required |= 1 << (k-1)
            forms[tuple(row)] = (len(labels), killed)
            labels.append((used, required))
    return forms, labels


def _offset_strata(normals, sizes, max_circuits, *, spectrum):
    """Visit feasible circuit patterns, up to relabelling within families.

    After imposing a circuit, proportional residual forms give the *same*
    section. Merge their cancellation masks and retain the least index.
    Descend only in increasing order of these indices: for any target flat
    the next equation must be its least not-yet-implied one. Otherwise that
    earlier equation can never be imposed later, even by implication.

    Among relabellings take a pattern preferring vanishing at earlier indices.
    Its next equation can only use the first as-yet unused copy in a family:
    swapping it with an earlier unused copy would improve the pattern without
    touching any previous equations. The ordering in _forms is increasing in
    each individual label. This pruning preserves at least one representative.
    """
    original_sizes = sizes
    table, sizes, projected = _prepare(normals, sizes, max_circuits, spectrum)
    groups = []
    start = 0
    for size in sizes:
        groups.append(range(start, start + size))
        start += size
    forbidden = set()
    for group in groups:
        for i, j in combinations(group, 2):
            row = [0] * start
            row[i], row[j] = 1, -1
            forbidden.add(tuple(row))
    forms, labels = _forms(table, groups)
    sweep = (_sweep_forms(table, *projected, forms, labels, forbidden, spectrum)
             if projected else None)

    def visit(section, after, used, killed):
        yield section.candidates(table.full & ~killed, original_sizes, sweep, spectrum)
        for equation, (index, mask) in section.forms.items():
            if index <= after or index == len(labels):
                continue
            copies, required = labels[index]
            if required & ~used:
                continue
            yield from visit(section.restrict(equation, or_), index, used | copies, killed | mask)

    # Construct the bounded table eagerly so a spectrum request can fail
    # fast before doing any deletion–restriction searches.
    return visit(_Section(forms, forbidden), -1, 0, 0)


def _partitions(n, length, ceiling):
    """Positive parts in nonincreasing order, with no repeated partitions."""
    if length == 1:
        if n <= ceiling:
            yield (n,)
        return
    first = min(ceiling, n-length+1)
    last = (n+length-1) // length
    for m in range(first, last-1, -1):
        for tail in _partitions(n-m, length-1, m):
            yield (m,) + tail


def _gap_section(shape):
    """One offset sum and one signed variable per distinct gap magnitude."""
    # Forbid zero and equal absolute values. A coincident pair of gaps is
    # handled in a partition with fewer parts.
    unit = [tuple(int(i == j) for j in range(len(shape)+1)) for i in range(1, len(shape)+1)]
    forbidden = set(unit)
    for left, right in combinations(unit, 2):
        for sign in (-1, 1):
            forbidden.add(tuple(a + sign*b for a, b in zip(left, right)))
    weights = {}
    for labels in product(*(range(m+1) for m in shape)):
        weights[(1,) + labels] = prod(comb(m, j) for m, j in zip(shape, labels))
    # High multiplicities first tighten the upper bound in the traversal.
    # The stable sort preserves lexicographic order at equal multiplicity.
    ordered = sorted(weights, key=weights.get, reverse=True)
    return _Section({row: (i, weights[row]) for i, row in enumerate(ordered)}, forbidden)


def _two_plane_strata(normals, counts, max_circuits):
    """A single circuit with one or two planes in each direction.

    After multiplying offsets by the circuit coefficients, a concurrent
    tuple is a subset sum of the pair differences with a common target.
    All directions can be permuted at this stage. Partition the differences
    by equal absolute value, counting the labelled subsets by binomials.
    """
    n = counts.count(2)
    if 2**n + n > max_circuits:
        raise _TableLimit(f"more than max_circuits={max_circuits} labelled circuits")
    relation = _circuit_relation(normals)
    generic = prod(m+1 for m in counts) - 2**n
    seen = set()
    missing = 0

    def realize(section, shape):
        base, *gaps = section.coordinates(len(shape)+1)
        steps = (gap for gap, m in zip(gaps, shape) for _ in range(m))
        groups = []
        for a, m in zip(relation, counts):
            x = base/a
            groups.append(tuple(sorted((x, x + next(steps)/a))) if m == 2 else (x,))
            base = ZERO
        return tuple(groups)

    def visit(shape, section, after, hits):
        nonlocal missing
        yield ((generic - hits, lambda: realize(section, shape)),)
        seen.add(hits)
        while missing in seen:
            missing += 1
        # An earlier equation cannot become true below this node: before
        # that happens it would have merged with the chosen equation and
        # supplied its smaller index. Only later weights can still contribute.
        upper = hits + sum(w for i, w in section.forms.values() if i > after)
        for equation, (i, weight) in section.forms.items():
            if i <= after:
                continue
            if upper < missing:
                break
            upper -= weight
            if after < 0 and any(2*j > m for j, m in zip(equation[1:], shape)):
                # Reversing this gap exchanges j and m-j. It leaves all
                # weights invariant and gives an earlier first equation.
                continue
            yield from visit(shape, section.restrict(equation, add), i, hits + weight)

    def traverse():
        for length in range(1, n+1):
            # Keep one of each distinct gap and allow the rest to vary
            # independently. Even this relaxed bound can close all later cases.
            if subset_sum_capacity((n-length+1,) + (1,)*(length-1)) < missing:
                break
            for shape in _partitions(n, length, n):
                if subset_sum_capacity(shape) < missing:
                    continue
                yield from visit(shape, _gap_section(shape), -1, 0)

    return traverse()
