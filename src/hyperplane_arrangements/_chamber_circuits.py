"""Counting many affine arrangements with the same rational directions.

Give the planes a total order, keeping each parallel family together. In the
subset expansion of the characteristic polynomial, pair consistent subsets
by toggling the *last* plane implied by the selected later planes, if any.
This preserves the intersection and changes the sign. The unpaired subsets
are independent, each contributing one chamber. A subset is paired exactly
when it contains the tail of a consistent circuit (all but its first plane).

One bit per independent subset makes both finite-pool sweeps and searches in
the real offset space inexpensive. Bit masks are local to a single search.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import lcm, prod

from .chambers import _pivot, _primitive, _reduce


class _TableLimit(ValueError):
    """The precomputed incidence table would exceed its space budget."""


@dataclass(frozen=True)
class _Circuit:
    indices: tuple[int, ...]
    coefficients: tuple[int, ...]


def _direction_subsets(normals):
    """Yield independent supports and minimal dependencies in increasing order.

    Appended identity columns track the combination of input rows. When a row
    reduces to zero, report it only if every selected index occurs in its
    relation. All other dependent extensions can be discarded.
    """
    d, n = len(normals[0]), len(normals)
    rows = [a + tuple(int(i == j) for j in range(n)) for i, a in enumerate(normals)]

    def visit(start, indices, basis):
        yield indices, None
        for i in range(start, n):
            reduced = _reduce(basis, rows[i])
            support = indices + (i,)
            if any(reduced[:d]):
                # The earlier pivots have already been eliminated, so forward
                # echelon form suffices here.
                extra = (_pivot(reduced), _primitive(reduced))
                yield from visit(i + 1, support, basis + (extra,))
            else:
                coefficients = tuple(reduced[d+j] for j in support)
                if all(coefficients):
                    yield support, _primitive(coefficients)

    yield from visit(0, (), ())


class _IndependentSets:
    """Index independent plane sets and all the circuits that can cancel them."""

    def __init__(self, normals, sizes, *, max_circuits):
        # Allocate only after the dimension and memory checks. Pool searches
        # can fall back to direct counts when this representation is large.
        planes = sum(sizes)
        if planes > 4096 or len(normals) > 128:
            raise _TableLimit("too many planes for the independent-set table")
        self.circuits = []
        supports = []
        count = 0
        incidences = sum(m * (m-1) // 2 for m in sizes)
        if incidences > max_circuits:
            raise _TableLimit(f"more than max_circuits={max_circuits} labelled circuits")
        for indices, relation in _direction_subsets(normals):
            size = prod(sizes[i] for i in indices)
            if relation is None:
                supports.append(indices)
                count += size
                if count > 250_000 or count * planes > 64_000_000:
                    raise _TableLimit("independent-set table too large")
            else:
                self.circuits.append(_Circuit(indices, relation))
                incidences += size
                if incidences > max_circuits:
                    raise _TableLimit(f"more than max_circuits={max_circuits} labelled circuits")

        self.incidences = incidences
        self.total = count
        self.full = (1 << count) - 1
        # Build in mutable bytes: extending a Python int one bit at a time
        # would repeatedly copy the whole bit vector.
        width = (count + 7) // 8
        bits = [[bytearray(width) for _ in range(m)] for m in sizes]
        bit = 0
        for support in supports:
            for labels in product(*(bits[i] for i in support)):
                byte, shift = divmod(bit, 8)
                for mask in labels:
                    mask[byte] |= 1 << shift
                bit += 1
        self.contains = [[int.from_bytes(b, "little") for b in group] for group in bits]

    def broken_circuits(self):
        """Yield direction circuits and choices of labels on their tails."""
        for circuit in self.circuits:
            tail = circuit.indices[1:]
            for labels in product(*(range(len(self.contains[i])) for i in tail)):
                yield circuit, labels

    def tail_mask(self, circuit, labels):
        """Sets containing this tail. Pool searches only need tails with a hit."""
        mask = self.full
        for i, j in zip(circuit.indices[1:], labels):
            mask &= self.contains[i][j]
        return mask


def _pool_masks(normals, choices):
    """For each family choice, the subsets it permits in the full pool.

    A selected plane forbids every broken circuit that it completes. An
    unselected plane forbids every subset containing that plane itself.
    """
    pools = [tuple(dict.fromkeys(x for group in options for x in group)) for options in choices]
    sizes = tuple(map(len, pools))
    table = _IndependentSets(normals, sizes, max_circuits=250_000)
    if table.total * sum(map(len, choices)) > 128_000_000:
        raise _TableLimit("too many pool masks")
    # The table can be narrow even when it would require millions of
    # full-width intersections. Bound the work as well as the storage.
    work = sum(len(c.indices[1:]) * prod(sizes[i] for i in c.indices[1:])
               for c in table.circuits)
    if table.total * work > 2_000_000_000:
        raise _TableLimit("too many circuit mask intersections")
    # Clear one common denominator so the circuit tests are integer lookups.
    scale = lcm(*(x.denominator for pool in pools for x in pool))
    values = [[x.numerator * (scale // x.denominator) for x in pool] for pool in pools]
    index = [{c: j for j, c in enumerate(pool)} for pool in values]
    forbidden = [[0] * len(pool) for pool in pools]
    for circuit, labels in table.broken_circuits():
        i, *tail = circuit.indices
        a, *coefficients = circuit.coefficients
        rhs = -sum(k * values[h][j] for h, j, k in zip(tail, labels, coefficients))
        c, remainder = divmod(rhs, a)
        if not remainder and c in index[i]:
            forbidden[i][index[i][c]] |= table.tail_mask(circuit, labels)

    result = []
    for i, options in enumerate(choices):
        by_value = dict(zip(pools[i], zip(table.contains[i], forbidden[i])))
        # A set contains at most one plane per family, so these masks are disjoint.
        absent = table.full ^ sum(table.contains[i])
        masks = []
        for group in options:
            allowed, killed = absent, 0
            for c in group:
                contains, forbids = by_value[c]
                allowed |= contains
                killed |= forbids
            masks.append(allowed & ~killed)
        result.append(masks)
    return table.full, result
