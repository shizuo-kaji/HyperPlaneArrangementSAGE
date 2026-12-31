"""Exact connected components of a plane realization chart over QQ.

Project the union of all incidence and exclusion curves onto the first
coordinate. Away from the projected critical values, their real branches
are continuous, disjoint graphs, ordered by height. A stack of sections
and open sectors in each strip or critical fiber gives sign-invariant
cells. Connect the admissible ones through *admissible* boundary cells,
including points where several branches merge or an entire sector closes.
Each adjacency joins two connected cells, one touching the closure of the
other. Conversely a union of graph components is relatively closed, since
the decomposition is finite and every allowed boundary contact was joined.
"""
from bisect import bisect_left
from itertools import combinations, groupby
from operator import index

from sage.rings.infinity import infinity
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA
from sage.rings.rational_field import QQ


def _between(a, b):
    """A rational strictly inside an interval with optional infinite ends."""
    if not a < b:
        raise ArithmeticError("non-increasing root sequence")
    if a == -infinity:
        return QQ.zero() if b == infinity else QQ(b.ceil() - 1)
    if b == infinity:
        return QQ(a.floor() + 1)
    d = 1
    while True:
        sample = QQ((a*d).floor() + 1) / d
        if sample < b:
            return sample
        d = max(2, d*d)


def _gaps(roots):
    return tuple(_between(a, b) for a, b in zip((-infinity, *roots), (*roots, infinity)))


def _factors(equations, exclusions):
    """Assign each curve bits for the equations it satisfies or violates."""
    # A factor of any exclusion sets a single extra, forbidden bit.
    allowed = (1 << len(equations)) - 1
    masks = {}
    for i, f in enumerate((*equations, *exclusions)):
        bit = 1 << min(i, len(equations))
        for g, _ in f.factor():
            g = g * (~g.lc())
            masks[g] = masks.get(g, 0) | bit
    return masks, allowed


def _projection(curves, y):
    """Fix degrees, simple roots and the ordering between distinct curves."""
    for f in curves:
        d = f.degree(y)
        yield f.coefficient({y: d})
        if d > 1:
            yield f.discriminant(y)
    for f, g in combinations((p for p in curves if p.degree(y)), 2):
        yield f.resultant(g, y)


def _roots(polys):
    """Collect distinct real roots of nonzero polynomials in x."""
    found = []
    seen = set()
    for p in polys:
        if not p:
            raise ArithmeticError("identically zero projection polynomial")
        if not p.is_constant():
            p = p.univariate_polynomial().monic()
            if p not in seen:
                seen.add(p)
                found.extend(p.roots(AA, multiplicities=False))
    return tuple(x for x, _ in groupby(sorted(found)))


def _fiber(curves, x):
    """Ordered real roots and vanishing masks for sections and sectors."""
    field = x.parent()
    ring = PolynomialRing(field, "z")
    vertical = 0
    events = []
    for coeffs, mask in curves:
        p = ring([c(x) for c in coeffs])
        if not p:
            vertical |= mask
        elif p.degree() == 1:
            events.append((-p[0]/p[1], mask))
        elif p.degree() > 1:
            events.extend((r, mask) for r in p.roots(AA, multiplicities=False))
    roots = []
    masks = [vertical]
    for r, group in groupby(sorted(events), key=lambda e: e[0]):
        bits = vertical
        for _, mask in group:
            bits |= mask
        roots.append(r)
        masks.extend((bits, vertical))
    return tuple(roots), masks


def _limits(curves, a, b, roots, crossings, cuts):
    """Limit of each section in the strip sampled at b, approaching a.

    The cluster set of a continuous section in the extended real line is
    connected. Its only possible finite limits are roots on the critical
    fiber: a nonvertical QQ-irreducible cannot specialize identically to
    zero, since then all its coefficients would share a factor in QQ[x].
    Rational horizontal cuts separate these roots and the two infinities.
    Choose a vertical sample with no crossing of any cut between it and a.
    """
    i = bisect_left(crossings, a)
    if b < a and i and b <= crossings[i-1]:
        roots, _ = _fiber(curves, _between(crossings[i-1], a))
    elif b > a and i < len(crossings) and b >= crossings[i]:
        roots, _ = _fiber(curves, _between(a, crossings[i]))
    # Section j on the critical fiber is cell 2*j+1. The two infinities
    # are outside that stack, with indices -1 and 2*len(critical_roots)+1.
    return [-1, *(2*bisect_left(cuts, r)-1 for r in roots), 2*len(cuts)-1]


def plane_cells(ring, equations, open_conditions, *, max_cells):
    """Return one sample per connected component and an exact point locator.

    The budget is for all sections and sectors, including excluded cells.
    The returned locator takes an exact real pair and returns a zero-based
    component index. A point off the locus raises ValueError.
    """
    budget = index(max_cells)
    equations = tuple(ring(f) for f in equations if f)
    open_conditions = tuple(map(ring, open_conditions))
    if any(not f for f in open_conditions) or any(f.is_constant() for f in equations):
        def empty(point):
            raise ValueError("point outside the real locus")
        return (), empty
    _, y = ring.gens()
    masks, allowed = _factors(equations, open_conditions)
    curves = [(p.polynomial(y).list(), m) for p, m in masks.items()]
    critical = _roots(_projection(masks, y))
    if 2*len(critical)+1 > budget:
        raise ValueError("real plane decomposition exceeds max_cells")
    samples = _gaps(critical)
    points = []
    parents = []

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        if i is not None and j is not None:
            parents[find(i)] = find(j)

    stacks = []
    for i in range(2*len(critical)+1):
        x = critical[i//2] if i % 2 else samples[i//2]
        roots, bits = _fiber(curves, x)
        budget -= len(bits)
        if budget < 0:
            raise ValueError("real plane decomposition exceeds max_cells")
        cells = [None]*len(bits)
        for j, mask in enumerate(bits):
            if mask == allowed:
                h = j//2
                z = roots[h] if j % 2 else _between(
                    roots[h-1] if h else -infinity, roots[h] if h < len(roots) else infinity)
                cells[j] = len(points)
                parents.append(len(points))
                points.append((x, z))
                if j:
                    join(cells[j-1], cells[j])
        stacks.append((x, roots, cells))

    for i in range(1, len(stacks), 2):
        a, roots, cells = stacks[i]
        if all(c is None for c in cells):
            continue
        cuts = _gaps(roots)
        crossings = _roots(p.subs({y: c}) for p in masks if p.degree(y) for c in cuts)
        for k in (i-1, i+1):
            b, sections, neighbors = stacks[k]
            limits = _limits(curves, a, b, sections, crossings, cuts)
            # A sector closes onto the entire interval between its two
            # limiting sections, even when both approach the same point.
            for j, node in enumerate(neighbors):
                if node is None:
                    continue
                lo = max(0, limits[(j+1)//2])
                hi = min(len(cells)-1, limits[j//2+1])
                for h in range(lo, hi+1):
                    join(node, cells[h])

    labels = {}
    representatives = []
    for i, p in enumerate(points):
        root = find(i)
        if root not in labels:
            labels[root] = len(representatives)
            representatives.append(p)

    def locate(point):
        x, z = map(AA, point)
        i = bisect_left(critical, x)
        on_wall = i < len(critical) and x == critical[i]
        sample, roots, cells = stacks[2*i + int(on_wall)]
        if x != sample:
            roots, _ = _fiber(curves, x)
        j = bisect_left(roots, z)
        node = cells[2*j + int(j < len(roots) and z == roots[j])]
        if node is None:
            raise ValueError("point outside the real locus")
        return labels[find(node)]

    return tuple(representatives), locate
