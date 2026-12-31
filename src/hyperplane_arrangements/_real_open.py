"""Connectivity of an open real chart by cylindrical decomposition.

Keep only sectors of full dimension and the faces of codimension one.
An open connected subset of R^n remains path connected after removing a
finite union of semialgebraic sets of codimension at least two (perturb a
polygonal path). This shortcut would be incorrect for incidence equations.
"""
from bisect import bisect_left
from itertools import combinations, groupby, product

from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA
from sage.rings.rational_field import QQ
from sage.structure.element import parent

from ._real_plane import _gaps
from .lattice_realization import _open_factors


def _coefficients(f, x):
    return tuple(f.coefficient({x: k}) for k in range(f.degree(x) + 1))


def _projection(polys, x):
    """Control specialization of degrees, multiple roots and common roots.

    On a sign-invariant base cell use the truncation at the actual degree
    of each polynomial. The first nonzero subresultant fixes the gcd
    degree, both with the derivative and between pairs. Thus distinct
    roots stay distinct except for persistent coincidences.
    """
    def reducta(f):
        truncated = f.parent().zero()
        for i, c in enumerate(_coefficients(f, x)):
            if c:
                truncated += c*x**i
                if i:
                    yield truncated

    def project():
        lists = []
        for f in polys:
            yield from _coefficients(f, x)
            if f.degree(x) > 0:
                choices = tuple(reducta(f))
                lists.append(choices)
                for g in choices:
                    if g.degree(x) > 1:
                        for h in g.subresultants(g.derivative(x), x):
                            yield from _coefficients(h, x)
        for left, right in combinations(lists, 2):
            for f, g in product(left, right):
                if f.degree(x) == g.degree(x) == 1:
                    yield f.derivative(x)*g - g.derivative(x)*f
                else:
                    for h in f.subresultants(g, x):
                        yield from _coefficients(h, x)

    return _open_factors(p for p in project() if p and not p.is_constant())


def _roots(coeffs):
    degree = len(coeffs)-1
    while degree > 0 and not coeffs[degree]:
        degree -= 1
    if degree <= 0:
        return ()
    if degree == 1:
        return (-coeffs[0] / coeffs[1],)
    K = AA if any(c.parent() == AA for c in coeffs) else QQ
    return PolynomialRing(K, 'z')(list(coeffs)).roots(AA, multiplicities=False)


def _step(polys, point, direction):
    """A certified punctured interval around 0, along a transverse line."""
    K = AA if any(parent(a) == AA for a in point) else QQ
    R = PolynomialRing(K, 's')
    t = R.gen()
    specialize = polys[0].parent().hom(
        [a + t*b for a, b in zip(point, direction)], R)
    # The reciprocal Cauchy bound after removing all powers of s.
    bound = K.one()
    for f in polys:
        g = specialize(f)
        if not g:
            raise ArithmeticError("direction lies in a projection wall")
        c = g.list()[g.valuation():]
        if len(c) > 1:
            bound = max(bound, 1 + max(abs(b) for b in c[1:]) / abs(c[0]))
    return QQ.one() / (bound.ceil() + 1)


class _Stack:
    """Projection factors for one coordinate and offsets into its sectors."""

    def __init__(self, polys, ring, axis):
        x = ring.gen(axis)
        self.padding = (QQ.zero(),) * (ring.ngens() - axis)
        self.vertical = tuple(f for f in polys if not f.degree(x))
        self.fibers = tuple(_coefficients(f, x) for f in polys if f.degree(x))
        self.linear = all(len(c) == 2 for c in self.fibers)
        self.offsets = []
        self.leading = []

    def roots(self, base):
        args = base + self.padding
        roots = []
        for coeffs in self.fibers:
            roots.extend(_roots(tuple(c(*args) for c in coeffs)))
        # Equal QQ and AA values need not have equal hashes in Sage.
        return [a for a, _ in groupby(sorted(roots))]

    def add(self, base, offset):
        self.offsets.append(offset)
        if self.linear:
            args = base + self.padding
            self.leading.append(tuple(c(*args) > 0 for _, c in self.fibers))

    def neighbors(self, base, height, axis, sides, polys):
        """Lift the two sectors adjacent to a face in the base.

        For linear fibers the side of every root follows from the sign at
        the face and the leading sign inside the neighboring base sector.
        For higher degrees use an exact displacement in the face normal.
        """
        if self.linear:
            args = base + self.padding
            values = [c(*args) + height*a(*args) for c, a in self.fibers]
            if all(values):
                signs = tuple(v > 0 for v in values)
                return tuple(self.offsets[i] + sum(a == b for a, b in
                             zip(signs, self.leading[i])) for i in sides)
        n = len(base) + len(self.padding)
        point = (*base, height, *self.padding[1:])
        direction = tuple(int(j == axis) for j in range(n))
        eps = _step(polys, point, direction)
        lifted = []
        for i, h in zip(sides, (-eps, eps)):
            near = (*base[:axis], base[axis]+h, *base[axis+1:])
            lifted.append(self.offsets[i] + bisect_left(self.roots(near), height))
        return tuple(lifted)


def open_cells(ring, open_conditions, *, max_cells):
    """Return rational samples and a locator for an open subset of R^n."""
    levels = [tuple(open_conditions)]
    for x in reversed(ring.gens()[1:]):
        levels.append(_projection(levels[-1], x))
    levels.reverse()
    cells = [()]
    faces = []
    stacks = []
    all_polys = {}
    for k, level in enumerate(levels):
        all_polys.update(dict.fromkeys(level))
        stack = _Stack(level, ring, k)
        stacks.append(stack)
        top = k + 1 == len(levels)
        lifted, walls = [], []

        def budget():
            if len(lifted) + len(walls) > max_cells:
                raise ValueError("cylindrical decomposition exceeds max_cells")

        for base in cells:
            start = len(lifted)
            stack.add(base, start)
            roots = stack.roots(base)
            lifted.extend((*base, t) for t in _gaps(roots))
            # Every root section on the top floor is forbidden.
            if not top:
                walls.extend(((*base, t), k, (start+j, start+j+1))
                             for j, t in enumerate(roots))
            budget()
        for base, axis, sides in faces:
            if top and any(not f(*(base + stack.padding)) for f in stack.vertical):
                continue
            for t in _gaps(stack.roots(base)):
                point = (*base, t)
                if top and not all(f(*point) for f in level):
                    continue
                pair = stack.neighbors(base, t, axis, sides, tuple(all_polys))
                walls.append((point, axis, pair))
                budget()
        cells, faces = lifted, walls

    parent = list(range(len(cells)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, _, (i, j) in faces:
        parent[root(i)] = root(j)
    indices = {}
    samples = []
    for i, point in enumerate(cells):
        if root(i) not in indices:
            indices[root(i)] = len(samples)
            samples.append(point)

    def locate(point):
        if any(not f(*point) for f in open_conditions):
            raise ValueError("point violates an open condition")
        if any(not f(*point) for f in all_polys):
            # On an auxiliary wall, move inside the same open component.
            direction = tuple(b-a for a, b in zip(point, samples[0]))
            eps = _step(tuple(all_polys), point, direction)
            point = tuple(a + eps*b for a, b in zip(point, direction))
        i = 0
        for k, stack in enumerate(stacks):
            i = stack.offsets[i] + bisect_left(stack.roots(point[:k]), point[k])
        return indices[root(i)]

    return tuple(samples), locate
