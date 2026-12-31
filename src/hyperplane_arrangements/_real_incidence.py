"""Sign-invariant cylindrical cells for real incidence equations.

For a closed condition one must keep *all* dimensions, including isolated
points. Make the projection finite for each nonvertical hypersurface at
each stage by a rational shear. Then sections over a base cell have unique
finite limits on every incident cell. Derivative signs identify the limits
without numeric continuation. This is more expensive than _real_open.
"""
from bisect import bisect_left
from itertools import combinations, count

from sage.matrix.constructor import matrix
from sage.rings.rational_field import QQ
from sage.sets.disjoint_set import DisjointSet

from ._real_open import _Stack
from ._real_plane import _gaps
from .lattice_realization import _open_factors


def _shear(polys, xs, k):
    """Make every nonvertical polynomial monic up to a constant."""
    x = xs[k]
    if all(f.degree(x) == 0 or f.coefficient({x: f.degree(x)}).is_constant()
           for f in polys):
        return {}
    # Choose a rational direction outside the union of the leading cones.
    forms = [f.homogeneous_components()[f.total_degree()].subs({x: 1}) for f in polys]
    change = {}
    for y in xs[:k]:
        for c in count():
            trial = [h.subs({y: c}) for h in forms]
            if all(trial):
                forms = trial
                if c:
                    change[y] = y + c*x
                break
    return change


def _prepare(ring, polynomials, limit):
    xs = ring.gens()
    levels = [None]*len(xs)
    original = list(xs)
    for k in reversed(range(len(xs))):
        x = xs[k]
        factors = _open_factors(f for f in polynomials if f and not f.is_constant())
        if not k:
            # Over the unique zero-coordinate base no section can collide.
            levels[k] = factors
            break
        change = _shear(factors, xs, k)
        if change:
            factors = tuple(f.subs(change) for f in factors)
            original = [f.subs(change) for f in original]
            for i in range(k+1, len(xs)):
                levels[i] = tuple(f.subs(change) for f in levels[i])
        vertical = []
        lifting = {}
        for f in factors:
            if not f.degree(x):
                vertical.append(f)
            while f.degree(x) > 0:
                f = f * (~f.lc())
                lifting[f] = None
                f = f.derivative(x)
        levels[k] = tuple(lifting)
        # Derivatives are separate curves, so pairs also detect multiple
        # roots. The first nonzero subresultant of index j has degree j.
        # Its leading coefficient suffices to detect the gcd degree.
        polynomials = vertical
        if len(lifting) > limit:
            raise ValueError("projection exceeds max_cells")
        for a, b in combinations(lifting, 2):
            for h in a.subresultants(b, x):
                polynomials.append(h.coefficient({x: h.degree(x)}))
    change = matrix(QQ, [[f.monomial_coefficient(x) for x in xs] for f in original])
    return levels, change


def _apply(M, point):
    return tuple(sum(a*b for a, b in zip(row, point) if a) for row in M.rows())


def _signatures(polys, x, point):
    """Derivative signs for each section through this sample."""
    signatures = {}
    for i, f in enumerate(polys):
        if not f(*point):
            signs = []
            while f.degree(x) > 1:
                f = f.derivative(x)
                signs.append(f(*point).sign())
            signatures[i] = tuple(signs)
    return signatures


def _limit(signature, targets):
    """Identify a section's limit in the stack over an incident cell.

    Roots stay bounded since the leading coefficient is constant. Every
    limit must be a root with weakly compatible derivative signs. Two
    different roots cannot both qualify: take the highest derivative
    with a zero strictly between them (Rolle). It is strictly monotone
    there, so its endpoint signs are opposite and nonzero. A derivative
    vanishing identically on the source section must vanish in the limit.
    """
    i = next(iter(signature))
    signs = signature[i]
    candidates = [j for j, target in enumerate(targets) if i in target and
                  all(b == 0 or a == b for a, b in zip(signs, target[i]))]
    if len(candidates) != 1:
        raise ArithmeticError("inconsistent section limits in real decomposition")
    return 2*candidates[0]+1


def _closures(stacks, incidence, budget):
    """Enumerate all cells B in the closure of A, including A itself."""
    for i, j in incidence:
        start, above = stacks[i]
        end, below = stacks[j]
        mapped = (range(1, 2*len(above), 2) if i == j else
                  (_limit(s, below) for s in above))
        limits = [-1, *mapped, 2*len(below)+1]
        # A graph closes onto its limiting graph. A gap closes onto the
        # full interval between its limits, even when that is a singleton.
        for k in range(2*len(above)+1):
            lo = max(0, limits[(k+1)//2])
            hi = min(2*len(below), limits[k//2+1])
            budget -= hi-lo+1
            if budget < 0:
                raise ValueError("real closure incidence enumeration exceeds max_cells")
            for h in range(lo, hi+1):
                yield start+k, end+h


def incidence_cells(ring, equations, opened, *, max_cells):
    """Compute exact real components, including lower-dimensional contacts."""
    levels, change = _prepare(ring, (*equations, *opened), max_cells)
    inverse = change.inverse()
    cells = [()]
    incidence = [(0, 0)]
    stacks = []
    for k, polys in enumerate(levels):
        stack = _Stack(polys, ring, k)
        stacks.append(stack)
        next_cells = []
        signatures = []
        for base in cells:
            roots = stack.roots(base)
            if len(next_cells) + 2*len(roots)+1 > max_cells:
                raise ValueError("real incidence decomposition exceeds max_cells")
            start = len(next_cells)
            stack.offsets.append(start)
            sections = []
            for j, gap in enumerate(_gaps(roots)):
                next_cells.append((*base, gap))
                if j < len(roots):
                    p = (*base, roots[j])
                    next_cells.append(p)
                    sections.append(_signatures(polys, ring.gen(k), p+stack.padding[1:]) if k else None)
            signatures.append((start, sections))
        cells = next_cells
        incidence = _closures(signatures, incidence, max_cells)

    points = {}
    for i, sample in enumerate(cells):
        p = _apply(change, sample)
        if not any(f(*p) for f in equations) and all(f(*p) for f in opened):
            points[i] = p
    graph = DisjointSet(len(cells))
    for i, j in incidence:
        if i in points and j in points:
            graph.union(i, j)
    indices = {}
    samples = []
    for i, p in points.items():
        if graph.find(i) not in indices:
            indices[graph.find(i)] = len(samples)
            samples.append(p)

    def locate(point):
        p = _apply(inverse, point)
        i = 0
        for k, stack in enumerate(stacks):
            roots = stack.roots(p[:k])
            j = bisect_left(roots, p[k])
            i = stack.offsets[i] + 2*j + int(j < len(roots) and roots[j] == p[k])
        if i not in points:
            raise ValueError("point outside real incidence locus")
        return indices[graph.find(i)]

    return tuple(samples), locate
