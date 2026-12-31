"""Exact connected components of an open subset of a complex variety.

Each surviving geometric irreducible component is path connected. Join
two vertices when the corresponding components meet on the open locus.
We keep conjugate components together during elimination: the Gröbner
bases are all over QQ, even for intersections involving two extensions.
"""

from itertools import combinations_with_replacement, count, product
from math import gcd
from subprocess import run

from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import QQbar
from sage.rings.rational_field import QQ
from sage.sets.disjoint_set import DisjointSet

from .lattice_realization import _isolated_points


def _absolute_equations(prime, T):
    """Run absPrimdecGTZ without a pseudo-terminal or a shared current ring.

    Singular stores the result in the newly created ring. Export each
    term as a rational coefficient and exponents in that ring's order.
    The input ring is always our internal QQ[u0,...], never user names.
    """
    names = ",".join(prime.ring().variable_names())
    generators = ",".join(map(str, prime.gens()))
    program = f"""
LIB "primdec.lib";
ring R=0,({names}),dp;
ideal I={generators};
def S=absPrimdecGTZ(I);
setring S;
print("BEGIN "+varstr(basering));
print(string(size(absolute_primes))+" "+string(absolute_primes[1][2]));
ideal J=absolute_primes[1][1];
int i;
poly term;
for (i=1; i<=size(J); i++)
{{
    term=J[i];
    print("P");
    while (term!=0)
    {{
        print(string(leadcoef(term))+" "+string(leadexp(term)));
        term=term-lead(term);
    }}
}}
print("END");
quit;
"""
    result = run(["Singular", "-q", "-t", "--no-rc", "--no-shell"],
                 input=program, capture_output=True, encoding="utf-8", check=True)
    lines = iter(result.stdout.splitlines())
    try:
        variables = next(s[6:] for s in lines if s.startswith("BEGIN "))
        if variables.rsplit(",", 1)[0] != names:
            raise ValueError("unexpected variable order")
        orbits, degree = map(int, next(lines).split())
        if orbits != 1:
            raise ValueError("expected a single absolute orbit")
        equations = []
        for line in lines:
            if line == "END" and equations:
                return tuple(T(f) for f in equations), degree
            if line == "P":
                equations.append({})
            else:
                scalar, powers = line.split()
                equations[-1][tuple(map(int, powers.split(",")))] = QQ(scalar)
        raise ValueError("incomplete output")
    except (ValueError, StopIteration, IndexError, TypeError) as exc:
        details = (result.stderr or result.stdout)[-500:]
        raise ArithmeticError(f"Singular absolute decomposition failed\n{details}") from exc


def _absolute_class(prime, T, budget):
    """Encode a Galois orbit by a rational ideal J(x,t) and roots of h(t).

    A minimal prime over QQ has just one orbit. Specializing the last
    coordinate to a root gives the equations of one geometric component.
    """
    if budget < 1:
        raise ValueError("absolute components exceed max_cells")
    R = prime.ring()
    t = T.gens()[-1]
    lift = R.hom(list(T.gens()[:-1]), T)
    extended = T.ideal([lift(f) for f in prime.gens()])
    # A reduced Gröbner basis with variable leading terms describes a
    # polynomial graph over the remaining variables, hence is absolute.
    if all(not f or f.lm().total_degree() == 1 for f in prime.groebner_basis()):
        return extended + T.ideal(t), (QQbar.zero(),)

    equations, degree = _absolute_equations(prime, T)
    if equations[0].variables() != (t,):
        raise ArithmeticError("missing defining polynomial in absolute decomposition")
    h = equations[0].univariate_polynomial()
    J = T.ideal(equations)
    # The projection is finite since h is monic up to a scalar. Its
    # image must recover the entire rational prime, including all fibers.
    if (h.degree() != degree or not h.is_irreducible()
            or J.elimination_ideal([t]) != extended or not J.is_prime()):
        raise ArithmeticError("inconsistent absolute decomposition")
    if degree > budget:
        raise ValueError("absolute components exceed max_cells")
    roots = tuple(h.roots(QQbar, multiplicities=False))
    if len(roots) != degree:
        raise ArithmeticError("an absolute conjugate is missing")
    return J, roots


def _on_open(ideal, opened):
    """Closure after removing forbidden divisors, or None for the empty set."""
    if ideal.is_one():
        return None
    for g in opened:
        remainder = ideal.reduce(g)
        if not remainder:
            return None
        if not remainder.is_constant():
            ideal = ideal.saturation(ideal.ring().ideal(remainder))[0]
            if ideal.is_one():
                return None
    return ideal


def _intersections(left, right, opened, same):
    """Yield all intersecting pairs of conjugate indices from one elimination.

    A projection of an affine variety is generally only constructible.
    Here its values lie in a *finite* set of root pairs, so taking the
    closure after deleting forbidden divisors adds no parameter pairs.
    """
    I, roots = left
    J, others = right
    T = I.ring()
    V = PolynomialRing(QQ, "u", T.ngens() + 1)
    *xs, a, b = V.gens()
    first, second = T.hom([*xs, a], V), T.hom([*xs, b], V)
    meeting = V.ideal([first(f) for f in I.gens()] + [second(f) for f in J.gens()])
    excluded = [a-b] if same else []
    meeting = _on_open(meeting, excluded + list(map(first, opened)))
    if meeting is None:
        return
    # Coprime extension degrees force the compositum to have product
    # degree. All pairs are then conjugate, so one meeting implies all.
    if gcd(len(roots), len(others)) == 1:
        yield from product(range(len(roots)), range(len(others)))
        return
    conditions = meeting.elimination_ideal(xs).gens()
    zeros = [QQbar.zero()]*len(xs)
    for i, alpha in enumerate(roots):
        for j, beta in enumerate(others):
            if same and i >= j:
                continue
            if all(not f(*zeros, alpha, beta) for f in conditions):
                yield i, j


def _witnesses(orbit, opened):
    """Cut down to a finite nonempty slice over QQ, then lift every root.

    A variable with no pure power in the initial ideal has dense image
    on the line. The image on the open locus is cofinite, so the search
    for a rational slice terminates. Each cut fixes another coordinate.
    A nonempty rational slice meets every conjugate by Galois symmetry.
    """
    ideal, roots = orbit
    T = ideal.ring()
    while ideal.dimension() > 0:
        constrained = {f.lm().variables()[0] for f in ideal.groebner_basis()
                       if f and len(f.lm().variables()) == 1}
        x = next(x for x in T.gens() if x not in constrained)
        for c in count(2):
            restricted = _on_open(ideal + T.ideal(x-c), opened)
            if restricted is not None:
                ideal = restricted
                break
    points = {}
    for p in _isolated_points(ideal, QQbar):
        if all(g(*p) for g in opened):
            points.setdefault(p[-1], p[:-1])
    if set(points) != set(roots):
        raise ArithmeticError("failed to find representatives of every conjugate")
    return tuple(points[t] for t in roots)


def complex_cells(ring, equations, open_conditions, *, max_cells, count_only=False):
    """Return representatives and a component locator in complex topology.

    The budget counts surviving geometric irreducible components before
    joining them. Inputs are polynomials over QQ in a common chart. With
    count_only, return an integer without computing any witness slices.
    """
    n = ring.ngens()
    if not n:
        valid = not any(equations) and all(open_conditions)
        if valid and max_cells < 1:
            raise ValueError("absolute components exceed max_cells")
        if count_only:
            return int(valid)

        def constant(point):
            if not valid or tuple(point):
                raise ValueError("point is outside the chart")
            return 0

        return (((),) if valid else ()), constant

    # Internal names avoid collisions with Singular's own auxiliary names.
    R = PolynomialRing(QQ, "u", n)
    convert = ring.hom(list(R.gens()), R)
    ideal = R.ideal(list(map(convert, equations)))
    opens = tuple(map(convert, open_conditions))
    T = PolynomialRing(QQ, "u", n+1)
    lift = R.hom(list(T.gens()[:-1]), T)
    opened = tuple(map(lift, opens))
    orbits = []
    offsets = []
    size = 0
    if not ideal.is_one():
        primes = ideal.minimal_associated_primes()
        if not primes:
            raise ArithmeticError("no minimal primes for a proper ideal")
        for prime in primes:
            # Each forbidden divisor is rational, hence contains all or
            # none of a rational prime's conjugates as whole components.
            if any(g in prime for g in opens):
                continue
            orbit = _absolute_class(prime, T, max_cells - size)
            offsets.append(size)
            size += len(orbit[1])
            orbits.append(orbit)

    graph = DisjointSet(size)
    for i, j in combinations_with_replacement(range(len(orbits)), 2):
        if graph.number_of_subsets() == 1:
            break
        if i == j and len(orbits[i][1]) == 1:
            continue
        for a, b in _intersections(orbits[i], orbits[j], opened, i == j):
            graph.union(offsets[i]+a, offsets[j]+b)
            if graph.number_of_subsets() == 1:
                break
    if count_only:
        return graph.number_of_subsets()

    numbers = {}
    representatives = []
    for offset, orbit in zip(offsets, orbits):
        samples = None
        for i in range(len(orbit[1])):
            component = graph.find(offset+i)
            if component not in numbers:
                if samples is None:
                    samples = _witnesses(orbit, opened)
                numbers[component] = len(representatives)
                representatives.append(samples[i])

    def locate(point):
        try:
            point = tuple(map(QQbar.coerce, point))
        except (ValueError, TypeError) as exc:
            raise ValueError("expected exact algebraic coordinates") from exc
        if (len(point) == n and all(g(*point) for g in opens)
                and all(not f(*point) for f in ideal.gens())):
            for offset, (block, roots) in zip(offsets, orbits):
                for i, root in enumerate(roots):
                    if all(not f(*point, root) for f in block.gens()):
                        return numbers[graph.find(offset+i)]
        raise ValueError("point is outside the chart")

    if any(locate(p) != i for i, p in enumerate(representatives)):
        raise ArithmeticError("complex component representatives failed verification")
    return tuple(representatives), locate
