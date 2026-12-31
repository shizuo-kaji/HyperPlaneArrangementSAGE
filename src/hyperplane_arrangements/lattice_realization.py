r"""
Marked projective realizations of a lattice or a matroid

Fix an ordered basis of normal rows. Its rows become the identity. The
support of each other row is determined by single basis exchanges. Nonzero
entries on a spanning forest of the bipartite support graph can be made 1
by scaling rows and basis vectors. Residual scalings are constant on each
component, hence act trivially. This gives one chart covering the quotient,
also for direct sums and arrangements without a projective frame.

EXAMPLES:

Four labeled points on a projective line have one free coordinate.
The two forbidden values correspond to coincidences of points::

    sage: from hyperplane_arrangements import RealizationSpace
    sage: L = matroids.Uniform(2, 4).lattice_of_flats()
    sage: S = RealizationSpace(L)
    sage: S.normals
    [ 1  0]
    [ 0  1]
    [ 1  1]
    [ 1 u0]
    sage: S.open_conditions
    (u0, u0 - 1)
    sage: S.coordinates(S.specialize(3/2))
    (3/2,)

See :mod:`hyperplane_arrangements.connected` for the topology of the
quotient and :mod:`hyperplane_arrangements.isotopy` for paths in the
original ambient space.
"""

from collections import deque
from fractions import Fraction
from functools import cached_property
from itertools import chain, combinations, permutations, product
from math import comb
from operator import index

from sage.arith.misc import gcd
from sage.combinat.posets.lattices import LatticePoset
from sage.combinat.posets.posets import FinitePoset
from sage.matrix.constructor import matrix
from sage.matroids.constructor import Matroid
from sage.matroids.matroid import Matroid as SageMatroid
from sage.misc.cachefunc import cached_method
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.infinity import infinity
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.rings.real_lazy import LazyField
from sage.structure.element import parent
from sage.structure.sage_object import SageObject
from sage.structure.sequence import Sequence
from sage.symbolic.ring import SymbolicRing

from .arrangement import HyperplaneArrangement


def _isomorphisms(space, other):
    """Enumerate all row bijections preserving maximal nonbases.

    A partial bijection splits the nonbases into blocks according to
    membership of the already matched labels. Corresponding blocks must
    have equal cardinalities. At a leaf this condition is sufficient too.
    """
    n = len(space.labels)
    if len(other) != len(space._nonbases):
        return
    if not other:
        yield from permutations(range(n))
        return

    def incidence(subsets):
        masks = [0] * n
        for k, subset in enumerate(subsets):
            for i in subset:
                masks[i] |= 1 << k
        return masks

    left, right = incidence(space._nonbases), incidence(other)
    candidates = [[j for j in range(n) if left[i].bit_count() == right[j].bit_count()]
                  for i in range(n)]
    if not all(candidates):
        return
    labels = sorted(range(n), key=lambda i: len(candidates[i]))
    order = [None] * n

    def visit(depth, blocks, used):
        if depth == n:
            yield tuple(order)
            return
        i = labels[depth]
        for j in candidates[i]:
            if used & (1 << j):
                continue
            split = []
            for a, b in blocks:
                x, y = left[i] & a, right[j] & b
                if x.bit_count() != y.bit_count():
                    break
                if x:
                    split.append((x, y))
                if x != a:
                    split.append((a ^ x, b ^ y))
            else:
                order[i] = j
                yield from visit(depth+1, split, used | (1 << j))

    mask = (1 << len(other)) - 1
    yield from visit(0, [(mask, mask)], 0)


def _from_poset(poset):
    if not poset or not poset.is_lattice():
        raise ValueError("expected a finite geometric lattice")
    lattice = LatticePoset(poset)
    if not lattice.is_geometric():
        raise ValueError("expected a finite geometric lattice")
    atoms = lattice.atoms()
    # Both A.intersection_lattice() and Sage matroid flats use singleton
    # containers for atoms. Abstract geometric lattices may use any names.
    names = [getattr(a, "element", a) for a in atoms]
    if all(isinstance(a, (tuple, frozenset)) and len(a) == 1 for a in names):
        names = [next(iter(a)) for a in names]
    flats = {i: [] for i in range(lattice.rank() + 1)}
    for x in lattice:
        flats[lattice.rank(x)].append(frozenset(
            name for atom, name in zip(atoms, names) if lattice.le(atom, x)))
    return Matroid(groundset=names, flats=flats)


def _basis_indices(matroid, labels, basis):
    if basis is None:
        chosen = []
        for i, label in enumerate(labels):
            if matroid.is_independent([labels[j] for j in chosen] + [label]):
                chosen.append(i)
                if len(chosen) == matroid.rank():
                    break
        return tuple(chosen)
    basis = tuple(basis)
    if (len(basis) != matroid.rank() or not set(basis) <= set(labels)
            or not matroid.is_basis(basis)):
        raise ValueError("basis must list the labels of a matroid basis")
    return tuple(labels.index(b) for b in basis)


def _support_graph(labels, basis, matroid):
    """Return a spanning forest and the remaining (row, column) entries."""
    neighbors = [[] for _ in labels]
    edges = []
    for i in range(len(labels)):
        if i in basis:
            continue
        for j, b in enumerate(basis):
            exchange = basis[:j] + (i,) + basis[j+1:]
            if matroid.is_basis([labels[k] for k in exchange]):
                neighbors[i].append(b)
                neighbors[b].append(i)
                edges.append((i, j))
    seen = set()
    forest = []
    components = []
    tree_edges = set()
    for root in basis:
        if root in seen:
            continue
        seen.add(root)
        queue = deque([root])
        columns = []
        while queue:
            p = queue.popleft()
            if p in basis:
                columns.append(basis.index(p))
            for q in neighbors[p]:
                if q in seen:
                    continue
                seen.add(q)
                queue.append(q)
                i, b = (q, p) if p in basis else (p, q)
                edge = (i, basis.index(b))
                tree_edges.add(edge)
                forest.append((p, q, edge))
        components.append(tuple(columns))
    return tuple(forest), tuple(e for e in edges if e not in tree_edges), tuple(components)


def _ring(field, n):
    return PolynomialRing(field, n, names=[f"u{i}" for i in range(n)])


def _minor(rows, indices, basis, ring):
    """Delete identity rows and corresponding columns, ignoring a sign."""
    extra = [i for i in indices if i not in basis]
    cols = [j for j, b in enumerate(basis) if b not in indices]
    if not extra:
        return ring.one()
    if len(extra) == 1:
        return rows[extra[0]][cols[0]]
    if len(extra) == 2:
        a, b = (rows[i] for i in extra)
        j, k = cols
        return a[j]*b[k] - a[k]*b[j]
    return matrix(ring, [[rows[i][j] for j in cols] for i in extra]).det()


def _monic(f):
    return f * (~f.lc())


def _equation(f):
    # All coordinates here come from nonzero entries of the original
    # support. Removing common monomials preserves the localized ideal.
    if not f:
        return f
    if f.is_constant() or f.number_of_terms() == 1:
        return f.parent().one()
    for x in f.variables():
        while not f.subs({x: 0}):
            f = f // x
    return _monic(f)


def _eliminate(rows, equations, variables, basis, bases):
    """Solve linear incidences having an invertible leading coefficient.

    For a*x+b=0 the coefficient a is a unit on this torus. Clear its
    powers row by row (projective scaling), and retain all denominator
    conditions even after later substitutions.
    """
    units = list(variables)
    while equations and variables:
        choices = []
        for f in equations:
            for x in f.variables():
                if f.degree(x) == 1:
                    a = f.derivative(x)
                    if a.number_of_terms() == 1:
                        key = (a.total_degree(), f.total_degree(),
                               f.number_of_terms(), -variables.index(x))
                        choices.append((key, x, a, a*x-f))
        if not choices:
            # A second pass uses the other basis inequalities. Defer this
            # until the cheap pivots have reduced the number of variables.
            R = variables[0].parent()
            opened = _open_factors(chain(
                units, (_minor(rows, subset, basis, R) for subset in bases)))
            if opened is None:
                return None
            units = list(opened)
            for f in equations:
                for g in opened:
                    while g.divides(f):
                        f = f // g
                if f.is_constant():
                    return None
                for x in f.variables():
                    if f.degree(x) != 1:
                        continue
                    a = f.derivative(x)
                    if a.is_constant() or all(_monic(g) in opened for g, _ in a.factor()):
                        key = (a.total_degree(), f.total_degree(),
                               f.number_of_terms(), -variables.index(x))
                        choices.append((key, x, a, a*x-f))
            if not choices:
                break
        _, x, a, b = min(choices, key=lambda choice: choice[0])
        variables.remove(x)

        def clear(f, degree=None):
            if not f:
                return f
            if degree is None:
                degree = f.degree(x)
            if not degree:
                return f
            if a == 1:
                return f.subs({x: b})
            return sum((f.coefficient({x: k}) * b**k * a**(degree-k)
                        for k in range(degree + 1)), f.parent().zero())

        for i, row in enumerate(rows):
            degree = max((f.degree(x) for f in row if f), default=0)
            if degree:
                rows[i] = [clear(f, degree) for f in row]
        units = [clear(f) for f in units]
        equations = dict.fromkeys(_equation(clear(f)) for f in equations)
        equations.pop(x.parent().zero(), None)
        if x.parent().one() in equations or not all(units):
            return None
    return units


def _open_factors(minors):
    factors = {}
    seen = set()
    for f in minors:
        if not f:
            return None
        if f.is_constant():
            continue
        f = _monic(f)
        if f in seen:
            continue
        seen.add(f)
        if f.total_degree() == 1:
            factors[f] = None
        else:
            for g, _ in f.factor():
                factors[_monic(g)] = None
    return tuple(factors)


def _exact_field(field, base=None):
    # Lazy reals and complexes advertise exactness but do not supply
    # decidable field operations. Incidence tests require exact equality.
    if isinstance(field, (SymbolicRing, LazyField)):
        return False
    try:
        return (field.is_field() and field.is_exact()
                and (base is None or field.has_coerce_map_from(base)))
    except (AttributeError, NotImplementedError):
        return False


def _evaluation(ring, values, field=None):
    """Evaluate only by exact, characteristic-compatible coercions."""
    if ring.ngens() == 1:
        if isinstance(parent(values), (SymbolicRing, LazyField)) or _exact_field(parent(values)):
            values = (values,)
        else:
            try:
                values = iter(values)
            except TypeError:
                values = (values,)
    values = tuple(QQ(c) if isinstance(c, Fraction) else c for c in values)
    if len(values) != ring.ngens():
        raise ValueError(f"expected {ring.ngens()} coordinates")
    base = ring.base_ring()
    if field is None:
        field = Sequence([base.zero(), *values]).universe()
    if not _exact_field(field, base):
        raise ValueError("coordinates require a compatible exact field")
    try:
        point = tuple(field.coerce(c) for c in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("coordinates require a compatible exact field") from exc
    if not point:
        return field, lambda f: field(f.constant_coefficient())
    return field, ring.hom(list(point), field)


def _isolated_points(ideal, field):
    """Solve a zero-dimensional QQ ideal using in-process lex elimination.

    With x0 > ... > x(n-1) the Groebner basis includes a polynomial
    with leading term a pure power of each xi. After specializing the
    later coordinates it is still nonzero and univariate in xi. Impose
    every relation as soon as only one of its variables remains unknown.
    """
    R = ideal.ring().change_ring(order="lex")
    n = R.ngens()
    layers = [[] for _ in range(n)]
    position = {x: i for i, x in enumerate(R.gens())}
    for f in R.ideal([R(g) for g in ideal.gens()]).groebner_basis():
        layers[min(position[x] for x in f.variables())].append(f)
    T = PolynomialRing(field, "z")
    tails = [()]
    for i in reversed(range(n)):
        extended = []
        for tail in tails:
            specialize = R.hom([T.zero()]*i + [T.gen(), *map(T, tail)], T)
            equations = [specialize(f) for f in layers[i]]
            h = min((g for g in equations if g), key=lambda g: g.degree())
            for root in h.roots(multiplicities=False):
                if all(not g(root) for g in equations):
                    extended.append((root, *tail))
        tails = extended
    return tails


class RealizationSpace(SageObject):
    r"""
    A marked realization space modulo coordinate changes and row scalings.

    INPUT:

    - ``source`` -- a central arrangement over an exact field, a simple
      Sage matroid, or a finite geometric lattice with the ambient space
      at the bottom. Multiplicities of an arrangement are ignored.

    - ``base_field`` -- (default: ``None``) `\QQ` or a prime finite
      field. By default use `\QQ`, except for an arrangement in positive
      characteristic where the prime subfield is used.

    - ``order`` -- (default: ``None``) ground-set labels in row order.
      The default sorts the labels.

    - ``basis`` -- (default: ``None``) a list of basis labels. The
      default chooses the first independent rows in the given order.

    - ``simplify`` -- boolean (default: ``True``), whether to eliminate
      variables by substitutions invertible on the open locus

    - ``max_minors`` -- (default: 100000) bound on the number of
      maximal row minors

    OUTPUT:

    A chart with polynomial normal matrix ``normals`` over ``ring``.
    Each polynomial in ``equations`` must vanish and each polynomial
    in ``open_conditions`` must be nonzero. Points retain the labeling.
    No quotient by field automorphisms is taken.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: M = matroids.catalog.Fano()
        sage: RealizationSpace(M).dimension()
        -1
        sage: S = RealizationSpace(M, base_field=GF(2))
        sage: S.dimension(), S.points()
        (0, ((),))

    A realization can itself specify the lattice::

        sage: A = S.specialize()
        sage: RealizationSpace(A).base_field == GF(2)
        True

    TESTS::

        sage: RealizationSpace(matroids.Uniform(2, 5), max_minors=9)
        Traceback (most recent call last):
        ...
        ValueError: need 10 maximal row minors, exceeding max_minors
    """

    __hash__ = object.__hash__

    def __init__(self, source, *, base_field=None, order=None, basis=None,
                 simplify=True, max_minors=100_000):
        ambient = None
        if isinstance(source, HyperplaneArrangement):
            if not _exact_field(source.K):
                raise ValueError("realization spaces require an exact field")
            matroid = source._row_matroid()
            ambient = source.n
            if base_field is None and source.K.characteristic():
                base_field = GF(source.K.characteristic())
        elif isinstance(source, FinitePoset):
            matroid = _from_poset(source)
        elif isinstance(source, SageMatroid):
            matroid = source
            if not matroid.is_simple():
                raise ValueError("expected a simple matroid (no loops or parallel elements)")
        else:
            raise TypeError("expected an arrangement, a simple Sage matroid or a geometric lattice")
        field = QQ if base_field is None else base_field
        if field != QQ and not (_exact_field(field) and field.is_finite() and field.is_prime_field()):
            raise ValueError("use QQ or a prime field GF(p) for base_field")
        self.base_field = field
        self._raw_matroid = matroid if not simplify else None
        ground = matroid.groundset()
        if order is None:
            try:
                order = sorted(ground)
            except TypeError:
                order = sorted(ground, key=repr)
        self.labels = tuple(order)
        if len(self.labels) != len(ground) or set(self.labels) != ground:
            raise ValueError("order must list every ground-set label exactly once")
        self.rank = int(matroid.rank())
        self.ambient_dimension = self.rank if ambient is None else ambient
        n = len(ground)
        count = comb(n, self.rank)
        if count > index(max_minors):
            raise ValueError(f"need {count} maximal row minors, exceeding max_minors")
        self._basis = _basis_indices(matroid, self.labels, basis)
        self.basis = tuple(self.labels[i] for i in self._basis)
        self._forest, edges, self._components = _support_graph(self.labels, self._basis, matroid)
        R = _ring(field, len(edges))
        rows = [[R.zero()]*self.rank for _ in range(n)]
        for j, i in enumerate(self._basis):
            rows[i][j] = R.one()
        for _, _, (i, j) in self._forest:
            rows[i][j] = R.one()
        for (i, j), x in zip(edges, R.gens()):
            rows[i][j] = x
        bases, dependent = [], []
        for subset in combinations(range(n), self.rank):
            if matroid.is_basis([self.labels[i] for i in subset]):
                bases.append(subset)
            else:
                dependent.append(subset)
        self._nonbases = tuple(dependent)

        def relations():
            return dict.fromkeys(_equation(f) for subset in dependent
                                 if (f := _minor(rows, subset, self._basis, R)))

        equations = relations()
        variables = list(R.gens())
        empty = R.one() in equations
        units = []
        if simplify and not empty and equations:
            units = _eliminate(rows, equations, variables, self._basis, bases)
            empty = units is None
        self._entries = tuple(edge for edge, x in zip(edges, R.gens()) if x in variables)
        if len(variables) != len(edges):
            target = _ring(field, len(variables))
            # Only the retained variables occur in the transformed rows.
            mapping = dict(zip(variables, target.gens()))
            convert = R.hom([mapping.get(x, target.zero()) for x in R.gens()], target)
            rows = [[convert(f) for f in row] for row in rows]
            units = [convert(f) for f in units or ()]
            R = target
            equations = relations()
        self.ring = R
        self.normals = matrix(R, n, self.rank, rows)
        self.normals.set_immutable()
        opened = None if empty else _open_factors(chain(
            units, (_minor(rows, subset, self._basis, R) for subset in bases)))
        if opened is None or R.one() in equations:
            self.equations = (R.one(),)
            self.open_conditions = ()
        else:
            self.equations = tuple(equations)
            self.open_conditions = opened

    def _repr_(self):
        r"""
        Return a string representation of this chart.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: RealizationSpace(matroids.Uniform(2, 5))
            Marked realization space of rank 2 on 5 labels over Rational Field
            (2 parameters, 0 equations, 5 open conditions)
        """
        return (f"Marked realization space of rank {self.rank} on {len(self.labels)} "
                f"labels over {self.base_field} ({self.ring.ngens()} parameters, "
                f"{len(self.equations)} equations, {len(self.open_conditions)} open conditions)")

    def _point(self, values, field=None):
        K, evaluate = _evaluation(self.ring, values, field)
        if any(evaluate(f) for f in self.equations):
            raise ValueError("point violates an incidence equation")
        if any(not evaluate(f) for f in self.open_conditions):
            raise ValueError("point violates an open condition")
        return K, evaluate

    def specialize(self, values=(), *, field=None):
        r"""
        Construct an arrangement at an exact point of this chart.

        INPUT:

        - ``values`` -- (default: ``()``) coordinates in generator order.
          In one variable a scalar is also accepted.

        - ``field`` -- (default: ``None``) a compatible exact field.
          By default infer a common field for the coefficients and values.

        OUTPUT:

        A :class:`~hyperplane_arrangements.arrangement.HyperplaneArrangement`
        in label order. For a nonessential input the normal matrix is
        padded with zero columns to recover its ambient dimension.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: S.specialize(-1).mat
            [ 1  0]
            [ 0  1]
            [ 1  1]
            [ 1 -1]
            sage: S.specialize(1)
            Traceback (most recent call last):
            ...
            ValueError: point violates an open condition
        """
        K, evaluate = self._point(values, field)
        data = [evaluate(f) for f in self.normals.list()]
        rows = matrix(K, len(self.labels), self.rank, data)
        if self.rank < self.ambient_dimension:
            rows = rows.augment(matrix(K, len(self.labels), self.ambient_dimension - self.rank))
        return HyperplaneArrangement(rows)

    def _normalize(self, rows):
        """Return the point, a lift to the given ambient space and unit forest rows."""
        K = rows.base_ring()
        if not _exact_field(K, self.base_field):
            raise ValueError("expected a compatible exact field")
        if rows.nrows() != len(self.labels) or rows.rank() != self.rank:
            raise ValueError("row count or rank differs from the marked lattice")
        frame = rows.matrix_from_rows(self._basis)
        cols = frame.pivots()
        if len(cols) != self.rank:
            raise ValueError("the marked basis is dependent")
        coords = rows.matrix_from_columns(cols) * frame.matrix_from_columns(cols).inverse()
        scales = [K.one()] * len(self.labels)
        for p, q, (i, j) in self._forest:
            c = coords[i, j]
            if not c:
                raise ValueError("missing an entry of the marked basis support")
            scales[q] = scales[p] / c if i == q else scales[p] * c
        for j, b in enumerate(self._basis):
            frame.rescale_row(j, scales[b])
            coords.rescale_col(j, ~scales[b])
        for i, c in enumerate(scales):
            coords.rescale_row(i, c)
        point = tuple(coords[i, j] for i, j in self._entries)
        _, evaluate = self._point(point, K)
        # Check eliminated coordinates too. They are unique on the open
        # set, but a different marked matroid can have the same free entries.
        for i in range(len(self.labels)):
            pivot = next(j for j in range(self.rank) if coords[i, j])
            scale = evaluate(self.normals[i, pivot])
            if not scale or any(evaluate(self.normals[i, j])*coords[i, pivot] != scale*coords[i, j]
                                for j in range(self.rank)):
                raise ValueError("the rows do not realize the marked lattice")
        return point, frame, coords

    def coordinates(self, arrangement):
        r"""
        Recover the coordinates of an arrangement in this chart.

        INPUT:

        - ``arrangement`` -- an arrangement over a compatible exact
          field with rows corresponding to ``self.labels`` in order

        OUTPUT:

        A tuple of coordinates. The entire marked lattice is checked,
        including coordinates eliminated during simplification.
        The ambient dimension may exceed the rank.

        EXAMPLES::

            sage: from hyperplane_arrangements import HyperplaneArrangement, RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: A = HyperplaneArrangement([[2, 0], [0, -3], [5, 5], [1, 2]])
            sage: S.coordinates(A)
            (2,)
        """
        return self._normalize(arrangement.mat)[0]

    def automorphisms(self):
        r"""
        Iterate over the automorphisms of the marked lattice.

        OUTPUT:

        An iterator of tuples giving the images of the zero-based
        row positions, independently of the names of the labels.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: len(list(S.automorphisms()))
            24
        """
        return _isomorphisms(self, self._nonbases)

    def projective_orbits(self, field=None, *, max_candidates=100_000, max_permutations=4096):
        r"""
        Group the points of :meth:`points` up to projectivity and relabeling.

        INPUT:

        - ``field`` -- (default: ``None``) field of definition as in
          :meth:`points`

        - ``max_candidates`` -- (default: 100000) bound on the number
          of tuples tested over a finite field

        - ``max_permutations`` -- (default: 4096) upper bound on the
          number of lattice automorphisms to enumerate

        OUTPUT:

        A tuple of orbits, each a tuple of chart points. Field automorphisms
        are ignored. If enumeration exceeds its budget, raise
        :exc:`ValueError` to avoid returning a partial partition.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4), base_field=GF(5))
            sage: len(S.points()), len(S.projective_orbits())
            (3, 1)
        """
        points = self.points(field, max_candidates=max_candidates)
        if len(points) < 2:
            return (points,) if points else ()
        limit = index(max_permutations)
        if limit < 1:
            raise ValueError("max_permutations must be positive")
        orders = []
        for order in self.automorphisms():
            if len(orders) == limit:
                raise ValueError("lattice automorphism group exceeds max_permutations")
            orders.append(order)
        remaining = set(points)
        orbits = []
        for point in points:
            if point not in remaining:
                continue
            rows = self.specialize(point, field=field).mat
            orbit = {}
            for order in orders:
                image = self._normalize(rows.matrix_from_rows(order))[0]
                orbit[image] = None
            if not orbit.keys() <= remaining:
                raise ArithmeticError("relabeling did not preserve the realization set")
            remaining.difference_update(orbit)
            orbits.append(tuple(orbit))
        return tuple(orbits)

    def tangent_dimension(self, values=(), *, field=None):
        r"""
        Return the Zariski tangent dimension at an exact point.

        INPUT:

        - ``values`` -- (default: ``()``) coordinates as in :meth:`specialize`

        - ``field`` -- (default: ``None``) a compatible exact field,
          inferred from the coordinates by default

        OUTPUT:

        The nullity of the Jacobian of the incidence equations. This can
        exceed the local dimension, for instance at a nonreduced point.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 5))
            sage: S.tangent_dimension((2, 3))
            2
        """
        K, evaluate = self._point(values, field)
        variables = self.ring.gens()
        J = matrix(K, len(self.equations), len(variables),
                   [evaluate(f.derivative(x)) for f in self.equations for x in variables])
        return int(len(variables) - J.rank())

    @cached_property
    def _univariate(self):
        """Generator of a saturated nonzero ideal on the parameter line."""
        f = gcd([g.univariate_polynomial() for g in self.equations]).monic()
        # Remove excluded factors to their full multiplicity. Preserve
        # multiplicities everywhere else, including inseparable roots.
        for condition in self.open_conditions:
            g = condition.univariate_polynomial()
            while g.divides(f):
                f = f // g
        return f

    @cached_property
    def closure_ideal(self):
        r"""
        The defining ideal of the scheme-theoretic closure of this chart.

        OUTPUT:

        The incidence ideal in ``self.ring`` saturated by the open
        conditions. A point of the closure can still violate an open
        condition.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: S.closure_ideal.is_zero()
            True
            sage: bool(S.open_conditions)
            True
        """
        R = self.ring
        ideal = R.ideal(list(self.equations))
        if not self.equations or R.one() in self.equations:
            return ideal
        if R.ngens() == 1:
            return R.ideal(R(self._univariate))
        # Sequential saturation avoids forming the product of all basis minors.
        for g in self.open_conditions:
            if g in ideal:
                return R.ideal(R.one())
            ideal = ideal.saturation(R.ideal(g))[0]
        return ideal

    def dimension(self):
        r"""
        Return the dimension over an algebraic closure of the ground field.

        OUTPUT: a nonnegative integer or `-1` for the empty locus

        EXAMPLES:

        A positive-dimensional space may have no rational point over
        its ground field::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4), base_field=GF(2))
            sage: S.dimension(), S.points()
            (1, ())
        """
        if not self.equations:
            return self.ring.ngens()
        if self.ring.one() in self.equations:
            return -1
        if self.ring.ngens() == 1:
            return 0 if self._univariate.degree() else -1
        return int(self.closure_ideal.dimension())

    def components(self):
        r"""
        Return the irreducible components of the closure over the ground field.

        OUTPUT:

        A tuple of minimal prime ideals of :attr:`closure_ideal`.
        A prime ideal can split after extending the ground field.
        For the Euclidean topology use :meth:`connected_components`.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: len(S.components()), len(S.connected_components('real'))
            (1, 3)
        """
        if not self.equations:
            return (self.closure_ideal,)
        if self.dimension() < 0:
            return ()
        if self.ring.ngens() == 1:
            return tuple(self.ring.ideal(self.ring(g)) for g, _ in self._univariate.factor())
        return tuple(self.closure_ideal.minimal_associated_primes())

    @cached_property
    def _reduced_chart(self):
        if self._raw_matroid is None or not self.equations:
            return None
        return RealizationSpace(self._raw_matroid, basis=self.basis, order=self.labels,
                                base_field=self.base_field,
                                max_minors=comb(len(self.labels), self.rank))

    @cached_method
    def _marked_cells(self, field, max_cells):
        from .connected import marked_cells

        return marked_cells(self, field, max_cells)

    @cached_method
    def _connected_partition(self, field, labeled, max_cells):
        from .connected import connected_components

        return connected_components(self, field, labeled, max_cells)

    def connected_components(self, field="complex", *, labeled=True, max_cells=100_000):
        r"""
        Return the Euclidean connected components of this projective chart.

        INPUT:

        - ``field`` -- ``'complex'`` (default) or ``'real'``. The chart
          must have ground field `\QQ`.

        - ``labeled`` -- boolean (default: ``True``). Set to ``False`` to
          identify components exchanged by lattice automorphisms.

        - ``max_cells`` -- (default: 100000) limit on cells enumerated
          during the decomposition

        OUTPUT:

        A tuple of :class:`~hyperplane_arrangements.connected.RealizationComponent`
        objects with exact representatives. In the real case the projective
        quotient identifies both orientations of the frame. The method
        raises an exception for unsupported loci or an exhausted budget.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: len(S.connected_components('real'))
            3
            sage: C, = S.connected_components('real', labeled=False)
            sage: len(C.representatives)
            3
            sage: C.contains(C.arrangement())
            True

        TESTS::

            sage: S.connected_components('real', max_cells=2)
            Traceback (most recent call last):
            ...
            ValueError: real components exceed max_cells
        """
        from .connected import _check_options

        _check_options(self, field, labeled, max_cells)
        return self._connected_partition(field, labeled, index(max_cells))

    def number_of_connected_components(self, field="complex", *, labeled=True,
                                       max_cells=100_000):
        r"""
        Count the Euclidean connected components of this projective chart.

        INPUT:

        - ``field`` -- ``'complex'`` (default) or ``'real'``

        - ``labeled`` -- boolean (default: ``True``), whether to keep
          all labels fixed

        - ``max_cells`` -- (default: 100000) limit on cell enumeration
          when needed

        OUTPUT:

        A nonnegative integer. Use :meth:`connected_components` to
        obtain representatives.

        ALGORITHM:

        Count chambers directly for linear real charts with fixed labels.
        A nonempty complex chart with no equations is connected. For
        independent blocks of coordinates, multiply the marked counts.

        EXAMPLES:

        Twelve distinct points on a projective line have `11!/2` cyclic
        orders up to reversal. The count avoids enumerating them::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 12))
            sage: S.number_of_connected_components('real')
            19958400
            sage: S.number_of_connected_components('real', labeled=False)
            1
        """
        from .connected import number_of_connected_components

        return number_of_connected_components(self, field, labeled, max_cells)

    def component_of(self, point, field="complex", *, labeled=True, max_cells=100_000):
        r"""
        Find the connected component containing a given point.

        INPUT:

        - ``point`` -- exact algebraic coordinates, a scalar in one
          variable, or an arrangement with rows in label order

        - ``field`` -- ``'complex'`` (default) or ``'real'``

        - ``labeled`` -- boolean (default: ``True``), whether to keep
          all labels fixed

        - ``max_cells`` -- (default: 100000) limit as in
          :meth:`connected_components`

        OUTPUT:

        A :class:`~hyperplane_arrangements.connected.RealizationComponent`.
        The point must belong to the realization space.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: A = S.specialize(-1)
            sage: S.component_of(A, 'real').contains(2)
            False
            sage: S.component_of(A, 'real', labeled=False).contains(2)
            True
        """
        from .connected import _coordinates

        components = self.connected_components(field, labeled=labeled, max_cells=max_cells)
        values = _coordinates(self, field, point)
        if not components:
            raise ValueError("the realization space is empty")
        return components[components[0]._locate(values)]

    def real_intervals(self):
        r"""
        Return the connected intervals of an open parameter line over `\QQ`.

        OUTPUT:

        A tuple of pairs of excluded endpoints, possibly infinite, in
        increasing order. For zero-dimensional charts use ``self.points(AA)``.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: S.real_intervals()
            ((-Infinity, 0), (0, 1), (1, +Infinity))
        """
        if self.base_field != QQ or self.ring.ngens() != 1 or self.equations:
            raise ValueError("expected an open parameter line over QQ")
        walls = sorted({root for f in self.open_conditions
                        for root in f.univariate_polynomial().roots(AA, multiplicities=False)})
        return tuple(zip([-infinity, *walls], [*walls, infinity]))

    def as_family(self, *, max_minors=100_000):
        r"""
        Convert an open parameter line over `\QQ` into a family of normals.

        INPUT:

        - ``max_minors`` -- (default: 100000) bound on the number of
          maximal minors tested by the family

        OUTPUT:

        A :class:`~hyperplane_arrangements.lattice_family.LatticeFamily`
        in the ambient dimension of the original chart.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: F = S.as_family()
            sage: F.real_walls()
            (0, 1)
            sage: F.specialize(2).mat == S.specialize(2).mat
            True
        """
        from .lattice_family import LatticeFamily

        if self.base_field != QQ or self.ring.ngens() != 1 or self.equations:
            raise ValueError("expected an open parameter line over QQ")
        R = PolynomialRing(QQ, self.ring.variable_name())
        convert = self.ring.hom([R.gen()], R)
        rows = self.normals.apply_map(convert, R=R)
        if self.rank < self.ambient_dimension:
            rows = rows.augment(matrix(R, len(self.labels), self.ambient_dimension - self.rank))
        return LatticeFamily(rows, max_minors=max_minors)

    def points(self, field=None, *, max_candidates=100_000):
        r"""
        Enumerate exact points in dimension zero or over a finite field.

        INPUT:

        - ``field`` -- (default: ``None``) over `\QQ` use ``QQbar``
          (default), ``AA`` or ``QQ``. In positive characteristic use
          the prime field (default) or a finite extension.

        - ``max_candidates`` -- (default: 100000) bound on the number
          of tuples of nonzero coordinates tested over a finite field

        OUTPUT:

        A tuple of distinct tuples of coordinates, without multiplicity.
        A chart with no coordinates has at most one point, ``()``.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4), base_field=GF(2))
            sage: S.points()
            ()
            sage: len(S.points(GF(4, 'a')))
            2

        TESTS::

            sage: S.points(GF(4, 'a'), max_candidates=2)
            Traceback (most recent call last):
            ...
            ValueError: finite-field enumeration exceeds max_candidates
        """
        R = self.ring
        if field is None:
            field = QQbar if self.base_field == QQ else self.base_field
        if not _exact_field(field, self.base_field):
            raise ValueError("expected a compatible exact field")
        if self.base_field == QQ and field not in (QQ, AA, QQbar):
            raise ValueError("use QQ, AA or QQbar in characteristic zero")
        if self.base_field != QQ and not field.is_finite():
            raise ValueError("point enumeration requires a finite field in positive characteristic")
        if R.one() in self.equations:
            return ()
        if not R.ngens():
            return ((),)
        if field.is_finite():
            size = int(field.order()) - 1
            if size**R.ngens() > index(max_candidates):
                raise ValueError("finite-field enumeration exceeds max_candidates")
            choices = tuple(x for x in field if x)
            return tuple(p for p in product(choices, repeat=R.ngens())
                         if not any(f(*p) for f in self.equations)
                         and all(f(*p) for f in self.open_conditions))
        dim = self.dimension()
        if dim < 0:
            return ()
        if dim > 0:
            raise ValueError("cannot enumerate a positive-dimensional space over an infinite field")
        if R.ngens() == 1:
            return tuple((x,) for x in self._univariate.roots(field, multiplicities=False))
        points = []
        for point in _isolated_points(self.closure_ideal, field):
            _, evaluate = _evaluation(R, point, field)
            if all(evaluate(f) for f in self.open_conditions):
                points.append(point)
        return tuple(points)
