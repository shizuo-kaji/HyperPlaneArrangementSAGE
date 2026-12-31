r"""
Connected components of projective realization spaces

Use the methods of
:class:`~hyperplane_arrangements.lattice_realization.RealizationSpace`
to compute components in the Euclidean topology. The labels distinguish
the three real intervals for the cross-ratio of four points. Relabeling
identifies all three.

EXAMPLES::

    sage: from hyperplane_arrangements import RealizationSpace
    sage: S = RealizationSpace(matroids.Uniform(2, 4))
    sage: S.number_of_connected_components('real')
    3
    sage: S.number_of_connected_components('real', labeled=False)
    1
    sage: S.component_of(-1, 'real').contains(2)
    False
    sage: S.component_of(-1, 'complex').contains(2)
    True
"""

from bisect import bisect_left
from dataclasses import dataclass, field as data_field
from itertools import count, product
from math import prod
from operator import index

from sage.arith.misc import gcd
from sage.graphs.graph import Graph
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.sets.disjoint_set import DisjointSet
from sage.structure.sage_object import SageObject

from .arrangement import HyperplaneArrangement
from .lattice_realization import _evaluation, _isolated_points, _open_factors
from ._real_linear import linear_cell_count, linear_cells
from ._real_plane import _gaps, plane_cells


def _check_options(space, field, labeled, max_cells):
    if space.base_field != QQ:
        raise ValueError("real and complex components require a realization chart over QQ")
    if field not in ("real", "complex"):
        raise ValueError("field must be 'real' or 'complex'")
    if not isinstance(labeled, bool):
        raise TypeError("labeled must be a boolean")
    if index(max_cells) < 1:
        raise ValueError("max_cells must be positive")


def _coordinates(space, field, point):
    if isinstance(point, HyperplaneArrangement):
        point = space.coordinates(point)
    K = AA if field == "real" else QQbar
    _, at = _evaluation(space.ring, point, K)
    if any(at(f) for f in space.equations) or not all(at(f) for f in space.open_conditions):
        raise ValueError("point is outside the realization space")
    return tuple(at(x) for x in space.ring.gens())


def _restore_component(space, point, field, labeled, max_cells):
    """Recover a component by its sample, independent of enumeration order."""
    return space.component_of(point, field, labeled=labeled, max_cells=max_cells)


@dataclass(frozen=True, repr=False)
class RealizationComponent(SageObject):
    r"""
    A connected component of a real or complex realization chart.

    Obtain these objects from ``S.connected_components()`` or
    ``S.component_of(point)``. The attribute ``index`` is local to the
    chosen decomposition. For an unlabeled component, ``labeled_indices``
    lists the components in its preimage and ``representatives`` gives
    an exact chart point in each one, in the same order.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: S = RealizationSpace(matroids.Uniform(2, 4))
        sage: C, = S.connected_components('real', labeled=False)
        sage: C.labeled_indices
        (0, 1, 2)
        sage: all(C.contains(p) for p in C.representatives)
        True
    """

    space: object
    field: str
    labeled: bool
    index: int
    labeled_indices: tuple
    representatives: tuple
    _locate: object = data_field(compare=False)
    _max_cells: int = data_field(default=100_000, compare=False)

    def __reduce__(self):
        r"""
        Save a point and its chart instead of the local point locator.

        TESTS::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: C = loads(dumps(S.component_of(-2, 'real')))
            sage: C.contains(-1), C.contains(2)
            (True, False)
        """
        return _restore_component, (self.space, self.representative, self.field,
                                    self.labeled, self._max_cells)

    def _repr_(self):
        r"""
        Return a string representation of this component.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 3))
            sage: S.component_of((), field='real')
            Realization component 0 (real, labeled, representative=())
        """
        return (f"Realization component {self.index} ({self.field}, "
                f"{'labeled' if self.labeled else 'unlabeled'}, "
                f"representative={self.representative})")

    @property
    def representative(self):
        r"""
        An exact sample in the original chart coordinates.

        OUTPUT: a tuple of coordinates suitable for ``self.space.specialize``

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: C = S.component_of(1/3, 'real')
            sage: x, = C.representative
            sage: 0 < x < 1
            True
        """
        return self.representatives[0]

    def arrangement(self):
        r"""
        Construct an arrangement representing this component.

        OUTPUT:

        The specialization at :attr:`representative` in the label order
        of the original chart.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: C = S.component_of(-1, 'real')
            sage: S.coordinates(C.arrangement()) == C.representative
            True
        """
        return self.space.specialize(self.representative)

    def contains(self, point):
        r"""
        Test membership in this component.

        INPUT:

        - ``point`` -- exact chart coordinates, a scalar in one variable,
          or an arrangement in the label order of the chart

        OUTPUT:

        A boolean. A point outside the realization space raises
        :exc:`ValueError`.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: C = S.component_of(2, 'real')
            sage: C.contains(S.specialize(3)), C.contains(-1)
            (True, False)
            sage: C.contains(1)
            Traceback (most recent call last):
            ...
            ValueError: point is outside the realization space
        """
        return self._locate(_coordinates(self.space, self.field, point)) == self.index


def _generators(space):
    """Generate the group via the two-colored nonbasis incidence graph."""
    n = len(space.labels)
    if not space._nonbases:
        # A transposition and a cycle generate the whole symmetric group.
        if n >= 2:
            yield (1, 0, *range(2, n))
        if n > 2:
            yield (*range(1, n), 0)
        return
    G = Graph()
    left = list(range(n))
    right = list(range(n, n+len(space._nonbases)))
    G.add_vertices(left + right)
    for j, subset in zip(right, space._nonbases):
        G.add_edges((j, i) for i in subset)
    for g in G.automorphism_group(partition=[left, right]).gens():
        yield tuple(g(i) for i in left)


def _unordered_uniform(space):
    # Distinct points of RP^1 have one unordered cyclic order. Duality
    # preserves the marked quotient and commutes with relabeling.
    return not space._nonbases and min(space.rank, len(space.labels)-space.rank) <= 2


def _partition(space, samples, locate, labeled):
    n = len(samples)
    if labeled or n <= 1:
        return [(i,) for i in range(n)], locate
    if _unordered_uniform(space):
        return [tuple(range(n))], lambda p: 0
    graph = DisjointSet(n)
    generators = tuple(_generators(space))
    if generators:
        for i, point in enumerate(samples):
            rows = space.specialize(point).mat
            for g in generators:
                image = space._normalize(rows.matrix_from_rows(g))[0]
                graph.union(i, locate(image))
            if graph.number_of_subsets() == 1:
                break
    classes = {}
    for i in range(n):
        classes.setdefault(graph.find(i), []).append(i)
    indices = {c: i for i, c in enumerate(classes)}
    return list(map(tuple, classes.values())), lambda p: indices[graph.find(locate(p))]


def connected_components(space, field, labeled, max_cells):
    r"""
    Group the marked components of a chart according to a labeling policy.

    INPUT:

    - ``space`` -- a realization space over `\QQ`

    - ``field`` -- ``'real'`` or ``'complex'``

    - ``labeled`` -- boolean, whether to keep the row labels fixed

    - ``max_cells`` -- positive integer bounding the cell decomposition

    OUTPUT: a tuple of :class:`RealizationComponent` objects

    ALGORITHM:

    To forget labels, compute orbits of marked components. For each
    generator of the lattice automorphism group, relabel a representative
    and locate its normalized image. A homeomorphism maps a component
    onto a component, so one sample per component suffices.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: from hyperplane_arrangements.connected import connected_components
        sage: S = RealizationSpace(matroids.Uniform(2, 5))
        sage: C, = connected_components(S, 'real', False, 100)
        sage: len(C.labeled_indices)
        12
    """
    samples, locate = space._marked_cells(field, max_cells)
    groups, find = _partition(space, samples, locate, labeled)
    return tuple(RealizationComponent(space, field, labeled, i, group,
                                      tuple(samples[j] for j in group), find, max_cells)
                 for i, group in enumerate(groups))


def _finite(points, field, limit):
    K = AA if field == "real" else QQbar
    if len(points) > limit:
        raise ValueError("number of isolated points exceeds max_cells")
    # Hash only after converting both the keys and queries to one field.
    positions = {tuple(map(K, p)): i for i, p in enumerate(points)}

    def locate(p):
        try:
            return positions[tuple(map(K, p))]
        except KeyError as exc:
            raise ValueError("point outside the finite locus") from exc

    return tuple(points), locate


def _generic_point(ring, opened):
    """Choose rational coordinates successively off the zero polynomial."""
    result = []
    for x in ring.gens():
        for i in count(2):
            at = {x: QQ(i)}
            next_open = tuple(g.subs(at) for g in opened)
            if all(next_open):
                result.append(QQ(i))
                opened = next_open
                break
    return tuple(result)


def _blocks(ring, equations, opened):
    """Factor the locus when constraints use disjoint sets of variables."""
    n = ring.ngens()
    graph = DisjointSet(n)
    pos = {x: j for j, x in enumerate(ring.gens())}
    for f in (*equations, *opened):
        support = f.variables()
        for x in support[1:]:
            graph.union(pos[support[0]], pos[x])
    if graph.number_of_subsets() <= 1:
        yield tuple(range(n)), (ring, equations, opened)
        return
    groups = {}
    for i in range(n):
        groups.setdefault(graph.find(i), []).append(i)
    for indices in groups.values():
        R = PolynomialRing(QQ, len(indices), names=[f"u{j}" for j in range(len(indices))])
        xs = dict(zip(indices, R.gens()))
        change = ring.hom([xs.get(j, R.zero()) for j in range(n)], R)

        def select(polys):
            return tuple(change(f) for f in polys if pos[f.variables()[0]] in xs)

        yield tuple(indices), (R, select(equations), select(opened))


def _product_cells(n, blocks, limit):
    sizes = [len(samples) for _, (samples, _) in blocks]
    if prod(sizes) > limit:
        raise ValueError("product of component counts exceeds max_cells")

    def combine(parts):
        point = [None]*n
        for (indices, _), part in zip(blocks, parts):
            for i, x in zip(indices, part):
                point[i] = x
        return tuple(point)

    def locate(p):
        rank = 0
        for (indices, (_, find)), size in zip(blocks, sizes):
            rank = rank*size + find(tuple(p[i] for i in indices))
        return rank

    samples = product(*(points for _, (points, _) in blocks))
    return tuple(map(combine, samples)), locate


def _graph_projection(ideal, opened, limit, count_only):
    """Remove a coordinate determined by a regular function on the locus.

    Saturation can reveal graph equations or certify new invertible
    coefficients that are not visible during the initial chart reduction.
    """
    R = ideal.ring()
    basis = ideal.groebner_basis()
    for f in basis:
        for x in f.variables():
            if f.degree(x) != 1:
                continue
            a = f.derivative(x)
            if not (a.is_constant() or (ideal + R.ideal(a)).is_one()):
                continue
            i = R.gens().index(x)
            T = PolynomialRing(QQ, "v", R.ngens()-1)
            ys = list(T.gens())
            drop = R.hom([*ys[:i], T.zero(), *ys[i:]], T)
            den, num = drop(a), -drop(f)
            substitute = R.hom([*ys[:i], num/den, *ys[i:]], T.fraction_field())
            equations = tuple(g for h in basis if (g := substitute(h).numerator()))
            walls = _open_factors([den, *(substitute(h).numerator() for h in opened)])
            if walls is None or any(g.is_constant() for g in equations):
                return 0 if count_only else _finite([], "real", limit)
            result = _chart(T, equations, walls, "real", limit, count_only)
            if count_only:
                return result
            points, locate = result
            samples = tuple((*p[:i], num(*p)/den(*p), *p[i:]) for p in points)
            return samples, lambda p: locate((*p[:i], *p[i+1:]))
    return None


def _chart(ring, equations, opened, field, limit, count_only=False):
    """Solve an independent block, or return just its size if requested."""
    def finish(cells):
        return len(cells[0]) if count_only else cells

    n = ring.ngens()
    real = field == "real"
    K = AA if real else QQbar
    if not n:
        return finish(_finite([()], field, limit))
    if not real and not equations:
        return 1 if count_only else ((_generic_point(ring, opened),), lambda p: 0)
    if real and all(f.total_degree() <= 1 for f in (*equations, *opened)):
        if count_only:
            return linear_cell_count(ring, equations, opened)
        return linear_cells(ring, equations, opened, max_cells=limit)
    if n == 1:
        if equations:
            f = gcd([g.univariate_polynomial() for g in equations])
            pts = [(x,) for x in f.roots(K, multiplicities=False) if all(h(x) for h in opened)]
            return finish(_finite(pts, field, limit))
        roots = sorted(x for f in opened
                       for x in f.univariate_polynomial().roots(AA, multiplicities=False))
        # The open conditions are distinct irreducible monic factors.
        if count_only:
            return len(roots)+1
        if len(roots)+1 > limit:
            raise ValueError("number of intervals exceeds max_cells")
        return tuple((q,) for q in _gaps(roots)), lambda p: bisect_left(roots, p[0])
    if real and n == 2:
        return finish(plane_cells(ring, equations, opened, max_cells=limit))
    if not equations:
        from ._real_open import open_cells

        return finish(open_cells(ring, opened, max_cells=limit))

    I = ring.ideal(list(equations))
    dim = I.dimension()
    if dim <= 0:
        points = [] if dim < 0 else [p for p in _isolated_points(I, K)
                                     if all(g(*p) for g in opened)]
        return finish(_finite(points, field, limit))
    if not real:
        from ._complex_cells import complex_cells

        return complex_cells(ring, equations, opened, max_cells=limit, count_only=count_only)
    # Components supported on the excluded boundary can raise the
    # dimension of the unsaturated ideal. Remove them before deciding.
    for f in opened:
        I = I.saturation(ring.ideal(f))[0]
    dim = I.dimension()
    if dim <= 0:
        points = [] if dim < 0 else _isolated_points(I, K)
        return finish(_finite(points, field, limit))
    projected = _graph_projection(I, opened, limit, count_only)
    if projected is not None:
        return projected
    from ._real_incidence import incidence_cells

    return finish(incidence_cells(ring, tuple(I.groebner_basis()), opened, max_cells=limit))


def marked_cells(space, field, limit, *, count_only=False):
    r"""
    Decompose the chart with fixed labels or count its components.

    INPUT:

    - ``space`` -- a realization space over `\QQ`

    - ``field`` -- ``'real'`` or ``'complex'``

    - ``limit`` -- positive integer bounding the cell decomposition

    - ``count_only`` -- boolean (default: ``False``), whether to return
      just the number of components

    OUTPUT:

    A pair ``(samples, locate)`` or an integer if ``count_only`` is true.
    The function ``locate`` takes a valid exact point of the chart and
    returns the zero-based index of its component in ``samples``.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: from hyperplane_arrangements.connected import marked_cells
        sage: S = RealizationSpace(matroids.Uniform(2, 4))
        sage: samples, locate = marked_cells(S, 'real', 100)
        sage: [locate(p) for p in samples]
        [0, 1, 2]
        sage: marked_cells(S, 'complex', 100, count_only=True)
        1
    """
    if space.ring.one() in space.equations:
        return 0 if count_only else _finite([], field, limit)
    if space._reduced_chart is not None:
        # Elimination is a homeomorphism on the open locus. Lift samples
        # into the user's chart, even if they requested raw coordinates.
        reduced = space._reduced_chart
        if count_only:
            return reduced.number_of_connected_components(field, max_cells=limit)
        samples, find = reduced._marked_cells(field, limit)
        raw = tuple(space.coordinates(reduced.specialize(p)) for p in samples)
        return raw, lambda p: find(reduced.coordinates(space.specialize(p)))

    blocks = list(_blocks(space.ring, space.equations, space.open_conditions))
    if count_only:
        if field == "real" and len(blocks) == 1 and space.ring.ngens() >= 2:
            # The nonlinear real algorithms already enumerate the cells.
            # Retain their locator for subsequent orbit and point queries.
            return len(space._marked_cells(field, limit)[0])
        return prod(_chart(*data, field, limit, True) for _, data in blocks)
    cells = [(indices, _chart(*data, field, limit)) for indices, data in blocks]
    return cells[0][1] if len(cells) == 1 else _product_cells(space.ring.ngens(), cells, limit)


def number_of_connected_components(space, field, labeled, max_cells):
    r"""
    Count the connected components of a projective realization space.

    INPUT:

    - ``space`` -- a realization space over `\QQ`

    - ``field`` -- ``'real'`` or ``'complex'``

    - ``labeled`` -- boolean, whether to keep the row labels fixed

    - ``max_cells`` -- positive integer bounding cell enumeration when needed

    OUTPUT: a nonnegative integer

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: from hyperplane_arrangements.connected import number_of_connected_components
        sage: S = RealizationSpace(matroids.Uniform(2, 6))
        sage: number_of_connected_components(S, 'real', True, 100)
        60
    """
    _check_options(space, field, labeled, max_cells)
    if space.ring.one() in space.equations:
        return 0
    if field == "complex" and not space.equations:
        return 1
    if not labeled:
        if _unordered_uniform(space):
            return 1
        return len(space.connected_components(field, labeled=False, max_cells=max_cells))
    if space._marked_cells.is_in_cache(field, index(max_cells)):
        return len(space._marked_cells(field, index(max_cells))[0])
    if field == "real" and all(f.total_degree() <= 1
                               for f in (*space.equations, *space.open_conditions)):
        return linear_cell_count(space.ring, space.equations, space.open_conditions)
    return marked_cells(space, field, index(max_cells), count_only=True)
