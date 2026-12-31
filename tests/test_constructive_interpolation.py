"""Exact interpolation certificates for the single-cell and patch constructions."""

from math import nextafter

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, QQ, Polyhedron, prod, vector

from hyperplane_arrangements import ConvexPolyhedralDomain, PolyhedralComplex
from hyperplane_arrangements.piecewise import l_shape


def _check_patch(X, data, bound, **options):
    assert X.interpolation_degree_bound(data, **options) == bound
    field = X.lagrange_interpolant(data, **options)
    for c, cell in enumerate(X.cells):
        assert cell.domain.is_tangential(field[c])
        assert field[c].degree() <= bound
        if options.get('divergence_free'):
            assert field[c].divergence() == 0
        for p, u in data:
            if cell.polyhedron.contains(p):
                assert cell.domain.evaluate_exact(field[c], p) == list(u)
    return field


def test_divergence_free_lift_on_tetrahedron():
    P = ConvexPolyhedralDomain.from_vertices([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    q = QQ(1) / 4
    data = [((q, q, q), (2, -1, 0)), ((q, 2*q, q), (1, -1, 0))]
    field = P.lagrange_interpolant(data, divergence_free=True)
    assert P.interpolation_degree_bound(data, divergence_free=True) == 6
    assert field.degree() <= 6
    assert field.divergence() == 0
    assert P.is_tangential(field)
    for p, u in data:
        assert P.evaluate_exact(field, p) == list(u)


@pytest.mark.parametrize('divergence_free, local, bound', [
    (False, False, 8), (True, False, 10), (False, True, 7), (True, True, 8),
])
def test_patch_field_on_both_sides_of_interface(divergence_free, local, bound):
    squares = [[(i, 0), (i+1, 0), (i+1, 1), (i, 1)] for i in range(3)]
    X = PolyhedralComplex(squares)
    q = QQ(1) / 2
    data = [((1, q), (1, 2)), ((2+q, 0), (2, 0))]
    field = _check_patch(X, data, bound, smoothness=1, divergence_free=divergence_free, local=local)
    x = X.cells[0].domain.x[0]
    for c in (0, 1):
        for a, b in zip(field[c], field[c+1]):
            assert (a - b) % ((x - (c+1)) ** 2) == 0


def test_all_incident_walls_constrain_a_reentrant_corner():
    X = l_shape()
    assert X.tangent_space((1, 1)).nrows() == 0
    assert X.tangent_space((1, QQ(1) / 2)).nrows() == 2
    assert X.tangent_space((AA(2).sqrt(), 0)).nrows() == 1
    with pytest.raises(ValueError, match='not compatible'):
        X.lagrange_interpolant([((1, 1), (1, 0))], divergence_free=True)
    with pytest.raises(ValueError, match='outside'):
        X.interpolation_degree_bound([((2, 2), (0, 0))])


def test_distinct_projections_when_every_coordinate_repeats():
    P = ConvexPolyhedralDomain.whole_space(2)
    sites = [(0, 0), (1, 0), (1, 1), (0, 1)]
    data = [(p, (i+1, -i)) for i, p in enumerate(sites)]
    with pytest.raises(ValueError, match='separate'):
        P.lagrange_interpolant(data, direction=(1, 1))
    field = P.lagrange_interpolant(data, divergence_free=True)
    for p, u in data:
        assert P.evaluate_exact(field, p) == list(u)
    assert field.divergence() == 0


def test_one_dimensional_tangential_interpolation():
    P = ConvexPolyhedralDomain([[-1, 0], [1, -1]])
    data = [((QQ(1)/2,), (1,))]
    assert P.evaluate_exact(P.lagrange_interpolant(data), data[0][0]) == [1]
    with pytest.raises(ValueError, match='dimension at least two'):
        P.lagrange_interpolant(data, divergence_free=True)


@pytest.mark.parametrize('divergence_free', [False, True])
def test_high_order_jets_on_an_isolated_corner_contact(divergence_free):
    X = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)],
                           [(1, 1), (2, 1), (2, 2), (1, 2)]])
    q = QQ(1) / 2
    data = [((q, q), (1, 2))]
    kwargs = dict(smoothness=3, divergence_free=divergence_free)
    field = X.lagrange_interpolant(data, **kwargs)
    # The four wall factors are supplemented by a cutoff through the
    # contact of multiplicity 4 (5 before the divergence-free lift).
    bound = X.interpolation_degree_bound(data, **kwargs)
    assert bound == 8 + int(divergence_free)
    left = X.cells[0].domain
    assert left.evaluate_exact(field[0], (q, q)) == [1, 2]
    assert left.is_tangential(field[0])
    assert field[0].degree() <= bound
    assert all(f == 0 for f in field[1])
    if divergence_free:
        assert field[0].divergence() == 0
    for f in field[0]:
        for i in range(4):
            for j in range(4-i):
                jet = f.derivative(left.x[0], i).derivative(left.x[1], j)
                assert jet(1, 1, 1) == 0


def test_facet_connected_corner_needs_no_additional_factor():
    X = l_shape()
    # The site is in the right arm. Its contact with the upper arm is the
    # reentrant corner, already covered by the one interface with the elbow.
    data = [((QQ(3) / 2, QQ(1) / 2), (1, 2))]
    assert X.interpolation_degree_bound(data, smoothness=3) == 3 + 4


def test_grouped_potential_equals_sum_of_individual_three_dimensional_lifts():
    P = ConvexPolyhedralDomain.whole_space(3)
    data = [((i, i*i, 1), (i-1, 2, 3-i)) for i in range(5)]
    x = vector(P.S, P.x)
    axis = vector(QQ, [1, 2, 3])
    projected = [axis.dot_product(vector(p)) for p, _ in data]
    t = axis.dot_product(x)
    expected = vector(P.S, [0, 0, 0])
    for (p, u), a in zip(data, projected):
        b = prod((t-c)/(a-c) for c in projected if c != a)**2
        y = x - vector(p)
        grad = vector([b.derivative(z) for z in x])
        v = vector(u)
        expected += b*v + (y.dot_product(grad)*v - v.dot_product(grad)*y)/2
    field = P.lagrange_interpolant(data, direction=axis, divergence_free=True)
    assert field.v == expected
    assert field.divergence() == 0


def test_local_projection_can_repeat_on_opposite_sides_of_an_unbounded_interface():
    X = PolyhedralComplex([Polyhedron(ieqs=[[0, -1, 0]]), Polyhedron(ieqs=[[0, 1, 0]])])
    data = [((-1, 1), (1, 2)), ((1, 1), (3, 4)), ((0, 2), (1, 4))]
    # The two interior sites project to the same coordinate. Both belong to
    # the neighbourhood of the interface site, which still has a distinct value.
    with pytest.raises(ValueError, match='separate'):
        X.lagrange_interpolant(data, direction=(0, 1))
    with pytest.raises(ValueError, match='separate'):
        X.lagrange_interpolant(data, direction=(1, 1), local=True)
    opts = dict(divergence_free=True, smoothness=2, local=True)
    assert X.interpolation_degree_bound(data, **opts) == 6
    field = X.lagrange_interpolant(data, direction=(0, 1), **opts)
    x = X.cells[0].domain.x[0]
    for a, b in zip(field[0], field[1]):
        assert (a-b) % x**3 == 0
    for c, cell in enumerate(X.cells):
        assert field[c].degree() == 6 and field[c].divergence() == 0
        for p, u in [data[c], data[2]]:
            assert cell.domain.evaluate_exact(field[c], p) == list(u)


def test_corner_and_active_wall_cutoffs_may_differ_inside_one_patch():
    X = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)],
                           [(1, 1), (2, 1), (2, 2), (1, 2)]])
    q = QQ(1)/2
    data = [((q, 1), (1, 0)), ((1, q), (0, 1)), ((1, 1), (0, 0)), ((1+q, 1+q), (1, 2))]
    for local, bound in [(True, 12), (False, 15)]:
        field = _check_patch(X, data, bound, local=local, smoothness=3, divergence_free=True)
        x, y = X.cells[0].domain.x
        for a, b in zip(field[0], field[1]):
            jump = (a-b)(x+1, y+1, 1)
            assert all(m.degree() >= 4 for m in jump.monomials())
    with pytest.raises(ValueError, match='not compatible'):
        X.lagrange_interpolant([((1, 1), (1, 0))], local=True)


@pytest.mark.parametrize('local, bound', [(True, 12), (False, 14)])
def test_vicinity_of_shared_facet_uses_same_exact_sites_for_bound_and_field(local, bound):
    X = l_shape()
    data = [((nextafter(1, 0), 0.5), (1, 1)), ((nextafter(1, 2), 0.5), (2, 1))]
    opts = dict(local=local, smoothness=3, divergence_free=True)
    assert X.interpolation_degree_bound(data, **opts) == bound
    field = X.lagrange_interpolant(data, **opts)
    for c, ((x, y), u) in enumerate(data):
        p = (QQ(x.as_integer_ratio()), QQ(y.as_integer_ratio()))
        assert field[c].degree() <= bound
        assert X.cells[c].domain.evaluate_exact(field[c], p) == list(u)
    for fn in (X.interpolation_degree_bound, X.lagrange_interpolant):
        with pytest.raises(ValueError, match='distinct'):
            fn(data + [data[0]], **opts)
