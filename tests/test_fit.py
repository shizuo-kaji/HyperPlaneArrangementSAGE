"""Tests for the least-squares fitting pipelines in ``fit.py``."""
import numpy as np
import pytest

from conftest import require_sage

require_sage()

from sage.all import QQ, RDF, PolynomialRing, matrix, vector

from hyperplane_arrangements import ConvexPolyhedralDomain, PiecewiseField, VectorField, l_shape
from hyperplane_arrangements.fit import _solve_design, evaluation_matrix


@pytest.fixture(scope="module")
def triangle():
    return ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (0, 1)])


_SAMPLE_POINTS = [
    (0.20, 0.20), (0.50, 0.20), (0.20, 0.50), (0.30, 0.30),
    (0.10, 0.60), (0.60, 0.10), (0.35, 0.45), (0.45, 0.35),
]


def test_velocity_and_curl_fits_recover_a_tangent_cubic(triangle):
    """The field (x²(1-x-y), 0) has curl x². Check each fit off the training set."""
    velocity = {(x, y): np.array([x**2 * (1 - x - y), 0.0]) for x, y in _SAMPLE_POINTS}
    vorticity = {(x, y): x**2 for x, y in _SAMPLE_POINTS}
    held_out = [(0.1, 0.2), (0.4, 0.1)]

    fit = triangle.fit(velocity, 3)
    assert fit.rank == fit.dimension == 8
    assert fit.residual < 1e-9
    assert np.allclose(triangle.evaluate(fit.field, held_out), [[0.007, 0], [0.08, 0]])

    fit = triangle.fit([], 3, vorticity=vorticity)
    assert fit.residual < 1e-9
    u, v = fit.field
    x, y = triangle.x
    curl = v.derivative(x) - u.derivative(y)
    for a, b in _SAMPLE_POINTS + held_out:
        assert float(curl(a, b, 1)) == pytest.approx(a**2, abs=1e-9)


def test_fit_vorticity_rejects_non_planar_domains():
    P = ConvexPolyhedralDomain.whole_space(3)
    with pytest.raises(ValueError, match="planar domain"):
        P.fit([], 0, vorticity=[((0, 0, 0), 1)])


def test_repeated_velocities_count_and_exact_ranks():
    P = ConvexPolyhedralDomain.whole_space(2)
    data = [((1, 2), (0, 0)), ((1, 2), (2, 4))]
    report = P.fit(data, 0)
    assert report.exact and report.row() == (0, 2, 2, 3)
    assert P.evaluate(report.field, [(1, 2)])[0] == pytest.approx([1, 2])
    assert P.residual_floor(data) == pytest.approx(10)
    assert report.residual == pytest.approx(10)
    assert not P.fit([((1., 2.), (0., 0.))], 0).exact


def test_zero_space_keeps_observations_and_empty_data_keeps_columns():
    P = ConvexPolyhedralDomain([[-1, 0], [1, -1]])
    A, b, exact = evaluation_matrix(P, [((0,), (1,)), ((1,), (0,))], [])
    assert exact and A.dimensions() == (2, 0) and list(b) == [1, 0]
    report = P.fit([((0,), (1,))], 0)
    assert report.row() == (0, 0, 0, 1)
    assert report.residual == 1
    assert P.fit([], 2).row() == (2, 1, 0, 0)


def test_polynomial_coefficient_differential_equation():
    plane = ConvexPolyhedralDomain.whole_space(2)
    x, y = plane.x
    # Both components satisfy x*d_x u + y*d_y u = 2u, so only quadratics survive.
    def quadratic_equation(u):
        return VectorField([x*p.derivative(x) + y*p.derivative(y) - 2*p for p in u], u.S)

    basis = plane.basis(3, constraint=quadratic_equation)
    assert len(basis) == 6
    assert all(all(p == 0 for p in quadratic_equation(u)) for u in basis)
    assert plane.fit([((1, 0), (1, 0))], 3, constraint=quadratic_equation).dimension == 6


def test_single_cell_observations_use_the_cell_closure():
    from sage.all import AA

    interval = ConvexPolyhedralDomain.from_vertices([(0,), (1,)])
    assert interval.fit([((AA(2).sqrt() / 2,), (1,))], 2).rank == 1
    outside = [((2,), (1,))]
    with pytest.raises(ValueError, match='outside'):
        interval.fit(outside, 0)
    with pytest.raises(ValueError, match='outside'):
        interval.select_degree(outside, [0, 2])


def test_zero_vorticity_data_and_empty_basis(triangle):
    report = triangle.fit([], 3, vorticity={p: 0.0 for p in _SAMPLE_POINTS})
    assert report.residual < 1e-9 and len(report.field) == 2
    report = triangle.fit([], 0, vorticity=[((0, 0), 1), ((0, 0), 2)])
    assert list(report.field) == [0, 0] and report.residual == pytest.approx(5)
    report = triangle.fit_to_tolerance({(0, 0): (1, 0)}, 1)
    assert report.residual == 1 and report.degree == 0


def test_joint_velocity_and_vorticity_on_convex_domain():
    P = ConvexPolyhedralDomain.whole_space(2)
    mid = (0, 0)
    report = P.fit([(mid, (1, 2))], 1, vorticity=[(mid, 4)])
    assert report.exact and report.rank == 3 and report.interpolates
    assert P.evaluate(report.field, [mid])[0] == pytest.approx([1, 2])
    assert float(report.field.curl()(*mid, 1)) == pytest.approx(4)


def test_explicit_spatial_basis_in_one_variable():
    line = ConvexPolyhedralDomain.whole_space(1)
    ring = PolynomialRing(QQ, 's')
    basis = [VectorField([ring.gen()], ring)]
    assert line.evaluate_exact(basis[0], (3,)) == [3]
    A, _, exact = evaluation_matrix(line, [((QQ(2)/3,), (1,))], basis)
    assert exact and A[0, 0] == QQ(2)/3
    report = line.fit([((2.0,), (6.0,))], 1, basis=basis)
    assert not report.exact and report.dimension == 1
    assert line.evaluate(report.field, [(1,), (2,)])[:, 0] == pytest.approx([3, 6])


def test_joint_design_matches_substitution_in_spatial_and_cone_coordinates():
    plane = ConvexPolyhedralDomain.whole_space(2)
    x, y, t = plane.S.gens()
    u, v = PolynomialRing(QQ, 'u,v').gens()
    basis = [VectorField([x*t**2/3 + x*t, t**3 + x**2*y]), VectorField([v**2, u/7])]
    p = (QQ(3)/11, QQ(5)/17)
    points = [p, p, (2, 0)]
    data = [(p, (i, -i)) for i, p in enumerate(points)]
    curls = [(p, i) for i, p in enumerate(reversed(points))]
    A, b, exact = evaluation_matrix(plane, data, iter(basis), vorticity=curls)
    assert exact and A.base_ring() is QQ
    assert list(b) == [0, 0, 1, -1, 2, -2, 0, 1, 2]
    for j, field in enumerate(basis):
        args = [p + (1,) if j == 0 else p for p in points]
        expected = [component(*p) for p in args for component in field]
        expected.extend(field.curl()(*p) for p in reversed(args))
        assert list(A.column(j)) == expected
    X, y, exact = evaluation_matrix(plane, data, basis, vorticity=curls, exact=False)
    assert not exact and X.base_ring() is y.base_ring() is RDF
    np.testing.assert_allclose(list(map(float, X.list())), list(map(float, A.list())))


def test_measured_interface_and_exact_nearby_site_in_the_same_batch():
    L = l_shape()
    S = L.cells[0].domain.S
    x = S.gen(0)
    basis = [PiecewiseField(L, [VectorField([0, 0], S), VectorField([0, x - 1], S),
                                VectorField([0, 0], S)])]
    p = (1 + 5e-10, 0.5)                   # first incident cell owns this velocity
    q = (1 + QQ(1)/10**12, QQ(1)/2)        # exactly inside the second cell
    data = [(p, (1, 2)), (q, (3, 4))]
    A, b, exact = evaluation_matrix(L, data, basis, vorticity=[(p, 1, 1), (p, 0, 0)])
    assert not exact and list(b) == [1, 2, 3, 4, 1, 0]
    assert list(A.column(0)) == [0, 0, 0, float(q[0]) - 1, 1, 0]
    with pytest.raises(ValueError, match='cell index'):
        evaluation_matrix(L, data, basis, vorticity=[(p, 1)])


@pytest.mark.parametrize('transpose', [False, True], ids=['tall', 'wide'])
def test_exact_rank_diagnostics_detect_sub_roundoff_inconsistency(transpose):
    A = matrix(QQ, [[1, 1], [2, 2], [3, 3]])
    if transpose:
        A = A.transpose()
    b = vector(QQ, A.column(0))
    assert _solve_design(A, b, True)[2:] == (1, 1)
    b[0] += QQ(1)/10**50
    assert _solve_design(A, b, True)[2:] == (1, 2)
