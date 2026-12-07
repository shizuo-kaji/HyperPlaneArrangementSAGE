"""Tests for the least-squares fitting pipelines in ``fit.py``."""
import numpy as np
import pytest
from sage.all import QQ, PolynomialRing

from hyperplane_arrangements import ConvexPolyhedralDomain, VectorField


@pytest.fixture(scope="module")
def triangle():
    return ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (0, 1)])


_SAMPLE_POINTS = [
    (0.20, 0.20), (0.50, 0.20), (0.20, 0.50), (0.30, 0.30),
    (0.10, 0.60), (0.60, 0.10), (0.35, 0.45), (0.45, 0.35),
]


def test_fit_vorticity_runs(triangle):
    """A curl-only model accepts identically zero measurements."""
    P = triangle
    observations = {p: 0.0 for p in _SAMPLE_POINTS}
    report = P.fit([], 3, vorticity=observations)
    assert report.residual == pytest.approx(0.0, abs=1e-9)
    assert len(report.field) == 2


def test_fit_vorticity_recovers_the_vorticity_of_a_module_element(triangle):
    """Fitting the curl of a basis element reproduces that curl pointwise."""
    from sage.all import diff

    P = triangle
    basis = P.basis(3)
    target = basis[len(basis) - 1]
    x, y = P.S.gens()[0], P.S.gens()[1]
    curl = diff(target[1], x) - diff(target[0], y)

    observations = {p: float(curl.subs({x: QQ(p[0]), y: QQ(p[1])})) for p in _SAMPLE_POINTS}
    report = P.fit([], 3, vorticity=observations)
    fitted = report.field
    assert report.residual == pytest.approx(0.0, abs=1e-8)

    fitted_curl = diff(fitted[1], x) - diff(fitted[0], y)
    for p in _SAMPLE_POINTS:
        subs = {x: QQ(p[0]), y: QQ(p[1])}
        assert float(fitted_curl.subs(subs)) == pytest.approx(observations[p], abs=1e-7)


def test_velocity_fit_recovers_an_element_of_the_module(triangle):
    P = triangle
    basis = P.basis(3)
    target = basis[0]
    x, y = P.S.gens()[0], P.S.gens()[1]

    observations = {}
    for p in _SAMPLE_POINTS:
        subs = {x: QQ(p[0]), y: QQ(p[1])}
        observations[p] = np.array([float(target[0].subs(subs)), float(target[1].subs(subs))])

    report = P.fit(observations, 3)
    assert report.residual == pytest.approx(0.0, abs=1e-9)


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
    from hyperplane_arrangements.fit import evaluation_matrix

    P = ConvexPolyhedralDomain([[-1, 0], [1, -1]])
    A, b, exact = evaluation_matrix(P, [((0,), (1,)), ((1,), (0,))], [])
    assert exact and A.dimensions() == (2, 0) and list(b) == [1, 0]
    report = P.fit([((0,), (1,))], 0)
    assert report.row() == (0, 0, 0, 1)
    assert report.residual == 1
    assert P.fit([], 2).row() == (2, 1, 0, 0)


def test_interval_syzygies_and_differential_kernels():
    interval = ConvexPolyhedralDomain.from_vertices(iter([(0,), (1,)]))
    for k in range(5):
        assert interval.cross_check(k)
    line = ConvexPolyhedralDomain.whole_space(1)
    assert len(line.basis(3, constraint='divergence-free', method='syzygy')) == 1
    assert line.dimension(3, constraint='harmonic') == 2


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


def test_vorticity_empty_basis_and_degree_zero(triangle):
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
    report = line.fit([((2.0,), (6.0,))], 1, basis=basis)
    assert not report.exact and report.dimension == 1
    assert line.evaluate(report.field, [(1,), (2,)])[:, 0] == pytest.approx([3, 6])
