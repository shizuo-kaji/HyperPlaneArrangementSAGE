import numpy as np
import pytest

from conftest import require_sage

require_sage()

from sage.all import QQ

from hyperplane_arrangements.piecewise import PolyhedralComplex
from hyperplane_arrangements.fit import evaluation_matrix
from hyperplane_arrangements.legendre_fit import (
    LegendreFitPlan, LocalLegendreField, exact_legendre_basis,
)


@pytest.fixture(scope='module')
def strip():
    return PolyhedralComplex([
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(1, 0), (2, 0), (1, 1), (2, 1)],
    ])


def test_vorticity_on_two_sides(strip):
    mid = (1, QQ(1)/2)
    # (0, 0) on the left and (0, (x-1)y(1-y)) on the right
    velocity = [(mid, (0, 0))]
    curls = [(mid, 0, 0), (mid, QQ(1)/4, 1)]
    report = strip.fit(velocity, 3, vorticity=curls)
    numeric = strip.fit_legendre(velocity, 3, vorticity=curls)
    field = report.field
    assert report.exact and report.interpolates and not report.unique
    assert report.residual < 1e-25
    assert np.allclose(field.evaluate(mid), [[0, 0]])
    assert numeric.row() == report.row() and numeric.residual < 1e-25
    for side, omega in enumerate([0.0, 0.25]):
        assert float(field[side].curl()(*mid, 1)) == pytest.approx(omega, abs=1e-12)
        assert numeric.field.vorticity(mid, cell=side)[0] == pytest.approx(omega, abs=1e-12)
    assert np.isnan(numeric.field.vorticity([(1.25, 0.5)], cell=0)).all()


def test_observation_side_validation_even_in_empty_model(strip):
    for fit in (strip.fit, strip.fit_legendre):
        with pytest.raises(ValueError, match='cell index'):
            fit([], 0, vorticity=[((1, QQ(1)/2), 0)])
        with pytest.raises(ValueError, match='does not contain'):
            fit([], 0, vorticity=[((0, QQ(1)/2), 0, 1)])
        with pytest.raises(ValueError, match='outside'):
            fit([((3, 1), (0, 0))], 0)
    with pytest.raises(ValueError, match='dimension'):
        strip.fit([((0, 0), (0,))], 0)


def test_shared_vorticity_at_higher_smoothness(strip):
    mid = (1, QQ(1)/2)
    basis = strip.basis(3, smoothness=1)
    observations = [(mid, 3), (mid, 3, 0), (mid, 3, 1)]
    A, b, exact = evaluation_matrix(strip, [], basis, smoothness=1, vorticity=observations)
    assert exact
    assert A[0] == A[1] == A[2]
    assert list(b) == [3, 3, 3]
    report = strip.fit_legendre([], 3, smoothness=1, vorticity=observations)
    assert report.rank == 1 and report.interpolates


def test_vorticity_only_recovers_planar_divergence_free_bubble():
    square = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)]])
    # The cubic divergence-free tangent space is the rotated gradient of
    # x(1-x)y(1-y); its vorticity at the centre is one.
    report = square.fit([], 3, constraint='divergence-free',
                               vorticity={(QQ(1)/2, QQ(1)/2): 1})
    field = report.field
    assert report.dimension == report.rank == 1
    assert report.exact and report.interpolates
    assert field[0].divergence() == 0
    assert np.allclose(field.evaluate([[0.25, 0.5]]), [[0, -0.125]])
    legendre = square.fit_legendre([], 3, constraint='divergence-free',
                                  vorticity={(QQ(1)/2, QQ(1)/2): 1})
    assert legendre.row() == report.row()
    assert np.allclose(legendre.field.evaluate([[0.25, 0.5]]), [[0, -0.125]])


def test_repeated_velocity_and_zero_model(strip):
    mid = (1, QQ(1)/2)
    report = strip.fit([(mid, (0, 0)), (mid, (2, 0))], 1)
    field = report.field
    assert np.allclose(field.evaluate(mid), [[1, 0]])
    assert report.residual == pytest.approx(2)
    assert report.exact and not report.interpolates
    report = strip.fit([], 0, vorticity=[(mid, QQ(1)/3, 0)])
    assert report.dimension == report.rank == 0 and report.augmented_rank == 1
    assert report.residual == pytest.approx(1/9)


def test_float_observations_use_numerical_ranks(strip):
    report = strip.fit([((1.0, 0.25), (0.5, 0.0))], 2)
    assert not report.exact and report.residual < 1e-25


def test_local_legendre_on_the_degree_nine_hexagonal_ring():
    from hyperplane_arrangements import irregular_annulus

    ring = irregular_annulus()
    rng = np.random.default_rng(20260922)
    training, validation = [], []
    velocity, expected = [], []
    wall_forms = np.asarray(ring.cells[0].facets.rows(), dtype=float)
    for c, cell in enumerate(ring.cells):
        vertices = np.array(cell.vertices())
        points = rng.dirichlet(np.ones(len(vertices)), size=128) @ vertices
        # A degree-eight bubble supported on the first quadrilateral. The
        # square of its wall product makes its first derivatives match zero.
        values = np.zeros((len(points), 2))
        if c == 0:
            centre = np.mean(vertices, axis=0)
            wall_values = points @ wall_forms[:, :2].T + wall_forms[:, 2]
            scales = wall_forms[:, :2] @ centre + wall_forms[:, 2]
            bubble = np.prod(wall_values / scales, axis=1)**2
            values = bubble[:, None] * np.array([0.5, -1.0])
        training.extend(points[:110])
        validation.extend(points[110:])
        velocity.extend(values[:110])
        expected.extend(values[110:])
    report = ring.fit_legendre(zip(training, velocity), 9, smoothness=1)
    field = report.field
    assert report.rank == report.dimension == 312
    assert not report.exact
    assert np.allclose(field.evaluate(validation), expected, atol=1e-7)
    assert np.max(field.boundary_leakage()) < 1e-7
    assert np.max(field.smoothness_profile(1)) < 1e-7
    assert np.isnan(field.evaluate([[3.0, 3.0]])).all()


def test_exact_basis_in_local_legendre_coordinates(strip, monkeypatch):
    from hyperplane_arrangements import legendre_fit
    from hyperplane_arrangements.coefficient_model import orthonormal_rowspace

    rng = np.random.default_rng(4)
    points = np.column_stack((rng.uniform(0, 2, 30), rng.uniform(0, 1, 30)))
    field = LocalLegendreField(strip, 4)
    nodes, normals, owners = field.boundary_nodes(7)
    assert len(nodes) == 6 * 7
    for smoothness, constraint in ((0, None), (1, None), (0, 'divergence-free'),
                                   (0, 'curl-free'), (0, 'harmonic')):
        Z, dimension = exact_legendre_basis(strip, 4, smoothness=smoothness,
                                            constraint=constraint)
        assert dimension == Z.shape[1] == strip.dimension(4, 'syzygy', smoothness,
                                                          constraint=constraint)
        assert Z.shape[0] == field.coefficients.size
        assert np.allclose(Z.T @ Z, np.eye(dimension), atol=1e-12)
        rows = field.constraint_matrix(smoothness, constraint=constraint)
        assert np.max(np.abs(rows @ Z)) < 1e-12
        assert rows.shape[1] - np.linalg.matrix_rank(rows) == dimension

        field.coefficients[:] = (Z @ rng.normal(size=dimension)).reshape(field.coefficients.shape)
        flat = field.coefficients.ravel()
        assert np.allclose(field.velocity_matrix(points) @ flat, field.evaluate(points).ravel())
        assert np.allclose(field.curl_matrix(points) @ flat, field.vorticity(points))
        assert np.allclose(field.divergence_matrix(points) @ flat, field.divergence(points))
        leak = field.normal_matrix(nodes, normals, owners) @ flat
        assert np.max(np.abs(leak)) < 1e-12
        assert np.max(np.abs(leak)) == pytest.approx(np.max(field.boundary_leakage(7)), abs=1e-13)
        if constraint == 'divergence-free':
            assert np.max(np.abs(field.divergence(points))) < 1e-12
        elif constraint == 'curl-free':
            assert np.max(np.abs(field.vorticity(points))) < 1e-12
        elif constraint is None and smoothness == 0:
            # Compare the split projector with an independent basis and
            # a single projector formed in the full coefficient space.
            with monkeypatch.context() as check:
                check.setattr(legendre_fit, '_orthonormal_blocks', orthonormal_rowspace)
                W, _ = exact_legendre_basis(strip, 4, method='restriction')
            assert Z.shape == W.shape
            assert np.allclose(Z @ (Z.T @ W), W, atol=1e-12)
            matching = field.constraint_matrix(0, tangency=False)
            assert np.linalg.matrix_rank(matching) == 2 * 5
            assert np.max(np.abs(matching @ Z)) < 1e-12

    assert exact_legendre_basis(strip, 0, smoothness=0)[0].shape == (4, 0)
    with pytest.raises(ValueError, match='cell of the decomposition'):
        LocalLegendreField(strip, 2).velocity_matrix([(5.0, 5.0)])


def test_legendre_plan_reuses_mixed_design_and_matches_exact_subspace(monkeypatch):
    from hyperplane_arrangements import legendre_fit

    # Different side lengths test both scale factors in the derivative rows.
    X = PolyhedralComplex([
        [(0, 0), (3, 0), (0, 1), (3, 1)],
        [(3, 0), (5, 0), (3, 1), (5, 1)],
    ])
    sites = [(4, 0.5), (1, 0.2), (2, 0.4), (4, 0.5)]
    curls = [(3, 0.5), (3, 0.5), (1, 0.5)]
    plan = LegendreFitPlan(X, sites, 4, constraint='divergence-free',
                           vorticity_points=curls, vorticity_cells=[1, 0, None])
    F = LocalLegendreField(X, 4)
    Z, dim = exact_legendre_basis(X, 4, constraint='divergence-free')
    A = np.vstack([F.velocity_matrix(sites), F.curl_matrix(curls, [1, 0, 0])]) @ Z
    rng = np.random.default_rng(924)
    Y = rng.normal(size=(len(A), 3))
    expected, _, rank, _ = np.linalg.lstsq(A, Y, rcond=None)
    assert plan.dimension == dim and plan.rank == rank

    # The plans are reusable even after callers mutate the returned fields.
    monkeypatch.setattr(legendre_fit, "svd", lambda *a, **kw: pytest.fail("second SVD"))
    velocities = Y[:-3].T.reshape(3, len(sites), 2)
    reports = plan.fit_many(velocities, vorticity=Y[-3:].T)
    assert len(reports) == 3
    for j, report in enumerate(reports):
        assert not report.exact and report.augmented_rank == rank + 1
        assert np.allclose(report.field.coefficients.ravel(), Z @ expected[:, j])
        assert report.residual == pytest.approx(np.linalg.norm(A @ expected[:, j] - Y[:, j])**2)
    reports[0].field.coefficients.fill(0)
    first = plan.fit(velocities[0], vorticity=Y[-3:, 0])
    assert np.allclose(first.field.coefficients.ravel(), Z @ expected[:, 0])


def test_legendre_repeated_sites_close_to_a_fixed_corner():
    from hyperplane_arrangements import LegendreFitPlan, l_shape

    p = (1e-6, 1e-6)
    plan = LegendreFitPlan(l_shape(), [p, p], 2)
    good, bad = plan.fit_many([[(1, 0), (1, 0)], [(1, 0), (1.0000001, 0)]])
    assert good.rank == good.augmented_rank == 2
    assert bad.rank == 2 and bad.augmented_rank == 3
    assert good.residual < 1e-16
    assert bad.residual == pytest.approx(5e-15, rel=1e-4, abs=0)


def test_legendre_curl_free_on_a_small_rotated_square():
    # Both components equal to (x+y)(2L-x-y)/(2L^2) give a tangential
    # curl-free field. Scaling the square must not change consistency.
    L = QQ(1)/10000
    square = PolyhedralComplex([[(0, 0), (L, L), (0, 2*L), (-L, L)]])
    p = (L/2, L)
    plan = LegendreFitPlan(square, [p], 2, constraint='curl-free', vorticity_points=[p])
    good, bad = plan.fit_many([[(3/8, 3/8)]] * 2, vorticity=[[0], [1e-7]])
    assert good.rank == good.augmented_rank == 2
    assert bad.augmented_rank == 3
    assert np.allclose(good.field.coefficients, bad.field.coefficients)
    assert good.residual < 1e-16


def test_legendre_numerically_zero_rows_and_empty_design(strip):
    # At a corner both velocity components must vanish. A curl observation
    # also vanishes identically on the curl-free subspace.
    plan = LegendreFitPlan(strip, [(0, 0)], 3, constraint='curl-free',
                           vorticity_points=[(0.5, 0.5)])
    assert plan.rank == 0 < plan.dimension
    good, bad = plan.fit_many([[(0, 0)], [(3, 0)]], vorticity=[[0], [4]])
    assert good.interpolates and not bad.interpolates
    assert bad.residual == pytest.approx(25)
    assert not np.any(bad.field.coefficients)
    empty = strip.fit_legendre([], 3)
    assert empty.rank == empty.augmented_rank == 0 < empty.dimension
    assert empty.field.evaluate([]).shape == (0, 2)
    with pytest.raises(ValueError, match='vorticity'):
        plan.fit([(1, 0)])
    with pytest.raises(ValueError, match='finite'):
        plan.fit([(1, 0)], vorticity=[np.inf])


def test_legendre_vertex_contact_and_degree_below_matching_order():
    complex_ = PolyhedralComplex([
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 1), (2, 1), (2, 2), (1, 2)],
    ])
    data = [((QQ(1)/2, QQ(1)/3), (1, -1)), ((QQ(3)/2, QQ(5)/3), (-3, 2))]
    report = complex_.fit_legendre(data, 2, smoothness=1)
    field = report.field
    assert report.dimension == complex_.dimension(2, smoothness=1)
    assert np.max(field.smoothness_profile(1)) < 1e-10
    report = complex_.fit_legendre(data, 0, smoothness=3)
    field = report.field
    assert report.dimension == 0
    assert report.residual == pytest.approx(15.0)
    assert np.allclose(field.evaluate([[1, 1]]), [[0, 0]])


def test_exact_real_measurement_outside_coefficient_field(strip):
    from sage.all import AA

    x = AA(2).sqrt() / 2
    report = strip.fit([((x, QQ(1)/2), (x, 0))], 2)
    field = report.field
    assert not report.exact
    assert np.allclose(field.evaluate([[float(x), 0.5]]), [[float(x), 0]])
