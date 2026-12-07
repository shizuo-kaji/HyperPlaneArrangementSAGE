import numpy as np
import pytest
from sage.all import QQ

from hyperplane_arrangements.piecewise import PolyhedralComplex
from hyperplane_arrangements.fit import evaluation_matrix


@pytest.fixture(scope='module')
def strip():
    return PolyhedralComplex([
        [(0, 0), (1, 0), (0, 1), (1, 1)],
        [(1, 0), (2, 0), (1, 1), (2, 1)],
    ])


def test_vorticity_on_two_sides(strip):
    mid = (1, QQ(1)/2)
    # (0, 0) on the left and (0, (x-1)y(1-y)) on the right
    report = strip.fit([(mid, (0, 0))], 3,
                              vorticity=[(mid, 0, 0), (mid, QQ(1)/4, 1)])
    field = report.field
    assert report.exact and report.interpolates and not report.unique
    assert report.residual < 1e-25
    assert np.allclose(field.evaluate(mid), [[0, 0]])
    for side, omega in enumerate([0.0, 0.25]):
        assert float(field[side].curl()(*mid, 1)) == pytest.approx(omega, abs=1e-12)


def test_observation_side_validation_even_in_empty_model(strip):
    with pytest.raises(ValueError, match='cell index'):
        strip.fit([], 0, vorticity=[((1, QQ(1)/2), 0)])
    with pytest.raises(ValueError, match='does not contain'):
        strip.fit([], 0, vorticity=[((0, QQ(1)/2), 0, 1)])
    with pytest.raises(ValueError, match='outside'):
        strip.fit([((3, 1), (0, 0))], 0)
    with pytest.raises(ValueError, match='dimension'):
        strip.fit([((0, 0), (0,))], 0)


def test_shared_vorticity_at_higher_smoothness(strip):
    mid = (1, QQ(1)/2)
    basis = strip.basis(3, smoothness=1)
    A, b, exact = evaluation_matrix(
        strip, [], basis, smoothness=1, vorticity=[(mid, 3), (mid, 3, 0), (mid, 3, 1)])
    assert exact
    assert A[0] == A[1] == A[2]
    assert list(b) == [3, 3, 3]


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


def test_exact_basis_in_local_legendre_coordinates(strip):
    from hyperplane_arrangements.legendre_fit import LocalLegendreField, exact_legendre_basis

    rng = np.random.default_rng(4)
    points = np.column_stack((rng.uniform(0, 2, 30), rng.uniform(0, 1, 30)))
    for smoothness, divergence_free in ((0, False), (1, False), (0, True)):
        field = LocalLegendreField(strip, 4)
        Z, dimension = exact_legendre_basis(strip, 4, smoothness=smoothness,
                                            divergence_free=divergence_free)
        constraint = 'divergence-free' if divergence_free else None
        assert dimension == Z.shape[1] == strip.dimension(4, 'syzygy', smoothness,
                                                          constraint=constraint)
        assert Z.shape[0] == field.coefficients.size
        assert np.allclose(Z.T @ Z, np.eye(dimension), atol=1e-12)
        assert np.max(np.abs(field.constraint_matrix(smoothness) @ Z)) < 1e-12

        field.coefficients[:] = (Z @ rng.normal(size=dimension)).reshape(field.coefficients.shape)
        flat = field.coefficients.ravel()
        assert np.allclose(field.velocity_matrix(points) @ flat, field.evaluate(points).ravel())
        assert np.allclose(field.vorticity_matrix(points) @ flat, field.vorticity(points))
        nodes, normals, owners = field.boundary_nodes(7)
        leak = field.normal_matrix(nodes, normals, owners) @ flat
        assert len(nodes) == 6 * 7 and np.max(np.abs(leak)) < 1e-12
        assert np.max(np.abs(leak)) == pytest.approx(np.max(field.boundary_leakage(7)), abs=1e-13)
        if divergence_free:
            divergence = (field.evaluate(points, (1, 0))[:, 0]
                          + field.evaluate(points, (0, 1))[:, 1])
            assert np.max(np.abs(divergence)) < 1e-12

    # The same exact space by facet restriction.
    Z, _ = exact_legendre_basis(strip, 4)
    W, _ = exact_legendre_basis(strip, 4, method='restriction')
    assert np.allclose(Z @ (Z.T @ W), W, atol=1e-12)
    assert exact_legendre_basis(strip, 0, smoothness=0)[0].shape == (4, 0)
    # Matching rows alone give the continuous fields with no wall condition.
    matching = LocalLegendreField(strip, 4).constraint_matrix(0, tangency=False)
    assert np.linalg.matrix_rank(matching) == 2 * 5
    assert np.max(np.abs(matching @ Z)) < 1e-12
    with pytest.raises(ValueError, match='cell of the decomposition'):
        LocalLegendreField(strip, 2).velocity_matrix([(5.0, 5.0)])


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
