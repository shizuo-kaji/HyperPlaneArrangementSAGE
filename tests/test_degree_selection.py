import numpy as np
import pytest

from conftest import require_sage

require_sage()

from sage.all import QQ

from hyperplane_arrangements import ConvexPolyhedralDomain, l_shape
from hyperplane_arrangements.degree_selection import block_loo_score, block_loo_scores


def test_block_formula_agrees_with_direct_velocity_deletions():
    rng = np.random.default_rng(631)
    A = rng.normal(size=(18, 5))
    Y = rng.normal(size=(18, 4))
    errors = []
    for rows in np.arange(18).reshape(-1, 3):
        keep = np.ones(18, dtype=bool)
        keep[rows] = False
        coeffs = np.linalg.lstsq(A[keep], Y[keep], rcond=None)[0]
        errors.append(np.linalg.norm(A[rows] @ coeffs - Y[rows], axis=0)**2)
    expected = np.sqrt(np.mean(errors, axis=0))
    scores = block_loo_scores(A, Y, 3)
    assert scores.shape == (4,)
    assert scores == pytest.approx(expected)
    assert block_loo_score(A, Y[:, 0], 3) == pytest.approx(expected[0])
    with pytest.raises(ValueError):
        block_loo_scores(A, Y[:, 0], 3)
    with pytest.raises(ValueError):
        block_loo_score(A, Y, 3)


def test_deletion_rank_loss_even_when_the_full_design_has_full_rank():
    A = np.array([[1, 0], [0, 1], [1, 0], [2, 0], [3, 0], [4, 0]])
    assert np.linalg.matrix_rank(A) == 2
    assert np.isinf(block_loo_score(A, np.ones(6), 2))
    assert np.all(np.isinf(block_loo_scores(A, np.ones((6, 2)), 2)))


def test_zero_model_scores_are_root_mean_square_block_norms():
    A = np.empty((6, 0))
    Y = np.column_stack((np.ones(6), np.arange(6)))
    assert block_loo_score(A, Y[:, 0], 2) == pytest.approx(np.sqrt(2))
    assert block_loo_scores(A, Y, 2) == pytest.approx(np.linalg.norm(Y, axis=0) / np.sqrt(3))


@pytest.fixture(scope="module")
def line():
    return ConvexPolyhedralDomain.whole_space(1)


@pytest.fixture(scope="module")
def L():
    return l_shape()


def test_degree_selection_on_an_interval(line):
    data = [((x,), (1 + 3 * x,)) for x in (-2, -1, 0, 1, 2)]
    best, scores = line.select_degree(data, [4, 1, 0])
    assert best == 1 and scores[1] < 1e-12
    assert scores[0] > 1 and np.isinf(scores[4])
    with pytest.raises(ValueError, match='full column rank'):
        line.select_degree(data, [4])


def test_piecewise_degree_selection_and_exterior_residual_floor(L, monkeypatch):
    data = [((QQ(1)/3, QQ(1)/3), (1, 0)), ((1, QQ(1)/2), (0, 0))]
    original = L.basis

    def bounded(k, **options):
        assert k <= 5
        return original(k, **options)

    monkeypatch.setattr(L, "basis", bounded)
    degree, scores = L.select_degree(data, [9, 0, 5, 8], smoothness=1, constraint='divergence-free')
    assert degree == 0 and scores[0] == pytest.approx(np.sqrt(0.5))
    assert all(np.isinf(scores[k]) for k in (5, 8, 9))
    assert L.residual_floor([((1, 1), (3, 4))]) == pytest.approx(25)


def test_tolerance_search_uses_exact_sse_on_both_sides_of_threshold(line):
    data = [((0,), (0,)), ((1,), (1,)), ((2,), (2,))]
    assert line.fit_to_tolerance(data, 2).degree == 0
    assert line.fit_to_tolerance(data, QQ(2) - QQ(1)/10**24).degree == 1
    report = line.fit_to_tolerance(data, 0)
    assert report.exact and report.residual == 0
    assert report.field[0] == line.x[0]
    with pytest.raises(ValueError, match='through 0'):
        line.fit_to_tolerance(data, 0, max_degree=0)
    with pytest.raises(ValueError, match='max_degree'):
        line.fit_to_tolerance(data, 0, max_degree=-1)
    with pytest.raises(ValueError, match='nonnegative'):
        line.fit_to_tolerance(data, np.nan)


def test_tolerance_floor_at_repeated_oblique_wall_site():
    P = ConvexPolyhedralDomain([[1, 1, 0]])
    data = [((0, 0), (3, 1)), ((0, 0), (1, -1))]
    floor = P.residual_floor(data, exact=True)
    assert floor == 8
    with pytest.raises(ValueError, match='residual floor'):
        P.fit_to_tolerance(data, floor - QQ(1)/10**30)
    report = P.fit_to_tolerance(data, floor)
    assert report.degree == 0 and report.residual == floor
    assert P.evaluate_exact(report.field, (0, 0)) == [1, -1]


def test_tolerance_recovers_exact_fit_of_binary_measurements(line):
    data = [((0.0,), (0.1,)), ((1.0,), (0.2,))]
    report = line.fit_to_tolerance(data, 0)
    assert report.degree == 1 and report.residual == 0
    assert line.evaluate_exact(report.field, (1,)) == [QQ((0.2).as_integer_ratio())]


def test_piecewise_tolerance_search_with_repeated_interface_observations(L):
    p = (1, QQ(1)/2)
    data = [(p, (1, 0)), (p, (3, 0))]
    assert L.residual_floor(data) == pytest.approx(2)
    report = L.fit_to_tolerance(data, 2, smoothness=1)
    field = report.field
    assert report.degree > 0 and report.residual == 2
    assert all(L.cells[c].domain.evaluate_exact(field[c], p) == [2, 0]
               for c in L.incident_cells(p))
    assert L.fit(data, report.degree - 1, smoothness=1).residual > 2
    with pytest.raises(ValueError, match='residual floor'):
        L.fit_to_tolerance(data, 1, smoothness=1)


def test_nearby_measurements_remain_distinct_for_the_bound_and_exact_fit(line):
    a = 0.1
    b = np.nextafter(a, 1.0)
    data = [((a,), (0.0,)), ((b,), (1.0,))]
    assert line.interpolation_degree_bound(data) == 1
    report = line.fit_to_tolerance(data, 0)
    assert report.degree == 1 and report.residual == 0
    field = line.lagrange_interpolant(data)
    for point, value in data:
        assert line.evaluate_exact(field, point) == list(value)
        assert line.evaluate_exact(report.field, point) == list(value)


def test_zero_tolerance_keeps_the_least_degree_for_nearly_coincident_sites(line):
    a = 0.1
    b = np.nextafter(a, 1.0)
    c = np.nextafter(b, 1.0)
    # Equally spaced binary points admit an affine interpolant, although
    # the numerical design loses rank before the degree-two upper bound.
    data = [((a,), (0.0,)), ((b,), (1.0,)), ((c,), (2.0,))]
    for limit in (None, 1):
        report = line.fit_to_tolerance(data, 0, max_degree=limit)
        assert report.exact and report.degree == 1 and report.residual == 0
        for point, value in data:
            assert line.evaluate_exact(report.field, point) == list(value)


def test_measured_data_and_real_extension_sites_allow_numerical_search():
    from sage.all import AA
    P = ConvexPolyhedralDomain.whole_space(1)
    data = [((AA(2).sqrt(),), (0.25,)), ((AA(3).sqrt(),), (0.5,))]
    assert P.interpolation_degree_bound(data) == 1
    report = P.fit_to_tolerance(data, 0.1)
    assert report.degree == 0 and not report.exact
    report = P.fit_to_tolerance([((1.0,), (0.25,))], 1, exact=True)
    assert report.exact and 'residual' in repr(report)


def test_fit_to_tolerance_supports_constraints():
    unit_tri = ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (0, 1)])
    q = QQ
    data = [((q(1)/3, q(1)/3), (1, -1))]
    report = unit_tri.fit_to_tolerance(data, 0, constraint='divergence-free')
    assert report.exact and report.interpolates and report.field.divergence() == 0
    with pytest.raises(ValueError, match='max_degree is required'):
        unit_tri.fit_to_tolerance(data, 0, constraint='harmonic')
    harm = unit_tri.fit_to_tolerance(data, 0, constraint='harmonic', max_degree=6)
    assert harm.exact and harm.interpolates and all(c == 0 for c in harm.field.laplacian())
