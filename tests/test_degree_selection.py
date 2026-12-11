import numpy as np
import pytest
from sage.all import QQ

from hyperplane_arrangements import ConvexPolyhedralDomain, l_shape
from hyperplane_arrangements.degree_selection import block_loo_score, block_loo_scores


def test_block_formula_agrees_with_direct_velocity_deletions():
    rng = np.random.default_rng(631)
    A = rng.normal(size=(18, 5))
    y = rng.normal(size=18)
    errors = []
    for rows in np.arange(18).reshape(-1, 3):
        keep = np.ones(18, dtype=bool)
        keep[rows] = False
        coeffs = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        errors.append(np.linalg.norm(A[rows] @ coeffs - y[rows])**2)
    assert block_loo_score(A, y, 3) == pytest.approx(np.sqrt(np.mean(errors)))


def test_deletion_rank_loss_even_when_the_full_design_has_full_rank():
    A = np.array([[1, 0], [0, 1], [1, 0], [2, 0], [3, 0], [4, 0]])
    assert np.linalg.matrix_rank(A) == 2
    assert np.isinf(block_loo_score(A, np.ones(6), 2))
    assert block_loo_score(np.empty((6, 0)), np.ones(6), 2) == pytest.approx(np.sqrt(2))


def test_scores_for_several_right_hand_sides_share_one_factorization():
    rng = np.random.default_rng(632)
    A = rng.normal(size=(18, 5))
    Y = rng.normal(size=(18, 4))
    scores = block_loo_scores(A, Y, 3)
    assert scores.shape == (4,)
    assert np.allclose(scores, [block_loo_score(A, Y[:, t], 3) for t in range(4)])
    assert np.allclose(block_loo_scores(np.empty((18, 0)), Y, 3),
                       np.linalg.norm(Y, axis=0) / np.sqrt(6))
    singular = np.array([[1, 0], [0, 1], [1, 0], [2, 0], [3, 0], [4, 0]])
    assert np.all(np.isinf(block_loo_scores(singular, np.ones((6, 2)), 2)))
    with pytest.raises(ValueError):
        block_loo_scores(A, Y[:, 0], 3)
    with pytest.raises(ValueError):
        block_loo_score(A, Y, 3)


def test_degree_selection_on_an_interval():
    line = ConvexPolyhedralDomain.whole_space(1)
    data = [((x,), (1 + 3 * x,)) for x in (-2, -1, 0, 1, 2)]
    best, scores = line.select_degree(data, [4, 1, 0])
    assert best == 1 and scores[1] < 1e-12
    assert scores[0] > 1 and np.isinf(scores[4])
    with pytest.raises(ValueError, match='full column rank'):
        line.select_degree(data, [4])


def test_piecewise_degree_selection_and_exterior_residual_floor():
    X = l_shape()
    data = [((QQ(1)/3, QQ(1)/3), (1, 0)), ((1, QQ(1)/2), (0, 0))]
    degree, scores = X.select_degree(data, [0, 5], smoothness=1, constraint='divergence-free')
    assert degree == 0 and scores[0] == pytest.approx(np.sqrt(0.5))
    assert np.isinf(scores[5])
    repeat = [((1, QQ(1)/2), (1, 0)), ((1, QQ(1)/2), (3, 0))]
    assert X.residual_floor(repeat) == pytest.approx(2)
    assert X.residual_floor([((1, 1), (3, 4))]) == pytest.approx(25)


def test_tolerance_search_uses_exact_sse_on_both_sides_of_threshold():
    P = ConvexPolyhedralDomain.whole_space(1)
    data = [((0,), (0,)), ((1,), (1,)), ((2,), (2,))]
    assert P.fit_to_tolerance(data, 2).degree == 0
    assert P.fit_to_tolerance(data, QQ(2) - QQ(1)/10**24).degree == 1
    report = P.fit_to_tolerance(data, 0)
    assert report.exact and report.residual == 0
    assert report.field[0] == P.x[0]
    with pytest.raises(ValueError, match='through 0'):
        P.fit_to_tolerance(data, 0, max_degree=0)
    with pytest.raises(ValueError, match='max_degree'):
        P.fit_to_tolerance(data, 0, max_degree=-1)
    with pytest.raises(ValueError, match='nonnegative'):
        P.fit_to_tolerance(data, np.nan)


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


def test_tolerance_recovers_exact_fit_of_binary_measurements():
    P = ConvexPolyhedralDomain.whole_space(1)
    data = [((0.0,), (0.1,)), ((1.0,), (0.2,))]
    report = P.fit_to_tolerance(data, 0)
    assert report.degree == 1 and report.residual == 0
    assert P.evaluate_exact(report.field, (1,)) == [QQ((0.2).as_integer_ratio())]


def test_piecewise_tolerance_search_with_repeated_interface_observations():
    X = l_shape()
    p = (1, QQ(1)/2)
    data = [(p, (1, 0)), (p, (3, 0))]
    report = X.fit_to_tolerance(data, 2, smoothness=1)
    field = report.field
    assert report.degree > 0 and report.residual == 2
    assert all(X.cells[c].domain.evaluate_exact(field[c], p) == [2, 0]
               for c in X.incident_cells(p))
    assert X.fit(data, report.degree - 1, smoothness=1).residual > 2
    with pytest.raises(ValueError, match='residual floor'):
        X.fit_to_tolerance(data, 1, smoothness=1)


def test_nearby_measurements_remain_distinct_for_the_bound_and_exact_fit():
    P = ConvexPolyhedralDomain.whole_space(1)
    a = 0.1
    b = np.nextafter(a, 1.0)
    data = [((a,), (0.0,)), ((b,), (1.0,))]
    assert P.interpolation_degree_bound(data) == 1
    report = P.fit_to_tolerance(data, 0)
    assert report.degree == 1 and report.residual == 0
    field = P.lagrange_interpolant(data)
    for point, value in data:
        assert P.evaluate_exact(field, point) == list(value)
        assert P.evaluate_exact(report.field, point) == list(value)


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
