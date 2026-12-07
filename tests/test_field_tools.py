import numpy as np

from hyperplane_arrangements import field_tools as ft
from hyperplane_arrangements.field_tools import (
    boundary_samples,
    distance_to_segment,
    evaluate_polynomial_field,
    field_on_grid,
    fit_unconstrained_polynomial,
    grid_inside_polygon,
    min_distance_to_boundary,
    monomial_exponents,
    monomial_matrix,
    point_in_polygon,
    polygon_outline,
    sample_random_points_in_polygon,
    velocity_design_matrix,
)


def test_polygon_geometry_helpers():
    vertices = [(0, 0), (1, 0), (0, 1)]

    outline = polygon_outline(vertices)
    assert outline.shape == (4, 2)
    assert np.allclose(outline[0], outline[-1])

    assert point_in_polygon((0.2, 0.2), vertices)
    assert not point_in_polygon((1.2, 0.2), vertices)
    assert distance_to_segment((0.5, 1.0), (0, 0), (1, 0)) == 1.0
    assert min_distance_to_boundary((0.25, 0.25), vertices) > 0


def test_sampling_and_grid_helpers():
    vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]

    pts = sample_random_points_in_polygon(vertices, 20, seed=123, min_dist_from_boundary=0.05)
    assert pts.shape == (20, 2)
    assert all(point_in_polygon(pt, vertices) for pt in pts)

    xs, ys, mask = grid_inside_polygon(vertices, nx=8, ny=9, pad_fraction=0)
    assert mask.shape == (9, 8)

    vx, vy, speed = field_on_grid(lambda p: np.column_stack((p[:, 0], -p[:, 1])), xs, ys, mask)
    assert vx.shape == mask.shape
    assert vy.shape == mask.shape
    assert speed.shape == mask.shape
    assert np.isnan(vx[~mask]).all()


def test_boundary_samples_shape_and_normals():
    vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]
    points, normals, arclength = boundary_samples(vertices, samples_per_edge=3)

    assert points.shape == (12, 2)
    assert normals.shape == (12, 2)
    assert arclength.shape == (12,)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)


def test_unconstrained_polynomial_fit_round_trips_linear_field():
    points = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 1]], dtype=float)
    vectors = np.column_stack((1 + 2 * points[:, 0] - points[:, 1], 3 + points[:, 0] + 4 * points[:, 1]))

    assert monomial_exponents(1) == [(0, 0), (0, 1), (1, 0)]
    assert monomial_matrix(points, 1).shape == (5, 3)
    assert velocity_design_matrix(points, 1).shape == (10, 6)

    coeffs = fit_unconstrained_polynomial(points, vectors, degree=1)
    predicted = evaluate_polynomial_field(coeffs, points, degree=1)
    assert np.allclose(predicted, vectors)


def test_samplers_accept_sage_integer_seeds():
    """Under the Sage kernel every integer literal is a Sage ``Integer``.

    ``np.random.default_rng`` rejects those outright, so the helpers must coerce
    the seed rather than making every notebook call site wrap it in ``int()``.
    """
    from sage.all import Integer

    vertices = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    pts = ft.sample_random_points_in_polygon(vertices, 5, seed=Integer(4321))
    assert pts.shape == (5, 2)
    # the coercion must not change the stream
    same = ft.sample_random_points_in_polygon(vertices, 5, seed=4321)
    assert np.allclose(pts, same)


def test_clockwise_closed_boundary_uses_outward_normals():
    square = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]
    points, normals, arclength = boundary_samples(square, samples_per_edge=2)
    assert points.shape == (8, 2) and arclength.shape == (8,)
    assert np.allclose(np.sum((points - 0.5) * normals, axis=1), 0.5)
    assert np.allclose(arclength, np.arange(8) / 8)


def test_planar_polynomial_batch_specializes_the_chart_and_handles_empty_input():
    from types import SimpleNamespace
    from sage.all import PolynomialRing, QQ

    S = PolynomialRing(QQ, names=('x', 'y', 't'))
    x, y, t = S.gens()
    A = SimpleNamespace(S=S)
    vf = [x*y*t**2 + 2*x, x**2*t + y*t]
    points = np.array([[0.3, -0.5], [1.5, 0.7], [-1., 2.]])
    assert np.allclose(ft.evaluate_planar_field_batch(A, vf, points),
                       [ft.evaluate_planar_field(A, vf, pt) for pt in points])
    assert np.allclose(ft.evaluate_planar_vorticity_batch(A, vf, points), points[:, 0])
    assert ft.evaluate_planar_field_batch(A, vf, []).shape == (0, 2)
    assert ft.evaluate_planar_vorticity_batch(A, vf, []).shape == (0,)


def test_empty_grid_and_zero_samples_keep_their_spatial_shape():
    def fail(points):
        raise AssertionError("empty grid must not invoke the evaluator")
    mask = np.zeros((3, 2), dtype=bool)
    vx, vy, speed = field_on_grid(fail, [0, 1], [0, 1, 2], mask)
    assert all(np.isnan(a).all() for a in (vx, vy, speed))
    assert np.isnan(ft.vorticity_on_grid(fail, [0, 1], [0, 1, 2], mask)).all()
    assert sample_random_points_in_polygon([(0, 0), (1, 0), (0, 1)], 0).shape == (0, 2)
    assert ft.sample_points_in_polyhedron(np.vstack([np.eye(3), np.zeros(3)]), 0).shape == (0, 3)


def test_rk4_trajectories_follow_a_rotation_and_stop_on_request():
    def rotation(p):
        return np.column_stack((-p[:, 1], p[:, 0]))

    seeds = np.array([[1.0, 0.0], [0.0, 0.5]])
    tracks = ft.rk4_trajectories(rotation, seeds, 2 * np.pi, 2 * np.pi / 400)
    assert tracks.shape == (2, 401, 2)
    assert np.allclose(tracks[:, 0], seeds) and np.allclose(tracks[:, -1], seeds, atol=1e-8)
    assert np.allclose(np.linalg.norm(tracks, axis=2), [[1.0], [0.5]], atol=1e-8)
    assert np.allclose(seeds, [[1.0, 0.0], [0.0, 0.5]])

    stopped = ft.rk4_trajectories(lambda p: np.ones_like(p), np.zeros((1, 2)), 1.0, 0.1,
                                  stop=lambda p: p[:, 0] >= 0.35)
    assert np.allclose(stopped[0, -1], [0.4, 0.4])
