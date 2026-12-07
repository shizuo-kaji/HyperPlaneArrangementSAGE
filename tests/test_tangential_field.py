import numpy as np
import pytest
from hyperplane_arrangements.tangential_field import ConvexPolygonFlow, Vortex

def test_convex_polygon_flow_init():
    vertices = [(0, 0), (1, 0), (0, 1)]
    flow = ConvexPolygonFlow(vertices, n_vortices=2, seed=42)
    assert len(flow.vortices) == 2
    assert flow.bounds is not None
    assert flow.centroid is not None
    assert len(flow.edges) == 3

def test_convex_polygon_flow_invalid_vertices():
    # Only 2 vertices
    with pytest.raises(ValueError, match="need at least three vertices"):
        ConvexPolygonFlow([(0, 0), (1, 1)])
    
    # Collinear vertices
    with pytest.raises(ValueError, match="polygon vertices must be non-collinear"):
        ConvexPolygonFlow([(0, 0), (1, 1), (2, 2)])

def test_convex_polygon_flow_velocity():
    vertices = [(0, 0), (10, 0), (10, 10), (0, 10)]
    flow = ConvexPolygonFlow(vertices, seed=42)
    vel = flow.velocity((5, 5))
    assert isinstance(vel, np.ndarray)
    assert vel.shape == (2,)

    # test out of bounds point
    with pytest.raises(ValueError, match="point lies outside the polygon"):
        flow.velocity((20, 20))

def test_convex_polygon_flow_sampling():
    vertices = [(0, 0), (1, 0), (0, 1)]
    flow = ConvexPolygonFlow(vertices, seed=42)
    pts = flow.sample_random_points(10)
    assert pts.shape == (10, 2)
    for pt in pts:
        assert flow.path.contains_point(pt)
        
    vel_dict = flow.sample_velocity(5, noise=0.1)
    assert len(vel_dict) == 5
    for k, v in vel_dict.items():
        assert isinstance(k, tuple)
        assert len(k) == 2
        assert isinstance(v, np.ndarray)

def test_vorticity_divergence():
    vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]
    flow = ConvexPolygonFlow(vertices, seed=42)
    vor = flow.vorticity((0.5, 0.5))
    div = flow.divergence((0.5, 0.5))
    assert isinstance(vor, float)
    assert isinstance(div, float)


class _AnalyticFlow(ConvexPolygonFlow):
    """A flow whose velocity is a known closed-form field.

    Overriding :meth:`velocity` isolates the central-difference stencils in
    :meth:`vorticity` and :meth:`divergence` from the vortex simulation, so the
    derivatives can be checked against exact values.
    """

    def __init__(self, vertices, field):
        super().__init__(vertices, n_vortices=1, n_steps=0, seed=0)
        self._field = field

    def velocity(self, point):
        return np.asarray(self._field(float(point[0]), float(point[1])), dtype=float)


_SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def test_vorticity_matches_a_rigid_rotation():
    """``u = (-y, x)`` has vorticity ``2`` and divergence ``0`` everywhere.

    The two stencils were previously crossed, which made ``vorticity`` compute
    ``dv/dy - du/dx`` -- zero for this field.
    """
    flow = _AnalyticFlow(_SQUARE, lambda x, y: (-y, x))
    assert flow.vorticity((0.5, 0.5)) == pytest.approx(2.0, abs=1e-6)
    assert flow.divergence((0.5, 0.5)) == pytest.approx(0.0, abs=1e-6)


def test_divergence_matches_a_pure_source():
    """``u = (x, y)`` has divergence ``2`` and vorticity ``0`` everywhere."""
    flow = _AnalyticFlow(_SQUARE, lambda x, y: (x, y))
    assert flow.divergence((0.5, 0.5)) == pytest.approx(2.0, abs=1e-6)
    assert flow.vorticity((0.5, 0.5)) == pytest.approx(0.0, abs=1e-6)


def test_vorticity_and_divergence_separate_the_two_derivative_pairs():
    """A shear field distinguishes every entry of the Jacobian.

    ``u = (3y, 5x)`` has ``du/dy = 3`` and ``dv/dx = 5``, hence vorticity ``2``;
    ``u = (7x, -2y)`` has divergence ``5``.  Crossing the stencils changes both.
    """
    shear = _AnalyticFlow(_SQUARE, lambda x, y: (3 * y, 5 * x))
    assert shear.vorticity((0.4, 0.6)) == pytest.approx(2.0, abs=1e-5)
    assert shear.divergence((0.4, 0.6)) == pytest.approx(0.0, abs=1e-5)

    stretch = _AnalyticFlow(_SQUARE, lambda x, y: (7 * x, -2 * y))
    assert stretch.divergence((0.4, 0.6)) == pytest.approx(5.0, abs=1e-5)
    assert stretch.vorticity((0.4, 0.6)) == pytest.approx(0.0, abs=1e-5)


def test_convex_flow_respects_every_wall_and_corner_of_a_closed_polygon():
    vertices = [(0, 0), (0.5, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    flow = ConvexPolygonFlow(vertices, n_vortices=2, n_steps=0, seed=42)
    for point in [(0, 0.5), (1, 0.5)]:
        assert flow.velocity(point)[0] == pytest.approx(0, abs=1e-14)
    for point in [(0.5, 0), (0.5, 1)]:
        assert flow.velocity(point)[1] == pytest.approx(0, abs=1e-14)
    for corner in _SQUARE:
        assert np.array_equal(flow.velocity(corner), [0, 0])
    vortex = flow.vortices[0]
    assert np.array_equal(flow._rankine_velocity(vortex.center, vortex), [0, 0])


def test_wall_and_oblique_corner_derivatives_use_feasible_stencils():
    verts = [(0, 0), (2, 1), (1, 2)]
    flow = _AnalyticFlow(verts, lambda x, y: (2*x + 3*y, 7*x - y))
    for point in [(0, 0), (1, 0.5), (1, 0.5000000001), (2, 1)]:
        assert flow.vorticity(point) == pytest.approx(4, abs=1e-8)
        assert flow.divergence(point) == pytest.approx(1, abs=1e-8)
    with pytest.raises(ValueError, match='outside'):
        flow.vorticity((-1, 0))
    with pytest.raises(ValueError, match='positive'):
        flow.divergence((1, 1), h=0)
    with pytest.raises(ValueError, match='convex'):
        ConvexPolygonFlow([(0, 0), (2, 0), (0.5, 0.5), (2, 2), (0, 2)])
