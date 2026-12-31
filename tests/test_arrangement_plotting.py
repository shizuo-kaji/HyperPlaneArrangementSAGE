from conftest import require_sage

from hyperplane_arrangements.arrangement_plotting import (
    affine_intersection,
    plot_arrangement,
    constructive_points,
    hyperplanes_through_flat,
    segment_from_row,
)


def test_segment_from_row_clips_affine_line():
    segment = segment_from_row([1, 0, -1], xlim=(0, 2), ylim=(0, 2))
    assert segment == ((1.0, 0), (1.0, 2))

    assert segment_from_row([0, 0, 1], xlim=(0, 2), ylim=(0, 2)) is None


def test_affine_intersection():
    point = affine_intersection([1, 0, -1], [0, 1, -2])
    assert point == (1.0, 2.0)

    assert affine_intersection([1, 0, -1], [2, 0, -3]) is None


def test_close_distinct_pencils_and_algebraic_coordinates():
    require_sage()
    from sage.all import AA, QQ
    from hyperplane_arrangements import HyperplaneArrangement

    delta = QQ(1) / 10**10
    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 0], [1, 1, 0],
                               [1, 0, -delta], [1, 1, -delta]])
    points = constructive_points(A, range(5))
    assert {carriers for _, _, carriers in points} == {(0, 1, 2), (1, 3, 4)}
    root = AA(2).sqrt()
    assert affine_intersection([1, 0, -root], [0, 1, 0]) == (float(root), 0.0)
    assert segment_from_row([delta, 0, -delta], (0, 2), (0, 2)) == ((1.0, 0), (1.0, 2))


def test_constructive_plotting_helpers_find_carriers():
    require_sage()
    from hyperplane_arrangements import HyperplaneArrangement

    A = HyperplaneArrangement([
        [1, 0, -1], [0, 1, -1], [1, -1, 0], [1, 1, -2], [1, 0, 0],
    ])
    assert hyperplanes_through_flat(A, (0, 1)) == (0, 1, 2, 3)
    points = constructive_points(A, (0, 1))
    assert len(points) == 1
    point, flat, carriers = points[0]
    assert point == (1.0, 1.0)
    assert flat == (0, 1)
    assert carriers == (0, 1, 2, 3)


def test_plot_affine_chart_uses_numeric_contours_and_velocity_components():
    require_sage()
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.quiver import Quiver
    from hyperplane_arrangements import HyperplaneArrangement

    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    x, y, t = A.v
    ax = Figure().subplots()
    plot_arrangement(A, [2*x*t, -y], ax=ax, xlim=(0, 1), ylim=(0, 1),
           observations={}, levels=2, nx=3, ny=2)
    arrows = next(c for c in ax.collections if isinstance(c, Quiver))
    np.testing.assert_allclose(arrows.U, [0, 1, 2, 0, 1, 2])
    np.testing.assert_allclose(arrows.V, [0, 0, 0, -1, -1, -1])
