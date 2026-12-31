"""Exact samples, point location and budgets for the real component algorithms."""
from itertools import combinations, product
from math import factorial

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, GF, PolynomialRing, QQ

from hyperplane_arrangements._real_incidence import incidence_cells
from hyperplane_arrangements._real_linear import linear_cell_count, linear_cells
from hyperplane_arrangements._real_open import open_cells
from hyperplane_arrangements._real_plane import plane_cells
from hyperplane_arrangements.chambers import build_flats, mobius_chamber_count
from hyperplane_arrangements.connected import _chart


PLANE = PolynomialRing(QQ, names=("x", "y"))
SPACE = PolynomialRing(QQ, names=("x", "y", "z"))
x, y, z = SPACE.gens()


def _check_samples(cells, count, equations, walls, *, rational=False):
    """Every component supplies a valid witness that locates back to itself."""
    points, locate = cells
    assert len(points) == count
    for i, point in enumerate(points):
        if rational:
            assert all(c.parent() == QQ for c in point)
        assert all(not f(*point) for f in equations)
        assert all(f(*point) for f in walls)
        assert locate(point) == i
    return locate


def _signs(point, walls):
    values = [f(*point) for f in walls]
    if all(values):
        return tuple(value > 0 for value in values)
    return None


def _check_sign_grid(cells, walls, grid, error):
    """Compare with signs only for examples with connected sign regions."""
    points, locate = cells
    by_sign = {_signs(p, walls): i for i, p in enumerate(points)}
    assert len(by_sign) == len(points) and None not in by_sign
    for p in product(grid, repeat=len(points[0])):
        signs = _signs(p, walls)
        if signs is None:
            with pytest.raises(ValueError, match=error):
                locate(p)
        else:
            assert locate(p) == by_sign[signs]


def _linear(ring, equations, walls, count):
    assert linear_cell_count(ring, equations, walls) == count
    cells = linear_cells(ring, equations, walls, max_cells=count)
    _check_samples(cells, count, equations, walls, rational=True)
    assert len({_signs(p, walls) for p in cells[0]}) == count
    if count > 1:
        with pytest.raises(ValueError, match="max_cells"):
            linear_cells(ring, equations, walls, max_cells=count-1)
    return cells


def test_order_cells_with_and_without_fixed_cuts():
    R = PolynomialRing(QQ, 4, "x")
    pairs = [y-x for x, y in combinations(R.gens(), 2)]
    for cuts in [(), (0, 1), (-2, QQ(1)/3, 3)]:
        walls = pairs + [x-c for x in R.gens() for c in cuts]
        count = factorial(4+len(cuts)) // factorial(len(cuts))
        _, locate = _linear(R, (), walls, count)
        assert locate(tuple(AA(i).sqrt() for i in (2, 3, 5, 7))) == locate(
            tuple(QQ(i)/10 for i in (13, 17, 22, 26)))
        with pytest.raises(ValueError, match="wall"):
            locate((0, 1, 2, 2))


def test_slicing_identifies_coincident_walls_and_discards_constants():
    R = PolynomialRing(QQ, 4, "x")
    x, y, z, w = R.gens()
    equations = [2*y - z, 3*x + y - 4, 6*x + z - 8]
    walls = [y, z, x - QQ(4)/3, w, 3*x + y, -y + w, z-2*w]
    # Only y=0, w=0, y=w survive.
    _, locate = _linear(R, equations, walls, 6)
    a = AA(2).sqrt()
    assert locate(((4-a)/3, a, 2*a, -1)) == locate((1, 1, 2, -3))
    with pytest.raises(ValueError, match="subspace"):
        locate((1, 1, 3, -3))
    for eq, excluded in [(equations + [3*x+y-1], ()), (equations, [2*y-z])]:
        _, empty = _linear(R, eq, excluded, 0)
        with pytest.raises(ValueError, match="empty"):
            empty((1, 1, 2, -3))
    points, _ = _linear(R, equations + [w - 2, y - 1], walls, 1)
    assert points == ((1, 1, 2, 2),)
    # On the same two-dimensional slice these induce three nonconcurrent
    # lines, with no special total-order structure.
    _linear(R, equations, [x-w, z+w-1, y+w+2], 7)


def test_general_walls_against_flat_poset_and_grid():
    R = PolynomialRing(QQ, 3, "x")
    normals = [(0, -3, 1), (3, 1, 1), (3, 1, 1), (1, 0, 0),
               (1, 1, 0), (-3, 0, 0), (4, -2, 1), (-1, 3, 1)]
    offsets = [0, 1, -2, 0, QQ(1)/3, 0, 1, QQ(-1)/5]
    walls = [sum(a*x for a, x in zip(row, R.gens())) - b
             for row, b in zip(normals, offsets)]
    count = mobius_chamber_count(build_flats(normals, [[b] for b in offsets]))
    cells = _linear(R, (), walls, count)
    _check_sign_grid(cells, walls, range(-2, 3), "wall")


def test_nonessential_complement_and_input_checks():
    line = PolynomialRing(QQ, "t")
    t = line.gen()
    _linear(line, (), [t, t-1], 3)
    R = PolynomialRing(QQ, 5, "x")
    x, y, z, w, t = R.gens()
    points, _ = _linear(R, (), (), 1)
    assert points == ((0,)*5,)
    _linear(R, [x+y+z+w], [x-y, x-y-1, w+t, 2*(x-y)+1], 8)
    with pytest.raises(ValueError, match="linear"):
        linear_cell_count(R, (), [x*y])
    with pytest.raises(ValueError, match="QQ"):
        linear_cells(PolynomialRing(GF(2), 2, "x"), (), (), max_cells=10)


def _plane(count, equations=(), excluded=()):
    cells = plane_cells(PLANE, equations, excluded, max_cells=5000)
    return _check_samples(cells, count, equations, excluded)


def test_crossing_curves_and_removed_intersections():
    x, y = PLANE.gens()
    # Both equations contain the same line, plus a common isolated point.
    locate = _plane(2, (x*(y-1), x*(x-2)))
    assert locate((0, -4)) == locate((0, 18)) != locate((2, 1))
    with pytest.raises(ValueError):
        locate((2, 2))
    _plane(1, (x*y,))
    _plane(4, (x*y,), (x+y,))
    _plane(2, (x*x*y*y,), (x*(y-1),))
    _plane(0, (x*y,), (x*y,))


def test_isolated_points_and_empty_sets():
    x, y = PLANE.gens()
    locate = _plane(1, (x*x+y*y,))
    assert locate((0, 0)) == 0
    with pytest.raises(ValueError):
        locate((0, 1))
    _plane(1, excluded=(x*x+y*y,))
    _plane(4, (x*x-2, y*y-3))
    _plane(0, (x*x+y*y+1,))
    _plane(0, (PLANE.one(),))
    _plane(0, excluded=(PLANE.zero(),))
    _plane(1, (PLANE.zero(),), (PLANE.one(),))


def test_branch_limits_at_infinity_and_duplicate_signs():
    x, y = PLANE.gens()
    # The two outer sectors have the same sign of x*y-1, but each
    # disappears at infinity on approach to the vertical asymptote.
    h = x*y-1
    locate = _plane(3, excluded=(h,))
    assert locate((-2, -2)) != locate((2, 2))
    assert locate((0, 0)) == locate((0, 100)) == locate((-1, 1))
    with pytest.raises(ValueError):
        locate((7, QQ(1)/7))
    _plane(2, (h,))
    # At x=0, two finite branches remain and the third escapes to
    # infinity. Away from x=0 its height crosses horizontal separators.
    locate = _plane(7, excluded=(h, y-10, y+10))
    assert locate((0, 30)) == locate((-1, 30))
    assert locate((0, 30)) == locate((QQ(1)/100, 30))
    assert locate((0, 30)) != locate((1, 30))


def test_circles_cusps_and_vertical_fibers():
    x, y = PLANE.gens()
    circle = x*x+y*y-2
    a = AA(2).sqrt()
    locate = _plane(1, (circle,))
    assert locate((0, a)) == locate((-a, 0)) == locate((a, 0))
    _plane(4, (circle,), (x*y,))
    _plane(2, excluded=(circle**2, circle))
    _plane(1, ((y*y-x**3)**2,))
    _plane(2, (y*y-x**3,), (x,))
    _plane(3, (y*y-x*x*(x+1),), (x,))
    # A connected pair of tangent circles, meeting at (1, 0).
    tangent = (x*x+y*y-1)*((x-2)**2+y*y-1)
    _plane(1, (tangent,))
    _plane(2, (tangent,), (x-1,))
    _plane(3, excluded=(tangent,))
    # At x=9 the linear and quadratic factors share a root represented
    # by both QQ and AA. Equal roots must give just one section.
    _plane(4, excluded=(y-3, y*y-x))


def test_rational_samples_between_very_close_algebraic_values():
    x = PLANE.gen(0)
    delta = QQ(1)/2**100
    p = (x*x-2)*((x-delta)**2-2)
    locate = _plane(5, excluded=(p,))
    a = AA(2).sqrt()
    assert len({locate((a+delta*s/2, 1)) for s in (-1, 1, 3)}) == 3


def test_an_affine_arrangement_by_direct_vertex_count():
    x, y = PLANE.gens()
    # Inserting a line adds one region plus one per distinct point
    # where it meets an earlier line. Include parallels and concurrences.
    lines = [(0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 1, 1),
             (0, 1, 2), (1, 0, 2), (1, -1, 1), (2, 3, 6)]
    vertices = [set() for line in lines]
    for (_, (a, b, c)), (i, (d, e, f)) in combinations(enumerate(lines), 2):
        det = a*e - b*d
        if det:
            vertices[i].add((QQ(c*e-b*f)/det, QQ(a*f-c*d)/det))
    expected = 1 + len(lines) + sum(map(len, vertices))
    _plane(expected, excluded=tuple(a*x+b*y-c for a, b, c in lines))


def test_cell_limit_counts_excluded_cells_too():
    x, y = PLANE.gens()
    with pytest.raises(ValueError, match="max_cells"):
        plane_cells(PLANE, (), (x, y), max_cells=8)
    assert len(plane_cells(PLANE, (), (x, y), max_cells=9)[0]) == 4


def _incidence(count, equations, opened=()):
    cells = incidence_cells(SPACE, equations, opened, max_cells=5000)
    return _check_samples(cells, count, equations, opened)


def test_vertex_of_a_cone_can_be_the_only_connection():
    cone = x*x+y*y-z*z
    find = _incidence(1, (cone,))
    assert find((0, 0, 0)) == find((1, 0, -1)) == find((1, 0, 1))
    find = _incidence(2, (cone,), (z,))
    assert find((1, 0, -1)) != find((1, 0, 1))
    with pytest.raises(ValueError):
        find((0, 0, 0))


def test_tangent_spheres_and_isolated_intersection():
    a = x*x+y*y+z*z-1
    b = (x-2)**2+y*y+z*z-1
    _incidence(1, (a*b,))
    find = _incidence(2, (a*b,), (x-1,))
    assert find((-1, 0, 0)) != find((3, 0, 0))
    find = _incidence(1, (a, b))
    assert find((1, 0, 0)) == 0
    _incidence(8, (a,), (x, y, z))
    _incidence(0, (a+2,))


def test_projection_with_a_vanishing_leading_coefficient():
    # The original z projection has a whole fiber at (x,y) = (0,0).
    # A shear makes it finite. On the graph y=xz removing y=0 amounts
    # to deleting both axes in the (x,z) plane.
    find = _incidence(4, (x*z-y,), (y,))
    root = AA(2).sqrt()
    assert len({find((i, i*j, j)) for i in (-root, root) for j in (-1, 1)}) == 4
    _incidence(2, (x*z-1,))
    with pytest.raises(ValueError, match="max_cells"):
        incidence_cells(SPACE, (x*z-y,), (y,), max_cells=3)


def test_graph_reduction_and_saturation_before_real_cad():
    for eq in (x*y*z-1, (x*y*z-1)*x):
        points, find = _chart(SPACE, (eq,), (x,), "real", 100)
        assert len(points) == 4
        assert all(a*b*c == 1 for a, b, c in points)
        assert len({find((i, j, i*j)) for i in (-1, 1) for j in (-1, 1)}) == 4
    for g in ((), (z,)):
        assert _chart(SPACE, (x*x+y*y-z*z,), g, "real", 500, True) == 1+len(g)
    # A plane component is excluded, leaving two isolated roots.
    eqs = (x*(x*x-2), x*y, x*z)
    assert _chart(SPACE, eqs, (x,), "real", 10, True) == 2


def test_incidence_budget_even_when_cell_enumeration_fits():
    # Each coordinate supplies three cells and five closure incidences.
    # The product has 27 cells and 125 incidences including the diagonal.
    with pytest.raises(ValueError, match="closure incidence.*max_cells"):
        incidence_cells(SPACE, (x*y*z,), (), max_cells=124)
    assert len(incidence_cells(SPACE, (x*y*z,), (), max_cells=125)[0]) == 1


def _open(count, *walls):
    cells = open_cells(SPACE, walls, max_cells=1000)
    locate = _check_samples(cells, count, (), walls, rational=True)
    return lambda *point: locate(tuple(map(AA, point)))


def test_coinciding_rational_and_algebraic_roots():
    # (y-3, y^2-x, z-x-y) are polynomial coordinates, so each octant
    # gives exactly one component. At x=9, the first two equations give
    # the same root y=3 via QQ and AA respectively.
    walls = (y-3, y*y-x, z-x-y)
    cells = open_cells(SPACE, walls, max_cells=1000)
    _check_samples(cells, 8, (), walls, rational=True)
    _check_sign_grid(cells, walls, map(QQ, (-4, 0, 2, 4, 9, 18)), "open")


def test_real_algebraic_projection_walls():
    sphere = x*x + y*y + z*z - 2
    locate = _open(2, sphere)
    a = AA(2).sqrt()
    outside = locate(3, 0, 0)
    assert locate(a, 0, 1) == locate(0, -a, -1) == outside
    assert locate(0, 0, 0) == locate(0, 0, a - QQ(1)/2**60) != outside
    with pytest.raises(ValueError, match="open"):
        locate(a, 0, 0)


def test_codimension_two_holes_and_nullification():
    # The z axis can be avoided by going around it.
    locate = _open(1, x*x+y*y)
    assert locate(-2, 0, 0) == locate(2, 0, 0) == locate(0, 1, 4)
    with pytest.raises(ValueError, match="open"):
        locate(0, 0, 5)
    # At x=y=0 the entire fiber is forbidden. Off the surface the
    # coordinate change y -> y-x*z gives two half-spaces.
    locate = _open(2, x*z-y)
    assert locate(0, -1, 4) == locate(-2, 0, -1) != locate(1, 2, 1)
    with pytest.raises(ValueError, match="open"):
        locate(0, 0, -4)


def test_linear_branch_at_infinity():
    # The negative locus retracts to z=0. Over xy>1 the positive locus
    # has two components, one over each lobe. Over xy<1 it has one.
    locate = _open(4, (x*y-1)*z-1)
    negative = locate(0, 0, 0)
    a = AA(2).sqrt()
    assert locate(a, 1/a, 2**30) == locate(-1, -1, -3) == negative
    assert len({negative, locate(2, 2, 1), locate(-2, -2, 1), locate(0, 0, -2)}) == 4


def test_two_branches_escape_at_infinity():
    # Positive points require x>y and have two choices of sign for z.
    # The negative region again retracts to z=0.
    locate = _open(3, (x-y)*z*z-1)
    delta = QQ(1)/2**100
    central = locate(0, 0, 2**51)
    assert locate(delta, 0, 2**49) == locate(-delta, 0, -2**51) == central
    assert len({central, locate(delta, 0, 2**51), locate(delta, 0, -2**51)}) == 3
    with pytest.raises(ValueError, match="open"):
        locate(delta, 0, 2**50)


def test_budget_is_checked_before_merging_sectors():
    # Just one connected component, but it needs several sectors.
    with pytest.raises(ValueError, match="max_cells"):
        open_cells(SPACE, (x*x+y*y,), max_cells=1)
