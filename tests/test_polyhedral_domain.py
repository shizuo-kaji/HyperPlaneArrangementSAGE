"""Tests for :mod:`hyperplane_arrangements.polyhedral_domain`.

The numbers pinned here are the ones stated in the accompanying paper
*Polynomial Interpolation of a Vector Field on a Convex Polyhedral Domain*, so a
drift in the module shows up as a disagreement with the manuscript rather than
as a silently different notebook figure.
"""
import numpy as np
import pytest

from conftest import require_sage

require_sage()

from sage.all import QQ

from hyperplane_arrangements import ConvexPolyhedralDomain, InterpolationData


# ---------------------------------------------------------------------------
# fixtures: the paper's running examples
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def triangle():
    """``x <= 0``, ``y <= 0``, ``x + y + 1 >= 0``."""
    return ConvexPolyhedralDomain.from_vertices([(0, 0), (-1, 0), (0, -1)])


@pytest.fixture(scope="module")
def unit_triangle():
    """``x >= 0``, ``y >= 0``, ``x + y <= 1``."""
    return ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (0, 1)])


@pytest.fixture(scope="module")
def tetrahedron():
    """``x, y, z >= 0``, ``x + y + z <= 1``."""
    return ConvexPolyhedralDomain([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [1, 1, 1, -1]])


@pytest.fixture(scope="module")
def triangle_data():
    """The six prescribed velocities of the paper's planar example."""
    q = QQ
    points = [(-q(1) / 5, -q(1) / 5), (-q(1) / 2, -q(1) / 5), (-q(1) / 5, -q(1) / 2),
              (-q(4) / 5, -q(1) / 10), (-q(1) / 10, -q(4) / 5), (-q(2) / 5, -q(2) / 5)]
    velocities = [(1, q(1) / 2), (0, 1), (0, 0), (2, 2), (0, 0), (q(1) / 2, -2)]
    return InterpolationData(points, velocities)


# ---------------------------------------------------------------------------
# dimensions
# ---------------------------------------------------------------------------
def test_triangle_dimensions_match_the_resolution(triangle):
    """``3*binom(k,2) - binom(k-1,2)``: the dimensions are 3, 8, 15 at k = 2, 3, 4."""
    assert [triangle.dimension(k) for k in range(5)] == [0, 0, 3, 8, 15]
    for k in range(6):
        assert triangle.dimension(k, 'resolution') == triangle.dimension(k)
    # cross_check also verifies exact tangency for both constructions.
    for k in range(5):
        assert triangle.cross_check(k)


def test_boundary_matrix_has_the_stated_shape(triangle):
    """``m*binom(k+d-1,d-1)`` rows by ``d*binom(k+d,d)`` columns."""
    assert triangle.boundary_matrix(3).dimensions() == (12, 20)
    assert triangle.boundary_matrix(4).dimensions() == (15, 30)


def test_tetrahedron_dimensions_and_syzygies(tetrahedron):
    assert tetrahedron.dimension(2) == 6
    assert tetrahedron.dimension(3) == 20
    for k in range(4):
        assert tetrahedron.cross_check(k)


def test_interval_syzygies_and_differential_kernels():
    interval = ConvexPolyhedralDomain.from_vertices(iter([(0,), (1,)]))
    for k in range(5):
        assert interval.cross_check(k)
    line = ConvexPolyhedralDomain.whole_space(1)
    assert len(line.basis(3, constraint='divergence-free', method='syzygy')) == 1
    assert line.dimension(3, constraint='harmonic') == 2


def test_whole_space_is_unconstrained():
    """A domain with no facet gives all of ``R_{<=k}^d``.

    This is the local model of a cell that touches no exterior boundary, so the
    degenerate case has to work rather than raise.
    """
    P = ConvexPolyhedralDomain.whole_space(2)
    for k in range(4):
        assert len(P.basis(k)) == P.ambient_dimension(k)
        assert P.dimension(k, 'resolution') == P.ambient_dimension(k)


def test_half_plane_and_slab_dimensions():
    """Unbounded domains and zero Jacobian entries are handled."""
    half = ConvexPolyhedralDomain([[0, -1, 0]])           # y >= 0
    assert [half.dimension(k) for k in range(3)] == [1, 4, 9]
    slab = ConvexPolyhedralDomain([[0, -1, 0], [0, 1, -1]])   # 0 <= y <= 1
    assert [slab.dimension(k) for k in range(3)] == [1, 3, 7]
    for k in range(3):
        assert half.cross_check(k)
        assert slab.cross_check(k)


# ---------------------------------------------------------------------------
# tangency
# ---------------------------------------------------------------------------
def test_exact_tangency_and_numerical_leakage(triangle):
    basis = triangle.basis(3)
    for field in basis:
        assert triangle.is_tangential(field)
        assert triangle.tangency_defect(field) == 0.0
    leak = triangle.boundary_leakage(basis[0], samples_per_facet=40)
    assert leak.ndim == 1 and float(np.max(leak)) < 1e-12


def test_evaluation_with_a_scalar_component_agrees_with_the_polynomial_path(unit_triangle):
    # A Python scalar forces pointwise substitution. Both paths must set t = 1.
    x, y = unit_triangle.x
    f = x + 2*y + unit_triangle.x0
    points = [(0, 0), (0.5, 0.25)]
    expected = [[1, -2], [2, -2]]
    for constant in (-2, x.parent()(-2)):
        assert np.allclose(unit_triangle.evaluate([f, constant], points), expected)


def test_domain_vorticity_and_divergence_evaluate_at_points(unit_triangle):
    basis = unit_triangle.basis(4, constraint='divergence-free')
    field = basis[0]
    points = np.array([[0.2, 0.3], [0.4, 0.1]])
    assert np.allclose(unit_triangle.divergence(field, points), 0.0)
    assert np.allclose(unit_triangle.vorticity(field, points), field.vorticity(points))
    space = ConvexPolyhedralDomain.whole_space(3)
    with pytest.raises(NotImplementedError):
        space.vorticity(space.basis(0)[0], np.zeros((1, 3)))


def test_tangency_defect_separates_a_fitted_field_from_an_unconstrained_one(triangle, triangle_data):
    """A numerically fitted field needs a relative test, not exact divisibility.

    ``domain.fit`` returns coefficients over ``RDF``, so the remainder is a small
    nonzero polynomial. The defect has to be scaled by the size of the normal
    component, and the float coefficients have to be lifted back to ``QQ``
    before dividing -- polynomial remainder over ``RDF`` cancels leading terms
    in floating point and reports nonsense.
    """
    data = triangle_data[:3]
    fitted = triangle.fit(data, 4).field
    assert not fitted[0].parent().base_ring().is_exact()
    assert triangle.tangency_defect(fitted) < 1e-9
    assert triangle.is_tangential(fitted)

    free = ConvexPolyhedralDomain.whole_space(2)
    stray = free.fit(data, 4).field
    assert triangle.tangency_defect(stray) > 1e-3
    assert not triangle.is_tangential(stray)


def test_tangent_spaces_have_the_expected_rank(triangle):
    """Full in the interior, a line on an edge, zero at a vertex."""
    assert triangle.tangent_space((-QQ(1) / 4, -QQ(1) / 4)).nrows() == 2
    assert triangle.tangent_space((-QQ(1) / 2, 0)).nrows() == 1
    assert triangle.tangent_space((0, 0)).nrows() == 0


# ---------------------------------------------------------------------------
# interpolation
# ---------------------------------------------------------------------------
def test_the_paper_rank_table(triangle, triangle_data):
    """``(k, n) -> (dim, rank A, rank [A|b])`` for the four published scenarios."""
    expected = {(3, 3): (8, 6, 6), (3, 6): (8, 8, 9),
                (4, 4): (15, 8, 8), (4, 6): (15, 12, 12)}
    for (k, n), want in expected.items():
        report = triangle.fit(triangle_data[:n], k)
        assert report.exact
        assert report.row()[1:] == want
        assert report.interpolates == (want[1] == want[2])


def test_tetrahedron_rank_table(tetrahedron):
    q = QQ
    points = [(q(15) / 100, q(5) / 100, q(75) / 100), (q(50) / 100, q(15) / 100, q(10) / 100),
              (q(10) / 100, q(30) / 100, q(30) / 100), (q(10) / 100, q(50) / 100, q(15) / 100),
              (q(30) / 100, q(30) / 100, q(10) / 100), (q(10) / 100, q(10) / 100, q(50) / 100)]
    velocities = [(1, q(1) / 2, -q(3) / 10), (0, 1, q(1) / 2), (0, 0, 0),
                  (-q(1) / 2, 0, 1), (q(3) / 10, q(4) / 10, -1), (0, 0, 0)]
    data = InterpolationData(points, velocities)
    expected = {(2, 3): (6, 6, 7), (2, 6): (6, 6, 7),
                (3, 3): (20, 9, 9), (3, 6): (20, 18, 18)}
    for (k, n), want in expected.items():
        assert tetrahedron.fit(data[:n], k).row()[1:] == want


def test_compatibility_and_residual_floor(triangle):
    """A velocity that points through a facet cannot be interpolated at any degree."""
    interior = InterpolationData([(-QQ(1) / 4, -QQ(1) / 4)], [(1, 1)])
    assert triangle.is_compatible(interior)
    assert triangle.residual_floor(interior) == pytest.approx(0.0)

    on_edge = InterpolationData([(-QQ(1) / 2, 0)], [(0, 1)])   # normal to y = 0
    assert not triangle.is_compatible(on_edge)
    assert triangle.residual_floor(on_edge) == pytest.approx(1.0)

    at_vertex = InterpolationData([(0, 0)], [(3, 4)])
    assert not triangle.is_compatible(at_vertex)
    assert triangle.residual_floor(at_vertex) == pytest.approx(25.0)


def test_lagrange_interpolant_matches_the_data_and_the_degree_bound(triangle, triangle_data):
    """The constructive proof really does produce an interpolant."""
    data = triangle_data[:4]
    field = triangle.lagrange_interpolant(data)
    assert triangle.is_tangential(field)
    assert field.degree() <= triangle.interpolation_degree_bound(data)
    values = triangle.evaluate(field, data.points)
    want = np.asarray([[float(c) for c in u] for u in data.velocities])
    assert np.allclose(values, want, atol=1e-9)


def test_lagrange_interpolant_refuses_incompatible_data(triangle):
    bad = InterpolationData([(-QQ(1) / 2, 0)], [(0, 1)])
    with pytest.raises(ValueError, match='not compatible'):
        triangle.lagrange_interpolant(bad)


def test_lagrange_interpolant_handles_a_boundary_sample(triangle):
    """A sample on an edge shortens the bound: its ``W_s`` skips that facet."""
    data = InterpolationData([(-QQ(1) / 2, 0), (-QQ(1) / 4, -QQ(1) / 4)],
                             [(1, 0), (1, 1)])
    assert triangle.is_compatible(data)
    field = triangle.lagrange_interpolant(data)
    assert triangle.is_tangential(field)
    assert np.allclose(triangle.evaluate(field, data.points),
                       [[1.0, 0.0], [1.0, 1.0]], atol=1e-9)


# ---------------------------------------------------------------------------
# differential constraints
# ---------------------------------------------------------------------------
def test_constrained_dimensions_on_the_unit_triangle(unit_triangle):
    """Degree 8: 63 tangential, 28 curl-free, 28 divergence-free, 8 harmonic."""
    k = 8
    assert len(unit_triangle.basis(k, constraint='tangential')) == 63
    assert len(unit_triangle.basis(k, constraint='curl-free')) == 28
    assert len(unit_triangle.basis(k, constraint='divergence-free')) == 28
    assert len(unit_triangle.basis(k, constraint='harmonic')) == 8


def test_constrained_spaces_interpolate_the_paper_data(unit_triangle):
    q = QQ
    data = InterpolationData(
        [(q(1) / 4, q(1) / 2), (q(1) / 2, q(33) / 100), (q(33) / 100, q(1) / 10),
         (q(4) / 25, q(1) / 10)],
        [(1, 0), (q(1) / 2, 1), (1, 0), (0, 0)])
    for name in ('curl-free', 'divergence-free', 'harmonic'):
        basis = unit_triangle.basis(8, constraint=name)
        report = unit_triangle.fit(data, 8, basis=basis)
        assert report.rank == 8
        assert report.interpolates
    # only the harmonic space is small enough to pin the interpolant
    assert unit_triangle.fit(data, 8,
                             basis=unit_triangle.basis(8, constraint='harmonic')).unique


def test_stream_function_basis_agrees_with_the_divergence_free_space(unit_triangle):
    """``p -> grad^perp(B p)`` has the same span, at a fraction of the cost."""
    for k in range(3, 9):
        direct = unit_triangle.stream_function_basis(k)
        assert len(direct) == unit_triangle.stream_function_dimension(k)
        assert len(direct) == len(unit_triangle.basis(k, constraint='divergence-free'))
        for field in direct:
            assert unit_triangle.is_tangential(field)
            assert field.divergence() == 0


def test_curl_free_constraint_is_planar_only(tetrahedron):
    with pytest.raises(NotImplementedError):
        tetrahedron.basis(2, constraint='curl-free')


def test_grad_of_b_squared_is_the_vorticity_ambiguity(unit_triangle):
    """``grad(B^2)`` is nonzero, curl-free, tangential and zero on the boundary.

    That combination makes it invisible to a vorticity objective, so it is an
    explicit kernel direction from degree ``2m - 1`` on.
    """
    field = unit_triangle.curl_free_kernel_field()
    assert field.degree() == 2 * unit_triangle.m - 1
    assert field.curl() == 0
    assert unit_triangle.is_tangential(field)
    boundary, _ = unit_triangle.sample_boundary(40)
    assert np.max(np.abs(unit_triangle.evaluate(field, boundary))) < 1e-12
    assert np.max(unit_triangle.boundary_leakage(field, samples_per_facet=40)) < 1e-12
    assert unit_triangle.basis(2 * unit_triangle.m - 1, constraint='curl-free')


def test_grad_of_b_squared_needs_a_facet():
    with pytest.raises(ValueError, match='no facets'):
        ConvexPolyhedralDomain.whole_space(2).curl_free_kernel_field()


def test_square_domain_facet_signs_and_contains():
    """Hull facet equations must maintain h_i <= 0 inside P, even with negative normals."""
    square = ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert square.m == 4
    assert square.contains((0.5, 0.5))
    assert square.contains((0.0, 0.0))
    assert square.contains((1.0, 1.0))
    assert not square.contains((1.5, 0.5))
    assert not square.contains((-0.1, 0.5))
    assert not square.contains((0.5, 1.2))


@pytest.mark.parametrize('facets', [
    [], [[1, -2, -1]], [[1, -1, 0], [1, 2, -1]], [[1, -1, 0], [-1, 1, -1]],
], ids=['plane', 'half-plane', 'wedge', 'strip'])
def test_stream_functions_on_unbounded_cells(facets):
    P = ConvexPolyhedralDomain(facets, _dim=2)
    for k in range(-1, 4):
        basis = P.stream_function_basis(k)
        assert len(basis) == len(basis.vector_basis()) == P.stream_function_dimension(k)
        assert len(basis) == len(P.basis(k, constraint='divergence-free'))
        assert all(f.degree() <= k and f.divergence() == 0 and P.is_tangential(f) for f in basis)


def test_rational_protrusion_preserves_all_supporting_facets_and_extreme_points():
    # Qhull succeeds on the rounded square, where the new roof vertex disappears.
    tiny = QQ(1) / 10**30
    peak = (QQ(1) / 2, 1 + tiny)
    extremes = [(0, 0), (1, 0), (1, 1), peak, (0, 1)]
    points = [*extremes, (0, 0), (QQ(1) / 2, 0), (QQ(1) / 2, QQ(1) / 2)]
    P = ConvexPolyhedralDomain.from_vertices(iter(points))
    assert P.vertices(exact=True) == extremes
    assert P.m == 5
    assert all(P.contains(v) for v in points)
    assert len(P.active_facets(peak)) == 2
    assert not P.contains((peak[0], 1 + 2 * tiny))
    from_rows = ConvexPolyhedralDomain(P.facets)
    assert set(from_rows.vertices(exact=True)) == set(extremes)


def test_boundary_samples_use_exact_incidence_on_close_walls():
    width = QQ(1) / 10**12
    P = ConvexPolyhedralDomain([[0, -1, 0], [1, 0, -1], [0, 1, -width], [-1, 0, 0]])
    points, normals = P.sample_boundary(8, seed=17)
    assert points.shape == (32, 2)
    assert np.array_equal(normals[:8], np.tile([0, -1], (8, 1)))
    assert np.all(points[:8, 1] == 0)
    assert np.allclose(points[16:24, 1], float(width), atol=1e-28, rtol=0)


def test_vertices_exclude_lineality_representatives_and_empty_samples():
    strip = ConvexPolyhedralDomain([[1, 0, -1], [-1, 0, 0]])
    assert strip.vertices(exact=True) == []
    assert ConvexPolyhedralDomain.whole_space(2).vertices() == []
    wedge = ConvexPolyhedralDomain([[-1, 0, 0], [0, -1, 0]])
    assert wedge.vertices(exact=True) == [(0, 0)]
    interval = ConvexPolyhedralDomain.from_vertices([(0,), (2,), (1,), (1,)])
    assert interval.vertices(exact=True) == [(0,), (2,)]
    assert interval.sample_boundary(0)[0].shape == (0, 1)


def test_hull_facets_match_the_edges_on_simple_inputs():
    vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]
    P = ConvexPolyhedralDomain.from_vertices(vertices)
    edges = {frozenset((i, (i + 1) % 4)) for i in range(4)}
    assert {frozenset(i for i, p in enumerate(vertices) if facet in P.active_facets(p))
            for facet in range(P.m)} == edges
