"""Tests for :mod:`hyperplane_arrangements.piecewise`.

The L-shaped counts are the ones stated in the paper: local dimensions
``12, 9, 9``, a gluing matrix of rank ``12``, and ``dim W_3 = 18``.
"""
import numpy as np
import pytest

from conftest import require_sage

require_sage()

from sage.all import Polyhedron, QQ, RDF, infinity, matrix

from hyperplane_arrangements import (PiecewiseField, PolyhedralComplex, VectorField,
                                     irregular_annulus, l_shape, plus_shape, square_annulus)


@pytest.fixture(scope="module")
def L():
    return l_shape()


@pytest.fixture(scope="module")
def rectangle():
    return PolyhedralComplex([
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
    ])


@pytest.fixture(scope="module")
def ring():
    return square_annulus()


@pytest.fixture(scope="module")
def irregular():
    return irregular_annulus()


# ---------------------------------------------------------------------------
# the decomposition
# ---------------------------------------------------------------------------
def test_exterior_facets_and_shared_faces(L):
    """A facet is interior exactly when another cell meets it in a facet."""
    assert [len(cell.exterior) for cell in L.cells] == [2, 3, 3]
    assert len(L.exterior_facets()) == 8
    # The eight exterior facets sit on only six distinct lines: ``x = 0`` is
    # shared by cells 1 and 3, ``y = 0`` by cells 1 and 2.  Cell 3 keeps
    # ``x = 1`` as exterior, since cell 2 touches it only at the vertex (1, 1).
    lines = {tuple(L.cells[c].facets.row(i)) for c, i in L.exterior_facets()}
    assert len(lines) == 6
    assert (1, 0, -1) in lines
    # The corner contact also contributes matching conditions.
    dims = sorted(face.dim() for _, _, face in L.interior_faces())
    assert dims == [0, 1, 1]


def test_local_dimensions_and_gluing_rank(L):
    assert L.local_dimensions(3) == [12, 9, 9]
    gluing = L.gluing_matrix(3)
    assert gluing.dimensions() == (18, 30)
    assert gluing.rank() == 12
    assert L.dimension(3) == 18
    assert len(L.basis(3)) == 18
    assert L.cross_check(degree=3)
    assert L.cross_check(degree=3, smoothness=1)


def test_matching_kernel_coordinates_and_bad_reduction(irregular):
    from hyperplane_arrangements._piecewise_linear import matching_kernel, matching_nullity

    G = irregular.gluing_matrix(4, smoothness=1)
    sparse = irregular.gluing_matrix(4, smoothness=1, sparse=True)
    assert sparse.is_sparse() and sparse == G
    expected = G.right_kernel().matrix()
    for A in (G, sparse):
        rows = [[row.get(j, 0) for j in range(A.ncols())] for row in matching_kernel(A)]
        assert matrix(QQ, rows) == expected
        assert matching_nullity(A) == expected.nrows()
    # Modular rank may drop, or a denominator may vanish. Neither outcome
    # can justify a positive nullity over the rationals.
    for value in (QQ(1)/65521, QQ(65521), QQ(0)):
        B = matrix.identity(QQ, 64)
        B[0, 0] = QQ(1)/2**100
        B[1, 1] = value
        assert matching_nullity(B) == int(not value)


def test_dimension_reuses_built_in_models_but_not_mutable_operators(monkeypatch):
    X = l_shape()
    calls = []
    original = X._glue

    def count(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(X, '_glue', count)
    assert len(X.basis(3)) == X.dimension(3) == 18
    assert X.dimension(3, smoothness=1) == X.dimension(3, smoothness=1) == 8
    assert len(calls) == 2
    scale = 0

    def operator(g):
        return scale * g.divergence()

    assert X.dimension(3, constraint=operator) == 18
    scale = 1
    assert X.dimension(3, constraint=operator) == 1


def test_local_spaces_have_the_shape_the_paper_states(L):
    """``(x a_1, y b_1)``, ``((x-2) a_2, y(y-1) b_2)``, ``(x(x-1) a_3, (y-2) b_3)``."""
    x, y = L.cells[0].domain.x
    factors = [(x, y), (x - 2, y * (y - 1)), (x * (x - 1), y - 2)]
    for cell, basis, (fx, fy) in zip(L.cells, L.local_basis(3), factors):
        for field in basis:
            assert field[0] % fx == 0
            assert field[1] % fy == 0


# ---------------------------------------------------------------------------
# continuity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('method, smoothness', [('restriction', 0), ('global-syzygy', 1)])
def test_piecewise_basis_respects_walls_and_interfaces(L, method, smoothness):
    model = L.basis(3, method=method, smoothness=smoothness)
    assert len(model) == L.dimension(3, smoothness=smoothness)
    midpoint = (1, QQ(1) / 2)
    traces = []
    for field in model:
        assert all(cell.domain.is_tangential(field[c]) for c, cell in enumerate(L.cells))
        assert np.max(field.boundary_leakage(samples_per_facet=25, seed=1)) < 1e-9
        jumps = field.smoothness_profile(smoothness, samples_per_face=25, seed=2)
        assert len(jumps) == smoothness + 1 and max(jumps) < 1e-9
        left = L.cells[0].domain.evaluate_exact(field[0], midpoint)
        right = L.cells[1].domain.evaluate_exact(field[1], midpoint)
        assert left == right
        traces.extend(left)
    assert any(traces)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------
def test_fit_recovers_an_element_of_the_model(L):
    """Exact data drawn from ``W_3`` are interpolated exactly.

    The sample points are rational and the target values are computed by exact
    substitution, so ``rank A == rank [A|b]`` is a statement about the model and
    not about floating-point round-off in the right-hand side.
    """
    target = L.basis(3)[3]
    offsets = [QQ(1) / 6, QQ(1) / 3, QQ(1) / 2, QQ(2) / 3, QQ(5) / 6]
    data = []
    for index, cell in enumerate(L.cells):
        base = min(cell.polyhedron.vertices_list())
        for a in offsets:
            for b in offsets[: 2 + index % 2]:
                point = (QQ(base[0]) + a, QQ(base[1]) + b)
                value = cell.domain.evaluate_exact(target.fields[index], point)
                data.append((point, tuple(value)))

    report = L.fit(data, 3)
    fitted = report.field
    assert report.exact
    assert report.dimension == 18
    assert report.interpolates
    assert report.residual < 1e-18
    points = [p for p, _ in data]
    assert np.allclose(L.evaluate(fitted, points), L.evaluate(target, points), atol=1e-8)
    assert np.allclose(L.vorticity(fitted, points), L.vorticity(target, points), atol=1e-8)
    assert np.allclose(L.divergence(fitted, points), L.divergence(target, points), atol=1e-8)
    pts_b, normals_b = L.sample_boundary(samples_per_facet=25, seed=7)
    assert pts_b.shape == normals_b.shape and len(pts_b) > 0
    assert fitted.interface_mismatch(samples_per_face=25) < 1e-8
    assert float(np.max(fitted.boundary_leakage(samples_per_facet=25))) < 1e-8
    assert L.is_compatible(data)
    assert L.fit_table(data, [(3, 4)])[0].dimension == 18
    assert L.fit(data, 3, basis=L.basis(3, constraint='divergence-free')).dimension == L.dimension(3, constraint='divergence-free')
    with pytest.raises(ValueError, match='either a basis or'):
        L.fit(data, 3, basis=L.basis(3), constraint='divergence-free')
    assert L.project_to_tangent_space((0, QQ(1)/2), (3.0, 4.0)) == pytest.approx([0.0, 4.0])


def test_fit_respects_the_reentrant_corner(L):
    outside = (1.5, 1.5)
    assert L.cell_containing((0.5, 0.5)) == 0
    assert L.cell_containing(outside) is None
    with pytest.raises(ValueError, match='outside the domain'):
        L.fit([(outside, (0.0, 0.0))], 3)


def test_global_syzygy_fit_at_a_shared_vertex(L):
    report = L.fit([((1, 1), (0, 0))], 3, method='global-syzygy', smoothness=1)
    assert report.exact and report.interpolates


# ---------------------------------------------------------------------------
# degenerate decompositions
# ---------------------------------------------------------------------------
def test_a_single_cell_reproduces_the_convex_case():
    """One cell, no interfaces: the complex is the convex model verbatim."""
    square = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)]])
    assert square.local_dimensions(2) == [square.dimension(2)]
    assert square.cells[0].domain.m == 4
    assert square.dimension(2) == square.cells[0].domain.dimension(2)


def test_split_rectangle_dimensions_and_exact_matching(rectangle):
    """C¹ fields lie between globally polynomial fields and continuous splines."""
    assert [len(c.exterior) for c in rectangle.cells] == [3, 3]
    whole = PolyhedralComplex([[(0, 0), (2, 0), (2, 1), (0, 1)]])
    for k in (3, 4, 5):
        continuous = rectangle.dimension(k, smoothness=0)
        differentiable = rectangle.dimension(k, smoothness=1)
        assert whole.dimension(k) <= differentiable < continuous

    for field in rectangle.basis(3):
        assert field.interface_mismatch(samples_per_face=20, seed=1) < 1e-9
    # Divisibility checks the values and both first derivatives on the entire edge.
    x, y = rectangle.cells[0].domain.x
    for field in rectangle.basis(4, smoothness=1):
        for left, right in zip(field[0], field[1]):
            assert (left - right) % (x - 1)**2 == 0


def test_smoothness_must_be_nonnegative(L):
    with pytest.raises(ValueError, match='nonnegative'):
        L.gluing_matrix(3, smoothness=-1)


def test_exact_orders_include_vertex_jets_and_the_affine_chart():
    X = PolyhedralComplex([[(0, 0), (1, 0), (0, 1)], [(1, 0), (2, 0), (1, 1)]])
    S = X.cells[0].domain.S
    x, y, t = S.gens()
    zero = VectorField([0, 0], S)
    for jump, expected in [(1, -1), ((x-t)*y**2, 2), (t-1, infinity)]:
        f = PiecewiseField(X, [VectorField([jump, 0], S), zero])
        assert f.interface_orders() == {(0, 1): expected}
        assert f.is_smooth(2) == (expected >= 2)
        assert f.evaluate_exact((1, 0), cell=1) == [0, 0]
        if expected == -1:
            with pytest.raises(ValueError, match='traces'):
                X.evaluate_exact(f, (1, 0))
        else:
            assert f.evaluate_exact((1, 0)) == [0, 0]
    with pytest.raises(ValueError, match='outside'):
        f.evaluate_exact((-1, 0))
    with pytest.raises(ValueError, match='contain'):
        f.evaluate_exact((0, 0), cell=1)
    measured = VectorField([x, y], S.change_ring(RDF))
    with pytest.raises(ValueError, match='exact'):
        PiecewiseField(X, [measured, zero]).interface_orders()
    with pytest.raises(ValueError, match='exact'):
        PiecewiseField(X, [measured, zero]).evaluate_exact((0, 0))
    assert f.evaluate([]).shape == (0, 2)
    assert f.vorticity([]).shape == (0,)
    with pytest.raises(ValueError, match='coordinates'):
        X.cells_containing([[1, 2, 3]])

    # Positional spatial coordinates and a constant vector without a ring.
    a, b = QQ['a,b'].gens()
    g = PiecewiseField(X, [VectorField([a-1, b]), VectorField([0, 0])])
    assert g.interface_orders() == {(0, 1): 0}
    assert g.interface_mismatch(order=1) == pytest.approx(np.sqrt(2))


# ---------------------------------------------------------------------------
# the other named decompositions
# ---------------------------------------------------------------------------
def test_square_annulus_structure(ring):
    """Eight cells around a hole: two exterior facets each, four vertex faces."""
    assert len(ring.cells) == 8
    assert [len(c.exterior) for c in ring.cells] == [2] * 8
    assert len(ring.exterior_facets()) == 16          # 12 outer, 4 on the hole
    dims = sorted(face.dim() for _, _, face in ring.interior_faces())
    assert dims == [0, 0, 0, 0] + [1] * 8             # the four hole corners
    assert ring.cell_containing((1.5, 1.5)) is None   # the hole is not in the domain
    assert ring.cell_containing((0.5, 0.5)) is not None


def test_square_annulus_is_tangent_to_both_boundary_components(ring):
    field = ring.basis(3)[1]
    assert float(np.max(field.boundary_leakage(samples_per_facet=25))) < 1e-9
    assert field.interface_mismatch(samples_per_face=20) < 1e-9


def test_irregular_annulus_structure(irregular):
    """Six quadrilaterals around a hole, all shared faces being facets."""
    assert len(irregular.cells) == 6
    assert [len(c.exterior) for c in irregular.cells] == [2] * 6
    assert len(irregular.exterior_facets()) == 12     # 6 outer, 6 on the hole
    dims = sorted(face.dim() for _, _, face in irregular.interior_faces())
    assert dims == [1] * 6                            # no vertex-only condition
    assert irregular.cell_containing((3.0, 3.25)) is None      # inside the hole
    assert irregular.cell_containing((1.0, 2.0)) is not None


def test_irregular_annulus_is_generic(irregular):
    """The point of this decomposition: the geometry shortens nothing.

    No cell has two parallel exterior facets, so every local model has the
    dimension of the corner model rather than that of a slab.
    """
    def direction(row):
        a, b = QQ(row[0]), QQ(row[1])
        return b / a if a else None

    per_cell = [[direction(c.facets.row(i)) for i in c.exterior]
                for c in irregular.cells]
    assert all(len(set(d)) == 2 for d in per_cell)
    assert len({d for cell in per_cell for d in cell}) == 10


def test_irregular_annulus_dimensions(irregular):
    """The counts quoted in the paper's irregular-ring example."""
    from sage.all import binomial

    for k in (3, 4, 5):
        assert irregular.local_dimensions(k) == [2 * binomial(k + 1, 2)] * 6
    assert [irregular.dimension(k) for k in (3, 4, 5)] == [24, 60, 108]
    assert [irregular.dimension(k, smoothness=1) for k in (3, 4, 5)] == [0, 12, 48]
    # r >= k forces the cells to agree, and twelve lines in general position
    # admit no global tangential field of such a low degree.
    assert irregular.dimension(4, smoothness=4) == 0


def test_irregular_annulus_is_tangent_to_both_boundary_components(irregular):
    field = irregular.basis(4)[1]
    assert float(np.max(field.boundary_leakage(samples_per_facet=25))) < 1e-9
    assert field.interface_mismatch(samples_per_face=20) < 1e-9


def test_plus_shape_centre_cell_has_no_exterior_facet():
    """The degenerate local model: a cell whose facets are all interior."""
    plus = plus_shape()
    assert [len(c.exterior) for c in plus.cells] == [0, 3, 3, 3, 3]
    centre = plus.cells[0].domain
    assert centre.m == 0
    for k in range(4):
        assert len(centre.basis(k)) == centre.ambient_dimension(k)
    assert plus.local_dimensions(3)[0] == 20          # = 2 * binom(5, 2)


def test_cells_containing_agrees_with_the_scalar_lookup(ring):
    points = np.array([(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (2.9, 2.9), (-1.0, 0.0)])
    batched = ring.cells_containing(points)
    for point, index in zip(points, batched):
        scalar = ring.cell_containing(point)
        assert (None if index < 0 else int(index)) == scalar


# ---------------------------------------------------------------------------
# how smooth the glue actually is
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("order", [0, 1, 2])
def test_smoothness_profile_detects_the_requested_order(rectangle, order):
    """All basis fields match to the requested order and some jump one order above."""
    basis = rectangle.basis(5, smoothness=order)
    assert basis
    profile = np.max([f.smoothness_profile(order + 1, samples_per_face=12, seed=4)
                      for f in basis], axis=0)
    assert np.all(profile[:order + 1] < 1e-8)
    assert profile[order + 1] > 1e-6


def test_vorticity_jumps_across_an_interface_only_when_merely_continuous(ring):
    """The visible difference: the curl of a C^0 field is discontinuous."""
    rng = np.random.default_rng(4)
    points, values = [], []
    for cell in ring.cells:
        vertices = np.asarray(cell.vertices(), dtype=float)
        block = rng.dirichlet(np.ones(len(vertices)), size=12) @ vertices
        points.extend(block)
        for x, y in block:
            values.append((-(y - 1.5), x - 1.5))
    data = list(zip([tuple(p) for p in points], values))

    transect = np.column_stack((np.linspace(0.02, 2.98, 400), np.full(400, 0.5)))
    steps = {}
    for order in (0, 2):
        field = ring.fit(data, 5, smoothness=order, exact_ranks=False).field
        curl = field.vorticity(transect)
        steps[order] = float(np.nanmax(np.abs(np.diff(curl))))
    # The C^0 curl leaps at x = 1 and x = 2; the C^2 curl only varies smoothly.
    assert steps[0] > 20 * steps[2]


def test_unbounded_shared_ray_keeps_the_exterior_walls():
    # The origin lies on both walls of each quadrant. The positive y ray,
    # rather than just its vertex, identifies which wall is shared.
    quadrants = [Polyhedron(ieqs=[(0, sign, 0), (0, 0, 1)], base_ring=QQ)
                 for sign in (1, -1)]
    split = PolyhedralComplex([cell.interior() for cell in quadrants])
    assert [len(c.exterior) for c in split.cells] == [1, 1]
    assert split.local_dimensions(0) == [1, 1]
    assert split.dimension(0) == 1
    assert split.incident_cells((0, 1)) == (0, 1)
    assert split.incident_cells((-QQ(1) / 10**15, 1)) == (1,)
    assert split.incident_cells((0, -QQ(1) / 10**15)) == ()


def test_non_face_to_face_partition_is_rejected():
    square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    with pytest.raises(ValueError, match='face-to-face'):
        PolyhedralComplex([square, [(2, 0), (3, 0), (3, 1), (2, 1)]])
    with pytest.raises(ValueError, match='overlapping interiors'):
        PolyhedralComplex([square, square])


def _opposite_half_spaces(row):
    return PolyhedralComplex([Polyhedron(ieqs=[row], base_ring=QQ),
                              Polyhedron(ieqs=[[-v for v in row]], base_ring=QQ)])


def test_oblique_interface_has_the_facet_power_kernel_in_three_dimensions():
    split = _opposite_half_spaces((1, 1, 2, -1))
    # Six quadratic trace monomials and three linear transverse-derivative
    # monomials, independently in each of three components.
    assert split.gluing_matrix(2, smoothness=1).dimensions() == (27, 60)
    basis = split.basis(2, smoothness=1)
    assert len(basis) == 33
    x, y, z = split.cells[0].domain.x
    h = 1 + x + 2*y - z
    jumps = [u - v for f in basis for u, v in zip(f[0], f[1])]
    assert all(jump % h**2 == 0 for jump in jumps)
    assert any(jumps)
    assert split.dimension(2, smoothness=30) == 30


def test_cellwise_divergence_free_space_across_an_oblique_line():
    split = _opposite_half_spaces((0, 1, 1))
    global_dimension = 2*6 - 3
    # A quadratic C^1 jump is h^2 times a constant vector. Exactly one
    # jump direction is divergence-free, namely the tangent to h = 0.
    model = split.basis(2, smoothness=1, constraint='divergence-free')
    assert len(model) == global_dimension + 1
    assert all(f.divergence() == 0 for piece in model for f in piece)
    assert split.dimension(2, smoothness=2, constraint='divergence-free') == global_dimension
    assert len(split.basis(2, smoothness=1)) == 14

    # Independent one-sided curls from an explicitly continuous field whose
    # left polynomial is (0,x+y) and whose right polynomial is zero.
    domain = split.cells[0].domain
    x, y = domain.x
    field = PiecewiseField(split, [VectorField([0, x+y], domain.S),
                                   VectorField([0, 0], domain.S)])
    assert field.vorticity((0, 0), cell=0)[0] == 1
    assert field.vorticity((0, 0), cell=1)[0] == 0
    assert np.isnan(field.vorticity((1, 1), cell=1)[0])
    assert field.interface_orders() == {(0, 1): 0}

    # This jump vanishes at the line's only vertex representative.
    discontinuous = PiecewiseField(split, [VectorField([0, x], domain.S), field[1]])
    assert not discontinuous.is_smooth()
    assert discontinuous.interface_mismatch(seed=12) > 0


def test_interface_matching_in_one_dimension():
    split = _opposite_half_spaces((0, 1))
    assert split.gluing_matrix(3, smoothness=2).dimensions() == (3, 8)
    assert split.dimension(3, smoothness=2) == 5
    split.basis(3)
    with pytest.raises(ValueError, match='unknown method'):
        split.basis(3, method='invalid')


# ---------------------------------------------------------------------------
# homogeneous generators and their fixed-degree specializations
# ---------------------------------------------------------------------------
def test_homogeneous_module_on_one_cell():
    X = PolyhedralComplex([[(0, 0), (1, 0), (0, 1)]])
    generators = X.homogeneous_generators()
    assert X.homogeneous_generators(0) is generators
    assert generators.degrees() == [2, 2, 2]
    for k in range(4):
        assert X.dimension(k, method='global-syzygy') == X.dimension(k)


@pytest.mark.parametrize('order', [0, 1, 2])
def test_oblique_translated_interface_all_degrees(order):
    X = _opposite_half_spaces((1, 2, -1))
    x, y, t = X.cells[0].domain.S.gens()
    power = (2*x - y + t) ** (order + 1)
    model = X.homogeneous_generators(order)
    assert model.degrees() == [0, 0, order + 1, order + 1]
    for g in model:
        assert all(p.is_homogeneous() for p in g)
        assert all((g[q] - g[2+q]) % power == 0 for q in range(2))
    for k in range(4):
        assert X.dimension(k, method='global-syzygy', smoothness=order) == X.dimension(k, smoothness=order)


def test_isolated_cells_contribute_independent_generators():
    X = PolyhedralComplex([[(0,), (1,)], [(3,), (4,)]])
    assert X.homogeneous_generators().degrees() == [2, 2]
    assert X.dimension(2, method='global-syzygy') == 2


def test_jet_at_a_contact_without_a_shared_facet():
    X = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)],
                           [(1, 1), (2, 1), (2, 2), (1, 2)]])
    # Both fields vanish at the vertex by tangency. Their first derivatives
    # need two additional equations when r=1.
    assert X.dimension(2, method='global-syzygy') == X.dimension(2) == 4
    assert X.dimension(2, method='global-syzygy', smoothness=1) == 2
    assert X.dimension(2, smoothness=1) == 2
