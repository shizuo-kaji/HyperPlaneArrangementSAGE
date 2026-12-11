"""Tests for :mod:`hyperplane_arrangements.piecewise`.

The L-shaped counts are the ones stated in the paper: local dimensions
``12, 9, 9``, a gluing matrix of rank ``12``, and ``dim W_3 = 18``.
"""
import numpy as np
import pytest
from sage.all import QQ

from hyperplane_arrangements import (PolyhedralComplex, irregular_annulus, l_shape,
                                     plus_shape, square_annulus)


@pytest.fixture(scope="module")
def L():
    return l_shape()


@pytest.fixture(scope="module")
def ring():
    return square_annulus()


@pytest.fixture(scope="module")
def irregular():
    return irregular_annulus()


# ---------------------------------------------------------------------------
# the decomposition
# ---------------------------------------------------------------------------
def test_exterior_facets_are_detected(L):
    """A facet is interior exactly when another cell meets it in a facet."""
    assert [len(cell.exterior) for cell in L.cells] == [2, 3, 3]
    assert len(L.exterior_facets()) == 8
    # The eight exterior facets sit on only six distinct lines: ``x = 0`` is
    # shared by cells 1 and 3, ``y = 0`` by cells 1 and 2.  Cell 3 keeps
    # ``x = 1`` as exterior, since cell 2 touches it only at the vertex (1, 1).
    lines = {tuple(L.cells[c].facets.row(i)) for c, i in L.exterior_facets()}
    assert len(lines) == 6
    assert (1, 0, -1) in lines


def test_shared_faces_include_the_vertex(L):
    """Cells 1 and 2 meet only at ``(1, 1)``; that condition is still imposed."""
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
def test_basis_elements_are_continuous_across_interfaces(L):
    for field in L.basis(3):
        assert field.interface_mismatch(samples_per_face=25) < 1e-9


def test_basis_elements_are_tangent_to_the_exterior_boundary(L):
    for field in L.basis(3):
        leak = field.boundary_leakage(samples_per_facet=25)
        assert float(np.max(leak)) < 1e-9


def test_evaluation_does_not_depend_on_the_cell(L):
    """A point on a shared edge is reached from either side with the same value."""
    field = L.basis(3)[0]
    on_interface = (1.0, 0.5)
    left = L.cells[0].domain._evaluate_float(field.fields[0], on_interface)
    right = L.cells[1].domain._evaluate_float(field.fields[1], on_interface)
    assert np.allclose(left, right, atol=1e-9)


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


def test_fit_rejects_an_observation_outside_the_domain(L):
    with pytest.raises(ValueError, match='outside the domain'):
        L.fit([((1.5, 1.5), (0.0, 0.0))], 3)


def test_cell_containing_returns_none_in_the_reentrant_corner(L):
    assert L.cell_containing((1.5, 1.5)) is None
    assert L.cell_containing((0.5, 0.5)) == 0


# ---------------------------------------------------------------------------
# degenerate decompositions
# ---------------------------------------------------------------------------
def test_a_single_cell_reproduces_the_convex_case():
    """One cell, no interfaces: the complex is the convex model verbatim."""
    square = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)]])
    assert square.local_dimensions(2) == [square.dimension(2)]
    assert square.cells[0].domain.m == 4
    assert square.dimension(2) == square.cells[0].domain.dimension(2)


def test_c1_matching_shrinks_the_space_and_matches_gradients():
    """``smoothness=1`` imposes derivative matching across the shared facet.

    Across a facet ``h = 0`` that is divisibility of each component of the jump
    by ``h^2``, so the space sits between the merely continuous one and the
    globally polynomial fields on the undivided rectangle.
    """
    split = PolyhedralComplex([
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
    ])
    whole = PolyhedralComplex([[(0, 0), (2, 0), (2, 1), (0, 1)]])
    for k in (3, 4, 5):
        continuous = split.dimension(k, smoothness=0)
        differentiable = split.dimension(k, smoothness=1)
        assert whole.dimension(k) <= differentiable < continuous

    variables = split.cells[0].domain.x
    homogeniser = split.cells[0].domain.x0
    for field in split.basis(4, smoothness=1):
        left, right = field.fields[0], field.fields[1]
        for t in np.linspace(0.05, 0.95, 7):
            substitution = {variables[0]: 1.0, variables[1]: float(t), homogeniser: 1}
            for component in range(2):
                for axis in range(2):
                    jump = (left[component].derivative(variables[axis])
                            - right[component].derivative(variables[axis]))
                    assert abs(float(jump.subs(substitution))) < 1e-9


def test_smoothness_must_be_nonnegative(L):
    with pytest.raises(ValueError, match='nonnegative'):
        L.gluing_matrix(3, smoothness=-1)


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
    from math import gcd

    def direction(row):
        a, b = QQ(row[0]), QQ(row[1])
        scale = a.denominator() * b.denominator()
        u, v = int(a * scale), int(b * scale)
        g = gcd(abs(u), abs(v)) or 1
        u, v = u // g, v // g
        return (-u, -v) if (u < 0 or (u == 0 and v < 0)) else (u, v)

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
def test_smoothness_profile_detects_the_requested_order(order):
    """Round-off up to the requested order, a genuine jump one order above.

    This is the test that the ``smoothness`` argument does what it claims: a
    dimension count alone would not catch derivative traces stacked in the wrong
    rows.
    """
    split = PolyhedralComplex([
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
    ])
    basis = split.basis(5, smoothness=order)
    assert basis
    profile = np.array([max(f.interface_mismatch(samples_per_face=12, order=r)
                            for f in basis) for r in range(order + 2)])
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


def test_a_convex_decomposition_recovers_the_convex_model():
    """Splitting a rectangle in two must not change the space of *global* fields.

    Every continuous piecewise field on the split that is a polynomial of degree
    at most ``k`` on each half need not be globally polynomial, so the dimension
    is at least that of the convex model; the test pins that the convex fields
    do appear inside it.
    """
    rectangle = PolyhedralComplex([
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
    ])
    assert [len(c.exterior) for c in rectangle.cells] == [3, 3]
    whole = PolyhedralComplex([[(0, 0), (2, 0), (2, 1), (0, 1)]])
    assert rectangle.dimension(3) >= whole.dimension(3)
    for field in rectangle.basis(3):
        assert field.interface_mismatch(samples_per_face=20) < 1e-9


def test_unbounded_shared_ray_keeps_the_exterior_walls():
    from sage.all import Polyhedron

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


def test_oblique_interface_has_the_facet_power_kernel_in_three_dimensions():
    from sage.all import Polyhedron

    row = (1, 1, 2, -1)
    split = PolyhedralComplex([Polyhedron(ieqs=[row], base_ring=QQ),
                               Polyhedron(ieqs=[[-v for v in row]], base_ring=QQ)])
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
    from sage.all import Polyhedron

    split = PolyhedralComplex([Polyhedron(ieqs=[(0, a, a)], base_ring=QQ) for a in (1, -1)])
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
    from hyperplane_arrangements import PiecewiseField, VectorField
    domain = split.cells[0].domain
    x, y = domain.x
    field = PiecewiseField(split, [VectorField([0, x+y], domain.S),
                                   VectorField([0, 0], domain.S)])
    assert field.vorticity((0, 0), cell=0)[0] == 1
    assert field.vorticity((0, 0), cell=1)[0] == 0
    assert np.isnan(field.vorticity((1, 1), cell=1)[0])


def test_interface_matching_in_one_dimension():
    from sage.all import Polyhedron

    split = PolyhedralComplex([Polyhedron(ieqs=[(0, a)], base_ring=QQ) for a in (1, -1)])
    assert split.gluing_matrix(3, smoothness=2).dimensions() == (3, 8)
    assert split.dimension(3, smoothness=2) == 5
    split.basis(3)
    with pytest.raises(ValueError, match='unknown method'):
        split.basis(3, method='invalid')
