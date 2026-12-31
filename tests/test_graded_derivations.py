"""Check homogeneous pieces against independent Singular module generators."""
from math import comb

import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, QQ, PolynomialRing, matrix

from hyperplane_arrangements import HyperplaneArrangement as HA
from hyperplane_arrangements.vector_field import VectorFieldModule


@pytest.mark.parametrize('rows,n,degrees', [
    ([], 0, []),
    ([], 3, [0, 0, 0]),
    ([[1]], 1, [1]),
    ([[1, 2, 3]], 3, [0, 0, 1]),
    ([[1, 0, 0], [0, 1, 0], [1, 1, 0]], 3, [0, 1, 2]),
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], 3, [1, 2, 2, 2]),
])
def test_minimal_linear_and_syzygy_generators(rows, n, degrees):
    A = HA(matrix(QQ, rows) if rows else matrix(QQ, 0, n))
    assert A.degrees() == degrees
    for method in ('linear', 'syzygy'):
        generators = A.minimal_generators(method=method)
        assert generators.degrees() == degrees
        assert A.saito(generators).generates()
    assert A.minimal_generators(method='linear', max_degree=0).degrees() == [d for d in degrees if d == 0]


def test_graded_generators_use_arrangement_coordinates_in_finite_characteristic():
    S = PolynomialRing(GF(3), 'a,b,c')
    a, b, c = S.gens()
    A = HA.from_polynomial(a*b*(a+b))
    assert A.graded_basis(0).degrees() == [0]
    assert all(g.S is S and A.is_logarithmic(g) for g in A.graded_basis(2))
    for method in ('linear', 'syzygy'):
        generators = A.minimal_generators(method=method)
        assert generators.degrees() == [0, 1, 2]
        assert all(g.S is S and A.is_logarithmic(g) for g in generators)


@pytest.mark.parametrize("K", [QQ, GF(2), GF(3), GF(4, "u")])
@pytest.mark.parametrize("weighted", [False, True])
def test_graded_pieces_span_the_same_space_as_syzygies(K, weighted):
    S = PolynomialRing(K, "x,y,z")
    rows = [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1]]
    # Include an absent wall and orders larger than the characteristic.
    A = HA(rows, base_field=K, coordinate_ring=S, multiplicity=[1, 0, 3, 2, 4])
    reference = A.minimal_generators(method="syzygy", weighted=weighted)
    for d in range(-1, 6):
        basis = A.graded_basis(d, weighted=weighted)
        expected = reference.graded_component(d)
        assert len(basis) == A.graded_dimension(d, weighted=weighted) == len(expected)
        assert all(g.S is S and g.degree() == d and A.is_logarithmic(g, weighted=weighted)
                   for g in basis)
        assert len(basis.vector_basis()) == len(basis)
        union = VectorFieldModule([*basis, *expected])
        assert len(union.vector_basis()) == len(expected)
    for cap in (0, 3, 5):
        linear = A.minimal_generators(method="linear", max_degree=cap, weighted=weighted)
        assert linear.degrees() == [d for d in reference.degrees() if d <= cap]
    assert A.saito(linear, weighted=weighted).generates()


@pytest.mark.parametrize("K,exponents", [(QQ, [3, 3]), (GF(2), [2, 4])])
def test_frobenius_changes_the_weighted_exponents(K, exponents):
    A = HA([[1, 0], [0, 1], [1, 1]], base_field=K, multiplicity=[2]*3)
    assert A.minimal_generators(method="linear", weighted=True).degrees() == exponents
    gens = A.minimal_generators(method="linear", weighted=True, max_degree=4)
    assert gens.degrees() == exponents
    assert A.saito(gens, weighted=True).generates()
    assert A.graded_dimension(2) == 3
    assert A.graded_dimension(2, weighted=True) == int(K == GF(2))
    if K == GF(2):
        x, y = A.v
        assert A.is_logarithmic([x**2, y**2], weighted=True)


@pytest.mark.parametrize("K,last", [(QQ, 3), (GF(2), 4)])
def test_linear_search_stops_after_certifying_a_basis(monkeypatch, K, last):
    from hyperplane_arrangements import _graded_derivations as graded

    original = graded._system
    visited = []

    def trace(arrangement, degree, weights):
        visited.append(degree)
        assert degree <= last
        return original(arrangement, degree, weights)

    monkeypatch.setattr(graded, "_system", trace)
    # In GF(2) every possible specialization of the determinant vanishes.
    A = HA([[1, 0], [0, 1], [1, 1]], base_field=K, multiplicity=[2]*3)
    gens = A.minimal_generators(method="linear", weighted=True, max_degree=100)
    assert max(visited) == last
    assert A.saito(gens, weighted=True).generates()


def test_degree_sum_alone_does_not_certify_a_basis():
    # The four fields through degree two all have zero last component,
    # although the sum 1+2+2+2 already equals the weighted degree.
    rows = matrix.identity(QQ, 4).rows() + [(1, 1, 1, 0)]
    A = HA(matrix(QQ, rows), multiplicity=[1, 1, 1, 3, 1])
    early = A.minimal_generators(method="linear", max_degree=2, weighted=True)
    assert early.degrees() == [1, 2, 2, 2] and not early.coefficient_matrix().det()
    gens = A.minimal_generators(method="linear", max_degree=4, weighted=True)
    assert gens.degrees() == [1, 2, 2, 2, 3]
    assert A.saito(gens, weighted=True).generates()


@pytest.mark.parametrize("K", [QQ, GF(2), GF(4, "u")])
@pytest.mark.parametrize("weighted", [False, True])
def test_uncapped_free_nonessential_needs_no_syzygies(K, weighted, monkeypatch):
    from hyperplane_arrangements import _graded_derivations as graded

    # The first QQ wall contains (1,2,4). Over GF(2) every point lies
    # on a wall, but over GF(4) the curve has regular points.
    rows = ([[QQ(2)/3, -QQ(1)/3, 0], [-QQ(1)/4, 0, 0], [0, QQ(5)/7, 0]]
            if K == QQ else [[1, 1, 0], [1, 0, 0], [0, 1, 0]])
    A = HA(rows, base_field=K, multiplicity=[2]*3)

    def unexpected(*args):
        pytest.fail("the determinant should certify this basis directly")

    with monkeypatch.context() as patch:
        patch.setattr(HA, "_facet_kernel", unexpected)
        if K != GF(2):
            patch.setattr(graded, "PolynomialRing", unexpected)
        gens = A.minimal_generators(method="linear", weighted=weighted)
    assert gens.degrees() == A.minimal_generators(method="syzygy", weighted=weighted).degrees()
    assert A.saito(gens, weighted=weighted).generates()


@pytest.mark.parametrize("last", [3, 30, None])
def test_uncapped_nonfree_switches_as_soon_as_degree_constraints_fail(last, monkeypatch):
    from hyperplane_arrangements import _graded_derivations as graded

    if last is None:
        # One generator in degrees <=2. Two more degrees >=3 would
        # already overshoot the total multiplicity of six.
        A = HA([[1, j, j**2] for j in range(6)])
        expected = [1] + [4]*5
    else:
        # Four generators through degree two. For last=3 only the zero
        # determinant proves nonfreeness. For last=30 the degree sum suffices.
        rows = matrix.identity(QQ, 4).rows() + [(1, 1, 1, 0)]
        A = HA(matrix(QQ, rows), multiplicity=[1, 1, 1, last, 1])
        expected = [1, 2, 2, 2, last]
    original = graded._system

    def through_degree_two(arrangement, degree, weights):
        assert degree <= 2
        return original(arrangement, degree, weights)

    monkeypatch.setattr(graded, "_system", through_degree_two)
    weighted = last is not None
    gens = A.minimal_generators(method="linear", weighted=weighted)
    assert gens.degrees() == expected
    assert A.saito(gens, weighted=weighted).generates()


@pytest.mark.parametrize("K", [QQ, GF(2), GF(5)])
def test_uncapped_linear_search_completes_nonfree_generators(K, monkeypatch):
    from hyperplane_arrangements import _graded_derivations as graded

    # A rank-four nonfree factor already has seven generators in degrees
    # one and two. The independent fifth coordinate first occurs in degree 7.
    rows = matrix.identity(K, 5).rows() + [(1, 1, 1, 1, 0)]
    A = HA(matrix(K, rows), multiplicity=[1, 1, 1, 1, 7, 1])
    original = graded._system

    def through_degree_two(arrangement, degree, weights):
        assert degree <= 2
        return original(arrangement, degree, weights)

    monkeypatch.setattr(graded, "_system", through_degree_two)
    truncated = A.minimal_generators(method="linear", weighted=True, max_degree=2)
    assert truncated.degrees() == [1] + [2]*6
    for weighted in (False, True):
        gens = A.minimal_generators(method="linear", weighted=weighted)
        assert gens.degrees() == sorted([1] + [2]*6 + [7 if weighted else 1])
        assert A.saito(gens, weighted=weighted).generates()


def test_dimension_without_allocating_the_independent_wall_basis():
    A = HA([[1, 2, 0, 0], [0, 1, 1, 0]], multiplicity=[2, 5])
    k = 10**6
    assert A.graded_dimension(k, weighted=True) == (
        2*comb(k+3, 3) + comb(k+1, 3) + comb(k-2, 3))
    for d in range(6):
        assert A.graded_dimension(d, weighted=True) == len(A.graded_basis(d, weighted=True))
    A.multiplicity[:] = [0, 0]
    assert A.graded_dimension(k, weighted=True) == 4*comb(k+3, 3)
    assert A.minimal_generators(method="linear", weighted=True, max_degree=k).degrees() == [0]*4


@pytest.mark.parametrize("K", [QQ, GF(2), GF(5)])
def test_independent_walls_split_into_dual_directions(K, monkeypatch):
    from hyperplane_arrangements import _graded_derivations as graded

    def no_matrix(*args):
        pytest.fail("Independent normals do not need a degree-by-degree search")

    monkeypatch.setattr(graded, "_system", no_matrix)
    S = PolynomialRing(K, "a,b,c,d")
    rows = [[1, 0, 0, 0], [1, 1, 0, 1], [0, 1, 0, 1], [0, 1, 1, 0]]
    m = [10_000, 5, 0, 2]
    A = HA(rows, base_field=K, coordinate_ring=S, multiplicity=m)
    for cap, degrees in [(0, [0]), (2, [0, 2]), (5, [0, 2, 5]), (None, [0, 2, 5, 10_000])]:
        gens = A.minimal_generators(method="linear", weighted=True, max_degree=cap)
        assert [g.degree() for g in gens] == degrees
        assert all(g.S is S and A.is_logarithmic(g, weighted=True) for g in gens)
    forms = A.linear_forms()
    determinant = gens.coefficient_matrix().det()
    product = forms[0]**m[0] * forms[1]**m[1] * forms[3]**m[3]
    assert determinant and product.divides(determinant)


@pytest.mark.parametrize("weighted", [False, True])
def test_independent_rational_normals_with_nontrivial_kernel(weighted):
    A = HA([[QQ(2)/3, QQ(-1)/3, 0], [0, QQ(5)/4, -1]], multiplicity=[2, 4])
    gens = A.minimal_generators(method="linear", weighted=weighted)
    assert gens.degrees() == ([0, 2, 4] if weighted else [0, 1, 1])
    assert A.saito(gens, weighted=weighted).generates()


def test_empty_arrangements_and_univariate_coordinate_rings():
    for n in (0, 1, 3):
        A = HA(matrix(QQ, 0, n))
        for d in (0, 2):
            expected = n*comb(n+d-1, d) if n else 0
            assert len(A.graded_basis(d)) == A.graded_dimension(d) == expected
    S = QQ["u"]
    A = HA([[2]], coordinate_ring=S, multiplicity=[3])
    assert A.graded_dimension(2, weighted=True) == 0
    basis = A.graded_basis(4, weighted=True)
    assert basis[0][0] == S.gen()**4
    assert basis.vector_basis()[0][0] == S.gen()**4
    assert basis.graded_component(5)[0][0] == S.gen()**5
    assert basis.image_lambda(1) == matrix.identity(QQ, 1)
    assert basis.flatten_coefficients({(4,): 0}) == matrix.identity(QQ, 1)
    assert not basis.divergence_free()
    assert A.minimal_generators(method="linear").degrees() == [1]
    for d, expected in [(2, []), (4, [3])]:
        assert A.minimal_generators(method="linear", weighted=True, max_degree=d).degrees() == expected
