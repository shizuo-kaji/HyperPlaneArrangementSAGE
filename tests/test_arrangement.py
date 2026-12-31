import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, QQ, PolynomialRing, identity_matrix, matrix

from hyperplane_arrangements import ConvexPolyhedralDomain, HyperplaneArrangement, library
from hyperplane_arrangements.utils import coordinate_vectors


def test_defining_polynomial_multiplicities_and_cached_normals():
    S = PolynomialRing(QQ, 'x', 2)
    x, y = S.gens()
    A = HyperplaneArrangement.from_polynomial(3*x**2)
    assert A.Q == 3*x and A.multiplicity == [2]
    assert A.degrees(weighted=True) == [0, 2]
    assert A.is_logarithmic([x**2, 1], weighted=True)
    assert not A.is_logarithmic([x, 1], weighted=True)
    empty = HyperplaneArrangement.from_polynomial(S(1))
    assert empty.mat.dimensions() == (0, 2)
    assert empty.Q.parent() is S and empty.degrees() == [0, 0]
    for invalid in (S.zero(), x + 1, x*(y + 1), x**2 + y**2):
        with pytest.raises(ValueError):
            HyperplaneArrangement.from_polynomial(invalid)
    source = matrix(QQ, [[1, 0], [0, 1]])
    mult = [2, 3]
    B = HyperplaneArrangement(source, multiplicity=mult)
    source[0, 0] = 0
    mult[0] = 9
    assert B.mat.is_immutable() and B.mat[0, 0] == 1
    assert B.deletion(1).multiplicity == [2]
    assert B.deletion(1).addition((0, 1)).multiplicity == [2, 1]
    assert B.localization_at_prime(B.S.ideal(B.v[0])).multiplicity == [2]
    assert B.localization_at_prime(B.S.ideal(0)).mat.dimensions() == (0, 2)
    assert empty.product(B).multiplicity == [2, 3]
    assert empty.product(empty).mat.dimensions() == (0, 4)
    point = HyperplaneArrangement(matrix(QQ, 0, 0))
    assert point.is_free and point.projective_dimension() == 0
    assert point.saito().syzygy_matrix().nrows() == 0 and point.jacobian_ideal().is_zero()
    for rows, powers in [([[0, 0]], None), ([[1, 0]], []), ([[1, 0]], [-1])]:
        with pytest.raises(ValueError):
            HyperplaneArrangement(rows, multiplicity=powers)


def test_affine_equations_keep_scale_in_cones_and_yoshinaga_bound():
    from fractions import Fraction
    from hyperplane_arrangements.chambers import chamber_count
    from hyperplane_arrangements.affine import to_sage_affine, yoshinaga_multi_bound

    normals = [(Fraction(1, 2), 0), (-2, 0), (0, 1)]
    offsets = [[0, Fraction(1, 2)], [-2], [1, 1]]
    A = HyperplaneArrangement
    assert chamber_count(normals, offsets) == to_sage_affine(normals, offsets).n_regions() == 6
    C = A.cone(normals, offsets)
    assert (C.num_planes, C.n_regions()) == (4, 12)
    assert tuple(C.mat.row(0)) == (0, 0, 1)
    assert C.restriction(0).multiplicity == [2, 1]
    empty_cone = A.cone(matrix(QQ, 0, 3), [])
    empty_search = empty_cone.search_restriction()
    assert empty_search.solution.regions == 1 and empty_search.matches_input
    assert empty_search.cone.mat == empty_cone.mat
    assert empty_cone.mat.dimensions() == (1, 4)
    with pytest.raises(ValueError, match='length'):
        A.cone(normals, offsets[:-1])
    assert yoshinaga_multi_bound(normals, offsets) == 6
    assert yoshinaga_multi_bound([], []) == 1


def test_vertex_cones_preserve_oblique_facet_incidence_and_intervals():
    verts = [(0, 0), (3, 0), (1, 5)]
    cone = ConvexPolyhedralDomain.from_vertices(verts).arrangement
    assert all(sum(a*x + b*y + c == 0 for x, y in verts) == 2
               for a, b, c in cone.mat.rows()[1:])
    interval = ConvexPolyhedralDomain.from_vertices([(-2,), (3,)]).arrangement
    assert interval.n_regions() == 6 and interval.num_planes == 3


def test_single_hyperplane_in_dimension_one_has_only_the_euler_generator():
    t = PolynomialRing(QQ, 't').gen()
    B = HyperplaneArrangement.from_polynomial(t**2)
    for A in (HyperplaneArrangement([[1]]), B):
        assert A.degrees() == [1] and A.is_free
        assert A.saito([A.euler()]).generates()
        assert len(A.tangential_generators()) == 0
    assert B.S.variable_names() == ('t',)
    assert B.degrees(weighted=True) == [2]


def test_generic_arrangement_obeys_rank_and_handles_impossible_sizes():
    from itertools import combinations

    A = library.generic(3, 6)
    assert A.num_planes == 6 and A.n == 3
    assert all(matrix(QQ, three).rank() == 3 for three in combinations(A.mat.rows(), 3))
    assert library.generic(3, 0).mat.dimensions() == (0, 3)
    with pytest.raises(ValueError):
        library.generic(1, 2)


@pytest.mark.parametrize("diagonal,degrees", [
    (False, [1, 1, 1]), (True, [1, 2, 2, 2]),
])
def test_matrix_and_polynomial_presentations(diagonal, degrees):
    x, y, z = PolynomialRing(QQ, "x", 3).gens()
    Q = x*y*z
    rows = coordinate_vectors(3)
    if diagonal:
        Q *= x + y + z
        rows.append([1, 1, 1])
    for A in (HyperplaneArrangement(matrix(QQ, rows)), HyperplaneArrangement.from_polynomial(Q)):
        assert A.n == 3 and A.num_planes == len(rows)
        assert bool(A.is_free) is (not diagonal)
        assert A.degrees() == degrees
        generators = A.minimal_generators()
        assert len(generators) == len(degrees)
        assert all(A.is_logarithmic(g) for g in generators)
        if diagonal:
            assert A.tangential_dimension(2) == 3
            assert A.tangential_dimension(3) == 8


def test_linear_forms_and_euler():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    x, y = A.v
    assert list(A.linear_forms()) == [x, y, x + y]
    e = A.euler()
    assert len(e) == 2 and list(e.v) == [x, y] and A.is_logarithmic(e)
    B = HyperplaneArrangement.from_polynomial(x*y*(x+y))
    assert (B.num_planes, B.n) == (3, 2)
    assert B.Q == A.Q


def test_coordinate_jacobian_ideal():
    A = library.boolean(2)
    x, y = A.v
    derivatives = A.jacobian_ideal().gens()
    assert len(derivatives) == 2 and set(derivatives) == {x, y}


def test_constructive_closure_and_s_invariant():
    A = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, -1, 0],
    ]))

    closure_indices = A.constructive_closure(iter([2, 1, 0]))
    assert closure_indices == (0, 1, 2, 3)
    assert A.subarrangement(closure_indices).mat == A.mat

    indices = A.minimal_constructive_subset()
    assert indices == (0, 1, 2)
    assert A.subarrangement(indices).num_planes == 3
    assert A.constructively_generates(indices)
    assert A.s_invariant() == 3


def test_subarrangement_uses_original_row_labels_and_retains_ambient_coordinates():
    S = PolynomialRing(QQ, 'xyz', 3)
    A = HyperplaneArrangement(identity_matrix(QQ, 3), coordinate_ring=S, multiplicity=[2, 1, 4])
    B = A.subarrangement(iter([2, 0, 2]))
    assert B.S is S and B.multiplicity == [2, 4]
    assert B.mat.rows() == [A.mat[0], A.mat[2]]
    assert A.subarrangement(1).multiplicity == [1]
    empty = A.subarrangement([])
    assert empty.mat.dimensions() == (0, 3) and empty.S is S and empty.multiplicity == []
    with pytest.raises(IndexError):
        A.subarrangement([-1])


def test_rank_two_lattice_and_constructive_closure():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    indices = A.minimal_constructive_subset()
    assert indices == (0, 1, 2)
    assert A.constructive_closure([0, 1]) == (0, 1)
    assert A.s_invariant() == 3
    L = A.intersection_lattice()
    assert set(L) == {(), (0,), (1,), (2,), (0, 1, 2)}
    assert L.bottom() == () and L.top() == (0, 1, 2)
    assert L.is_lequal((0,), (0, 1, 2))
    assert not L.is_lequal((0, 1, 2), (0,))


def test_constructive_closure_rank_parameter():
    # R^4: boolean e0..e3 plus v = e0 + e1 (idx 4) and w = e2 + e3 (idx 5)
    A = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, 1, 0, 0], [0, 0, 1, 1],
    ]))
    # L_2: the pair (e0, e1) spans a rank-2 flat contained in v -> v is pulled in
    assert A.constructive_closure([0, 1], k=2) == (0, 1, 4)
    # L_3: two hyperplanes cannot form a rank-3 flat, so the closure is trivial
    assert A.constructive_closure([0, 1], k=3) == (0, 1)
    assert A.constructive_closure([0, 1, 2, 3], k=2) == (0, 1, 2, 3, 4, 5)
    assert A.constructively_generates([0, 1, 2, 3], k=2)
    # The default flat rank is n - 1.
    assert A.s_invariant() == A.s_invariant(3)


def test_s_invariant_depends_on_k():
    # rank-2 arrangement embedded in R^4: every normal lies in span(e0, e1)
    A = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, -1, 0, 0],
    ]))
    # L_2: any two independent hyperplanes span the whole rank-2 flat -> all four
    assert A.constructive_closure([0, 1], k=2) == (0, 1, 2, 3)
    assert A.s_invariant(2) == 2
    # L_3: there is no rank-3 flat at all, so nothing is ever pulled in
    assert A.s_invariant(3) == 4
    assert A.s_invariant() == 4  # default k = n - 1 = 3


def test_minimum_seed_in_generic_arrangement_and_nonspanning_seed():
    generic = HyperplaneArrangement(matrix(QQ, [[1, i, i*i, i**3] for i in range(10)]))
    assert generic.minimal_constructive_subset(k=2) == tuple(range(10))
    with pytest.raises(ValueError):
        generic.minimal_constructive_subset(k=2, max_size=9)

    # Three coplanar normals cannot trigger a rank-three closure, even though
    # Sage's unrestricted k-closure would complete their rank-two flat.
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0],
                                        [1, -1, 0, 0], [0, 0, 1, 0]]), multiplicity=[1, 2, 3, 4, 1])
    assert A.constructive_closure([0, 1, 2], k=3) == (0, 1, 2)
    assert A.minimal_constructive_subset(k=3) == (0, 1, 4)
    assert A.localization([0, 1]).multiplicity == [1, 2, 3, 4]
    assert A.localization([]).mat.dimensions() == (0, 4)


@pytest.mark.parametrize("field,degrees", [
    (QQ, [1]*7),
    (GF(2), [0, 0, 0, 1, 2, 3, 3, 3]),
])
def test_fano_incidence_matrix(field, degrees):
    seed = [1, 1, 0, 1, 0, 0, 0]
    rows = [seed[i:] + seed[:i] for i in range(len(seed))]
    assert HyperplaneArrangement(rows, base_field=field).degrees() == degrees


def test_orlik_terao_ex436():
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(3)+[[1,1,-1],[1,1,0]]))
    assert A.is_free
    assert A.degrees() == [1, 2, 2]

    B = A.deletion([4])
    assert not B.is_free
    assert B.degrees() == [1, 2, 2, 2]

    C = B.deletion([3])
    assert C.is_free
    assert C.degrees() == [1, 1, 1]


def test_restriction_preserves_coincident_wall_multiplicities():
    A = library.boolean_plus_diagonal(4).addition([1, 1, 1, -1])
    by_index = A.restriction(4)
    by_normal = A.restriction(A.mat[4])
    assert by_index.mat == by_normal.mat
    assert by_index.multiplicity == by_normal.multiplicity == [1, 1, 1, 2]

    B = A.restriction(3)
    assert B.multiplicity == [1, 1, 1, 2]
    assert B.minimal_generators(weighted=True).degrees() == [2, 2, 2, 2]

    C = A.deletion([0]).restriction(1)
    assert C.multiplicity == [1, 1, 1, 1]
    assert C.minimal_generators(weighted=True).degrees() == [1, 1, 2]


def test_euler_complement_projects_along_euler():
    A = library.boolean_plus_diagonal()
    E = A.euler().v
    # Adding E forces a nontrivial projection even for a horizontal generator.
    for g in A.tangential_generators():
        v = g.v + E
        assert A.euler_complement(v, 0).v == g.v
        projected = A.euler_complement(v).v
        assert projected == A.euler_complement(v, 2).v
        assert projected[-1] == 0 and A.is_logarithmic(projected)
        assert A.v[-1] * (v - projected) == v[-1] * E


def test_parametrised_family_free():
    b = 2
    t2 = 3
    # t = -b => free
    A = HyperplaneArrangement(matrix(QQ,
        coordinate_vectors(3)+[[1,1,0],[b,0,1],[0,-b,1],[0,t2,1]]))
    assert A.is_free
    assert A.degrees() == [1, 3, 3]

    # t != -b => not free
    A2 = HyperplaneArrangement(matrix(QQ,
        coordinate_vectors(3)+[[1,1,0],[b,0,1],[0,1,1],[0,t2,1]]))
    assert not A2.is_free


def test_degs_depend_on_base_field():
    mat = [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,1,1],[1,0,-1],[0,1,1]]
    A = HyperplaneArrangement(mat, base_field=QQ)
    B = HyperplaneArrangement(mat, base_field=GF(2))
    assert A.degrees() == [1, 3, 3]
    assert B.degrees() == [1, 2, 4]


def test_generic_arrangement_degree_pattern():
    n = 3
    mat = matrix(QQ, coordinate_vectors(n)+[[1,1,1],[2,3,1],[3,4,1]])
    A = HyperplaneArrangement(mat)
    # Six generic planes in dimension three have five non-Euler generators.
    assert A.num_planes == 6
    assert A.degrees() == [1, 4, 4, 4, 4, 4]


def test_addition_free():
    A = library.boolean_plus_diagonal()
    assert not A.is_free
    B = A.addition([1, 0, 1])
    assert B.is_free
    assert B.degrees() == [1, 2, 2]
    C = A.addition([1, 1, 0])
    assert C.is_free
    assert C.degrees() == [1, 2, 2]


@pytest.mark.parametrize("extra,expected", [
    ([[1, 1, 1]], [1, 2, 2, 2]),
    ([[1, 1, 0], [0, 1, -1], [1, 1, 1], [1, 1, 2], [1, 1, -2], [1, -1, 0]],
     [1, 4, 5, 5]),
])
def test_spog_level_relation(extra, expected):
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(3) + extra))
    assert A.is_spog() == expected
    (c, i), terms = A.level_coeff()
    G = A.minimal_generators()
    assert c.degree() == 1 and G[i].degree() == expected[-1]
    assert c * G[i].v == sum(a * G[j].v for a, j in terms)


def test_free_parent_has_spog_deletion_with_level_form_in_arrangement():
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(3) + [
        [1, 1, 0], [1, 3, 1], [0, 3, 1], [0, 2, 1], [0, 1, 1], [0, 1, -1], [0, 1, 2],
    ]))
    assert A.degrees() == [1, 3, 6] and A.is_free
    B = A.deletion([1, 5])
    assert B.is_spog() == [1, 3, 5, 6]
    (level, _), _ = B.level_coeff()
    assert level.degree() == 1 and level.divides(B.Q)


def test_flat_closure_rank_and_carriers():
    # x = 1, y = 1, x - y = 0, x + y = 2 all pass through (1, 1); x = 0 does not
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, -1], [0, 1, -1], [1, -1, 0], [1, 1, -2], [1, 0, 0]]))
    assert A.flat_closure(()) == (0, ())
    assert A.flat_closure((0, 1)) == (2, (0, 1, 2, 3))
    assert A.flat_closure((0, 1, 2)) == (2, (0, 1, 2, 3))      # dependent rows, same flat
    assert A.flat_closure((0, 4)) == (2, (0, 4))


def test_near_pencil_max_deg():
    n = 5
    for p in [6, 7, 8]:
        mat = matrix(QQ, coordinate_vectors(n)+[[t]+[1]*(n-1) for t in range(1, p-n+1)])
        A = HyperplaneArrangement(mat)
        assert A.num_planes == p
        assert max(A.degrees()) <= p - n + 1


@pytest.mark.parametrize("n,extra", [(3, [1, -1, 0]), (4, [1, -1, 1, -1])])
def test_unit_multiplicities_preserve_degrees(n, extra):
    mat = matrix(QQ, coordinate_vectors(n) + [[1]*n, extra])
    ordinary = HyperplaneArrangement(mat)
    multi = HyperplaneArrangement(mat, multiplicity=[1]*ordinary.num_planes)
    assert multi.minimal_generators(weighted=True).degrees() == ordinary.degrees()


def test_search_free_addition_returns_none_when_nothing_is_found():
    A = library.boolean(3)
    assert A.search_free_addition(a_range=range(0, 1), b_range=range(0, 1)) is None


def test_search_free_addition_returns_a_free_addition_when_one_exists():
    A = library.boolean_plus_diagonal()
    plane = A.search_free_addition(a_range=range(-2, 3), b_range=range(-2, 3))
    assert plane is not None
    assert A.addition(plane).is_free


def test_freeness_class_and_projective_dimension():
    free = library.boolean(3)
    assert free.freeness_class() == 'free'
    assert free.projective_dimension() == 0

    spog = library.spog_rank3()
    assert spog.freeness_class() == 'SPOG'
    assert spog.projective_dimension() == 1

    # plus-one generated but not SPOG, so it must report the pd instead
    pog = library.pog_not_spog()
    assert pog.freeness_class() == 'pd=1'


def test_notebook_helpers():
    from hyperplane_arrangements import notebook

    root = notebook.repo_root()
    assert (root / "src" / "hyperplane_arrangements").is_dir()

    tqdm = notebook.get_tqdm()
    assert list(tqdm([1, 2, 3])) == [1, 2, 3]

    show = notebook.latex_show()
    assert callable(show)
    show(matrix(QQ, [[1, 2], [3, 4]]))     # must not raise


def test_product_arrangement_is_block_diagonal():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    B = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    P = A.product(B)
    assert P.n == 5
    assert P.num_planes == 6
    # D(A x B) = D(A) (+) D(B), so the product of free arrangements is free
    assert bool(P.is_free)
    assert sorted(P.degrees()) == [1, 1, 1, 1, 2]


def test_localization_at_prime_selects_the_right_subarrangement():
    mat = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    A = HyperplaneArrangement(mat)
    x = A.v
    P = A.S.ideal([x[0], x[1]])
    loc = A.localization_at_prime(P)
    # x0, x1 and x0 + x1 lie in P; x2 does not
    assert loc.num_planes == 3
    assert A.local_projective_dimension(P) == loc.projective_dimension()


def test_euler_restriction_lands_in_the_restricted_derivation_module():
    A = library.ntf_dim4()
    AH, restricted = A.euler_restriction(1)
    assert AH.n == A.n - 1
    assert len(restricted) == len(A.minimal_generators())
    assert all(AH.is_logarithmic(r.v) for r in restricted)
    # A is free but the restriction is not; it is strictly plus-one generated
    assert bool(A.is_free) and not AH.is_free
    assert AH.is_spog()


def test_euler_restriction_requires_a_wall_and_logarithmic_inputs():
    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 2]])
    external = [1, 1, 3]
    assert A.restriction(external).num_planes == 2
    with pytest.raises(ValueError, match='hyperplane in the arrangement'):
        A.euler_restriction(external)
    for invalid in ([0, 0, 0], [0, 0], [1, 0, 0, 0]):
        for restrict in (A.restriction, A.euler_restriction):
            with pytest.raises(ValueError, match='nonzero ambient normal'):
                restrict(invalid)

    # A constant normal to the first wall would project to zero. A constant
    # tangent to that wall may still violate the second wall's condition.
    for invalid in ([1, 0, 0], [0, 1, 0]):
        with pytest.raises(ValueError, match='generator 1.*logarithmic'):
            A.euler_restriction(0, [A.euler(), invalid])


def test_euler_restriction_by_scaled_normal_keeps_the_same_coordinates():
    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 2]])
    H, rows = A.euler_restriction([0, -3, -6], iter([A.euler(), [0, -2, 1]]))
    assert H.mat == A.restriction(1).mat
    assert [list(row) for row in rows] == [list(H.v), [0, 1]]
    assert all(H.is_logarithmic(row) for row in rows)
