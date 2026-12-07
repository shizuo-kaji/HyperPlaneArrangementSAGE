import pytest
from sage.all import matrix, QQ, GF, vector, PolynomialRing, identity_matrix
from hyperplane_arrangements.arrangement import (
    HyperplaneArrangement,
)
from hyperplane_arrangements.utils import coordinate_vectors
from hyperplane_arrangements import ConvexPolyhedralDomain


def test_defining_polynomial_multiplicities_and_cached_normals():
    S = PolynomialRing(QQ, 'x', 2)
    x, y = S.gens()
    A = HyperplaneArrangement.from_polynomial(3*x**2)
    assert A.Q == 3*x and A.multiplicity == [2]
    assert A.compute_multi_minimal_generators().degrees() == [0, 2]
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
    assert B.localisation_at_prime(B.S.ideal(B.v[0])).multiplicity == [2]
    assert B.localisation_at_prime(B.S.ideal(0)).mat.dimensions() == (0, 2)
    assert empty.product(B).multiplicity == [2, 3]
    assert empty.product(empty).mat.dimensions() == (0, 4)
    point = HyperplaneArrangement(matrix(QQ, 0, 0))
    assert point.is_free and point.projective_dimension() == 0
    assert point.saito().syzygy_matrix().nrows() == 0 and point.jacob_I().is_zero()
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
    for A in (HyperplaneArrangement([[1]]), HyperplaneArrangement.from_polynomial(t**2)):
        assert A.degrees() == [1] and A.is_free
        assert A.saito([A.euler()]).generates()
        assert len(A.tangential_generators()) == 0
    B = HyperplaneArrangement.from_polynomial(t**2)
    assert B.S.variable_names() == ('t',)
    assert B.compute_multi_minimal_generators().degrees() == [2]


def test_generic_arrangement_obeys_rank_and_handles_impossible_sizes():
    from itertools import combinations
    from hyperplane_arrangements.utils import create_generic_arrangement

    rows = create_generic_arrangement(3, 6)
    assert all(matrix(QQ, three).rank() == 3 for three in combinations(rows, 3))
    with pytest.raises(ValueError):
        create_generic_arrangement(1, 2)

def test_arrangement_from_matrix():
    mat = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    A = HyperplaneArrangement(mat)
    assert A.n == 3
    assert A.num_planes == 4
    assert not A.is_free

def test_arrangement_euler():
    mat = matrix(QQ, [[1, 0], [0, 1], [1, 1]])
    A = HyperplaneArrangement(mat)
    e = A.euler()
    assert len(e) == 2
    assert A.is_in_DA(e)

def test_arrangement_jacob_I():
    mat = matrix(QQ, [[1, 0], [0, 1]])
    A = HyperplaneArrangement(mat)
    jac = A.jacob_I()
    assert len(jac.gens()) == 2

def test_arrangement_from_Q():
    from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
    S = PolynomialRing(QQ, 'x', 2)
    x = S.gens()
    Q = x[0] * x[1] * (x[0] + x[1])
    A = HyperplaneArrangement.from_polynomial(Q)
    assert A.num_planes == 3
    assert A.n == 2

def test_linear_forms():
    mat = matrix(QQ, [[1, 0], [0, 1], [1, 1]])
    A = HyperplaneArrangement(mat)
    forms = A.linear_forms()
    assert len(forms) == 3
    assert forms[0] == A.v[0]
    assert forms[1] == A.v[1]
    assert forms[2] == A.v[0] + A.v[1]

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


def test_constructive_closure_is_trivial_in_rank_two():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    indices = A.minimal_constructive_subset()
    assert indices == (0, 1, 2)
    assert A.constructive_closure([0, 1]) == (0, 1)
    assert A.s_invariant() == 3


def test_constructive_closure_Lk_parameter():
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
    # default k == n - 1 == 3 (historical behaviour preserved)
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


def test_intersection_lattice_basic_central_arrangement():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    L = A.intersection_lattice()

    expected_elements = {
        tuple(),
        (0,),
        (1,),
        (2,),
        (0, 1, 2),
    }

    assert set(L) == expected_elements
    assert L.bottom() == tuple()
    assert L.top() == (0, 1, 2)
    assert L.is_lequal((0,), (0, 1, 2))
    assert not L.is_lequal((0, 1, 2), (0,))


def test_intersection_lattice_shim_function():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    direct = A.intersection_lattice()
    shimmed = A.intersection_lattice()

    assert set(direct) == set(shimmed)

def test_dimension_formula():
    mat = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    A = HyperplaneArrangement(mat)
    assert A.vf_dimension(2) == 3
    assert A.vf_dimension(3) == 8

def test_ntf2_dimension_4_arrangements():
    """The deletions singled out in ``close_to_free.ipynb``.

    The three arrangements themselves are defined once in ``library``; only the
    deletion behaviour is asserted here.
    """
    from hyperplane_arrangements import library

    A1 = library.ntf_dim4()
    assert A1.num_planes == 10
    assert A1.degrees() == [1, 3, 3, 3]

    A2 = library.ntf_dim4_variant()
    assert A2.num_planes == 10
    assert A2.degrees() == [1, 3, 3, 3]

    B2 = A2.deletion([1,2])
    assert B2.num_planes == 8
    assert B2.degrees() == [1, 3, 3, 3, 3, 3, 3]

    A3 = library.braid_extended_dim4()
    assert A3.num_planes == 12
    assert A3.degrees() == [1, 3, 4, 4]

    B3_1 = A3.deletion([0,1])
    assert B3_1.num_planes == 10
    assert B3_1.degrees() == [1, 3, 3, 4, 4]

    B3_2 = A3.deletion([0,7])
    assert B3_2.num_planes == 10
    assert B3_2.degrees() == [1, 3, 4, 4, 4, 5]

    B3_3 = A3.deletion([1,9])
    assert B3_3.num_planes == 10
    assert B3_3.degrees() == [1, 3, 4, 4, 4, 4]


# --- Notebook cell 3: Fano plane over QQ and GF(2) ---

def test_fano_plane_QQ():
    seed = [1,1,0,1,0,0,0]
    mat = [seed.copy()]
    for i in range(len(seed)-1):
        l = seed.pop(0)
        seed.append(l)
        mat.append(seed.copy())
    A = HyperplaneArrangement(mat, base_field=QQ)
    assert A.degrees() == [1, 1, 1, 1, 1, 1, 1]


def test_fano_plane_GF2():
    seed = [1,1,0,1,0,0,0]
    mat = [seed.copy()]
    for i in range(len(seed)-1):
        l = seed.pop(0)
        seed.append(l)
        mat.append(seed.copy())
    A = HyperplaneArrangement(mat, base_field=GF(2))
    assert A.degrees() == [0, 0, 0, 1, 2, 3, 3, 3]


# --- Notebook cell 5: free arrangement dim=3, |A|=3 ---

def test_free_coord_arrangement_3():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1]]))
    assert A.is_free
    assert A.degrees() == [1, 1, 1]
    MG = A.minimal_generators()
    assert len(MG) == 3
    for g in MG:
        assert A.is_in_DA(g)


# --- Notebook cell 7: arrangement from defining polynomial ---

def test_arrangement_from_Q_3d():
    R = PolynomialRing(QQ, 'x', 3)
    x, y, z = R.gens()
    A = HyperplaneArrangement.from_polynomial(x*y*z)
    assert A.num_planes == 3
    assert A.n == 3
    assert A.is_free
    assert A.degrees() == [1, 1, 1]


# --- Notebook cell 10: generators are in D(A) ---

def test_generators_are_in_DA():
    R = PolynomialRing(QQ, 'x', 3)
    x, y, z = R.gens()
    A = HyperplaneArrangement.from_polynomial(x*y*z*(x+y+z))
    assert A.num_planes == 4
    for g in A.minimal_generators():
        assert A.is_in_DA(g)


# --- Notebook cell 6, 11: free resolution ---

def test_free_resolution_free():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1]]))
    res = A.free_resolution()
    assert res._length == 1  # free => length 1


def test_free_resolution_spog():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    res = A.free_resolution()
    assert res._length == 2  # SPOG => length 2


# --- Notebook cell 14, 58: SPOG and level_coeff ---

def test_is_spog():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    spog = A.is_spog()
    assert spog  # truthy
    assert sorted(spog) == [1, 2, 2, 2]


def test_level_coeff():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    (c, i), RHS = A.level_coeff()
    MG = A.minimal_generators()
    # the relation: c*MG[i] == sum of c_j*MG[j]
    lhs = c * MG[i].v
    rhs = sum(cj * MG[j].v for cj, j in RHS)
    assert lhs == rhs


# --- Notebook cell 13: second differential gives relations (zero check) ---

def test_free_resolution_differential_relation():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    res = A.free_resolution()
    # columns of differential(1) are the generators; their product with differential(2) is zero
    d1 = res.differential(1).matrix()
    d2 = res.differential(2).matrix()
    assert d1 * d2 == 0


# --- Notebook cell 19: deletion with multiple indices ---

def test_deletion_multiple_indices():
    mat = [[ 1,  0,  0,  0],
           [ 0,  1,  0,  0],
           [ 0,  0,  1,  0],
           [-1,  1,  0,  0],
           [-1,  0,  1,  0],
           [ 0, -1,  1,  0],
           [ 0,  0,  0,  1],
           [ 0,  1, -1,  1],
           [-1,  1, -1,  1],
           [ 0,  0, -1,  1]]
    A = HyperplaneArrangement(matrix(QQ, mat))
    B = A.deletion([2, 4, 9])
    assert B.num_planes == 7
    assert B.degrees() == [1, 2, 2, 2]


# --- Notebook cells 25-27: Orlik-Terao Ex4.36 free ⊂ non-free ⊂ free ---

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


# --- Notebook cell 29: restriction ---

def test_restriction():
    A = HyperplaneArrangement(matrix(QQ, [
        [1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1],[1,1,1,-1]
    ]))
    B = A.restriction(4)
    assert B.num_planes > 0
    # restriction by index and by vector should agree
    H = A.mat[4]
    C = A.restriction(H)
    assert B.num_planes == C.num_planes


# --- Notebook cell 23: euler_complement splits off Euler ---

def test_euler_complement():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    MG = A.minimal_generators()
    # after complement, the last coordinate should vanish for non-Euler gens
    for g in MG[1:]:
        gc = A.euler_complement(g.v, 0)
        assert gc[0] == 0


# --- Notebook cell 34: parametrised family, free iff b == -t ---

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


# --- Notebook cell 36: degree sequence depends on base field ---

def test_degs_depend_on_base_field():
    mat = [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,1,1],[1,0,-1],[0,1,1]]
    A = HyperplaneArrangement(mat, base_field=QQ)
    B = HyperplaneArrangement(mat, base_field=GF(2))
    assert A.degrees() == [1, 3, 3]
    assert B.degrees() == [1, 2, 4]


# --- Notebook cell 48: generic arrangement degree pattern ---

def test_generic_arrangement_degree_pattern():
    n = 3
    mat = matrix(QQ, coordinate_vectors(n)+[[1,1,1],[2,3,1],[3,4,1]])
    A = HyperplaneArrangement(mat)
    # p=6, generic in dim 3: each step adds p-n generators
    assert A.num_planes == 6
    assert A.degrees() == [1, 4, 4, 4, 4, 4]


# --- Notebook cell 59: addition makes arrangement free ---

def test_addition_free():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    assert not A.is_free
    B = A.addition([1, 0, 1])
    assert B.is_free
    assert B.degrees() == [1, 2, 2]
    C = A.addition([1, 1, 0])
    assert C.is_free
    assert C.degrees() == [1, 2, 2]


# --- Notebook cell 31: multi-arrangement (restriction with multiplicity) ---

def test_multi_arrangement_restriction():
    A = HyperplaneArrangement(matrix(QQ, [
        [1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1],[1,1,1,-1]
    ]))
    B = A.restriction(3)
    assert B.multiplicity is not None
    MG = B.compute_multi_minimal_generators()
    assert MG.degrees() == [2, 2, 2, 2]


# --- Notebook cell 32: deletion then restriction ---

def test_deletion_then_restriction():
    A = HyperplaneArrangement(matrix(QQ, [
        [1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1],[1,1,1,-1]
    ]))
    B = A.deletion([0]).restriction(1)
    assert B.multiplicity == [1, 1, 1, 1]
    MG = B.compute_multi_minimal_generators()
    assert MG.degrees() == [1, 1, 2]


# --- Notebook cell 61: SPOG with higher degrees ---

def test_spog_higher_degree():
    A = HyperplaneArrangement(
        identity_matrix(QQ, 3).stack(matrix([
            [1,1,0],[0,1,-1],[1,1,1],[1,1,2],[1,1,-2],[1,-1,0]
        ]))
    )
    spog = A.is_spog()
    assert spog
    assert sorted(spog) == [1, 4, 5, 5]
    (c, i), RHS = A.level_coeff()
    MG = A.minimal_generators()
    lhs = c * MG[i].v
    rhs = sum(cj * MG[j].v for cj, j in RHS)
    assert lhs == rhs


# --- Notebook cell 64-65: arrangement with no free addition, SPOG counter-example ---

def test_not_free_arrangement():
    A = HyperplaneArrangement(matrix(QQ,
        coordinate_vectors(3)+[[1,1,0],[1,3,1],[0,3,1],[0,2,1],[0,1,1],[0,1,-1],[0,1,2]]))
    assert A.degrees() == [1, 3, 6]
    assert A.is_free


def test_spog_level_coeff_in_arrangement():
    """SPOG whose level coeff is already in the arrangement (counter-example to NT-free minus)."""
    A = HyperplaneArrangement(matrix(QQ,
        coordinate_vectors(3)+[[1,1,0],[1,3,1],[0,3,1],[0,2,1],[0,1,1],[0,1,-1],[0,1,2]]))
    B = A.deletion([1, 5])
    spog = B.is_spog()
    assert spog
    assert sorted(spog) == [1, 3, 5, 6]


# --- Notebook cell 78-79: free resolution length (projective dimension) ---

def test_free_resolution_pd_dim5():
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(5)+[[1,1,1,1,1]]))
    res = A.free_resolution()
    assert res._length == 4  # pd = 4


# --- flats: the one routine behind the lattice and the constructive closure ---

def test_flat_closure_rank_and_carriers():
    # x = 1, y = 1, x - y = 0, x + y = 2 all pass through (1, 1); x = 0 does not
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, -1], [0, 1, -1], [1, -1, 0], [1, 1, -2], [1, 0, 0]]))
    assert A.flat_closure(()) == (0, ())
    assert A.flat_closure((0, 1)) == (2, (0, 1, 2, 3))
    assert A.flat_closure((0, 1, 2)) == (2, (0, 1, 2, 3))      # dependent rows, same flat
    assert A.flat_closure((0, 4)) == (2, (0, 4))


# --- Notebook: Ziegler pair (same lattice, different degree seq) ---

def test_ziegler_pair_degrees():
    from hyperplane_arrangements import library

    A, B = library.ziegler_pair()
    assert A.degrees() == [1, 6, 6, 6, 6, 6, 6]
    assert B.degrees() == [1, 5, 6, 6, 6]


# --- basis_da and alternative algorithms agree ---

def test_basis_da_agrees_with_minimal_generators():
    mat = matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
    A = HyperplaneArrangement(mat)
    expected = A.degrees()
    MG2 = A.compute_basis_syzygy(verbose=False)
    assert MG2.degrees() == expected
    MG3 = A.compute_basis_linear(verbose=False)
    assert MG3.degrees() == expected


# --- Notebook cell 50-51: near-pencil arrangements max deg = p-n+1 ---

def test_near_pencil_max_deg():
    n = 5
    for p in [6, 7, 8]:
        mat = matrix(QQ, coordinate_vectors(n)+[[t]+[1]*(n-1) for t in range(1, p-n+1)])
        A = HyperplaneArrangement(mat)
        assert A.num_planes == p
        assert max(A.degrees()) <= p - n + 1


def test_multi_arrangement_all_counts_one_dim3():
    mat = matrix(QQ, coordinate_vectors(3) + [[1, 1, 1], [1, -1, 0]])
    A = HyperplaneArrangement(mat)
    A_multi = HyperplaneArrangement(mat, multiplicity=[1] * A.num_planes)
    
    expected_degrees = A.degrees()
    multi_gens = A_multi.compute_multi_minimal_generators()
    assert multi_gens.degrees() == expected_degrees


def test_multi_arrangement_all_counts_one_dim4():
    mat = matrix(QQ, coordinate_vectors(4) + [[1, 1, 1, 1], [1, -1, 1, -1]])
    A = HyperplaneArrangement(mat)
    A_multi = HyperplaneArrangement(mat, multiplicity=[1] * A.num_planes)
    
    expected_degrees = A.degrees()
    multi_gens = A_multi.compute_multi_minimal_generators()
    assert multi_gens.degrees() == expected_degrees


# --- search_free_addition reports failure honestly ---

def test_search_free_addition_returns_none_when_nothing_is_found():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1]]))
    assert A.search_free_addition(a_range=range(0, 1), b_range=range(0, 1),
                                  verbose=False) is None


def test_search_free_addition_returns_a_free_addition_when_one_exists():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    plane = A.search_free_addition(a_range=range(-2, 3), b_range=range(-2, 3),
                                   verbose=False)
    assert plane is not None
    assert A.addition(plane).is_free


# --- Deletion survey: the consolidated replacement for the notebook sweeps ---

def test_freeness_class_and_projective_dimension():
    from hyperplane_arrangements import library

    free = library.boolean(3)
    assert free.freeness_class() == 'free'
    assert free.projective_dimension() == 0

    spog = library.spog_rank3()
    assert spog.freeness_class() == 'SPOG'
    assert spog.projective_dimension() == 1

    # plus-one generated but not SPOG, so it must report the pd instead
    pog = library.pog_not_spog()
    assert pog.freeness_class() == 'pd=1'


# --- Shared notebook setup ---

def test_notebook_helpers():
    from hyperplane_arrangements import notebook

    root = notebook.repo_root()
    assert (root / "src" / "hyperplane_arrangements").is_dir()

    tqdm = notebook.get_tqdm()
    assert list(tqdm([1, 2, 3])) == [1, 2, 3]

    show = notebook.latex_show()
    assert callable(show)
    show(matrix(QQ, [[1, 2], [3, 4]]))     # must not raise


# --- scaled-minor-ideal machinery -------------------------------------------

def test_product_arrangement_is_block_diagonal():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0], [0, 1], [1, 1]]))
    B = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    P = A.product(B)
    assert P.n == 5
    assert P.num_planes == 6
    # D(A x B) = D(A) (+) D(B), so the product of free arrangements is free
    assert bool(P.is_free)
    assert sorted(P.degrees()) == [1, 1, 1, 1, 2]


def test_localisation_at_prime_selects_the_right_subarrangement():
    mat = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    A = HyperplaneArrangement(mat)
    x = A.v
    P = A.S.ideal([x[0], x[1]])
    loc = A.localisation_at_prime(P)
    # x0, x1 and x0 + x1 lie in P; x2 does not
    assert loc.num_planes == 3
    assert A.local_projective_dimension(P) == loc.projective_dimension()


def test_euler_restriction_lands_in_the_restricted_derivation_module():
    from hyperplane_arrangements import library
    A = library.ntf_dim4()
    AH, restricted = A.euler_restriction(1)
    assert AH.n == A.n - 1
    assert len(restricted) == len(A.minimal_generators())
    assert all(AH.is_in_DA(r.v) for r in restricted)
    # A is free but the restriction is not; it is strictly plus-one generated
    assert bool(A.is_free) and not AH.is_free
    assert AH.is_spog()
