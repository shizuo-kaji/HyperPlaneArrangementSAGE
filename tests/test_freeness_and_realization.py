"""Tests for fast non-Euler bases, freeness testing, comparators, and realization spaces."""

from fractions import Fraction

import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, PolynomialRing, QQ, RDF, binomial, matrix, vector

from hyperplane_arrangements import (
    HyperplaneArrangement,
    VectorFieldModule,
    certify_terao_pair,
    compare_arrangements,
    free_extensions,
    freeness_test,
    join_candidates,
    library,
    mdr,
    non_euler_basis,
    normalize_to_projective_frame,
    rank2_invariants,
    realization_space,
    realization_tangent_dimension,
    univariate_jump_locus,
    univariate_nonfree_locus,
)
from hyperplane_arrangements.freeness import _verify_saito_determinant, tangency_matrix


@pytest.mark.parametrize("arr,degrees_to_check", [
    (library.boolean(3), (0, 1, 2, 3)),
    (library.spog_rank3(), (0, 1, 2, 3, 4)),
    (library.ntf_dim4(), (0, 1, 2, 3)),
    (HyperplaneArrangement(matrix(QQ, 0, 3)), (0, 1, 2)),
    # Non-essential rank-2 in QQ^4
    (HyperplaneArrangement(matrix(QQ, [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]])), (0, 1, 2, 3)),
    # Non-essential rank-3 in QQ^4
    (HyperplaneArrangement(matrix(QQ, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0]])), (0, 1, 2, 3)),
    # Non-essential arrangement requiring a nontrivial change of basis
    (HyperplaneArrangement(matrix(QQ, [[1, 1, 0, 1], [1, -1, 1, 0], [0, 1, 1, 1], [2, 1, 2, 2]])), (0, 1, 2, 3)),
    # Characteristic dividing num_planes (3 | 3)
    (library.braid(3, base_field=GF(3)), (0, 1, 2, 3)),
    (library.boolean(3, base_field=GF(3)), (0, 1, 2, 3)),
])
def test_non_euler_basis_matches_graded_basis_dimension(arr, degrees_to_check):
    n = arr.n
    euler_mod = VectorFieldModule([arr.euler()])
    for k in degrees_to_check:
        gb = arr.graded_basis(k)
        nb = arr.non_euler_basis(k)
        euler_dim = int(binomial(n + k - 2, k - 1)) if k >= 1 else 0
        assert len(gb) == len(nb) + euler_dim
        assert all(arr.is_logarithmic(field.v) for field in nb)
        if k >= 1:
            combined = list(nb) + list(euler_mod.graded_component(k))
            assert len(VectorFieldModule(combined).vector_basis()) == len(gb)


def test_non_euler_basis_and_mdr_edge_cases():
    # Ambient dim 1, single plane: D(A) = S * theta_E, so mdr is None.
    A1 = library.boolean(1)
    assert A1.mdr() is None
    assert mdr(A1, return_witness=True) == (None, None)
    assert len(A1.non_euler_basis(2)) == 0
    assert A1.freeness_test()["is_free"] is True
    assert A1.freeness_test()["exponents"] == [1]

    # Empty arrangement in dim 3: mdr is 0, essentialize gives None.
    empty = HyperplaneArrangement(matrix(QQ, 0, 3))
    r, w = empty.mdr(return_witness=True)
    assert r == 0 and empty.is_logarithmic(w.v)
    assert empty.mdr(essentialize=True) is None
    assert empty.freeness_test()["exponents"] == [0, 0, 0]

    # Negative degree returns empty basis.
    assert len(non_euler_basis(library.boolean(3), -1)) == 0

    # Non-essential rank-3 in QQ^4: mdr == 0, essentialize == 2.
    non_ess = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0],
    ]))
    assert non_ess.mdr() == 0
    r_ess, w_ess = non_ess.mdr(essentialize=True, return_witness=True)
    assert r_ess == 2 and non_ess.is_logarithmic(w_ess.v)
    ft = non_ess.freeness_test()
    assert ft["is_free"] is False and ft["exponents"] is None

    # Non-essential free rank-3 in QQ^4: exponents [0, 1, 2, 3].
    non_ess_free = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
        [1, -1, 0, 0], [1, 0, -1, 0], [0, 1, -1, 0],
    ]))
    ft_nef = non_ess_free.freeness_test()
    assert ft_nef["is_free"] is True and ft_nef["exponents"] == [0, 1, 2, 3]


@pytest.mark.parametrize("factory,planes,dimension,exponents", [
    pytest.param(lambda: library.boolean(3), 3, 3, [1, 1, 1], id="boolean"),
    (library.spog_rank3, 5, 3, None),
    (library.pog_not_spog, 7, 3, None),
    (library.ntf_dim4, 10, 4, [1, 3, 3, 3]),
    pytest.param(lambda: library.generic(4, 6), 6, 4, None, id="generic"),
    pytest.param(lambda: library.monomial(2, 1, 3), 9, 3, [1, 3, 5], id="G213"),
    pytest.param(lambda: library.monomial(2, 2, 3), 6, 3, [1, 2, 3], id="G223"),
    pytest.param(lambda: library.monomial(3, 1, 3), 12, 3, [1, 4, 7], id="G313"),
    pytest.param(lambda: library.monomial(3, 3, 3), 9, 3, [1, 4, 4], id="G333"),
    (library.hessian, 12, 3, [1, 4, 7]),
    pytest.param(lambda: library.hessian(extended=True), 21, 3, [1, 7, 13], id="G26"),
    (library.klein_g24, 21, 3, [1, 9, 11]),
    (library.wiman_g27, 45, 3, [1, 19, 25]),
    (library.tsujie_t27, 27, 3, [1, 13, 13]),
])
def test_freeness_test_matches_known_exponents(factory, planes, dimension, exponents):
    A = factory()
    assert (A.num_planes, A.n) == (planes, dimension)
    ft = A.freeness_test()
    assert ft["is_free"] is (exponents is not None)
    assert ft["exponents"] == exponents
    # Skip exact quartic-field Gaussian elimination on Wiman's 798 x 342 matrix;
    # the modular semicontinuity test above already certifies freeness rigorously.
    if exponents is not None and planes <= 30:
        exact = freeness_test(A, use_mod_filter=False)
        assert exact["is_free"] is True
        assert exact["exponents"] == exponents


def test_freeness_test_positive_characteristic_large_gap():
    # G_25 reduces cleanly to GF(7) (7 = 1 mod 3) with exponents [1, 4, 7] (d2 - d1 = 3 >= 3).
    F7 = GF(7)
    w = F7(2)  # primitive cube root of unity mod 7
    rows = [(F7(1), F7(0), F7(0)), (F7(0), F7(1), F7(0)), (F7(0), F7(0), F7(1))]
    rows.extend((F7(1), w ** a, w ** b) for a in range(3) for b in range(3))
    A_mod7 = HyperplaneArrangement(matrix(F7, rows))
    ft = A_mod7.freeness_test()
    assert ft["is_free"] is True
    assert ft["exponents"] == [1, 4, 7]


def test_weighted_freeness_requires_an_exact_field_even_for_zero_weights():
    A = HyperplaneArrangement([[1, 0], [0, 1]], base_field=RDF, multiplicity=[0, 0])
    with pytest.raises(ValueError, match="exact"):
        A.freeness_test(weighted=True)


def test_projective_change_preserves_row_weights_and_coordinate_names():
    S = PolynomialRing(QQ, "a,b,c")
    a, b, c = S.gens()
    A = HyperplaneArrangement.from_polynomial(a**2 * b * c * (a + 2*b + 3*c)**3)
    normalized, frame = normalize_to_projective_frame(A, frame=[3, 0, 2, 1])
    assert frame == (3, 0, 2, 1)
    assert normalized.S == A.S
    assert normalized.multiplicity == A.multiplicity
    assert normalized.degrees(weighted=True) == A.degrees(weighted=True)


def test_rank2_invariants_wl2_permutation_invariant():
    Z1, Z2 = library.ziegler_pair()
    inv1 = Z1.rank2_invariants()
    inv2 = Z2.rank2_invariants()
    assert inv1["mult_counts"] == {2: 18, 3: 6} == inv2["mult_counts"]
    assert inv1["c2"] == inv2["c2"]
    assert inv1["wl2_signature"] == inv2["wl2_signature"]

    # Permute rows of Z1; wl2_signature must be unchanged.
    perm_rows = [Z1.mat.row(i) for i in reversed(range(Z1.num_planes))]
    Z1_perm = HyperplaneArrangement(matrix(QQ, perm_rows))
    assert Z1_perm.rank2_invariants()["wl2_signature"] == inv1["wl2_signature"]
    assert rank2_invariants(library.tsujie_t27())["mult_counts"] == {2: 63, 3: 30, 4: 12, 7: 6}


def test_join_candidates_and_free_extensions():
    assert join_candidates(library.boolean(3), min_multiplicity=3) == []
    with pytest.raises(ValueError, match="essential"):
        join_candidates(library.braid(3), min_multiplicity=3)

    D3 = library.type_D(3)
    exts_explicit = free_extensions(D3, candidates=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert len(exts_explicit) == 3
    for h, exps in exts_explicit:
        assert exps == [1, 3, 3]
        assert D3.addition(list(h)).degrees() == [1, 3, 3]

    G26_del = library.hessian(extended=True).deletion(12)
    joins = join_candidates(G26_del, min_multiplicity=3)
    assert len(joins) > 0
    exts = free_extensions(G26_del, min_multiplicity=3)
    assert len(exts) > 0
    assert any(exps == [1, 7, 13] for _, exps in exts)


def test_ziegler_pair_comparison():
    # Ziegler pair: same matroid, different mdr, neither free.
    Z1, Z2 = library.ziegler_pair()
    cmp_z = compare_arrangements(Z1, Z2, check_poset=True)
    assert cmp_z["same_matroid"] is True
    assert cmp_z["poset_isomorphic"] is True
    assert cmp_z["is_ziegler_pair"] is True
    assert cmp_z["is_terao_pair"] is False
    assert (cmp_z["mdr_A"], cmp_z["mdr_B"]) == (6, 5)
    assert certify_terao_pair(Z1, Z2)["certified"] is False


def test_anghel_stan_gst_pair():
    G1, G2 = library.anghel_stan_gst_pair()
    assert G1.num_planes == G2.num_planes == 21
    assert G1.K == G2.K
    for G in (G1, G2):
        assert G.rank2_invariants()["mult_counts"] == {2: 54, 3: 24, 8: 3}
    # Comparison already performs both nonfree mdr searches.
    cmp_g = compare_arrangements(G1, G2)
    assert cmp_g["same_matroid"] is True
    assert cmp_g["is_ziegler_pair"] is True
    assert cmp_g["is_terao_pair"] is False
    assert (cmp_g["mdr_A"], cmp_g["mdr_B"]) == (9, 11)
    assert cmp_g["is_free_A"] is False and cmp_g["is_free_B"] is False


def test_tsujie_terao_pair():
    T_free, T_nf = library.tsujie_terao_pair()
    assert T_free.num_planes == T_nf.num_planes == 27
    assert T_free.K == T_nf.K
    assert T_free.freeness_test()["exponents"] == [1, 13, 13]
    assert T_nf.freeness_test()["is_free"] is False
    assert T_nf.mdr() == 11  # rank search independent of the kernel witness below
    cert = certify_terao_pair(T_free, T_nf)
    assert cert["certified"] is True
    assert cert["characteristic_A"] == 11 and cert["characteristic_B"] == 11
    assert cert["is_char0_counterexample"] is False
    assert cert["exponents_A"] == [1, 13, 13]
    assert cert["mdr_B"] == 11
    assert cert["witness_B"].degree() == 11
    assert T_nf.is_logarithmic(cert["witness_B"].v)


def test_realization_tangent_dim_and_space():
    assert realization_tangent_dimension(library.boolean(3)) == 0
    B3 = library.type_B(3)
    assert realization_tangent_dimension(B3) == 0
    assert realization_tangent_dimension(library.ziegler_pair()[0]) == 4

    # Near-pencil: 4 concurrent lines + 1 transverse line has 1D moduli (cross-ratio).
    near_pencil = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, -1, 0], [0, 0, 1],
    ]))
    assert near_pencil.realization_tangent_dimension() == 1

    # Rigid over QQ.
    rs_b3 = B3.realization_space()
    assert rs_b3["status"] == "rigid_over_QQ"
    assert rs_b3["n_params"] == 0
    assert rs_b3["num_components"] == 1
    assert rs_b3["max_dim"] == 0

    # Normalization maps frame lines to standard basis + [1,1,1].
    norm_arr, fr = normalize_to_projective_frame(B3)
    expected = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    for idx, exp in zip(fr, expected):
        row = norm_arr.mat.row(idx)
        assert row.cross_product(vector(QQ, exp)).is_zero()


@pytest.mark.parametrize("factory,degree", [
    pytest.param(lambda: library.exceptional_coxeter("H3"), 2, id="H3"),
    (library.tsujie_t27, 3),
])
def test_rigid_realizations_in_one_galois_orbit(factory, degree):
    A = factory()
    assert realization_tangent_dimension(A) == 0
    chart = realization_space(A, max_frames=50)
    assert chart["status"] == "ok"
    assert chart["n_params"] == chart["num_components"] == 1
    assert chart["max_dim"] == 0
    assert chart["components"][0]["ideal_gens"][0].degree() == degree


def test_jump_locus_requires_one_exact_parameter_and_rank_three():
    u, v = QQ["u"].gen(), QQ["v"].gen()
    axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for value in (v, 1/v, 0.1, RDF(0.1), GF(7)(5)):
        with pytest.raises(ValueError, match="exact.*parameter"):
            univariate_jump_locus(axes + [[1, u, value]])
    with pytest.raises(ValueError, match="rank 3"):
        univariate_jump_locus(axes[:2] + [[u, 1, 0]], degree=0)

    result = univariate_jump_locus(axes + [[1, Fraction(1, 2), 1/(u - 2)]])
    assert result["bad_factors"] == [u - 2]
    assert result["generic_mdr"] == 2
    assert result["certified_roots"] == []


def test_univariate_jump_locus_ziegler_conic():
    Ru = PolynomialRing(QQ, "u")
    u = Ru.gen()
    res = univariate_jump_locus(library.ziegler_family_rows(u))
    assert univariate_nonfree_locus is univariate_jump_locus
    assert res["status"] == "exact_minor"
    assert res["generic_mdr"] == 6
    assert res["target_degree"] == 5
    roots = [rt["root"] for rt in res["certified_roots"]]
    assert QQ(3) in roots
    hit = next(rt for rt in res["certified_roots"] if rt["root"] == QQ(3))
    assert hit["factor"] == u - 3
    assert hit["mdr"] == 5


def test_comparisons_require_equal_characteristics_for_pair_flags():
    T0 = library.tsujie_t27()
    T11 = library.tsujie_terao_pair()[1]
    cert_mix = certify_terao_pair(T0, T11)
    assert cert_mix["certified"] is False
    assert "characteristic" in cert_mix["reason"]
    cmp_mix = compare_arrangements(T0, T11)
    assert cmp_mix["same_characteristic"] is False
    assert cmp_mix["is_terao_pair"] is False
    assert cmp_mix["is_ziegler_pair"] is False


@pytest.mark.parametrize("arrangement", [
    HyperplaneArrangement(matrix(QQ, 0, 3)),
    library.boolean(1),
    library.boolean(3),
    library.braid(4),
    library.type_B(3),
    library.ntf_dim4(),
])
def test_free_comparison_degrees_match_direct_search(arrangement):
    comparison = compare_arrangements(arrangement, arrangement)
    assert comparison["is_free_A"]
    assert comparison["mdr_A"] == arrangement.mdr()
    assert comparison["essential_mdr_A"] == arrangement.mdr(essentialize=True)


def test_lineality_does_not_create_or_mask_ziegler_pairs():
    B3 = library.boolean(3)
    B3_emb = HyperplaneArrangement(matrix(QQ, [list(r) + [0] for r in B3.mat.rows()]))
    cmp_lin = compare_arrangements(B3, B3_emb)
    assert cmp_lin["same_matroid"] is True
    assert cmp_lin["is_ziegler_pair"] is False
    Z1, Z2 = library.ziegler_pair()
    Z1_emb = HyperplaneArrangement(matrix(QQ, [list(r) + [0] for r in Z1.mat.rows()]))
    Z2_emb = HyperplaneArrangement(matrix(QQ, [list(r) + [0] for r in Z2.mat.rows()]))
    assert compare_arrangements(Z1_emb, Z2_emb)["is_ziegler_pair"] is True


def test_independent_saito_determinant_verification():
    assert _verify_saito_determinant(library.type_B(3)) is True
    assert _verify_saito_determinant(library.spog_rank3()) is False


def test_tsujie_parameter_must_be_a_root():
    with pytest.raises(ValueError, match="psi"):
        library.tsujie_t27(QQ, 2)


def test_one_dimensional_tangency_matrix_checks_the_basis():
    A_scaled = HyperplaneArrangement(matrix(QQ, [[2]]))
    with pytest.raises(IndexError):
        tangency_matrix(A_scaled, 1, basis_indices=[99])
    _, (Binv_1d, _) = tangency_matrix(A_scaled, 1, basis_indices=[0])
    assert Binv_1d == matrix(QQ, [[QQ(1) / QQ(2)]])


def test_exact_entry_points_reject_inexact_fields():
    A_rdf = HyperplaneArrangement(matrix(RDF, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    for fn in (freeness_test, rank2_invariants, realization_space, realization_tangent_dimension):
        with pytest.raises(ValueError, match="exact"):
            fn(A_rdf)


def test_projective_frame_search_extends_beyond_initial_pool():
    many_rows = [[1, j, 0] for j in range(18)] + [[0, 0, 1], [1, 20, 1]]
    A_many = HyperplaneArrangement(matrix(QQ, many_rows))
    _, fr = normalize_to_projective_frame(A_many)
    assert len(fr) == 4


def test_two_parameter_charts_exclude_coincidences_and_extra_triples():
    U5 = HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 2, 3],
    ]))
    rs_u5 = realization_space(U5)
    assert rs_u5["status"] == "ok" and rs_u5["n_params"] == 2
    u, v = rs_u5["ring"].gens()
    assert set(rs_u5["open_conditions"]) == {u, v, u - v, u - 1, v - 1}
    assert all(g.subs(rs_u5["reference_point"]) != 0 for g in rs_u5["open_conditions"])
    assert rs_u5["max_dim"] == 2

    H3_ext = library.exceptional_coxeter("H3").addition([1, 2, 0])
    rs_h3e = realization_space(H3_ext)
    assert rs_h3e["status"] == "ok" and rs_h3e["n_params"] == 2
    assert len(rs_h3e["open_conditions"]) > 0
    assert rs_h3e["max_dim"] == 1
    assert all(g.subs(rs_h3e["reference_point"]) != 0 for g in rs_h3e["open_conditions"])


def test_jump_locus_uses_generic_rank_even_when_rational_probes_are_special():
    u = QQ["u"].gen()
    t = 3 + (31*u - 29) * (41*u - 37)
    result = univariate_jump_locus(library.ziegler_family_rows(t))
    assert result["generic_mdr"] == 6
    assert result["target_degree"] == 5
    assert result["status"] == "exact_minor"
    roots = sorted(rt["root"] for rt in result["certified_roots"])
    assert roots == sorted([QQ(29)/31, QQ(37)/41])


def test_jump_factor_survives_collision_with_degeneracy_modulo_a_prime():
    u = QQ["u"].gen()
    p = 1000003
    # Clearing the denominator produces polynomial rows with a bad fiber at 0.
    rows = library.ziegler_family_rows(u + 3 + p/u)
    for i in (-2, -1):
        rows[i] = [u.parent()(u*c) for c in rows[i]]
    result = univariate_jump_locus(rows)
    assert result["status"] == "exact_minor"
    assert [rt["factor"] for rt in result["certified_roots"]] == [u**2 + p]


def test_jump_locus_finds_root_larger_than_two_prime_crt_modulus():
    u = QQ["u"].gen()
    modulus = 1000003 * 1000033
    result = univariate_jump_locus(library.ziegler_family_rows(u - modulus))
    assert result["status"] == "exact_minor"
    assert [rt["root"] for rt in result["certified_roots"]] == [QQ(modulus + 3)]


@pytest.mark.parametrize("use_forms", [False, True])
def test_jump_locus_reads_vectors_and_homogeneous_forms(use_forms):
    R = QQ["u"]
    rows = [vector(R, r) for r in library.ziegler_family_rows(R.gen())]
    if use_forms:
        x, y, z = PolynomialRing(R, "x,y,z").gens()
        rows = [a*x + b*y + c*z for a, b, c in rows]
    result = univariate_jump_locus(rows)
    assert [rt["root"] for rt in result["certified_roots"]] == [QQ(3)]


def test_jump_locus_excludes_vanishing_rows_before_normalization():
    u = QQ["u"].gen()
    rows = library.ziegler_family_rows(u)
    rows[0] = (u - 3, 0, 0)
    result = univariate_jump_locus(rows)
    assert u - 3 in result["bad_factors"]
    assert result["certified_roots"] == []


def test_jump_locus_small_prime_cannot_certify_completeness():
    u = QQ["u"].gen()
    result = univariate_jump_locus(library.ziegler_family_rows(u), primes=(37,), max_exact_cols=0)
    assert result["status"] == "candidates_only"
    assert result["certified_roots"] == []
