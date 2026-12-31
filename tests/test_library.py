import pytest

from conftest import require_sage

require_sage()

from sage.all import QQ, matrix

from hyperplane_arrangements import library


def test_classical_arrangements_when_named_hyperplanes_coincide():
    from sage.all import GF

    assert library.boolean_plus_diagonal(1).num_planes == 1
    assert library.type_B(3, base_field=GF(2)).num_planes == 6
    assert library.type_D(3, base_field=GF(2)).num_planes == 3


@pytest.mark.parametrize("factory,planes,dimension", [
    (library.braid, 3, 3),
    (library.type_B, 9, 3),
    (library.type_D, 6, 3),
    (library.shi, 7, 4),
    (library.catalan, 10, 4),
    (library.linial, 4, 4),
    (library.ish, 7, 4),
])
def test_classical_presets(factory, planes, dimension):
    A = factory(3)
    assert (A.num_planes, A.n) == (planes, dimension)


@pytest.mark.parametrize("kind,planes,dimension", [
    ("F4", 24, 4), ("G2", 6, 3), ("H3", 15, 3), ("H4", 60, 4),
])
def test_exceptional_coxeter(kind, planes, dimension):
    A = library.exceptional_coxeter(kind)
    assert (A.num_planes, A.n) == (planes, dimension)


# --- Named examples: pin the invariants the notebooks rely on ---

@pytest.mark.parametrize("factory,planes,rank,degrees,free", [
    (library.boolean_plus_diagonal, 4, 3, [1, 2, 2, 2], False),
    (library.spog_rank3,            5, 3, [1, 2, 3, 3], False),
    (library.pog_not_spog,          7, 3, [1, 4, 4, 4], False),
    (library.pd1_rank2_syzygies,    7, 3, [1, 4, 4, 5, 5], False),
    (library.ntf_dim4,             10, 4, [1, 3, 3, 3], True),
    (library.ntf_dim4_variant,     10, 4, [1, 3, 3, 3], True),
    (library.braid_extended_dim4,  12, 4, [1, 3, 4, 4], True),
])
def test_named_examples(factory, planes, rank, degrees, free):
    A = factory()
    assert A.num_planes == planes
    assert A.n == rank
    assert A.degrees() == degrees
    assert bool(A.is_free) is free


def test_boolean_is_free_with_unit_exponents():
    A = library.boolean(4)
    assert A.num_planes == 4
    assert A.degrees() == [1, 1, 1, 1]
    assert bool(A.is_free)


def test_spog_examples_are_spog_and_pog_example_is_not():
    assert library.boolean_plus_diagonal().is_spog()
    assert library.spog_rank3().is_spog()
    # plus-one generated (pd = 1, ell+1 generators) but not strictly so
    A = library.pog_not_spog()
    assert A.projective_dimension() == 1
    assert len(A.degrees()) == A.n + 1
    assert not A.is_spog()


def test_ziegler_pair_same_lattice_different_degrees():
    A, B = library.ziegler_pair()
    for arrangement, u in ((A, QQ(5)/3), (B, QQ(3))):
        family = matrix(QQ, library.ziegler_family_rows(u))
        assert all(a.cross_product(b).is_zero() for a, b in zip(arrangement.mat, family, strict=True))
    assert A.intersection_lattice().is_isomorphic(B.intersection_lattice())
    assert A.characteristic_polynomial() == B.characteristic_polynomial()
    assert A.degrees() == [1, 6, 6, 6, 6, 6, 6]
    assert B.degrees() == [1, 5, 6, 6, 6]


def test_ziegler_pair_triple_points_on_a_conic():
    """Only in ``B`` do the six triple points lie on a conic."""
    import itertools

    def triple_points_on_conic(X):
        carriers = {X.flat_closure(pair)[1] for pair in itertools.combinations(range(X.num_planes), 2)}
        triples = [J for J in carriers if len(J) == 3]
        assert len(triples) == 6
        points = [matrix(QQ, [X.mat[k] for k in J[:2]]).right_kernel().basis()[0] for J in triples]
        conics = matrix(QQ, [[x * x, y * y, z * z, x * y, x * z, y * z] for x, y, z in points])
        return conics.det() == 0

    A, B = library.ziegler_pair()
    assert not triple_points_on_conic(A)
    assert triple_points_on_conic(B)


def test_exceptional_coxeter_rejects_unknown_type():
    with pytest.raises(ValueError, match="supported types are"):
        library.exceptional_coxeter("Z9")


# --- worked examples of the scaled-minor-ideal paper -------------------------

@pytest.mark.parametrize("factory,num_candidates,proper,height,generates", [
    # (A, G) pairs; ``height`` is ``ht I_A(G)``, ``None`` when the ideal is improper.
    (library.four_generic_planes,      4, True,  3, True),
    (library.boolean_redundant_list,   4, False, None, True),
    (library.boolean_non_reflexive_list, 5, True, 3, False),
    (library.free_with_artificial_power, 5, True, 3, False),
])
def test_paper_candidate_lists(factory, num_candidates, proper, height, generates):
    A, G = factory()
    criterion = A.saito(G)
    assert len(G) == num_candidates
    assert all(A.is_logarithmic(g.v) for g in G)

    I = criterion.scaled_minor_ideal()
    assert (not I.is_one()) is proper
    if proper:
        assert criterion.scaled_minor_ideal_height() == height
    assert criterion.generates() is generates


def test_four_generic_planes_certifies_minimal_spog():
    A, G = library.four_generic_planes()
    res = A.saito(G).check_generalized_saito(verify=True)
    assert res['generates'] and res['is_proper']
    assert res['actually_generates']
    assert res['predicts_minimal_spog']
    # g_1 vanishes although its expected degree e - d_1 = 2 is positive
    assert res['coefficients'][0] == 0
    assert sorted(str(g) for g in res['coefficients'][1:]) == ['-x1', 'x0', 'x2']


def test_boolean_non_reflexive_list_has_koszul_syzygies():
    A, G = library.boolean_non_reflexive_list()
    criterion = A.saito(G)
    # rank of Syz(G) is p - ell = 2, but it needs the three Koszul generators
    assert criterion.syzygy_matrix().nrows() == 3
    defect = criterion.generation_defect()
    assert not defect['generates']
    assert (defect['dimension'], defect['vdim']) == (0, 1)   # D(A)/E = S/m


def test_free_with_artificial_power_is_free_but_list_does_not_generate():
    A, G = library.free_with_artificial_power()
    criterion = A.saito(G)
    assert bool(A.is_free)
    assert A.degrees() == [1, 1, 2]
    # d = (ell - 2) * k = 1 with k = |A| - ell = 1
    assert criterion.scaled_minor_ideal() == A.S.ideal(A.v)
    assert not criterion.generation_defect()['generates']


def test_global_height_pd_failure():
    A = library.global_height_pd_failure()
    assert A.n == 7 and A.num_planes == 9
    report = A.saito().local_height_pd_report()
    assert report['global_pd'] == 2
    assert report['height'] == 3
    assert not report['global_bound_holds']      # ht = 3 < 4 = pd + 2
    assert report['local_bound_holds']           # but the local bound is a theorem
    assert [c['height'] for c in report['components']] == [3, 4]
    assert [c['local_pd'] for c in report['components']] == [1, 2]
