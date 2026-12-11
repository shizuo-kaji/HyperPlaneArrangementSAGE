"""Scaled minors, generation and Saito diagnostics on exact candidate lists."""
import pytest
from sage.all import GF, QQ, identity_matrix, matrix, vector

from hyperplane_arrangements import HyperplaneArrangement
from hyperplane_arrangements.utils import coordinate_vectors


def test_scaled_minor_subset_diagnostics_spog():
    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 2]])
    report = A.saito().subset_diagnostics(verify=True)

    assert report["dimension"] == 3
    assert report["num_generators"] == 4
    assert report["num_subsets"] == 1
    assert report["num_generating"] == 1
    assert report["num_actually_generates"] == 1


def test_subset_diagnostics_counts_unit_ideal_and_preserves_candidate_order():
    from hyperplane_arrangements import library

    A, G = library.boolean_redundant_list()
    system = A.saito([*G, G[-1]])
    report = system.subset_diagnostics()
    assert report['num_generating'] == 5 and report['num_actually_generates'] is None
    for indices, sub in report['subset_results']:
        assert sub['coefficients'] == A.saito(system.matrix.matrix_from_rows(indices)).cofactors()


def test_height_bound_diagnostic_free_vacuous():
    A = HyperplaneArrangement([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    report = A.saito().height_bound_diagnostic()

    assert report["projective_dimension"] == 0
    assert report["bound"] == 2
    assert report["ok"]


def test_generation_checks_use_the_original_field_and_require_tangency():
    from sage.all import QuadraticField

    for field, expected in ((QQ, True), (GF(2), False)):
        A = HyperplaneArrangement(identity_matrix(field, 3))
        x, y, z = A.v
        G = [(x, y, 0), (x, 0, z), (0, y, z)]
        assert A.saito(G).generates() is expected
        assert A.saito(G).generation_defect()['generates'] is expected
        units = identity_matrix(A.S, 3).rows()
        assert not A.saito(units).generates()
        with pytest.raises(ValueError, match='logarithmic'):
            A.saito(units).generation_defect()
    K = QuadraticField(2, 'a')
    A = HyperplaneArrangement(identity_matrix(K, 2))
    G = [K.gen() * g for g in A.minimal_generators()]
    assert A.saito(G).generation_defect() == dict(generates=True, dimension=-1, vdim=0)
    B = HyperplaneArrangement(identity_matrix(GF(2), 2))
    assert B.degrees() == [1, 1]
    assert B.saito(B.minimal_generators()).generates()


def test_scaled_minor_ideal_for_more_than_ell_plus_one_generators():
    n = 3
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(n)+[[1,1,1],[2,3,1],[3,4,1]]))
    G = list(A.minimal_generators())

    coeffs = A.saito(G).scaled_minors()
    assert isinstance(coeffs, dict)
    assert len(coeffs) == 20  # C(6, 3)

    assert A.saito(G).scaled_minor_ideal() == A.S.ideal([M // A.Q for M in matrix([g.v for g in G]).minors(A.n)])
    assert A.saito(G).scaled_minor_ideal_height() >= 0

    with pytest.raises(ValueError, match="ell \\+ 1 generators"):
        A.saito(G).check_generalized_saito()


def test_cofactors_of_ell_plus_one_generators():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,1,2]]))
    coeffs = A.saito().cofactors()

    assert isinstance(coeffs, list)
    assert len(coeffs) == A.n + 1
    assert A.saito().scaled_minor_ideal() == A.S.ideal([c for c in coeffs if c != 0])


def test_scaled_minors_and_signed_cofactors():
    A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
    system = A.saito(iter(A.minimal_generators()))
    cofactors = system.cofactors()
    assert vector(A.S, cofactors) * system.matrix == 0
    for rows, g in system.scaled_minors().items():
        i, = set(range(A.n + 1)).difference(rows)
        assert g * A.Q == system.matrix.matrix_from_rows(rows).det()
        assert cofactors[i] == (-1)**i * g
        assert system.scaled_minors([reversed(rows)]) == {rows: g}


def test_scaled_minor_matrix_annihilates_the_derivation_matrix():
    """The cofactor identity ``tilde g * M == 0`` is sign-convention critical."""
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,2,3]]))
    generators = list(A.minimal_generators())
    assert len(generators) == A.n + 2
    M = matrix([g.v for g in generators])
    assert A.saito(generators).scaled_minor_matrix() * M == 0


def test_syzygy_matrix_annihilates_the_generator_matrix():
    from hyperplane_arrangements import library
    A = library.spog_rank3()
    G = list(A.minimal_generators())
    N = A.saito(G).syzygy_matrix()
    M = matrix([g.v for g in G])
    assert N.nrows() == len(G) - A.n
    assert (N * M).is_zero()


def test_normalized_hilbert_burch_holds_in_projective_dimension_one():
    from hyperplane_arrangements import library
    A = library.spog_rank3()
    assert A.projective_dimension() == 1
    report = A.saito().check_normalized_hilbert_burch()
    assert report['syzygy_is_free']
    assert report['minors_match']       # det M_K = c Q eps(K) n_{[p]\K}
    assert report['ideals_match']       # I_A(G) = I_s(N)
    assert report['degree_ok']
    assert report['e'] == sum(A.degrees()) - A.num_planes
    # in pd <= 1 the scaled minor ideal is the Fitting ideal Fitt_ell(D(A))
    assert A.saito().fitting_ideal(A.n) == A.saito().scaled_minor_ideal()


def test_scaled_minor_and_fitting_ideal_share_a_radical():
    from hyperplane_arrangements import library
    A = library.boolean_plus_diagonal(4)          # generic, pd = 2
    assert A.projective_dimension() == 2
    I = A.saito().scaled_minor_ideal()
    F = A.saito().fitting_ideal(A.n)
    assert F <= I and F != I
    assert I.radical() == F.radical()


def test_nonfree_locus_is_empty_for_a_free_arrangement():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    assert A.saito().nonfree_locus() == []
    report = A.saito().local_height_pd_report()
    assert not report['is_proper']
    assert report['components'] == []
    assert report['global_bound_holds'] and report['local_bound_holds']


def test_bounds_on_the_failure_locus_distinguish_a_nonfree_point_from_a_defect():
    from hyperplane_arrangements import library

    A, G = library.four_generic_planes()
    origin = A.S.ideal(A.v)
    expected = dict(lower=[], upper=[(origin, 3)], exact=True)
    assert A.saito(G).failure_locus_bounds() == expected
    extended = A.saito([*G, G[0]])
    assert extended.failure_locus_bounds(check_candidate_pd=True) == expected

    B, bad = library.boolean_non_reflexive_list()
    bounds = B.saito(bad).failure_locus_bounds(check_candidate_pd=True)
    assert bounds == dict(lower=[], upper=[(B.S.ideal(B.v), 3)], exact=False)
    assert B.saito(bad).generation_defect()['vdim'] == 1


def test_weighted_criterion_uses_a_fixed_target():
    A = HyperplaneArrangement(identity_matrix(GF(2), 2), multiplicity=[2, 0])
    x, _ = A.v
    system = A.saito([(x**2, 0), (0, 1)], weighted=True)
    A.multiplicity[:] = [1, 1]
    assert system.divisor == x**2 and system.generates()
    assert system.generation_defect()['vdim'] == 0


def test_positive_rank_generation_defect_has_full_support():
    from sage.all import PolynomialRing
    from hyperplane_arrangements import SaitoCriterion

    S = PolynomialRing(QQ, 'x,y,z')
    x, y, _ = S.gens()
    target = matrix(S, [(x, 0), (0, y)])
    # The quotient has a free summand represented by the second coordinate.
    for rows in ([(x, 0), (x*y, 0), (0, 0)], [(x*y, 0)], []):
        system = SaitoCriterion.from_module(target, rows)
        assert system.generation_defect() == dict(generates=False, dimension=3, vdim=-1)
