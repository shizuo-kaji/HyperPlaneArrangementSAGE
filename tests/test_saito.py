"""Scaled minors, generation criteria and syzygies of candidate derivations."""
from itertools import combinations

import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, QQ, Permutation, matrix, vector

from hyperplane_arrangements import HyperplaneArrangement, SaitoCriterion, library
from hyperplane_arrangements.utils import coordinate_vectors


# Scaled minors and syzygies


def test_spog_cofactors_and_subset_diagnostics():
    A = library.spog_rank3()
    system = A.saito()
    coeffs = system.cofactors()
    assert isinstance(coeffs, list)
    assert len(coeffs) == A.n + 1
    assert system.scaled_minor_ideal() == A.S.ideal([c for c in coeffs if c != 0])

    report = system.subset_diagnostics(verify=True)
    assert report['dimension'] == 3
    assert report['num_generators'] == 4
    assert report['num_subsets'] == report['num_generating'] == report['num_actually_generates'] == 1


def test_subset_diagnostics_counts_unit_ideal_and_preserves_candidate_order():
    A, G = library.boolean_redundant_list()
    system = A.saito([*G, G[-1]])
    report = system.subset_diagnostics()
    assert report['num_generating'] == 5 and report['num_actually_generates'] is None
    for indices, sub in report['subset_results']:
        assert sub['coefficients'] == A.saito(system.matrix.matrix_from_rows(indices)).cofactors()


def test_scaled_minors_and_signed_cofactors():
    A = library.boolean_plus_diagonal()
    system = A.saito(iter(A.minimal_generators()))
    cofactors = system.cofactors()
    assert vector(A.S, cofactors) * system.matrix == 0
    for rows, g in system.scaled_minors().items():
        i, = set(range(A.n + 1)).difference(rows)
        assert g * A.Q == system.matrix.matrix_from_rows(rows).det()
        assert cofactors[i] == (-1)**i * g
        assert system.scaled_minors([reversed(rows)]) == {rows: g}


@pytest.mark.parametrize('extra', [
    pytest.param([[1, 1, 1], [1, 2, 3]], id='five-planes'),
    pytest.param([[1, 1, 1], [2, 3, 1], [3, 4, 1]], id='six-planes'),
])
def test_scaled_minor_ideal_and_shuffle_signs_for_long_lists(extra):
    A = HyperplaneArrangement(matrix(QQ, coordinate_vectors(3) + extra))
    G = list(A.minimal_generators())
    assert len(G) == 3 + len(extra)
    M = matrix([g.v for g in G])
    system = A.saito(G)
    minors = system.scaled_minors()
    assert isinstance(minors, dict)
    assert minors.keys() == set(combinations(range(len(G)), A.n))
    assert system.scaled_minor_ideal() == A.S.ideal([m // A.Q for m in M.minors(A.n)])
    assert system.scaled_minor_ideal_height() == 3

    # Shuffle retained rows to the front, preserving the order of both groups.
    signed = system.scaled_minors(signed=True)
    for rows, g in minors.items():
        other = tuple(i for i in range(len(G)) if i not in rows)
        sign = Permutation([i + 1 for i in rows + other]).signature()
        assert g * A.Q == M.matrix_from_rows(rows).det()
        assert signed[rows] == sign * g
    if len(G) == A.n + 2:
        assert system.scaled_minor_matrix() * M == 0
    else:
        with pytest.raises(ValueError, match=r'p = ell \+ 2'):
            system.scaled_minor_matrix()
    with pytest.raises(ValueError, match=r'ell \+ 1 generators'):
        system.check_generalized_saito()


def test_spog_syzygy_and_normalized_hilbert_burch():
    A = library.spog_rank3()
    assert A.projective_dimension() == 1
    G = list(A.minimal_generators())
    system = A.saito(G)
    N = system.syzygy_matrix()
    M = matrix([g.v for g in G])
    assert N.nrows() == len(G) - A.n
    assert (N * M).is_zero()

    report = system.check_normalized_hilbert_burch()
    assert report['syzygy_is_free']
    assert report['minors_match']       # det M_K = c Q eps(K) n_{[p]\K}
    assert report['ideals_match']       # I_A(G) = I_s(N)
    assert report['degree_ok']
    assert report['e'] == sum(A.degrees()) - A.num_planes
    assert system.fitting_ideal(A.n) == system.scaled_minor_ideal()


def test_scaled_minor_and_fitting_ideal_share_a_radical():
    A = library.boolean_plus_diagonal(4)
    assert A.projective_dimension() == 2
    system = A.saito()
    I = system.scaled_minor_ideal()
    F = system.fitting_ideal(A.n)
    assert F <= I and F != I
    assert I.radical() == F.radical()


def test_height_bounds_are_vacuous_when_the_nonfree_locus_is_empty():
    system = library.boolean(3).saito()
    assert system.nonfree_locus() == []
    bound = system.height_bound_diagnostic()
    assert bound['projective_dimension'] == 0
    assert bound['bound'] == 2
    assert bound['ok']
    report = system.local_height_pd_report()
    assert not report['is_proper']
    assert report['components'] == []
    assert report['global_bound_holds'] and report['local_bound_holds']


def test_bounds_on_the_failure_locus_distinguish_a_nonfree_point_from_a_defect():
    A, G = library.four_generic_planes()
    origin = A.S.ideal(A.v)
    expected = dict(lower=[], upper=[(origin, 3)], exact=True)
    assert A.saito(G).failure_locus_bounds() == expected
    extended = A.saito([*G, G[0]])
    assert extended.failure_locus_bounds(check_candidate_pd=True) == expected

    B, bad = library.boolean_non_reflexive_list()
    system = B.saito(bad)
    bounds = system.failure_locus_bounds(check_candidate_pd=True)
    assert bounds == dict(lower=[], upper=[(B.S.ideal(B.v), 3)], exact=False)
    assert system.generation_defect()['vdim'] == 1


# One extra generator


def test_minimal_resolution_without_an_ambient_pd_or_generator_calculation(monkeypatch):
    A, G = library.four_generic_planes()

    def redundant(*args, **kwargs):
        pytest.fail('the theorem does not require target generators or projective dimension')

    # Fixed-weight targets can call the cached implementations directly.
    for method in ('minimal_generators', 'projective_dimension',
                   '_cached_minimal_generators', '_derivation_resolution'):
        monkeypatch.setattr(HyperplaneArrangement, method, redundant)

    # Put a vanishing cofactor last. Coprimality must use another position.
    system = A.saito(G[1:] + G[:1])
    report = system.check_generalized_saito()
    assert report['generates'] and report['minimal'] and report['predicts_minimal_spog']
    assert report['basis_indices'] is None and report['relation_degree'] == 3
    assert report['coefficients'][report['linear_index']].degree() == 1
    assert report['coefficients'][-1] == 0 and report['common_divisor_mod'] == 1
    assert report['primitive_relation'] == tuple(report['coefficients'])
    assert vector(A.S, report['primitive_relation']) * system.matrix == 0
    assert system.same_reflexive_hull() and system.determinantal_divisor() == A.Q


def test_unit_ideal_basis_and_inhomogeneous_list_without_any_basis_sublist():
    A = library.boolean(2)
    x, y = A.v
    report = A.saito([(x, 0), (0, y), (0, 0)]).check_generalized_saito(verify=True)
    assert report['generates'] and report['actually_generates'] and not report['minimal']
    assert report['basis_indices'] == (0, 1) and report['linear_index'] is None

    system = A.saito([(x, 0), (0, x*y), (0, (x+1)*y)])
    report = system.check_generalized_saito(verify=True)
    assert report['generates'] and report['actually_generates'] and not report['is_proper']
    assert report['basis_indices'] is None and report['relation_degree'] is None
    assert report['minimal'] is None and not report['predicts_minimal_spog']
    assert vector(A.S, report['primitive_relation']) * system.matrix == 0


def test_primitive_relation_and_determinantal_divisor_with_a_nonunit_common_factor():
    A = library.boolean(2)
    x, y = A.v
    system = A.saito([(3*x**2, 0), (0, y), (0, 2*y)])
    report = system.check_generalized_saito(verify=True)
    assert report['height'] == 1 and not report['generates'] and not report['actually_generates']
    assert not system.same_reflexive_hull() and system.determinantal_divisor() == x*A.Q
    assert [x*h for h in system.primitive_relation()] == report['coefficients']
    assert vector(A.S, system.primitive_relation()) * system.matrix == 0


@pytest.mark.parametrize('field', [QQ, GF(2)], ids=['QQ', 'GF2'])
def test_height_two_and_coprimality_with_a_nonscalar_residue(field):
    A = library.boolean(3, base_field=field)
    x, y, z = A.v
    system = A.saito([(x, 0, 0), (0, y, 0), (0, 0, (x+y)*z), (0, 0, y**2*z)])
    report = system.check_generalized_saito(verify=True)
    assert report['height'] == 2 and not report['generates'] and not report['actually_generates']
    assert system.same_reflexive_hull() and system.determinantal_divisor() == A.Q
    assert report['common_divisor_mod'] == y**2
    assert report['coefficients'][report['linear_index']] in (x+y, -x-y)


def test_short_rank_deficient_and_nontangent_candidates():
    A = library.boolean(2)
    x, y = A.v
    deficient = A.saito([(x, 0), (2*x, 0), (0, 0)])
    for system in (A.saito([]), A.saito([(x, 0)]), deficient):
        assert system.determinantal_divisor() == 0 and not system.same_reflexive_hull()
    report = deficient.check_generalized_saito(verify=True)
    assert report['height'] == 0 and not report['generates'] and report['primitive_relation'] is None
    with pytest.raises(ValueError, match='full rank'):
        deficient.primitive_relation()
    # All maximal minors are divisible by Q, yet the first row is not logarithmic.
    with pytest.raises(ValueError, match='logarithmic'):
        A.saito([(1, 0), (0, x*y), (0, 0)]).check_generalized_saito()
    with pytest.raises(ValueError, match='positive'):
        HyperplaneArrangement(matrix(QQ, 0, 0)).saito([()]).check_generalized_saito()


# Partial relations and longer generating lists


def _check_completion(system, rows):
    """Check that completing the supplied rows gives a full syzygy basis."""
    report = system.partial_relation_certificate(rows, complete=True)
    assert report['certified']
    N = matrix(system.ring, [*rows, report['completion']])
    assert N * system.matrix == 0
    assert system.ring.ideal(N.minors(N.nrows())) == system.scaled_minor_ideal()
    return report


@pytest.mark.parametrize('field', [QQ, GF(5)], ids=['QQ', 'GF5'])
def test_five_planes_from_one_degree_four_relation(field):
    A = HyperplaneArrangement(matrix(field, [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 2, 3)]))
    x, y, z = A.v
    h = x + 2*y + 3*z
    G = [(x, y, z), (h*x*y, -h*x*y, 0), (0, h*y*z, -h*y*z), (h*x*z, 0, -h*x*z),
         (x*y*z, -2*x*y*z, x*y*z)]
    c = A.saito(G)
    row = (0, -z, -x, y, 0)
    certificate = _check_completion(c, [row])
    assert certificate['minor_height'] == certificate['relation_height'] == 3
    assert certificate['relation_degrees'] == (4,)
    assert certificate['missing_relation_degree'] == 4
    assert all(f.is_homogeneous() and f.degree() + d == 4
               for f, d in zip(certificate['completion'], c.generator_degrees()) if f)
    assert c.generates()

    # A poorly chosen relation fails to certify this very same generating list.
    weak = c.partial_relation_certificate([[x*a for a in row]], complete=True)
    assert weak['relation_height'] == 1 and weak['minor_height'] == 3
    assert not weak['certified'] and weak['missing_relation_degree'] is None
    assert 'completion' not in weak
    with pytest.raises(ValueError, match='not relations'):
        c.partial_relation_certificate([[1, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match='relation rows'):
        c.partial_relation_certificate([])


def test_unit_relations_arbitrary_shifts_and_ungraded_completion():
    A = library.boolean(2)
    x, y = A.v
    c = A.saito([(x, 0), (0, y), (x, 0), (0, y), (0, y)])
    assert c.scaled_minor_ideal().is_one()
    B = [[1, 0, -1, 0, 0], [0, 1, 0, -1, 0]]
    report = _check_completion(c, B)
    assert report['minor_height'] == report['relation_height'] == float('inf')
    assert report['relation_degrees'] == (1, 1)
    assert report['missing_relation_degree'] == 1

    B[0] = [a + x*b for a, b in zip(B[0], B[1])]
    report = _check_completion(c, B)
    assert report['relation_degrees'] is None
    assert report['missing_relation_degree'] is None


def test_empty_partial_matrix_and_rank_deficient_list():
    A, G = library.four_generic_planes()
    c = A.saito(G)
    report = _check_completion(c, [])
    assert report['missing_relation_degree'] == 3
    assert report['completion'] == vector(A.S, c.cofactors())
    x, y, z = A.v
    reduced = A.saito([(x, y, z)]*4)
    report = reduced.partial_relation_certificate([])
    assert not report['certified'] and report['minor_height'] == 0
    assert reduced.scaled_minor_components() == [(A.S.ideal(0), 0)]
    with pytest.raises(ValueError, match='full rank'):
        reduced.check_normalized_hilbert_burch()


@pytest.mark.parametrize('from_matrix', [False, True], ids=['arrangement', 'embedded_module'])
def test_same_minor_ideal_and_generator_degrees_different_spans(from_matrix):
    A = library.boolean_plus_diagonal(4)
    X = A.v
    eta = {}
    for i in range(4):
        for j in range(i+1, 4):
            row = [0]*4
            row[i], row[j] = X[i]*X[j], -X[i]*X[j]
            eta[i, j] = vector(A.S, row)
    G = [X, eta[0, 1] - eta[2, 3], eta[0, 2], eta[0, 3], eta[1, 2], eta[1, 3]]
    full = matrix(A.S, G + [eta[2, 3]])
    proper = matrix(A.S, G + [eta[0, 2] + eta[0, 3]])
    if from_matrix:
        plus = SaitoCriterion.from_module(full)
        minus = SaitoCriterion.from_module(full, proper)
    else:
        plus, minus = A.saito(full), A.saito(proper)
    assert minus.generator_degrees() == plus.generator_degrees()
    assert minus.scaled_minor_ideal() == plus.scaled_minor_ideal() == A.S.ideal(X)**2
    for c, generates in [(minus, False), (plus, True)]:
        default_report = c.unified_saito_diagnostic()
        assert 'actually_generates' not in default_report
        report = c.unified_saito_diagnostic(verify=True)
        assert report['height'] == 4 and report['generates_by_minors'] is None
        assert report['actually_generates'] is generates
    assert minus.generation_defect()['vdim'] == 1
    with pytest.raises(ValueError, match='generating list'):
        minus.nonfree_locus()
    assert plus.nonfree_locus() == minus.scaled_minor_components()
    assert plus.height_bound_diagnostic()['projective_dimension'] == 2
    assert not plus.check_normalized_hilbert_burch()['syzygy_is_free']
    partial = plus.syzygy_matrix().rows()[:2]
    assert not plus.partial_relation_certificate(partial)['certified']
