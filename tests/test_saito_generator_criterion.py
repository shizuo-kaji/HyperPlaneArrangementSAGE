"""One-extra-generator theorem for logarithmic derivations."""
import pytest
from sage.all import GF, QQ, identity_matrix, matrix, vector

from hyperplane_arrangements import HyperplaneArrangement, library


def test_minimal_resolution_without_an_ambient_pd_or_generator_calculation(monkeypatch):
    A, G = library.four_generic_planes()
    # Put a vanishing cofactor last: coprimality must use another position.
    system = A.saito(G[1:] + G[:1])
    def redundant(*args):
        pytest.fail('the theorem does not require target generators or projective dimension')
    monkeypatch.setattr(HyperplaneArrangement, 'minimal_generators', redundant)
    monkeypatch.setattr(HyperplaneArrangement, 'projective_dimension', redundant)
    report = system.check_generalized_saito()
    assert report['generates'] and report['minimal'] and report['predicts_minimal_spog']
    assert report['basis_indices'] is None and report['relation_degree'] == 3
    assert report['coefficients'][report['linear_index']].degree() == 1
    assert report['coefficients'][-1] == 0 and report['common_divisor_mod'] == 1
    assert report['primitive_relation'] == tuple(report['coefficients'])
    assert vector(A.S, report['primitive_relation']) * system.matrix == 0
    assert system.same_reflexive_hull() and system.determinantal_divisor() == A.Q


def test_unit_ideal_basis_and_inhomogeneous_list_without_any_basis_sublist():
    A = HyperplaneArrangement(identity_matrix(QQ, 2))
    x, y = A.v
    report = A.saito([(x,0), (0,y), (0,0)]).check_generalized_saito(verify=True)
    assert report['generates'] and report['actually_generates'] and not report['minimal']
    assert report['basis_indices'] == (0, 1) and report['linear_index'] is None

    system = A.saito([(x,0), (0,x*y), (0,(x+1)*y)])
    report = system.check_generalized_saito(verify=True)
    assert report['generates'] and report['actually_generates'] and not report['is_proper']
    assert report['basis_indices'] is None and report['relation_degree'] is None
    assert report['minimal'] is None and not report['predicts_minimal_spog']
    assert vector(A.S, report['primitive_relation']) * system.matrix == 0


def test_primitive_relation_and_determinantal_divisor_with_a_nonunit_common_factor():
    A = HyperplaneArrangement(identity_matrix(QQ, 2))
    x, y = A.v
    system = A.saito([(3*x**2,0), (0,y), (0,2*y)])
    report = system.check_generalized_saito(verify=True)
    assert report['height'] == 1 and not report['generates'] and not report['actually_generates']
    assert not system.same_reflexive_hull() and system.determinantal_divisor() == x*A.Q
    assert [x*h for h in system.primitive_relation()] == report['coefficients']
    assert vector(A.S, system.primitive_relation()) * system.matrix == 0


@pytest.mark.parametrize('field', [QQ, GF(2)])
def test_height_two_and_coprimality_with_a_nonscalar_residue(field):
    A = HyperplaneArrangement(identity_matrix(field, 3))
    x, y, z = A.v
    system = A.saito([(x,0,0), (0,y,0), (0,0,(x+y)*z), (0,0,y**2*z)])
    report = system.check_generalized_saito(verify=True)
    assert report['height'] == 2 and not report['generates'] and not report['actually_generates']
    assert system.same_reflexive_hull() and system.determinantal_divisor() == A.Q
    assert report['common_divisor_mod'] == y**2
    assert report['coefficients'][report['linear_index']] in (x+y, -x-y)


def test_short_rank_deficient_and_nontangent_candidates():
    A = HyperplaneArrangement(identity_matrix(QQ, 2))
    x, y = A.v
    for rows in ([], [(x,0)], [(x,0), (2*x,0), (0,0)]):
        system = A.saito(rows)
        assert system.determinantal_divisor() == 0 and not system.same_reflexive_hull()
    report = system.check_generalized_saito(verify=True)
    assert report['height'] == 0 and not report['generates'] and report['primitive_relation'] is None
    with pytest.raises(ValueError, match='full rank'):
        system.primitive_relation()
    # All maximal minors are divisible by Q, yet the first row is not logarithmic.
    with pytest.raises(ValueError, match='logarithmic'):
        A.saito([(1,0), (0,x*y), (0,0)]).check_generalized_saito()
    with pytest.raises(ValueError, match='positive'):
        HyperplaneArrangement(matrix(QQ,0,0)).saito([()]).check_generalized_saito()
