"""The generator theorems for a specified reflexive submodule of S^r."""
import pytest
from sage.all import GF, QQ, PolynomialRing, matrix

from hyperplane_arrangements import SaitoCriterion


@pytest.mark.parametrize('field', [QQ, GF(5)])
def test_module_rank_separate_from_number_of_variables(field):
    S = PolynomialRing(field, 'x,y,z,w')
    x, y, z, w = S.gens()
    H = matrix(S, [(2*x,0),(0,x),(y,z)])
    c = SaitoCriterion.from_module(H)
    assert c.matrix.dimensions() == (3,2) and c.divisor == x
    assert c.scaled_minor_ideal() == S.ideal(x,y,z)
    result = c.check_generalized_saito(verify=True)
    assert result['height'] == 3 and result['generates'] and result['actually_generates']
    assert result['minimal'] and result['relation_degree'] == 2
    assert not result['predicts_minimal_spog']
    assert c.subset_diagnostics()['num_generating'] == 1
    assert c.failure_locus_bounds()['exact'] and not c.failure_locus_bounds()['lower']
    local = c.local_height_pd_report()
    assert local['global_pd'] == 1
    assert [(row['height'], row['local_pd']) for row in local['components']] == [(3,1)]
    # The target and candidates were copied from the caller's mutable matrix.
    H[0,0] = 0
    assert c.matrix[0,0] == 2*x and c.generates()


def test_explicit_module_candidates_are_tested_against_original_target():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, z = S.gens()
    H = matrix(S, [(x,0),(0,x),(y,z)])
    c = SaitoCriterion.from_module(H, [H[0], H[1], y*H[2]])
    report = c.check_generalized_saito(verify=True)
    assert report['height'] == 2
    assert not report['generates'] and not report['actually_generates']
    assert c.same_reflexive_hull() and c.generation_defect()['dimension'] == 1
    outside = SaitoCriterion.from_module(H, [(1,0),(0,x),(y,z)])
    assert not outside.generates()
    with pytest.raises(ValueError, match='outside'):
        outside.check_generalized_saito()


def test_reflexivity_is_checked_at_every_nonexact_rank_locus():
    S = PolynomialRing(QQ, 'x,y,z,w')
    x, y, z, w = S.gens()
    for generators, diff in [((x,y),2), ((x,y,z),3), ((x,y,z,w),4),
                             ((x+1,y+1,z+1),3)]:
        # The homogeneous maximal ideals in their own variables and an
        # affine translate have depth one at their minimal prime.
        H = matrix(S, [(a,) for a in generators])
        with pytest.raises(ValueError, match=f'not reflexive.*differential {diff}'):
            SaitoCriterion.from_module(H)
    with pytest.raises(ValueError, match='full column rank'):
        SaitoCriterion.from_module(matrix(S, [(x,0),(y,0)]))
    with pytest.raises(ValueError, match='polynomial ring'):
        SaitoCriterion.from_module(matrix(QQ, [[1]]))


def test_ungraded_unit_ideal_over_univariate_input_ring():
    S = PolynomialRing(QQ, 'u')
    u = S.gen()
    q = u+2
    H = matrix(S, [[2*q]])
    c = SaitoCriterion.from_module(H, [(q*u,), (q*(1-u),)])
    report = c.check_generalized_saito(verify=True)
    assert c.divisor == c.ring.gen()+2
    assert report['generates'] and report['actually_generates']
    assert report['basis_indices'] is None and report['minimal'] is None
    assert report['relation_degree'] is None


def test_module_computations_are_over_the_polynomial_ring_even_with_a_local_input_order():
    S = PolynomialRing(QQ, 'x,y', order='negdegrevlex')
    x, y = S.gens()
    H = matrix.identity(S, 3)
    c = SaitoCriterion.from_module(H, [(1+x,0,0), (1+x,0,0), (0,1,0), (0,0,1)])
    report = c.check_generalized_saito(verify=True)
    assert c.ring.term_order().is_global()
    assert report['height'] == 1 and not report['generates'] and not report['actually_generates']
