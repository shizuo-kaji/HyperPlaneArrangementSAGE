"""Saito's criterion for reduced hypersurfaces and prescribed linear orders."""
import pytest
from sage.all import GF, QQ, PolynomialRing, QuadraticField, identity_matrix, vector

from hyperplane_arrangements import HyperplaneArrangement
from hyperplane_arrangements.saito import SaitoCriterion


def test_fermat_surface_has_nonlinear_cofactors_and_a_degree_five_relation():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, z = S.gens()
    f = x*y*z*(x**2+y**2+z**2)
    G = [(x,y,z), (x*y**2,-x**2*y,0), (0,y*z**2,-y**2*z), (x*z**2,0,-x**2*z)]
    system = SaitoCriterion.from_hypersurface(f, G)
    report = system.check_generalized_saito(verify=True)
    assert system.scaled_minor_ideal() == S.ideal(x**2, y**2, z**2)
    assert report['generates'] and report['actually_generates'] and report['minimal']
    assert report['relation_degree'] == 5 and report['linear_index'] is None
    assert not report['predicts_minimal_spog'] and report['common_divisor_mod'] is None
    assert vector(S, report['primitive_relation']) * system.matrix == 0
    assert system.generation_defect() == dict(generates=True, dimension=-1, vdim=0)
    local = system.local_height_pd_report()
    assert local['global_pd'] == 1
    point, = local['components']
    assert (point['prime'], point['height'], point['local_pd']) == (S.ideal(x,y,z), 3, 1)


def test_positive_characteristic_tests_the_differential_on_each_factor():
    K = PolynomialRing(GF(2), 'u').fraction_field()
    u = K.gen()
    S = PolynomialRing(K, 'x,y')
    x, y = S.gens()
    for f in (x**2 + u, y*(x**2 + u), x**2*y):
        with pytest.raises(ValueError, match='nonzero differential'):
            SaitoCriterion.from_hypersurface(f)
    f = x**2 + y + u
    system = SaitoCriterion.from_hypersurface(f, [(1,0), (0,f)])
    assert system.scaled_minor_ideal().is_one() and system.generates()
    assert not SaitoCriterion.from_hypersurface(f, [(1,0), (0,1)]).generates()


@pytest.mark.parametrize('K', [GF(4, 'a'), QuadraticField(2, 'a')])
def test_weighted_target_keeps_extension_coefficients_and_ignores_zero_orders(K):
    a = K.gen()
    A = HyperplaneArrangement([[1,a,0], [0,1,0], [0,0,1]], base_field=K, multiplicity=[2,0,1])
    x, y, z = A.v
    form = x + a*y
    G = [(form**2,0,0), (-a,1,0), (0,0,z)]
    system = A.saito(G, weighted=True)
    assert system.divisor == form**2*z
    assert system.scaled_minors() == {(0,1,2): 1}
    assert system.generates() and A.saito(weighted=True).generates()
    assert system.height_bound_diagnostic()['projective_dimension'] == 0
    assert not A.saito(G).generates()  # The unit y-component is permitted only at weight zero.
    defect = A.saito([(form**3,0,0), *G[1:]], weighted=True).generation_defect()
    assert not defect['generates'] and defect['dimension'] == 2
    bad = A.saito([(form,0,0), *G[1:]], weighted=True)
    assert not bad.generates()


def test_all_zero_weights_give_every_polynomial_derivation():
    A = HyperplaneArrangement(identity_matrix(GF(2), 3), multiplicity=[0,0,0])
    system = A.saito(weighted=True)
    assert system.divisor == 1 and system.matrix == identity_matrix(A.S, 3)
    assert system.generates() and system.scaled_minor_ideal().is_one()


def test_nonhomogeneous_smooth_surface_and_translated_nonfree_point():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, z = S.gens()
    # Smoothness makes Der(-log f) projective. A global resolution supplied
    # by Singular can still have multiple nonzero differentials in this case.
    smooth = SaitoCriterion.from_hypersurface(x**2 + y**2 + z**2 - 1)
    assert smooth.scaled_minor_ideal().is_one()
    assert smooth.local_height_pd_report()['global_pd'] == 0

    u, v, w = x-1, y-1, z-1
    f = u*v*w*(u+v+w)
    singular = SaitoCriterion.from_hypersurface(f)
    report = singular.local_height_pd_report()
    assert report['global_pd'] == 1
    component, = report['components']
    assert component['prime'] == S.ideal(u,v,w) and component['local_pd'] == 1
