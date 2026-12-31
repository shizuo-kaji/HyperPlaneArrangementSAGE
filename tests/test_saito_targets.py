"""Saito generation and defect over different coefficient fields and targets."""
import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, QQ, PolynomialRing, QuadraticField, identity_matrix, matrix, vector

from hyperplane_arrangements import HyperplaneArrangement, SaitoCriterion, library


# Ordinary and weighted logarithmic derivations


@pytest.mark.parametrize('field, expected', [(QQ, True), (GF(2), False)], ids=['QQ', 'GF2'])
def test_generation_checks_use_the_original_field_and_require_tangency(field, expected):
    A = library.boolean(3, base_field=field)
    x, y, z = A.v
    # The determinant is -2xyz, hence the change of rank in characteristic two.
    system = A.saito([(x, y, 0), (x, 0, z), (0, y, z)])
    assert system.generates() is expected
    assert system.generation_defect()['generates'] is expected
    units = A.saito(identity_matrix(A.S, 3).rows())
    assert not units.generates()
    with pytest.raises(ValueError, match='logarithmic'):
        units.generation_defect()


def test_generation_of_boolean_derivations_over_exact_fields():
    K = QuadraticField(2, 'a')
    A = library.boolean(2, base_field=K)
    G = [K.gen() * g for g in A.minimal_generators()]
    assert A.saito(G).generation_defect() == dict(generates=True, dimension=-1, vdim=0)
    B = library.boolean(2, base_field=GF(2))
    assert B.degrees() == [1, 1]
    assert B.saito(B.minimal_generators()).generates()


@pytest.mark.parametrize('K', [GF(4, 'a'), QuadraticField(2, 'a')], ids=['GF4', 'Qsqrt2'])
def test_weighted_target_keeps_extension_coefficients_and_ignores_zero_orders(K):
    a = K.gen()
    A = HyperplaneArrangement([[1, a, 0], [0, 1, 0], [0, 0, 1]], base_field=K, multiplicity=[2, 0, 1])
    x, y, z = A.v
    form = x + a*y
    G = [(form**2, 0, 0), (-a, 1, 0), (0, 0, z)]
    system = A.saito(G, weighted=True)
    assert system.divisor == form**2*z
    assert system.scaled_minors() == {(0, 1, 2): 1}
    assert system.generates() and A.saito(weighted=True).generates()
    assert system.height_bound_diagnostic()['projective_dimension'] == 0
    assert not A.saito(G).generates()  # The unit y-component is permitted only at weight zero.
    defect = A.saito([(form**3, 0, 0), *G[1:]], weighted=True).generation_defect()
    assert not defect['generates'] and defect['dimension'] == 2
    bad = A.saito([(form, 0, 0), *G[1:]], weighted=True)
    assert not bad.generates()


def test_weighted_criterion_uses_a_fixed_target():
    A = HyperplaneArrangement(identity_matrix(GF(2), 2), multiplicity=[2, 0])
    x, _ = A.v
    system = A.saito([(x**2, 0), (0, 1)], weighted=True)
    A.multiplicity[:] = [1, 1]
    assert system.divisor == x**2 and system.generates()
    assert system.generation_defect()['vdim'] == 0


def test_all_zero_weights_give_every_polynomial_derivation():
    A = HyperplaneArrangement(identity_matrix(GF(2), 3), multiplicity=[0, 0, 0])
    system = A.saito(weighted=True)
    assert system.divisor == 1 and system.matrix == identity_matrix(A.S, 3)
    assert system.generates() and system.scaled_minor_ideal().is_one()


# Reduced hypersurfaces


def test_fermat_surface_has_nonlinear_cofactors_and_a_degree_five_relation():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, z = S.gens()
    f = x*y*z*(x**2+y**2+z**2)
    G = [(x, y, z), (x*y**2, -x**2*y, 0), (0, y*z**2, -y**2*z), (x*z**2, 0, -x**2*z)]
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
    assert (point['prime'], point['height'], point['local_pd']) == (S.ideal(x, y, z), 3, 1)


def test_positive_characteristic_tests_the_differential_on_each_factor():
    K = PolynomialRing(GF(2), 'u').fraction_field()
    u = K.gen()
    S = PolynomialRing(K, 'x,y')
    x, y = S.gens()
    for f in (x**2 + u, y*(x**2 + u), x**2*y):
        with pytest.raises(ValueError, match='nonzero differential'):
            SaitoCriterion.from_hypersurface(f)
    f = x**2 + y + u
    system = SaitoCriterion.from_hypersurface(f, [(1, 0), (0, f)])
    assert system.scaled_minor_ideal().is_one() and system.generates()
    assert not SaitoCriterion.from_hypersurface(f, [(1, 0), (0, 1)]).generates()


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
    assert component['prime'] == S.ideal(u, v, w) and component['local_pd'] == 1


# Specified reflexive modules


@pytest.mark.parametrize('field', [QQ, GF(5)], ids=['QQ', 'GF5'])
def test_module_rank_separate_from_number_of_variables(field):
    S = PolynomialRing(field, 'x,y,z,w')
    x, y, z, w = S.gens()
    H = matrix(S, [(2*x, 0), (0, x), (y, z)])
    c = SaitoCriterion.from_module(H)
    assert c.matrix.dimensions() == (3, 2) and c.divisor == x
    assert c.scaled_minor_ideal() == S.ideal(x, y, z)
    result = c.check_generalized_saito(verify=True)
    assert result['height'] == 3 and result['generates'] and result['actually_generates']
    assert result['minimal'] and result['relation_degree'] == 2
    assert not result['predicts_minimal_spog']
    assert c.subset_diagnostics()['num_generating'] == 1
    bounds = c.failure_locus_bounds()
    assert bounds['exact'] and not bounds['lower']
    local = c.local_height_pd_report()
    assert local['global_pd'] == 1
    assert [(row['height'], row['local_pd']) for row in local['components']] == [(3, 1)]
    # The target and candidates were copied from the caller's mutable matrix.
    H[0, 0] = 0
    assert c.matrix[0, 0] == 2*x and c.generates()


def test_explicit_module_candidates_are_tested_against_original_target():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, z = S.gens()
    H = matrix(S, [(x, 0), (0, x), (y, z)])
    c = SaitoCriterion.from_module(H, [H[0], H[1], y*H[2]])
    report = c.check_generalized_saito(verify=True)
    assert report['height'] == 2
    assert not report['generates'] and not report['actually_generates']
    assert c.same_reflexive_hull() and c.generation_defect()['dimension'] == 1
    outside = SaitoCriterion.from_module(H, [(1, 0), (0, x), (y, z)])
    assert not outside.generates()
    with pytest.raises(ValueError, match='outside'):
        outside.check_generalized_saito()


def test_positive_rank_generation_defect_has_full_support():
    S = PolynomialRing(QQ, 'x,y,z')
    x, y, _ = S.gens()
    target = matrix(S, [(x, 0), (0, y)])
    # The quotient has a free summand represented by the second coordinate.
    for rows in ([(x, 0), (x*y, 0), (0, 0)], [(x*y, 0)], []):
        system = SaitoCriterion.from_module(target, rows)
        assert system.generation_defect() == dict(generates=False, dimension=3, vdim=-1)


def test_reflexivity_is_checked_at_every_nonexact_rank_locus():
    S = PolynomialRing(QQ, 'x,y,z,w')
    x, y, z, w = S.gens()
    for generators, diff in [((x, y), 2), ((x, y, z), 3), ((x, y, z, w), 4),
                             ((x+1, y+1, z+1), 3)]:
        # The homogeneous maximal ideals in their own variables and an
        # affine translate have depth one at their minimal prime.
        H = matrix(S, [(a,) for a in generators])
        with pytest.raises(ValueError, match=f'not reflexive.*differential {diff}'):
            SaitoCriterion.from_module(H)
    with pytest.raises(ValueError, match='full column rank'):
        SaitoCriterion.from_module(matrix(S, [(x, 0), (y, 0)]))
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
    c = SaitoCriterion.from_module(H, [(1+x, 0, 0), (1+x, 0, 0), (0, 1, 0), (0, 0, 1)])
    report = c.check_generalized_saito(verify=True)
    assert c.ring.term_order().is_global()
    assert report['height'] == 1 and not report['generates'] and not report['actually_generates']
