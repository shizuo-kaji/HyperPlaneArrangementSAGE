"""Longer Saito lists: partial-relation witnesses and the limits of minors."""
import pytest
from sage.all import GF, QQ, matrix, vector

from hyperplane_arrangements import HyperplaneArrangement, SaitoCriterion, library


@pytest.mark.parametrize('field', [QQ, GF(5)])
def test_five_planes_from_one_degree_four_relation(field):
    A = HyperplaneArrangement(matrix(field, [(1,0,0),(0,1,0),(0,0,1),(1,1,1),(1,2,3)]))
    x, y, z = A.v
    h = x + 2*y + 3*z
    G = [(x,y,z), (h*x*y,-h*x*y,0), (0,h*y*z,-h*y*z), (h*x*z,0,-h*x*z),
         (x*y*z,-2*x*y*z,x*y*z)]
    c = A.saito(G)
    row = (0,-z,-x,y,0)
    certificate = c.partial_relation_certificate([row], complete=True)
    assert certificate['certified']
    assert certificate['minor_height'] == certificate['relation_height'] == 3
    assert certificate['relation_degrees'] == (4,)
    assert certificate['missing_relation_degree'] == 4
    N = matrix(A.S, [row, certificate['completion']])
    assert N * c.matrix == 0
    assert all(f.is_homogeneous() and f.degree() + d == 4
               for f, d in zip(N[1], c.generator_degrees()) if f)
    # The completed rows form a basis, not merely a pair independent over Frac(S).
    assert A.S.ideal(N.minors(2)) == c.scaled_minor_ideal()
    assert c.generates()

    # A poorly chosen relation fails to certify this very same generating list.
    weak = c.partial_relation_certificate([[x*a for a in row]], complete=True)
    assert weak['relation_height'] == 1 and weak['minor_height'] == 3
    assert not weak['certified'] and weak['missing_relation_degree'] is None
    assert 'completion' not in weak
    with pytest.raises(ValueError, match='not relations'):
        c.partial_relation_certificate([[1,0,0,0,0]])
    with pytest.raises(ValueError, match='relation rows'):
        c.partial_relation_certificate([])


def test_unit_relations_arbitrary_shifts_and_ungraded_completion():
    A = library.boolean(2)
    x, y = A.v
    c = A.saito([(x,0),(0,y),(x,0),(0,y),(0,y)])
    B = [[1,0,-1,0,0],[0,1,0,-1,0]]
    report = c.partial_relation_certificate(B, complete=True)
    assert report['minor_height'] == report['relation_height'] == float('inf')
    assert report['relation_degrees'] == (1,1)
    assert report['missing_relation_degree'] == 1
    N = matrix(A.S, B + [report['completion']])
    assert N * c.matrix == 0 and A.S.ideal(N.minors(3)).is_one()

    B[0] = [a + x*b for a, b in zip(B[0], B[1])]
    report = c.partial_relation_certificate(B, complete=True)
    assert report['certified'] and report['relation_degrees'] is None
    assert report['missing_relation_degree'] is None
    N = matrix(A.S, B + [report['completion']])
    assert N * c.matrix == 0 and A.S.ideal(N.minors(3)).is_one()


def test_empty_partial_matrix_and_rank_deficient_list():
    A, G = library.four_generic_planes()
    c = A.saito(G)
    report = c.partial_relation_certificate([], complete=True)
    assert report['certified'] and report['missing_relation_degree'] == 3
    assert report['completion'] == vector(A.S, c.cofactors())
    x, y, z = A.v
    reduced = A.saito([(x,y,z)]*4)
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
            eta[i,j] = vector(A.S, row)
    G = [X, eta[0,1] - eta[2,3], eta[0,2], eta[0,3], eta[1,2], eta[1,3]]
    full = matrix(A.S, G + [eta[2,3]])
    proper = matrix(A.S, G + [eta[0,2] + eta[0,3]])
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
