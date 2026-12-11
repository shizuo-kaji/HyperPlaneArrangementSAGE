import pytest
from sage.all import GF, QQ, PolynomialRing, matrix, vector

from hyperplane_arrangements.arrangement import HyperplaneArrangement
from hyperplane_arrangements.vector_field import VectorField


@pytest.mark.parametrize('count', [0, 1, 2, 3])
@pytest.mark.parametrize('zero', [False, True])
def test_derivative_roundtrip_over_coordinate_ring(count, zero):
    S = PolynomialRing(QQ, 'x', 3)
    x, y, z = S.gens()
    values = [S.zero()] * count if zero else [x*y + z, S.zero(), x - y][:count]
    field = VectorField(vector(S, values))
    expression = field.to_derivative()
    restored = VectorField.from_derivative(expression)
    assert restored.S is S and restored.v == field.v
    assert restored.to_derivative() == expression


def test_derivative_coordinate_name_collision_and_custom_symbols():
    S = PolynomialRing(GF(3), 'd0,t')
    d, t = S.gens()
    field = VectorField(vector(S, [d**2, t + d]))
    assert VectorField.from_derivative(field.to_derivative()).v == field.v

    ring = PolynomialRing(GF(3), 'd0,t,dx,dy')
    d, t, dx, dy = ring.gens()
    assert VectorField.from_derivative(d**2*dx + (t + d)*dy, S).v == field.v
    with pytest.raises(ValueError, match='linear'):
        VectorField.from_derivative(dx*dy, S)

    univariate = QQ['t']
    field = VectorField(vector(univariate, [univariate.gen()**2]))
    restored = VectorField.from_derivative(field.to_derivative(), univariate)
    assert restored.S is univariate and restored.v == field.v


@pytest.mark.parametrize('rows,n,degrees', [
    ([], 0, []),
    ([], 3, [0, 0, 0]),
    ([[1]], 1, [1]),
    ([[1, 2, 3]], 3, [0, 0, 1]),
    ([[1, 0, 0], [0, 1, 0], [1, 1, 0]], 3, [0, 1, 2]),
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], 3, [1, 2, 2, 2]),
])
def test_minimal_linear_and_syzygy_generators(rows, n, degrees):
    A = HyperplaneArrangement(matrix(QQ, rows) if rows else matrix(QQ, 0, n))
    for method in ('linear', 'syzygy'):
        generators = A.minimal_generators(method=method)
        assert generators.degrees() == degrees
        assert A.saito(generators).generates()
    assert A.minimal_generators(method='linear', max_degree=0).degrees() == [d for d in degrees if d == 0]


def test_graded_generators_use_arrangement_coordinates_in_finite_characteristic():
    S = PolynomialRing(GF(3), 'a,b,c')
    a, b, c = S.gens()
    A = HyperplaneArrangement.from_polynomial(a*b*(a+b))
    for generators in [A.graded_basis(2), A.minimal_generators(method='linear'),
                       A.minimal_generators(method='syzygy')]:
        assert all(g.S is S and A.is_logarithmic(g) for g in generators)
    assert A.graded_basis(0).degrees() == [0]
    assert A.minimal_generators(method='linear').degrees() == [0, 1, 2]
    assert A.minimal_generators(method='syzygy').degrees() == [0, 1, 2]


def test_minimal_subset_of_deconed_fields_with_conflicting_coordinate_names():
    from hyperplane_arrangements.vector_field import VectorFieldModule

    S = PolynomialRing(QQ, 'd0,y,z')
    d, y, z = S.gens()
    g = VectorField(vector(S, [d, y]))
    h = VectorField(vector(S, [0, z]))
    redundant = VectorField(vector(S, [d*d, d*y + z*z]))
    fields = VectorFieldModule([redundant, g, h, g, VectorField(vector(S, [0, 0]))])
    result = fields.minimal_generating_set()
    assert len(result) == 2 and result[0] is g and result[1] is h
