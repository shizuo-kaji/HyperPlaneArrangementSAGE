"""Polynomial vector fields, derivative notation and graded subspaces."""
import copy

import pytest

from conftest import require_sage

require_sage()

import numpy as np
from sage.all import GF, QQ, PolynomialRing, vector

from hyperplane_arrangements import VectorField, VectorFieldModule, library


@pytest.mark.parametrize('count,zero', [
    pytest.param(0, True, id='empty'),
    pytest.param(1, True, id='zero-1'),
    pytest.param(2, True, id='zero-2'),
    pytest.param(3, True, id='zero-3'),
    pytest.param(1, False, id='nonzero-1'),
    pytest.param(2, False, id='nonzero-2'),
    pytest.param(3, False, id='nonzero-3'),
])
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


def test_minimal_subset_of_deconed_fields_with_conflicting_coordinate_names():
    S = PolynomialRing(QQ, 'd0,y,z')
    d, y, z = S.gens()
    g = VectorField(vector(S, [d, y]))
    h = VectorField(vector(S, [0, z]))
    redundant = VectorField(vector(S, [d*d, d*y + z*z]))
    fields = VectorFieldModule([redundant, g, h, g, VectorField(vector(S, [0, 0]))])
    result = fields.minimal_generating_set()
    assert len(result) == 2 and result[0] is g and result[1] is h


def test_sparse_vector_basis_and_multiplication_over_the_input_field():
    K = GF(3)
    S = PolynomialRing(K, 'x', 4)
    x, y, z, t = S.gens()
    u = VectorField([x**9, 0, y*z**8, 0], S)
    v = VectorField([0, t**9, 0, 0], S)
    zero = VectorField([0] * 4, S)
    M = VectorFieldModule([zero, u, 2*u, v, u + v])
    assert [w.v for w in M.vector_basis()] == [u.v, v.v]
    assert len(M.graded_component(9)) == 2
    multiplication = VectorFieldModule([u, v]).image_lambda(4)
    assert multiplication.base_ring() is K and multiplication.rank() == 8


@pytest.fixture(scope="module")
def boolean_plus_diagonal():
    """The rank-3 SPOG arrangement ``xyz(x + y + z)``."""
    return library.boolean_plus_diagonal()


def test_graded_component_uses_each_generator_own_degree(boolean_plus_diagonal):
    """``degrees()`` is sorted, so it must not be zipped against ``gens``."""
    A = boolean_plus_diagonal
    euler = A.euler()
    multiple = VectorField(A.S.gen(0) * euler.v, A.S)
    module = VectorFieldModule([multiple, euler])
    reordered = VectorFieldModule([euler, multiple])
    assert [g.degree() for g in module] == [2, 1]
    assert module.degrees() == [1, 2]

    # Degree k consists of all degree k-1 multiples of Euler in three variables.
    for k, dimension in [(2, 3), (3, 6)]:
        component = module.graded_component(k)
        assert len(component) == len(reordered.graded_component(k)) == dimension
        assert all(u.degree() == k for u in component)


def test_vector_field_supports_copy_and_deepcopy(boolean_plus_diagonal):
    theta = boolean_plus_diagonal.minimal_generators()[0]
    assert copy.copy(theta).v == theta.v
    assert copy.deepcopy(theta).v == theta.v
    with pytest.raises(AttributeError):
        theta.definitely_not_an_attribute


def test_image_lambda_rejects_mixed_degrees(boolean_plus_diagonal):
    """Mixed degrees used to raise an opaque ``KeyError``."""
    A = boolean_plus_diagonal
    with pytest.raises(ValueError, match="single degree"):
        A.minimal_generators().image_lambda(A.n)


def test_differential_kernels(boolean_plus_diagonal):
    module = boolean_plus_diagonal.minimal_generators()
    for u in module.harmonic():
        assert all(component == 0 for component in u.laplacian())
    assert all(u.divergence() == 0 for u in module.divergence_free())
    assert all(u.curl() == 0 for u in module.curl_free())


def test_rectangular_coefficient_matrix_and_affine_chart(boolean_plus_diagonal):
    A = boolean_plus_diagonal
    x, y, t = A.v
    field = VectorField([x*t, y*t, t + x], A.S)
    assert list(field.dehomogenize()) == [-x*x, -x*y]
    independent = VectorFieldModule([field, A.euler()])
    assert independent.coefficient_matrix().dimensions() == (2, 3)
    assert independent.is_independent()
    assert not VectorFieldModule([field, field]).is_independent()


def test_vector_field_evaluate_and_vorticity_specialize_cone_variable():
    S = PolynomialRing(QQ, names=('x', 'y', 't'))
    x, y, t = S.gens()
    vf = VectorField([x*y*t**2 + 2*x, x**2*t + y*t], S)
    points = np.array([[0.3, -0.5], [1.5, 0.7], [-1.0, 2.0]])
    expected_vel = np.column_stack((points[:, 0] * points[:, 1] + 2 * points[:, 0],
                                    points[:, 0]**2 + points[:, 1]))
    assert np.allclose(vf.evaluate(points), expected_vel)
    assert np.allclose(vf.evaluate((0.3, -0.5)), expected_vel[:1])
    assert np.allclose(vf.vorticity(points), points[:, 0])
    assert vf.evaluate([]).shape == (0, 2)
    assert vf.vorticity([]).shape == (0,)
    with pytest.raises(NotImplementedError):
        VectorField([x, y, t], S).vorticity(points)
