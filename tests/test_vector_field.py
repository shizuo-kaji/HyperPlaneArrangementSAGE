"""Regression tests for :mod:`hyperplane_arrangements.vector_field`.

Each test pins a bug that was previously live in the module.
"""
import copy

import numpy as np
import pytest
from sage.all import QQ, matrix

from hyperplane_arrangements import HyperplaneArrangement, VectorField, VectorFieldModule


def test_sparse_vector_basis_and_multiplication_over_the_input_field():
    from sage.all import GF, PolynomialRing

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
    return HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]))


def _unsorted_module(A):
    """A module whose generators are deliberately *not* in degree order."""
    S = A.S
    euler = A.euler()
    return VectorFieldModule([VectorField(S.gen(0) * euler.v, S), euler])


def test_graded_component_uses_each_generator_own_degree(boolean_plus_diagonal):
    """``degrees()`` is sorted, so it must not be zipped against ``gens``."""
    A = boolean_plus_diagonal
    module = _unsorted_module(A)
    assert [g.degree() for g in module] == [2, 1]
    assert module.degrees() == [1, 2]

    component = module.graded_component(2)
    assert len(component) > 0
    assert all(u.degree() == 2 for u in component)


def test_graded_component_matches_when_generators_are_sorted(boolean_plus_diagonal):
    """Sorting the same generators must not change the answer."""
    A = boolean_plus_diagonal
    module = _unsorted_module(A)
    reordered = VectorFieldModule(sorted(module.gens, key=lambda g: g.degree()))
    assert len(module.graded_component(2)) == len(reordered.graded_component(2))
    assert len(module.graded_component(3)) == len(reordered.graded_component(3))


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


def test_harmonic_constrains_every_component(boolean_plus_diagonal):
    """The Laplacian is a vector: all of its components must vanish."""
    A = boolean_plus_diagonal
    module = A.minimal_generators()
    harmonic = module.harmonic()
    for u in harmonic:
        laplacian = u.laplacian()
        assert all(component == 0 for component in laplacian)


def test_divergence_free_and_curl_free_are_annihilated(boolean_plus_diagonal):
    module = boolean_plus_diagonal.minimal_generators()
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
    from sage.all import PolynomialRing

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
