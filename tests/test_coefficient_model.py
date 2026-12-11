import numpy as np
import pytest
from sage.all import QQ, matrix

from hyperplane_arrangements import ConvexPolyhedralDomain, PolynomialModel
from hyperplane_arrangements.coefficient_model import least_squares, orthonormal_rowspace
from hyperplane_arrangements.field_tools import coefficient_table, evaluate_terms


@pytest.fixture(scope='module')
def square():
    return ConvexPolyhedralDomain.from_vertices([(0, 0), (1, 0), (1, 1), (0, 1)])


def test_orthonormal_rowspace_of_badly_scaled_rows():
    M = matrix(QQ, [[1, 2, 3, 4], [10**12, 2 * 10**12, 3 * 10**12, 4 * 10**12 + 1],
                    [0, 1, QQ(1) / 10**9, 0]])
    Z = orthonormal_rowspace(M)
    assert Z.shape == (4, 3)
    assert np.allclose(Z.T @ Z, np.eye(3), atol=1e-12)
    # The orthogonal complement of the rows is spanned by an exact kernel vector.
    kernel = np.array([float(c) for c in M.right_kernel_matrix().row(0)])
    assert np.max(np.abs(kernel @ Z)) < 1e-9 * np.linalg.norm(kernel)
    assert orthonormal_rowspace(matrix(QQ, 0, 4)).shape == (4, 0)
    with pytest.raises(Exception):
        orthonormal_rowspace(matrix(QQ, [[1, 2], [2, 4]]))


def test_least_squares_ignores_column_scaling():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(12, 4)) * np.array([1.0, 1e8, 1e-6, 3.0])
    B = rng.normal(size=(12, 3))
    X = least_squares(A, B)
    assert X.shape == (4, 3)
    assert np.allclose(A.T @ (A @ X - B), 0, atol=1e-6 * np.abs(A.T @ B).max())
    assert np.allclose(least_squares(A, B[:, 0]), X[:, 0])


def test_model_matches_exact_evaluation(square):
    basis = square.basis(4, method='syzygy')
    model = PolynomialModel(basis, 2)
    points = np.random.default_rng(1).uniform(0, 1, size=(7, 2))
    assert model.dim == len(basis) == square.dimension(4)
    for j, field in enumerate(basis):
        assert np.allclose(model.velocity_matrix(points)[:, j], square.evaluate(field, points).ravel())
        curl = evaluate_terms(coefficient_table(field.curl(), 2), points)
        assert np.allclose(model.curl_matrix(points)[:, j], curl)
        divergence = evaluate_terms(coefficient_table(field.divergence(), 2), points)
        assert np.allclose(model.divergence_matrix(points)[:, j], divergence)
    coefficients = np.arange(1.0, model.dim + 1)
    assert np.allclose(model.velocity(coefficients)(points).ravel(),
                       model.velocity_matrix(points) @ coefficients)


def test_orthonormal_model_spans_the_same_tangential_space(square):
    basis = square.basis(5, method='syzygy', constraint='divergence-free')
    plain = PolynomialModel(basis, 2)
    model = PolynomialModel(basis, 2, orthonormal=True)
    assert model.dim == plain.dim == len(basis)
    flat = model.M.reshape(-1, model.dim)
    assert np.allclose(flat.T @ flat, np.eye(model.dim), atol=1e-12)
    points = np.random.default_rng(2).uniform(0, 1, size=(40, 2))
    A, B = model.velocity_matrix(points), plain.velocity_matrix(points)
    assert np.allclose(A @ least_squares(A, B), B, atol=1e-9 * np.abs(B).max())
    boundary, normals = square.sample_boundary(9)
    assert np.max(np.abs(model.normal_matrix(boundary, normals))) < 1e-12
    assert np.max(np.abs(model.divergence_matrix(points))) < 1e-10


def test_spatial_and_empty_models():
    cube = ConvexPolyhedralDomain.from_vertices(
        [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    model = PolynomialModel(cube.basis(3, method='syzygy'), 3, orthonormal=True)
    assert model.dim == cube.dimension(3)
    points = np.random.default_rng(3).uniform(0, 1, size=(5, 3))
    assert model.values(points).shape == (5, 3, model.dim)
    with pytest.raises(NotImplementedError):
        model.curl_matrix(points)
    empty = PolynomialModel([], 2, orthonormal=True)
    assert empty.dim == 0 and empty.velocity_matrix(points[:, :2]).shape == (10, 0)
