import numpy as np
import pytest

from hyperplane_arrangements.baselines import (DivergenceFreeGaussian, P3StreamSpace,
                                               divergence_free_gaussian)


def test_kernel_columns_are_divergence_free_with_the_stated_curl():
    rng = np.random.default_rng(0)
    sites = rng.uniform(0, 1, size=(4, 2))
    kernel = DivergenceFreeGaussian(sites, 1.3)
    points = rng.uniform(0, 1, size=(6, 2))
    h = 1e-5
    ex, ey = np.array([h, 0.0]), np.array([0.0, h])
    dx = (kernel.velocity_matrix(points + ex) - kernel.velocity_matrix(points - ex)) / (2 * h)
    dy = (kernel.velocity_matrix(points + ey) - kernel.velocity_matrix(points - ey)) / (2 * h)
    assert np.max(np.abs(dx[0::2] + dy[1::2])) < 1e-8
    assert np.allclose(dx[1::2] - dy[0::2], kernel.curl_matrix(points), atol=1e-7)
    assert np.allclose(kernel.gram, kernel.gram.T)
    assert np.allclose(np.diag(kernel.gram), kernel.diagonal)
    assert divergence_free_gaussian(points, sites, 1.3).shape == (12, 8)


def test_spatial_kernel_is_divergence_free():
    rng = np.random.default_rng(1)
    kernel = DivergenceFreeGaussian(rng.uniform(-1, 1, size=(3, 3)), 0.8)
    points = rng.uniform(-1, 1, size=(5, 3))
    h = 1e-5
    divergence = 0
    for q in range(3):
        e = np.zeros(3)
        e[q] = h
        divergence = divergence + (kernel.velocity_matrix(points + e) - kernel.velocity_matrix(points - e))[q::3] / (2 * h)
    assert np.max(np.abs(divergence)) < 1e-8
    assert kernel.diagonal == pytest.approx(4 * 0.8 ** 2)
    with pytest.raises(NotImplementedError):
        kernel.curl_matrix(points)


def test_ridge_and_boundary_penalized_fits_solve_their_equations():
    rng = np.random.default_rng(2)
    sites = rng.uniform(0, 1, size=(8, 2))
    kernel = DivergenceFreeGaussian(sites, 2.0)
    B = rng.normal(size=(16, 3))
    C = kernel.fit(B, 0.1)
    assert np.allclose((kernel.gram + 0.1 * np.eye(16)) @ C, B)
    assert np.allclose(kernel.fit(B[:, 0], 0.1), C[:, 0])
    with pytest.raises(ValueError):
        kernel.fit(B, 0.0)

    t = (np.arange(5) + 0.5) / 5
    wall = np.column_stack((t, np.zeros(5)))
    normals = np.tile((0.0, -1.0), (5, 1))
    N = kernel.normal_matrix(wall, normals)
    g = 0.3 * np.ones(5)
    leaks = []
    for mu in (1.0, 1e3):
        c = kernel.fit_boundary_penalized(B, 0.05, mu, N, g)
        G = kernel.gram
        gradient = G.T @ (G @ c - B) + mu * N.T @ (N @ c - g[:, None]) + 0.05 * G @ c
        assert np.max(np.abs(gradient)) < 1e-6
        leaks.append(np.max(np.abs(N @ c - g[:, None])))
        assert np.allclose(kernel.velocity(c[:, 0])(wall).ravel(), kernel.velocity_matrix(wall) @ c[:, 0])
    assert leaks[1] < leaks[0]
    homogeneous = kernel.fit_boundary_penalized(B, 0.05, 1.0, N)
    assert np.allclose(homogeneous, kernel.fit_boundary_penalized(B, 0.05, 1.0, N, np.zeros(5)))

    # Mutating a supplied normal matrix in place must not reuse a stale CtC cache
    K2 = DivergenceFreeGaussian([(0.0, 0.0)], 1.0)
    N_mut = np.array([[2.0, 0.0]])
    c_before = K2.fit_boundary_penalized([1.0, 1.0], ridge=0.0, weight=1.0, normal_rows=N_mut, jitter=0.0)
    N_mut[0] = [0.0, 2.0]
    c_after = K2.fit_boundary_penalized([1.0, 1.0], ridge=0.0, weight=1.0, normal_rows=N_mut, jitter=0.0)
    c_fresh = K2.fit_boundary_penalized([1.0, 1.0], ridge=0.0, weight=1.0, normal_rows=N_mut.copy(), jitter=0.0)
    assert np.allclose(c_after, c_fresh)
    assert not np.allclose(c_before, c_after)


def unit_square_mesh(n):
    nodes = [(i / n, j / n) for j in range(n + 1) for i in range(n + 1)]
    index = lambda i, j: j * (n + 1) + i
    triangles = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
            triangles += [(a, b, c), (a, c, d)]
    return np.array(nodes), np.array(triangles)


def test_cubic_stream_functions_are_reproduced():
    def psi(p):
        return p[:, 0] ** 2 * p[:, 1] - 2 * p[:, 1] ** 3 + p[:, 0]

    def velocity(p):
        return np.column_stack((p[:, 0] ** 2 - 6 * p[:, 1] ** 2, -2 * p[:, 0] * p[:, 1] - 1))

    space = P3StreamSpace(*unit_square_mesh(2), psi)
    assert space.ndof == 9 + 2 * 16 + 8 and space.dim == space.ndof - len(space.bdofs)
    nodal = psi(space.coords)
    points = np.random.default_rng(3).uniform(0.05, 0.95, size=(30, 2))
    assert np.allclose(space.velocity_matrix(points) @ nodal, velocity(points).ravel())
    # For a global cubic the normal derivative has no jump, and the Hessian is
    # linear, so the three-point rule integrates its square exactly.
    exact = 4.0 / 3 + 48.0 + 8.0 / 3       # int (2y)^2 + (12y)^2 + 2 (2x)^2 over the square
    assert nodal @ (space.regularizer() @ nodal) == pytest.approx(exact)

    targets = velocity(points).ravel()[:, None] * np.array([[1.0, 2.0]])
    fits = space.fit(points, targets[:, :1], [1e-10, 1e-6])
    for coefficients in fits.values():
        assert np.allclose(space.evaluate(points, coefficients)[:, 0], targets[:, 0], atol=1e-5)
        assert np.allclose(coefficients[:, 0], nodal[space.free], atol=1e-4)
    with pytest.raises(ValueError):
        space.velocity_matrix([(2.0, 2.0)])
