"""Tests for the least-squares fitting pipelines in ``fit.py``."""
import numpy as np
import pytest
from sage.all import QQ, matrix

from hyperplane_arrangements import HyperplaneArrangement
from hyperplane_arrangements.fit import fit_vf, fit_vorticity


@pytest.fixture(scope="module")
def triangle_cone():
    """Cone of the affine triangle ``x >= 0``, ``y >= 0``, ``x + y <= 1``."""
    return HyperplaneArrangement(matrix(QQ, [
        [1, 0, 0],   # x = 0
        [0, 1, 0],   # y = 0
        [1, 1, -1],  # x + y = 1
        [0, 0, 1],   # the line at infinity
    ]))


_SAMPLE_POINTS = [
    (0.20, 0.20), (0.50, 0.20), (0.20, 0.50), (0.30, 0.30),
    (0.10, 0.60), (0.60, 0.10), (0.35, 0.45), (0.45, 0.35),
]


def test_fit_vorticity_runs(triangle_cone):
    """Regression: this used to die on a non-existent ``VectorField.rot``."""
    A = triangle_cone
    observations = {p: 0.0 for p in _SAMPLE_POINTS}
    field, residual = fit_vorticity(A, observations, A.minimal_generators(), verbose=False)
    assert residual == pytest.approx(0.0, abs=1e-9)
    assert len(field) >= 2


def test_fit_vorticity_recovers_the_vorticity_of_a_module_element(triangle_cone):
    """Fitting the curl of a basis element reproduces that curl pointwise."""
    from sage.all import diff

    A = triangle_cone
    basis = A.minimal_generators().affine_basis()
    target = basis[len(basis) - 1]
    x, y = A.S.gens()[0], A.S.gens()[1]
    curl = diff(target[1], x) - diff(target[0], y)

    observations = {p: float(curl.subs({x: QQ(p[0]), y: QQ(p[1])})) for p in _SAMPLE_POINTS}
    fitted, residual = fit_vorticity(A, observations, A.minimal_generators(), verbose=False)
    assert residual == pytest.approx(0.0, abs=1e-8)

    fitted_curl = diff(fitted[1], x) - diff(fitted[0], y)
    for p in _SAMPLE_POINTS:
        subs = {x: QQ(p[0]), y: QQ(p[1])}
        assert float(fitted_curl.subs(subs)) == pytest.approx(observations[p], abs=1e-7)


def test_fit_vf_recovers_an_element_of_the_module(triangle_cone):
    A = triangle_cone
    basis = A.minimal_generators().affine_basis()
    target = basis[0]
    x, y = A.S.gens()[0], A.S.gens()[1]

    observations = {}
    for p in _SAMPLE_POINTS:
        subs = {x: QQ(p[0]), y: QQ(p[1])}
        observations[p] = np.array([float(target[0].subs(subs)), float(target[1].subs(subs))])

    _, residual = fit_vf(A, observations, A.minimal_generators(), verbose=False)
    assert residual == pytest.approx(0.0, abs=1e-9)


def test_fit_vorticity_rejects_non_planar_domains():
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    with pytest.raises(NotImplementedError, match="2D domains"):
        fit_vorticity(A, {}, A.minimal_generators(), verbose=False)
