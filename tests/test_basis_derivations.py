"""Checks for the independent-normal algorithm for logarithmic derivations."""

from itertools import combinations
from math import comb

import pytest

from conftest import require_sage

require_sage()

from sage.all import GF, QQ, PolynomialRing, matrix, vector
from sage.libs.singular.function_factory import singular_function

from hyperplane_arrangements import HyperplaneArrangement as HA
from hyperplane_arrangements import _basis_derivations as basis
from hyperplane_arrangements._saito_module import _singular_module, _standard_basis


def _compare(A, weighted=False):
    """Verify both inclusions without using the default generator oracle."""
    G = A.minimal_generators(method="basis", weighted=weighted)
    reference = A.minimal_generators(method="syzygy", weighted=weighted)
    assert G.degrees() == reference.degrees()
    if not weighted:
        assert G[0].v == A.euler().v
        assert all(g.v.dot_product(A.mat[0]) == 0 for g in G[1:])
    tail = G if weighted else G[1:]
    assert [g.degree() for g in tail] == tail.degrees()
    for g in G:
        assert g.S is A.S and A.is_logarithmic(g, weighted=weighted)
        assert all(not f or (f.is_homogeneous() and f.degree() == g.degree()) for f in g)
    # The full divisibility-kernel generators must reduce to zero modulo G.
    gb = _standard_basis(_singular_module(G.coefficient_matrix()))
    remainder = singular_function("reduce")(
        _singular_module(reference.coefficient_matrix()), gb, attributes={gb: {"isSB": 1}})
    assert not any(remainder)
    return G


@pytest.mark.parametrize("K", [QQ, GF(2), GF(3), GF(4, "u")])
@pytest.mark.parametrize("weights", [None, [0, 1, 2, 1, 1], [1, 4, 2, 0, 3]])
def test_horizontal_and_weighted_kernels_in_a_nonessential_embedding(K, weights):
    S = PolynomialRing(K, "a,b,c,d")
    A = HA([[1, 1, 1, 0], [1, 0, 1, 0], [0, 1, 0, 0],
            [0, 0, 0, 1], [1, 1, 1, 1]], base_field=K,
           coordinate_ring=S, multiplicity=weights)
    _compare(A, weighted=weights is not None)


@pytest.mark.parametrize("K,r,m", [(QQ, 3, 8), (QQ, 4, 7), (GF(5), 3, 5), (GF(7), 4, 7)])
def test_uniform_direct_formula_with_nontrivial_pivot_columns(K, r, m, monkeypatch):
    A = HA([[0, 1, 1, *(i**k for k in range(1, r))] for i in range(m)], base_field=K)

    def unexpected(*args):
        pytest.fail("uniform normals admit direct product generators")

    monkeypatch.setattr(basis, "_block_generators", unexpected)
    G = _compare(A)
    assert G._uniform_rank == r
    assert G.degrees() == [0, 0, 1] + [m-r+1] * comb(m-1, r-2)
    columns = A.mat.pivots()
    rows = A.mat.matrix_from_columns(columns)
    # Index order and signs are part of the direct resolution construction.
    for g, J in zip(G[3:], combinations(range(1, m), r-2), strict=True):
        I = (0,) + J
        factor = A.S.one()
        for i, form in enumerate(A.linear_forms()):
            if i not in I:
                factor *= form
        expected = [A.S.zero()] * A.n
        for j, k in enumerate(columns):
            minor = rows.matrix_from_rows_and_columns(I, [t for t in range(r) if t != j])
            expected[k] = (-1)**j * minor.det() * factor
        assert g.v == vector(A.S, expected)


def test_last_subset_can_break_uniformity():
    rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 2]]
    A = HA(rows)
    assert not basis._uniform_rows(A.mat)
    assert not hasattr(_compare(A), "_uniform_rank")


def test_independent_pencils_and_zero_weights_need_no_elimination(monkeypatch):
    A = HA([[1, 1, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0],
            [1, 1, 1, 0], [1, 1, 2, 0], [0, 0, 0, 1]],
           multiplicity=[3, 1, 1, 1, 1, 0])

    def unexpected(*args):
        pytest.fail("each residual wall uses only one horizontal direction")

    monkeypatch.setattr(basis, "singular_function", unexpected)
    G = _compare(A, weighted=True)
    assert G.degrees() == [0, 2, 2, 3]
    A.multiplicity[:] = [0]*6
    assert A.minimal_generators(weighted=True).degrees() == [0]*4
    A.multiplicity[:] = [0, 0, 0, 0, 0, 5]
    assert A.minimal_generators(weighted=True).degrees() == [0, 0, 0, 5]


def test_two_independent_weighted_syzygy_blocks(monkeypatch):
    A = HA([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0],
            [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 1]], multiplicity=[2]*6)
    seen = []
    original = basis._block_generators

    def record(*args):
        seen.append(tuple(len(data) for data in args[-2:]))
        yield from original(*args)

    monkeypatch.setattr(basis, "_block_generators", record)
    assert _compare(A, weighted=True).degrees() == [3]*4
    assert seen == [(2, 1), (2, 1)]


def test_native_univariate_and_empty_rings():
    S = QQ["u"]
    A = HA([[2]], coordinate_ring=S, multiplicity=[4])
    assert A.minimal_generators()[0][0] == S.gen()
    assert A.minimal_generators(weighted=True)[0][0] == 8*S.gen()**4
    for n in (0, 1, 4):
        assert HA(matrix(QQ, 0, n)).minimal_generators().degrees() == [0]*n
