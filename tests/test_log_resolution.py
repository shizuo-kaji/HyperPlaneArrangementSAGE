"""Exactness and grading checks for the logarithmic resolutions."""

from math import comb

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, GF, QQ, QQbar, ZZ, PolynomialRing, dumps, loads, matrix

from hyperplane_arrangements import HyperplaneArrangement as HA, library


def _check_chain(R):
    assert R.verify()
    M = R.matrix(0)
    for i, degrees in enumerate(R.betti_table()):
        assert sum(degrees.values()) == M.ncols()
        assert M.is_immutable()
        N = R.matrix(i + 1)
        assert M.ncols() == N.nrows()
        assert M * N == 0
        assert all(not f.constant_coefficient() for f in N.dict().values())
        M = N
    assert M.ncols() == 0


@pytest.mark.parametrize("K", [QQ, GF(2), GF(3), GF(4, "a")])
@pytest.mark.parametrize("weighted", [False, True])
def test_mixed_shifts_in_nonessential_modules(K, weighted):
    rows = matrix.identity(K, 5).rows() + [(1, 1, 1, 1, 0), (1, 0, 1, 1, 0)]
    A = HA([list(v) + [0] for v in rows], base_field=K,
           multiplicity=[2, 1, 3, 1, 0, 2, 3])
    R = A.minimal_free_resolution(weighted=weighted)
    G = A.minimal_generators(weighted=weighted)
    assert tuple(g.degree() for g in G) == R.shifts(0)
    assert R.matrix(0).transpose() == G.coefficient_matrix()
    assert R.projective_dimension() == A.projective_dimension(weighted=weighted)
    _check_chain(R)
    for k in range(-1, 5):
        assert R.dimension(k) == A.graded_dimension(k, weighted=weighted, method="linear")
        if not weighted:
            assert A.tangential_dimension(k) == R.dimension(k) - (comb(k+4, 5) if k > 0 else 0)
    if weighted:
        assert R.shifts(0)[0] == 0
        assert A.local_projective_dimension(A.v, weighted=True) == R.projective_dimension()
    else:
        assert R.shifts(0)[:2] == (1, 0)


@pytest.mark.parametrize("K,n,m", [(QQ, 5, 7), (GF(7), 4, 7), (GF(2), 5, 6)])
def test_uniform_sparse_complex_in_all_exterior_degrees(K, n, m):
    # In characteristic two the divided powers in d_2 matter.
    rows = (matrix.identity(K, n).rows() + [(1,)*n] if m == n+1
            else [[K(i)**k for k in range(n)] for i in range(m)])
    A = HA(rows, base_field=K)
    R = A.minimal_free_resolution()
    assert R.projective_dimension() == n-2
    assert R.regularity() == m-n+1
    assert R.betti(0) == {1: 1, m-n+1: comb(m-1, n-2)}
    assert R.matrix(1).is_sparse()
    _check_chain(R)
    for p in range(n+1):
        W = A.logarithmic_forms(p)
        T = W.minimal_free_resolution()
        assert T is A.minimal_free_resolution(module="omega", p=p)
        assert T.matrix(0).transpose() == W.numerators()
        assert T.denominator == W.denominator
        _check_chain(T)
        if p <= n-2:
            assert T.projective_dimension() == p
            assert T.dimension(-p) == comb(m, p)
            assert T.dimension(-p-1) == 0
    assert A.is_tame()
    t = PolynomialRing(ZZ, 't').gen()
    assert (-1)**n * A.solomon_terao_polynomial()(t, 1) == A.characteristic_polynomial()


def test_nonessential_uniform_map_with_free_summands():
    A = HA([[0, 1, 1, i, i*i, i**3] for i in range(7)])
    R = A.minimal_free_resolution()
    assert R.shifts(0)[:3] == (1, 0, 0)
    assert not R.matrix(1)[:3, :]
    _check_chain(R)
    _check_chain(A.logarithmic_forms(5).minimal_free_resolution())


def test_generic_betti_and_large_hilbert_queries_do_not_build_maps(monkeypatch):
    from hyperplane_arrangements import log_resolution

    def unexpected(*args):
        pytest.fail("no polynomial kernels or differential matrices needed")

    monkeypatch.setattr(log_resolution, "_uniform_map", unexpected)
    monkeypatch.setattr(log_resolution, "_relations", unexpected)
    A = HA([[1, i, i*i] for i in range(11)])
    R = A.minimal_free_resolution()
    assert R.betti_table() == ({1: 1, 9: 10}, {10: 8})
    k = 10**6
    assert A.graded_dimension(k) == comb(k+1, 2) + 10*comb(k-7, 2) - 8*comb(k-8, 2)
    assert A.tangential_dimension(k) == R.dimension(k)-comb(k+1, 2)


@pytest.mark.parametrize("factory,pd", [
    pytest.param(lambda: library.boolean(3), 0, id="boolean"),
    (library.boolean_plus_diagonal, 1),
    pytest.param(lambda: library.boolean_plus_diagonal(5), 3, id="six-planes-in-dim-five"),
    (library.ntf_dim4, 0),
    pytest.param(lambda: library.ziegler_pair()[0], 1, id="ziegler-A"),
    pytest.param(lambda: library.ziegler_pair()[1], 1, id="ziegler-B"),
])
def test_sage_resolution_has_exact_width_and_matches_the_given_columns(factory, pd):
    A = factory()
    R = A.minimal_free_resolution()
    N = A.free_resolution()
    # The Sage complex also includes the map to the ambient free module.
    assert R.projective_dimension() == pd
    assert len(N) == pd + 1
    assert N.betti(0) == {0: A.n}
    _check_chain(R)
    for i in range(len(N)):
        assert N.matrix(i + 1) == R.matrix(i)
        assert N.matrix(i + 1).ncols() == sum(N.betti(i + 1).values())
        assert N.differential(i + 1).matrix() == R.matrix(i)
    assert N.differential(0).domain().rank() == A.n
    assert loads(dumps(R)).betti_table() == R.betti_table()


def test_nonfree_weighted_series_and_snapshot():
    A = HA(matrix.identity(QQ, 3).rows()+[(1,1,1)], multiplicity=[1,2,2,2])
    R = A.minimal_free_resolution(weighted=True)
    assert R.projective_dimension() == 1
    W = A.logarithmic_forms(weighted=True)
    criterion = A.saito(weighted=True)
    F = A.free_resolution(weighted=True)
    t = PolynomialRing(ZZ, 't').gen()
    assert A.characteristic_polynomial(weighted=True) == t**3-7*t**2+18*t-17
    assert A.characteristic_polynomial() == t**3-4*t**2+6*t-3
    A.multiplicity[:] = [0,0,0,0]
    assert A.minimal_free_resolution(weighted=True) is not R
    assert A.free_resolution(weighted=True) is not F
    assert A.characteristic_polynomial(weighted=True) == t**3
    assert A.projective_dimension(weighted=True) == 0
    assert criterion._target_pd() == criterion._target_pd(A.S.ideal(A.v)) == 1
    assert W.denominator.degree() == 7
    assert W.minimal_free_resolution().verify()
    A.multiplicity[:] = [1,2,2,2]
    assert A.minimal_free_resolution(weighted=True) is R
    assert A.logarithmic_forms(weighted=True) is W


def test_empty_and_univariate_and_validation():
    for n in range(4):
        A = HA(matrix(QQ, 0, n))
        R = A.minimal_free_resolution()
        assert R.dimension(0) == n
        assert R.hilbert_series()(2) == (-1)**n * n
        _check_chain(R)
        assert A.logarithmic_forms(0).minimal_free_resolution().dimension(0) == 1
    S = PolynomialRing(QQ, 'u')
    A = HA([[1]], multiplicity=[5], coordinate_ring=S)
    assert A.minimal_free_resolution(weighted=True).betti(0) == {5: 1}
    assert A.logarithmic_forms(weighted=True).minimal_free_resolution().betti(0) == {-5: 1}
    with pytest.raises(ValueError):
        A.minimal_free_resolution(module="other")
    with pytest.raises(ValueError):
        A.minimal_free_resolution(p=2)
    with pytest.raises(ValueError):
        A.graded_dimension(5, method="other")
    with pytest.raises(IndexError):
        A.minimal_free_resolution().matrix(-1)


@pytest.mark.parametrize("field,c", [(AA, AA(2).sqrt()), (QQbar, QQbar(-2).sqrt())])
def test_exact_algebraic_coefficients(field, c):
    S = PolynomialRing(field, 'a,b,c')
    A = HA([[1,0,0],[0,1,0],[0,0,1],[1,c,1],[1,1,0]], base_field=field,
           coordinate_ring=S, multiplicity=[1,2,1,3,1])
    for weighted in (False, True):
        R = A.minimal_free_resolution(weighted=weighted)
        _check_chain(R)
        assert R.matrix(1).base_ring() is S
        assert R.dimension(3) == A.graded_dimension(3, weighted=weighted, method="linear")
        assert all(A.is_logarithmic(g, weighted=weighted)
                   for g in A.minimal_generators(weighted=weighted))


@pytest.mark.parametrize("order", ["degrevlex", "lex", "negdegrevlex"])
def test_standard_monomials_and_multiple_term_orders(order):
    S = PolynomialRing(QQ, "x,y,z", order=order)
    A = HA([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,1,0]],
           coordinate_ring=S, multiplicity=[1,3,1,4,2])
    for weighted in (False, True):
        R = A.minimal_free_resolution(weighted=weighted)
        _check_chain(R)
        for k in [0, 3, 5, 6]:
            G = A.graded_basis(k, method="resolution", weighted=weighted)
            expected = A.graded_dimension(k, method="linear", weighted=weighted)
            assert len(G) == len(G.vector_basis()) == expected
            assert all(A.is_logarithmic(g, weighted=weighted) for g in G)


def test_expansion_is_lazy_and_jacobian_uses_a_defining_wall():
    A = HA([[1,1],[1,2]])
    G = A.minimal_generators()
    assert "Q" not in vars(A)
    assert G.degrees() == [1, 1]
    J = A.minimal_generators(method="jacobian")
    assert J[1][0]+J[1][1] == 0
    for method in ["basis", "jacobian", "syzygy", "linear"]:
        B = HA([[1]], coordinate_ring=QQ['u'])
        assert B.minimal_generators(method=method).degrees() == [1]


def test_product_and_free_specialization():
    A = HA(matrix.identity(QQ, 3).rows()+[(1,1,1)])
    B = A.product(A)
    assert B.minimal_free_resolution().betti_table() == ({1: 2, 2: 6}, {3: 2})
    assert B.logarithmic_forms().degrees() == [-1]*8
    assert B.solomon_terao_polynomial() == A.solomon_terao_polynomial()**2
    t = PolynomialRing(ZZ, 't').gen()
    for K, exponents in [(QQ, (3,3)), (GF(2), (2,4))]:
        C = HA([[1,0],[0,1],[1,1]], base_field=K, multiplicity=[2]*3)
        chi = C.characteristic_polynomial(weighted=True)
        assert chi == (t-exponents[0])*(t-exponents[1])
        assert C.solomon_terao_polynomial(weighted=True)(t, 1) == chi


def test_final_free_generator_has_a_zero_row_in_the_relations():
    planes = HA(matrix.identity(QQ, 3).rows()+[(1,1,1)])
    lines = HA([[1,0],[0,1],[1,1],[1,-1]])
    R = planes.product(lines).minimal_free_resolution()
    assert R.shifts(0)[-1] == 3
    assert R.matrix(1).dimensions() == (6, 1)
    assert not R.matrix(1).row(5)
    _check_chain(R)


def test_boolean_forms_and_the_ambient_quotient():
    from hyperplane_arrangements.log_resolution import _AmbientResolution

    A = HA(matrix.identity(QQ, 4))
    for p in range(1, 5):
        R = A.logarithmic_forms(p).minimal_free_resolution()
        assert R.betti_table() == ({-p: comb(4, p)},)
        assert R.projective_dimension() == 0
        assert R.verify()
        with pytest.raises(ValueError, match="polynomial derivations"):
            _AmbientResolution(R)
