"""Independent checks for logarithmic differential forms."""

from itertools import combinations
from math import comb

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, GF, QQ, QQbar, PolynomialRing, dumps, loads, matrix, vector
from sage.libs.singular.function_factory import singular_function

from hyperplane_arrangements import HyperplaneArrangement as HA, library
from hyperplane_arrangements._saito_module import _singular_module, _standard_basis
from hyperplane_arrangements.utils import minbase


def _direct(A, p, weights):
    """Full ambient membership matrix, including dependent wedge equations."""
    subsets = list(combinations(range(A.n), p))
    rows = []
    powers = []
    for normal, alpha, m in zip(A.mat.rows(), A.linear_forms(), weights):
        if not m:
            continue
        for J in combinations(range(A.n), p + 1):
            row = [A.S.zero()] * len(subsets)
            for k, j in enumerate(J):
                row[subsets.index(J[:k] + J[k+1:])] = (-1)**k * normal[j]
            rows.append(row)
            powers.append(alpha**m)
    if not powers:
        return matrix.identity(A.S, len(subsets))
    C = matrix(A.S, rows).augment(matrix.diagonal(A.S, powers)).dense_matrix()
    syz = singular_function('syz')(C)
    return matrix(A.S, minbase([vector(A.S, r[:len(subsets)]) for r in syz]))


def _check_kernel(W, weights):
    """Verify both inclusions, homogeneity and the minimal number of rows."""
    actual = W.numerators()
    expected = _direct(W.arrangement, W.p, weights)
    assert actual.is_immutable() and actual.dimensions() == expected.dimensions()
    assert all(W.is_logarithmic(r) for r in actual.rows())
    for row in actual.rows():
        assert len({c.degree() for c in row if c}) == 1
        assert all(c.is_homogeneous() for c in row if c)
    target = _standard_basis(_singular_module(actual))
    rem = singular_function('reduce')(_singular_module(expected), target,
                                      attributes={target: {'isSB': 1}})
    assert not any(rem)


@pytest.mark.parametrize("K", [QQ, GF(2), GF(3), GF(4, 'a')])
@pytest.mark.parametrize("weights", [[1]*6, [2, 1, 0, 1, 3, 2]])
def test_frame_reduction_matches_all_wedge_equations(K, weights):
    # The second case removes a wall used by the ordinary frame. In both
    # cases x4 is unconstrained and the remaining normals are dependent.
    rows = [[1,1,0,0,0], [0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0],
            [0,0,0,1,0], [1,1,1,1,0]]
    S = PolynomialRing(K, 'x,y,z,t,u')
    A = HA(rows, base_field=K, coordinate_ring=S, multiplicity=weights)
    for p in range(1, A.n):
        W = A.logarithmic_forms(p, weighted=True)
        _check_kernel(W, weights)
        assert W.numerators().base_ring() is S
        assert W.denominator * W.generators() == W.numerators()
        assert W.generators().is_immutable()
        assert W.numerators() is W.numerators()
        assert W is A.logarithmic_forms(p, weighted=True)
        R = W.minimal_free_resolution()
        assert R.matrix(0) == W.numerators().transpose()
        assert sorted(R.shifts(0)) == W.degrees()


@pytest.mark.parametrize("K", [QQ, GF(2), GF(5)])
def test_uniform_log_wedges_stop_before_next_to_top_degree(K):
    A = library.boolean_plus_diagonal(4, base_field=K)
    for p in (1, 2, 3):
        W = A.logarithmic_forms(p)
        _check_kernel(W, [1]*5)
        if p < 3:
            assert W.degrees() == [-p]*comb(5, p)
        else:
            # Contraction by Euler supplies a form of degree -4 which
            # cannot come from products of logarithmic one-forms.
            assert W.degrees() == [-4] + [-3]*6
        R = W.minimal_free_resolution()
        assert all(R.matrix(i-1) * R.matrix(i) == 0
                   for i in range(1, R.projective_dimension() + 1))


def test_nonmonic_polynomial_and_ordered_dlog_wedges():
    S = PolynomialRing(QQ, 'a,b,c,d')
    a, b, c, d = S.gens()
    A = HA.from_polynomial(-7*a*b*c*d*(a+b+c+d))
    W = A.logarithmic_forms()
    V = A.logarithmic_forms(2)
    assert W.denominator == V.denominator == A.Q
    for i, alpha in enumerate(A.linear_forms()):
        assert W.numerators().row(i) == (A.Q // alpha) * A.mat.row(i)
    rows = [W.wedge(a, b) for a, b in combinations(W.numerators().rows(), 2)]
    assert matrix(rows) == V.numerators()
    assert all(V.exterior_derivative(row).is_zero() for row in rows)


def test_cached_free_basis_produces_dual_exterior_bases(monkeypatch):
    from hyperplane_arrangements import log_forms

    A = library.type_B(4)
    D = list(A.minimal_generators())
    assert len(D) == A.n

    def unexpected(*args):
        pytest.fail("a known free basis needs no further polynomial kernel")

    monkeypatch.setattr(log_forms, '_solve', unexpected)
    for p in range(A.n + 1):
        W = A.logarithmic_forms(p)
        assert W.degrees() == sorted(-sum(g.degree() for g in group)
                                     for group in combinations(D, p))
        pairings = matrix([W.pairing(*group) for group in combinations(D, p)])
        assert pairings.det().is_unit()
        if 0 < p < A.n:
            assert all(W.is_logarithmic(r) for r in W.numerators().rows())


def test_weight_snapshot_survives_cache_and_round_trip():
    A = HA([[1,0,0], [0,1,0], [1,1,0]], multiplicity=[2,3,1])
    old = [A.logarithmic_forms(p, weighted=True) for p in (1, 2)]
    A.multiplicity[:] = [0]*3
    for W in old:
        _check_kernel(W, [2,3,1])
        assert loads(dumps(W)).degrees() == W.degrees()
        new = A.logarithmic_forms(W.p, weighted=True)
        assert new is not W and new.denominator == 1
        assert new.degrees() == [0]*3
        assert A.logarithmic_forms(W.p).denominator == A.Q


@pytest.mark.parametrize("K", [QQ, GF(2), GF(3)])
def test_d_squared_and_leibniz_for_multiple_poles(K):
    A = HA([[1,0,0], [0,1,0], [0,0,1], [1,1,1]], base_field=K,
           multiplicity=[2, 3, 1, 1])
    F, W, V, T = (A.logarithmic_forms(p, weighted=True) for p in range(4))
    x, y, z = A.v
    Q = W.denominator
    f = [(x**2 + y*z)*Q]
    df = F.exterior_derivative(f)
    assert df == Q * vector(A.S, [2*x, z, y])
    assert not W.exterior_derivative(df)
    u = vector(A.S, [(Q // x**2)*y*z, 0, 0])
    v = vector(A.S, [0, (Q // y**3)*z, 0])
    du, dv = W.exterior_derivative(u), W.exterior_derivative(v)
    assert V.is_logarithmic(du) and V.is_logarithmic(dv)
    assert not V.exterior_derivative(du)
    assert W.wedge(u, v) == -W.wedge(v, u)
    assert not W.wedge(u, u)
    lhs = V.exterior_derivative(W.wedge(u, v))
    assert lhs == V.wedge(du, v) - W.wedge(u, dv, 2)
    assert T.is_logarithmic(lhs)
    assert len(T.exterior_derivative(lhs)) == len(T.wedge(lhs, u)) == 0


def test_empty_zero_dimensional_and_univariate():
    for n in (0, 1, 3):
        A = HA(matrix(QQ, 0, n))
        for p in range(n+1):
            W = A.logarithmic_forms(p)
            assert W.degrees() == [0]*comb(n, p)
            assert W.numerators() == matrix.identity(A.S, comb(n, p))
        assert list(A.logarithmic_forms(0).pairing()) == [1]
        assert list(A.logarithmic_forms(0).wedge([2], [3], 0)) == [6]
    S = QQ['u']
    A = HA([[2]], coordinate_ring=S, multiplicity=[2])
    u = S.gen()
    W = A.logarithmic_forms(weighted=True)
    assert W.denominator == 4*u**2
    assert W.degrees() == [-2]
    assert W.pairing([u**2])[0] == QQ(1)/4
    assert A.logarithmic_forms(0, weighted=True).exterior_derivative([4*u**3])[0] == 4*u**2


def test_invalid_arguments_and_poles():
    A = library.boolean(3)
    for p in (-1, 4):
        with pytest.raises(ValueError):
            A.logarithmic_forms(p)
    W = A.logarithmic_forms()
    with pytest.raises(ValueError, match="3 coefficients"):
        W.is_logarithmic([1])
    with pytest.raises(ValueError, match="1 derivation"):
        W.pairing()
    with pytest.raises(ValueError, match="logarithmic derivations"):
        W.pairing([1, 0, 0])
    assert not W.is_logarithmic([1, 0, 0])
    with pytest.raises(ValueError, match="logarithmic numerator"):
        W.exterior_derivative([1, 0, 0])
    with pytest.raises(ValueError, match="logarithmic numerator"):
        W.wedge([0, 0, 0], [1, 0, 0])


@pytest.mark.parametrize('K', [AA, QQbar])
def test_algebraic_descent_and_distinct_coordinates(K):
    from hyperplane_arrangements._coefficient_descent import descend_arrangement, descend_matrix

    # Sage can mistake a coordinate named 'a' for the number field generator.
    S = PolynomialRing(K, 'a,b,c', order='lex')
    t = -K(2).sqrt() if K is AA else K(-1).sqrt()
    A = HA([[1,t,0], [1,0,0], [0,1,0], [0,0,1], [1,t,1]], base_field=K,
           coordinate_ring=S)
    A.Q *= K(3).sqrt()
    B, lift = descend_arrangement(A)
    assert lift(B.Q) == A.Q
    W, V = A.logarithmic_forms(), A.logarithmic_forms(2)
    assert W.degrees() == [-2, -2, -1]
    assert W.numerators().base_ring() is S
    # Compare inside the original polynomial ring. Sage's matrix action
    # probes fraction field elements via a separate Singular process.
    G, N = W.generators(), W.numerators()
    assert G.dimensions() == N.dimensions()
    for f, numerator in zip(G.list(), N.list(), strict=True):
        assert f.numerator() * A.Q == f.denominator() * numerator
    for row in W.numerators().rows():
        assert W.is_logarithmic(row)
        d = W.exterior_derivative(row)
        assert V.is_logarithmic(d)
        assert not V.exterior_derivative(d)
        assert all(c.is_homogeneous() for c in d if c)
    u, v = W.numerators().rows()[:2]
    assert V.is_logarithmic(W.wedge(u, v))
    assert not W.is_logarithmic([1, 0, 0])
    for M in (matrix(S, 1, 0), matrix(S, 1, W.numerators().list())):
        N, back = descend_matrix(M)
        assert N.apply_map(back, S) == M


def test_graded_basis_and_dimension_for_forms():
    W = library.boolean_plus_diagonal(3).logarithmic_forms()
    for degree, expected in [(-2, 0), (-1, 4), (0, 11), (1, 21)]:
        N = W.graded_basis(degree)
        assert N.nrows() == W.graded_dimension(degree) == expected
        assert N.ncols() == 3 and N.is_immutable()
        for row in N.rows():
            assert W.is_logarithmic(row)
            assert max(c.degree() for c in row) == degree + 4
