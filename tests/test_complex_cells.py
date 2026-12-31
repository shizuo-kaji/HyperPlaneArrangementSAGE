"""Synthetic constructible charts with known complex connected components."""

import pytest

from conftest import require_sage

require_sage()

from sage.all import PolynomialRing, QQ, QQbar

from hyperplane_arrangements._complex_cells import complex_cells


R = PolynomialRing(QQ, names=("a", "b", "c"))
x, y, z = R.gens()
i = QQbar(-1).sqrt()


def _check(equations, opens, expected, *, ring=R, budget=16):
    samples, locate = complex_cells(ring, equations, opens, max_cells=budget)
    assert len(samples) == expected
    for j, p in enumerate(samples):
        assert locate(p) == j
        assert all(not f(*p) for f in equations)
        assert all(f(*p) for f in opens)
    return locate


def test_conjugate_lines_join_only_on_the_open_locus():
    # Four lines in two parallel planes. They all come from one QQ prime.
    eq = (x*x+y*y, z*z+2)
    b = QQbar(-2).sqrt()
    locate = _check(eq, (), 2)
    for a in (b, -b):
        assert locate((i, 1, a)) == locate((-i, 1, a)) == locate((0, 0, a))
    assert locate((0, 0, b)) != locate((0, 0, -b))
    locate = _check(eq, (x,), 4)
    assert len({locate((s, 1, a)) for s in (i, -i) for a in (b, -b)}) == 4
    with pytest.raises(ValueError):
        locate((0, 0, b))


def test_rational_coefficients_and_reject_truncated_singular_output(monkeypatch):
    from types import SimpleNamespace
    from hyperplane_arrangements import _complex_cells as backend

    eq = (x*x + QQ(2)/3*y*y,)
    find = _check(eq, (y,), 2)
    a = QQbar(-QQ(2)/3).sqrt()
    assert find((a, 1, 1)) != find((-a, 1, 1))
    report = SimpleNamespace(stdout="BEGIN u0,u1,u2,a\n1 2\nP\n", stderr="")
    monkeypatch.setattr(backend, "run", lambda *args, **kw: report)
    with pytest.raises(ArithmeticError, match="Singular"):
        backend.complex_cells(R, eq, (), max_cells=10)


def test_intersections_between_orbits_require_matching_conjugates():
    eq = (x*x+1, y*z)
    locate = _check(eq, (), 2)
    assert locate((i, 1, 0)) == locate((i, 0, 1)) != locate((-i, 1, 0))
    _check(eq, (y+z,), 4)
    _check(eq, (y,), 2)
    _check(eq, (y, z), 0)


def test_rational_bridge_and_two_separate_exclusions():
    # A transverse plane connects the two conjugate planes away from x=0.
    eq = ((x+1)*(x*x+y*y),)
    locate = _check(eq, (x,), 1)
    assert locate((i, 1, 1)) == locate((-i, 1, 1))
    locate = _check(eq, (x, y*y+1), 3)
    assert len({locate((s, 1, 1)) for s in (i, -i, -1)}) == 3
    # A reducible intersection is entirely lost under a pair of exclusions
    # although neither one contains it on its own.
    eq = (z * (z-x*y),)
    _check(eq, (x,), 1)
    _check(eq, (y,), 1)
    _check(eq, (x, y), 2)


def test_nonreduced_mixed_dimensions_and_budget():
    # A plane and a transverse line with a common embedded component.
    eq = (x*x*y, x*x*z, x*y*y, x*z*z)
    _check(eq, (), 1)
    _check(eq, (x+y,), 2)
    _check(eq, (x,), 1, budget=1)
    _check(eq, (x, y), 0, budget=1)
    with pytest.raises(ValueError, match="max_cells"):
        _check((x*x+y*y,), (), 1, budget=1)


def test_slicing_skips_exceptional_fibers_and_returns_exact_points():
    eq = (x*x + y**3 - 1,)
    locate = _check(eq, (x-2, y-2, z-2, x-y), 1)
    assert locate((0, 1, 17)) == 0
    for point in ((0, 0, 17), (0, 1, 2), (0, 1), (0, 1, 17.0)):
        with pytest.raises(ValueError):
            locate(point)
    _check((x*z-1, x*x+y*y), (z-2, y-2), 2)


def test_open_empty_and_finite_charts():
    _check((), (x-y, x-z, y-z), 1)
    _check((x, x-1), (), 0)
    U = PolynomialRing(QQ, 1, names=("t",))
    t = U.gen()
    locate = _check(((t**2+1)**2 * t,), (t,), 2, ring=U)
    assert locate((i,)) != locate((-i,))
    _check((), (), 1, ring=PolynomialRing(QQ, "u", 0))


def test_count_only_joins_coprime_orbits_without_slicing(monkeypatch):
    from hyperplane_arrangements import _complex_cells

    def fail(*args):
        pytest.fail("counting should not construct witnesses")

    monkeypatch.setattr(_complex_cells, "_witnesses", fail)
    # Two vertical and three horizontal planes. The forbidden set x+y=0
    # contains none of their intersection lines.
    eq = ((x*x+1)*(y**3-2),)
    assert complex_cells(R, eq, (x+y,), max_cells=5, count_only=True) == 1
    assert complex_cells(R, eq, (x*x+y**3-1,), max_cells=5, count_only=True) == 5
    assert complex_cells(R, (x, x-1), (), max_cells=5, count_only=True) == 0
