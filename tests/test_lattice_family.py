"""Exact specialization and path certificates for one-parameter arrangements."""

from fractions import Fraction

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, GF, I, QQ, QQbar, RDF, RR, SR, PolynomialRing, RealField, Zmod, matrix, matroids

from hyperplane_arrangements import RealizationSpace
from hyperplane_arrangements.lattice_family import LatticeFamily, _detour_height


t = PolynomialRing(QQ, 't').gen()
i = QQbar(I)


def test_moving_pencil():
    family = LatticeFamily([[1, 0], [0, 1], [1, 1], [1, t]])
    assert family.parameter == t
    assert family.rank == 2
    assert set(family.bad_factors) == {t, t - 1}
    assert family.real_walls() == (0, 1)
    path = family.path(-1, 2)
    assert path.field == 'complex' and path.height == 1
    start = path.at(0)
    assert start.mat == family.specialize(-1).mat
    assert path.at(1).mat == family.specialize(2).mat
    assert start.K == QQ
    middle = path.at(Fraction(1, 2))
    assert middle.K == QQbar
    assert middle.mat[3, 1] == (2 + 3 * i) / 4
    assert set(middle.intersection_lattice()) == set(start.intersection_lattice())
    real = family.path(-1, -3, field='real')
    assert real.height == 0 and real.field == 'real'
    assert real.parameter_at(QQ(1) / 2) == -2
    assert real.at(QQ(1) / 2).K == QQ
    assert family.path(-1, -1).height == 0
    with pytest.raises(ValueError, match="wall"):
        family.path(2, -1, field='real')
    with pytest.raises(ValueError, match="endpoint"):
        family.path(0, 2)


def test_poles_and_zero_normals_are_excluded_without_rescaling_the_output():
    data = matrix(t.parent().fraction_field(), [
        [(t - 1)**2 / (t + 2), 0], [0, 1], [1, 1 / t],
    ])
    family = LatticeFamily(data)
    assert family.parameter.parent() == t.parent()
    assert set(family.bad_factors) == {t + 2, t - 1, t}
    for value in (-2, 0, 1):
        with pytest.raises(ValueError, match="forbidden"):
            family.specialize(value)
    assert family.specialize(2).mat == matrix(QQ, [[QQ(1) / 4, 0], [0, 1], [1, QQ(1) / 2]])


def test_sage_one_generator_multivariate_ring_and_fraction_field():
    S = RealizationSpace(matroids.Uniform(2, 4))
    u, = S.ring.gens()
    assert LatticeFamily(S.normals).real_walls() == (0, 1)
    assert _detour_height(S.open_conditions, -1, 2, "complex") == 1
    family = LatticeFamily([[1, 0], [0, 1], [1, 1], [1, 1/u]], parameter=u)
    assert family.real_walls() == (0, 1)
    assert family.specialize(2).mat[3, 1] == QQ(1)/2
    with pytest.raises(ValueError, match="same parameter"):
        LatticeFamily([[1, t], [1, u]])
    x, y = PolynomialRing(QQ, 2, "x").gens()
    with pytest.raises(ValueError):
        LatticeFamily([[1, x], [1, y]])


def test_nonessential_family_uses_common_zeros_in_all_column_charts():
    family = LatticeFamily([
        [1, 0, 0], [0, t, 1], [1, t, 1], [2, t * (t + 1), t + 1],
    ])
    assert family.rank == 2
    assert set(family.bad_factors) == {t - 1, t + 1}
    # The first two columns become dependent at t = 0.
    assert family.specialize(0).mat.rank() == 2
    assert family.path(QQ(-1) / 2, QQ(1) / 2, field='real').height == 0


def test_change_of_one_basis_without_a_drop_in_total_rank():
    rows = list(matrix.identity(QQ, 4).rows()) + [[t, 1, 1, 1]]
    family = LatticeFamily(rows, max_minors=5)
    assert family.rank == 4
    assert family.bad_factors == (t,)
    with pytest.raises(ValueError):
        family.specialize(0)
    with pytest.raises(ValueError, match="max_minors"):
        LatticeFamily(rows, max_minors=4)


def test_tangent_wall_with_irrational_parameter():
    family = LatticeFamily([[1, 0], [1, (t**2 - 2)**2]])
    root = AA(2).sqrt()
    assert family.bad_factors == (t**2 - 2,)
    assert family.real_walls() == (-root, root)
    assert family.specialize(root / 2).K == AA
    with pytest.raises(ValueError):
        family.specialize(root)
    with pytest.raises(ValueError, match="wall"):
        family.path(0, 2, field='real')
    assert family.path(0, 2).height == 1


def test_first_arc_also_obstructed_and_exact_near_miss():
    family = LatticeFamily([[1, 0], [1, t * (4 * t**2 + 1)]])
    assert family.real_walls() == (0,)
    path = family.path(-1, 1)
    assert path.height == 2
    assert path.parameter_at(QQ(1) / 2) == i
    assert _detour_height([t, 4 * t**2 + 1 + QQ(1) / 10**80], -1, 1, 'complex') == 1


def test_algebraic_coefficients_and_complex_endpoints():
    x = PolynomialRing(AA, 'x').gen()
    root = AA(2).sqrt()
    assert _detour_height([(x - root)**2], 2, 1, 'real') is None
    z = PolynomialRing(QQbar, 'z').gen()
    assert _detour_height([z, (z - i * root / 2)**2], -root, root, 'complex') == 2
    assert _detour_height([z, z + QQ(1) / 2], -i, i, 'complex') == 2
    path = LatticeFamily([[1, 0], [1, t]]).path(-i, i)
    assert path.height == 1 and path.at(0).mat[1, 1] == -i
    assert path.parameter_at(QQ(1) / 2).parent() == QQ
    with pytest.raises(ValueError, match="endpoint"):
        _detour_height([z - i], -i, i, 'complex')
    with pytest.raises(ValueError, match="real"):
        _detour_height([], -i, i, 'real')


def test_constant_and_empty_families():
    u = PolynomialRing(QQ, 'u').gen()
    family = LatticeFamily([[1, 2]], parameter=u)
    assert family.parameter == u
    assert family.rank == 1 and family.bad_factors == ()
    assert family.path(-1, 1, field='real').height == 0
    empty = LatticeFamily(matrix(QQ, 0, 3))
    assert empty.rank == 0 and empty.bad_factors == ()
    assert empty.specialize(1).mat.dimensions() == (0, 3)


@pytest.fixture(scope="module")
def single_row_path():
    family = LatticeFamily([[1, t]])
    return family, family.path(0, 1)


def test_invalid_entries_and_arguments(single_row_path):
    u = PolynomialRing(QQ, 'u').gen()
    for rows in ([[t, u]], [[t, 1 / u]], [[1, 0.5]], [[1, RR(2)]],
                 [[0, 0]], [[1, t], [t, t**2]], [[t], [1, 1]]):
        with pytest.raises(ValueError):
            LatticeFamily(rows)
    for parameter in (u, t + 1, 1 / t):
        with pytest.raises(ValueError):
            LatticeFamily([[1, t]], parameter=parameter)
    family, path = single_row_path
    with pytest.raises(ValueError):
        family.path(0, 1, field='invalid')
    for bad_time in (-1, 2, i):
        with pytest.raises(ValueError):
            path.at(bad_time)


@pytest.mark.parametrize("value", [
    0.5, 0.5 + 0j, RDF(0.5), RealField(97)(0.5), GF(11)(1), Zmod(12)(1), SR.var("free_t"),
], ids=["float", "complex", "RDF", "RealField", "GF", "Zmod", "symbolic"])
def test_reject_inexact_and_modular_values(single_row_path, value):
    family, path = single_row_path
    with pytest.raises(ValueError):
        family.path(value, 1)
    with pytest.raises(ValueError):
        family.specialize(value)
    with pytest.raises(ValueError):
        path.at(value)
