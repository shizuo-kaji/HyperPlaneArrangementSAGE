"""Independent checks of marked projective realization spaces in Sage."""
from fractions import Fraction
from itertools import combinations

import pytest

from conftest import require_sage

require_sage()

from sage.all import (
    AA, CLF, GF, QQ, QQbar, RDF, RLF, SR, Matroid, Poset, Posets, QuadraticField,
    infinity, matrix, matroids,
)

from hyperplane_arrangements import HyperplaneArrangement as HA, RealizationSpace, library


def _bases(A):
    r = A.mat.rank()
    return {subset for subset in combinations(range(A.num_planes), r)
            if A.mat.matrix_from_rows(subset).rank() == r}


def test_four_input_formats_for_four_points_on_a_projective_line():
    A = HA([[2, 0], [0, -3], [-4, -4], [5, 10]], multiplicity=[2, 1, 3, 1])
    space = RealizationSpace(A)
    t, = space.ring.gens()
    assert space.labels == (0, 1, 2, 3)
    assert space.basis == (0, 1)
    assert space.equations == ()
    assert set(space.open_conditions) == {t, t-1}
    assert space.coordinates(A) == (2,)

    # All sources give the same marked chart. Exercise its arithmetic once.
    uniform = matroids.Uniform(2, 4)
    for source in (A.intersection_lattice(), uniform, uniform.lattice_of_flats()):
        other = RealizationSpace(source)
        assert other.labels == space.labels and other.basis == space.basis
        assert other.normals == space.normals
        assert other.equations == space.equations
        assert set(other.open_conditions) == set(space.open_conditions)
        assert other.coordinates(A) == (2,)

    assert space.dimension() == 1
    assert space.real_intervals() == ((-infinity, 0), (0, 1), (1, infinity))
    root = AA(2).sqrt()
    assert space.coordinates(space.specialize(root)) == (root,)
    family = space.as_family()
    assert family.real_walls() == (0, 1)
    assert family.specialize(-3).mat == space.specialize(-3).mat
    assert space.tangent_dimension([2]) == 1
    B = space.specialize([Fraction(-1, 3)])
    assert B.multiplicity is None
    assert B.mat == matrix(QQ, [[1, 0], [0, 1], [1, 1], [1, -QQ(1)/3]])
    assert space.coordinates(B) == (-QQ(1)/3,)
    with pytest.raises(ValueError, match="positive-dimensional"):
        space.points()
    for v in (0, 1):
        with pytest.raises(ValueError, match="open"):
            space.specialize([v])
    for v in (0.5, GF(3)(2), RDF(3)):
        with pytest.raises(ValueError, match="exact"):
            space.specialize([v])


def test_ground_set_labels_and_nonstandard_marked_basis():
    M = Matroid(groundset='wxyz', bases=['wxy', 'wxz', 'wyz', 'xyz'])
    S = RealizationSpace(M.lattice_of_flats(), order='zxyw', basis='wzy')
    assert S.labels == tuple('zxyw') and S.basis == tuple('wzy')
    assert S.dimension() == 0 and S.points() == ((),)
    assert S.specialize().mat == matrix(QQ, [[0, 1, 0], [1, 1, 1], [0, 0, 1], [1, 0, 0]])
    assert RealizationSpace(Posets.BooleanLattice(4)).dimension() == 0
    with pytest.raises(ValueError, match="order"):
        RealizationSpace(M, order='xxyz')
    with pytest.raises(ValueError, match="basis"):
        RealizationSpace(M, basis='xxz')


def test_no_projective_frame_and_disconnected_nonessential_arrangements():
    pencil = matrix(QQ, [[1, 0], [0, 1], [1, 1], [1, -1]])
    near = HA(pencil.block_sum(matrix.identity(QQ, 1)))
    space = near.lattice_realization_space()
    assert space.dimension() == near.realization_tangent_dimension() == 1
    prod = pencil.block_sum(matrix(QQ, [[1, 0], [0, 1], [1, 1], [1, 3]]))
    A = HA(prod.augment(matrix(QQ, 8, 2)))
    B = HA(A.mat.matrix_from_columns([4, 0, 5, 2, 3, 1]))
    space = A.lattice_realization_space()
    assert space.rank == 4 and space.ambient_dimension == 6
    assert space.coordinates(B) == space.coordinates(A) == (-1, 3)
    assert space.dimension() == space.tangent_dimension((-1, 3)) == 2
    assert space.specialize((-1, 3)).mat == A.mat
    assert RealizationSpace(A.intersection_lattice()).ambient_dimension == 4


def test_projective_gauge_is_unique_up_to_row_scaling_and_gl():
    rows = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
                       [1, 2, 3], [3, 1, 4]])
    A = HA(rows)
    B = HA(matrix.diagonal(QQ, [3, -2, 1, -1, 4, -9]) * rows
           * matrix(QQ, [[0, 3, 1], [1, 0, 0], [0, -2, 1]]))
    bases = _bases(A)
    dimension = A.realization_tangent_dimension()
    for basis in ((0, 1, 2), (5, 0, 2), (4, 2, 1)):
        S = A.lattice_realization_space(basis=basis)
        point = S.coordinates(B)
        assert S.coordinates(A) == point
        assert _bases(S.specialize(point)) == bases
        assert S.tangent_dimension(point) == dimension


def test_characteristic_and_number_of_rational_points_are_distinct():
    L = matroids.catalog.Fano().lattice_of_flats()
    for field in (QQ, GF(3)):
        S = RealizationSpace(L, base_field=field)
        assert S.dimension() == -1 and not S.points() and not S.components()
        with pytest.raises(ValueError, match="incidence"):
            S.specialize()
    F = RealizationSpace(L, base_field=GF(2))
    assert F.dimension() == F.tangent_dimension() == 0
    assert F.points() == ((),)
    realization = F.specialize()
    assert realization.K == GF(2)
    assert realization.lattice_realization_space().base_field == GF(2)
    S = RealizationSpace(matroids.Uniform(3, 5), base_field=GF(2))
    assert S.dimension() == 2 and not S.points()
    assert len(S.points(GF(4, 'a'))) == 2
    assert len(S.points(GF(8, 'b'))) == 30
    with pytest.raises(ValueError, match="max_candidates"):
        S.points(GF(8, 'b'), max_candidates=48)
    with pytest.raises(ValueError, match="compatible"):
        S.points(QQ)


def test_eight_point_lattice_has_two_conjugate_marked_realizations():
    reduction = HA([[1, i, j] for i in range(3) for j in range(3) if i or j], base_field=GF(3))
    lattice = reduction.intersection_lattice()
    S = RealizationSpace(lattice)
    t, = S.ring.gens()
    assert S.equations == (t*t - t + 1,)
    assert S.dimension() == 0
    with pytest.raises(ValueError, match="open parameter"):
        S.real_intervals()
    assert len(S.components()) == 1 and not S.points(QQ) and not S.points(AA)
    points = S.points()
    assert len(points) == 2 and points[0][0].conjugate() == points[1][0]
    raw = RealizationSpace(lattice, simplify=False)
    assert raw.ring.ngens() == 6 and raw.dimension() == 0
    assert not raw.points(QQ) and not raw.points(AA)
    assert {S.coordinates(raw.specialize(p)) for p in raw.points()} == set(points)
    orbit, = S.projective_orbits()
    assert set(orbit) == set(points)
    bases = _bases(reduction)
    for p in points:
        B = S.specialize(p)
        assert B.K == QQbar and S.coordinates(B) == p
        assert _bases(B) == bases
        assert S.tangent_dimension(p) == 0
    # The reduction has a double root in characteristic three.
    F = reduction.lattice_realization_space()
    assert F.dimension() == 0
    assert F.points() == ((GF(3)(2),),)
    assert F.tangent_dimension(F.coordinates(reduction)) == 1
    u, = F.ring.gens()
    assert (u + 1)**2 in F.closure_ideal and u + 1 not in F.closure_ideal
    prime, = F.components()
    assert u + 1 in prime
    split = RealizationSpace(lattice, base_field=GF(7))
    assert len(split.components()) == len(split.points()) == 2
    with pytest.raises(ValueError, match="open parameter"):
        S.as_family()


def test_incidence_obstructions_without_an_input_realization():
    assert RealizationSpace(matroids.catalog.Pappus()).dimension() == 2
    for M in (matroids.catalog.NonPappus(), matroids.catalog.Vamos()):
        S = RealizationSpace(M)
        assert S.dimension() == -1
        assert S.points() == S.components() == ()


def test_projective_orbits_of_four_points_match_the_six_cross_ratios():
    S = RealizationSpace(matroids.Uniform(2, 4), base_field=GF(11))
    assert len(set(S.automorphisms())) == 24
    orbits = S.projective_orbits()
    assert sorted(map(len, orbits)) == [3, 6]
    for orbit in orbits:
        t, = orbit[0]
        assert {x for x, in orbit} == {t, 1/t, 1-t, 1/(1-t), (t-1)/t, t/(t-1)}
    with pytest.raises(ValueError, match="max_permutations"):
        S.projective_orbits(max_permutations=23)


def test_saturation_and_elimination_preserve_the_open_scheme():
    A = library.exceptional_coxeter("H3")
    S = A.lattice_realization_space()
    assert S.ring.ngens() == 1
    assert len(S.points(AA)) == len(S.points()) == 2
    assert len(S.components()) == 1
    assert S.dimension() == S.tangent_dimension(S.coordinates(A)) == 0
    # The raw equations are allowed to have spurious boundary solutions.
    A = library.type_B(3)
    raw = A.lattice_realization_space(simplify=False)
    S = A.lattice_realization_space()
    assert S.ring.ngens() == 0 and raw.ring.ngens() > 0
    assert raw.dimension() == S.dimension() == 0
    point, = raw.points(QQ)
    assert point == raw.coordinates(A)
    assert _bases(raw.specialize(point)) == _bases(S.specialize())
    with pytest.raises(ValueError):
        S.coordinates(HA([[1, i, i*i] for i in range(9)]))


@pytest.mark.parametrize("n", [0, 1, 4])
def test_empty_lattice_in_remembered_ambient_space(n):
    A = HA(matrix(QQ, 0, n))
    S = A.lattice_realization_space()
    assert S.points() == ((),)
    assert S.coordinates(A) == ()
    assert S.dimension() == S.tangent_dimension() == 0
    assert S.specialize().mat.dimensions() == (0, n)


def test_invalid_lattices_fields_or_limits():
    for L in (Poset(([1, 2], [])), Posets.ChainPoset(3)):
        with pytest.raises(ValueError, match="geometric"):
            RealizationSpace(L)
    with pytest.raises(ValueError, match="simple"):
        RealizationSpace(matroids.Uniform(1, 3))
    with pytest.raises(ValueError, match="exact"):
        RealizationSpace(HA(matrix(RDF, [[1, 0]])))
    with pytest.raises(ValueError, match="prime field"):
        RealizationSpace(matroids.Uniform(2, 4), base_field=GF(4, 'a'))
    with pytest.raises(ValueError, match="max_minors"):
        RealizationSpace(matroids.Uniform(4, 8), max_minors=69)
    with pytest.raises(ValueError, match="coordinates"):
        RealizationSpace(matroids.Uniform(2, 4)).specialize([])


def test_exact_zero_tests_and_enumeration_fields_checked_before_shortcuts():
    S = RealizationSpace(matroids.Uniform(2, 4))
    for value in (SR.var("t"), SR(2).sqrt(), RLF(2), CLF(2)):
        with pytest.raises(ValueError, match="exact"):
            S.specialize(value)
        with pytest.raises(ValueError, match="exact"):
            S.tangent_dimension([value])
    for simplify in (False, True):
        rigid = RealizationSpace(matroids.catalog.NonFano(), simplify=simplify)
        with pytest.raises(ValueError, match="characteristic zero"):
            rigid.points(QuadraticField(2))
        finite = RealizationSpace(matroids.catalog.Fano(), base_field=GF(2), simplify=simplify)
        with pytest.raises(ValueError, match="finite field"):
            finite.points(GF(2)["t"].fraction_field())
