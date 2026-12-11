"""General-dimensional affine flats, chamber counts and search routines."""

from fractions import Fraction

import pytest

from conftest import require_sage
from hyperplane_arrangements import minimal_region as mr
from hyperplane_arrangements import minimal_region_nd as mrnd
from hyperplane_arrangements import chamber_bounds as bounds, chambers as geometry


F = Fraction


# --------------------------------------------------------------------------- #
# Affine chamber counting
# --------------------------------------------------------------------------- #

def test_region_count_known_values():
    rc = geometry.chamber_count
    assert rc([], []) == 1
    # boolean R^3
    assert rc([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [[F(0)], [F(0)], [F(0)]]) == 8
    # three planes with independent normals always meet at one point -> 8
    assert rc([(1, 0, 0), (0, 1, 0), (1, 1, 1)], [[F(0)], [F(0)], [F(0)]]) == 8
    # two parallel x-planes (3 slabs) times one y-cut (2) = 6
    assert rc([(1, 0, 0), (0, 1, 0)], [[F(0), F(1)], [F(0)]]) == 6
    # boolean R^4 = 16
    assert rc([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)],
              [[F(0)]] * 4) == 16


def test_region_count_generic_position_r3():
    # N planes in general position in R^ell: sum_{k<=ell} C(N, k)
    from math import comb
    normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 3), (3, 1, 2)]
    offsets = [(F(1),), (F(2),), (F(3),), (F(5),), (F(7),)]  # generic offsets
    N = len(normals)
    expected = sum(comb(N, k) for k in range(0, 4))  # 1 + 5 + 10 + 10 = 26
    assert geometry.chamber_count(normals, offsets) == expected


def test_planar_count_matches_mobius_inversion():
    import random
    random.seed(0)
    normals = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for _ in range(40):
        offs = tuple(
            tuple(sorted(set(F(random.randint(-2, 2)) for _ in range(random.randint(0, 3)))))
            for _ in normals
        )
        assert geometry.chamber_count(normals, offs) == geometry.mobius_chamber_count(geometry.build_flats(normals, offs), 2)


# --------------------------------------------------------------------------- #
# Solver: ell=2 regression
# --------------------------------------------------------------------------- #

def test_minchamber_nd_matches_closed_forms():
    assert mrnd.solve_minimal_nd([(1, 0), (0, 1)], [3, 4]).regions == bounds.minchamber_n2((3, 4))
    for m in ([2, 3, 2], [3, 3, 3], [4, 2, 1]):
        assert mrnd.solve_minimal_nd([(1, 0), (0, 1), (1, 1)], m).regions == bounds.minchamber_n3(m)


def test_minchamber_nd_matches_2d_solver():
    def full2(normals, m):
        res = mr.GreedyCutAllSolver(list(normals), list(m)).solve_all()
        t = sorted(m)
        return next(s for c, s in res.items() if sorted(c) == t).regions

    for normals, m in [
        ([(1, 0), (0, 1)], [3, 4]),
        ([(1, 0), (0, 1), (1, 1)], [2, 2, 2]),
        ([(1, 0), (0, 1), (1, 1), (1, -1)], [2, 2, 1, 1]),
    ]:
        assert mrnd.solve_minimal_nd(normals, m).regions == full2(normals, m)


def test_full_rank_required():
    # directions spanning only a 2-plane inside R^3 -> degenerate, must raise
    with pytest.raises(ValueError):
        mrnd.GreedyCutAllSolverND([(1, 0, 0), (0, 1, 0), (1, 1, 0)], [1, 1, 1])


# --------------------------------------------------------------------------- #
# Solver vs exhaustive oracle (small ell=3 instances)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("normals,m", [
    ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [1, 1, 1]),
    ([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)], [1, 1, 1, 1]),
    ([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)], [1, 1, 1, 1]),
    ([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, -1, 0)], [1, 1, 1, 1, 1]),
])
def test_greedy_matches_exhaustive_ell3(normals, m):
    witness, = mrnd.search_offset_pool(iter(normals), iter(m))
    assert mrnd.solve_minimal_nd(iter(normals), iter(m)).regions == witness.regions


# --------------------------------------------------------------------------- #
# Sage cross-checks
# --------------------------------------------------------------------------- #

def test_region_count_matches_sage():
    require_sage()
    from hyperplane_arrangements.affine import to_sage_affine
    cases = [
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)], [[F(0)], [F(0)], [F(0)], [F(-1)]]),
        ([(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1)], [[F(0), F(2)], [F(0)], [F(1)], [F(0), F(3)]]),
        ([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 1, 1)],
         [[F(0)], [F(1)], [F(2)], [F(3)], [F(0)]]),
    ]
    for normals, offsets in cases:
        assert geometry.chamber_count(normals, offsets) == \
            to_sage_affine(normals, offsets).n_regions()


def test_cone_roundtrip_and_chamber():
    require_sage()
    from hyperplane_arrangements.affine import to_sage_affine
    from hyperplane_arrangements import HyperplaneArrangement as HA

    normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    m = [2, 1, 1, 1]
    sol = mrnd.solve_minimal_nd(normals, m)
    A_min = HA.cone(sol.normals, sol.offsets_by_dir)

    # cone round-trips through restriction to its infinity wall
    P = A_min.restriction(0)
    recov = sorted(geometry.normalize_normal(tuple(int(x) for x in r)) for r in P.mat.rows())
    orig = sorted(geometry.normalize_normal(n) for n in normals)
    assert recov == orig
    assert sum(int(x) for x in P.multiplicity) == sum(m)

    # chamber(c(B)) = 2 r(B) = Sage n_regions(A_min)
    r = geometry.chamber_count(sol.normals, sol.offsets_by_dir)
    assert r == to_sage_affine(sol.normals, sol.offsets_by_dir).n_regions()
    assert int(A_min.n_regions()) == 2 * r


def test_minimal_arrangement_end_to_end():
    require_sage()
    from hyperplane_arrangements import HyperplaneArrangement as HA

    normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    m = [2, 1, 1, 1]
    Bmin = mrnd.solve_minimal_nd(normals, m)
    A_min = HA.cone(Bmin.normals, Bmin.offsets_by_dir)

    # A_min is minimal
    res = A_min.search_restriction()
    assert res.matches_input is True
    assert res.cone.n_regions() == 2 * Bmin.regions

    # a generic cone with the same (P, m) is NOT minimal (more chambers)
    A_gen = HA.cone(
        normals, [[F(0), F(7)], [F(0)], [F(0)], [F(13)]]
    )
    res2 = A_gen.search_restriction()
    assert res2.matches_input is False
    assert int(A_gen.n_regions()) > res2.cone.n_regions()


def test_repeated_and_rescaled_rational_planes_define_the_same_flats():
    normals = [(F(1, 2), 0, 0), (-2, 0, 0), (0, 1, 0)]
    offsets = [[F(1, 2), F(1, 2)], [-2], [0]]
    flats = geometry.build_flats(normals, offsets)
    assert len(flats) == 4
    assert sorted(f.rank for f in flats) == [0, 1, 1, 2]
    assert geometry.mobius_chamber_count(list(reversed(flats)), 3) == 4
    assert geometry.chamber_count(normals, offsets) == 4
    for flat in flats:
        assert len(flat.hull) == 3 - flat.rank
        for row in flat.key:
            assert sum(x*y for x, y in zip(row, flat.witness)) == row[-1]
            assert all(sum(x*y for x, y in zip(row, v)) == 0 for v in flat.hull)


@pytest.mark.parametrize("normals, offsets", [
    ([(1, 0)], []), ([], [[0]]), ([(1,), (0, 1)], [[0], [0]]),
    ([(0, 0)], [[0]])
])
def test_region_counts_reject_inconsistent_equations(normals, offsets):
    with pytest.raises(ValueError):
        geometry.chamber_count(normals, offsets)


def test_pool_minimum_can_exclude_zero_in_the_first_direction():
    normals = [(1, 0), (0, 1), (1, -2)]
    counts = (1, 2, 2)
    # Verify the witness using the independent planar chamber count.
    sol, = mrnd.search_offset_pool(normals, counts, pool=(0, 1, 2))
    assert sol.regions == 12 == geometry.chamber_count(sol.normals, sol.offsets_by_dir)
    assert 0 not in sol.offsets_by_dir[0]
    assert mrnd.search_offset_pool(normals, counts, pool=(0, 1, 2), pin_origin=True)[0].regions == 13
    solutions = mrnd.search_offset_pool(normals, counts, pool=(0, 1, 2), all_minimizers=True)
    assert sol in solutions and all(s.regions == 12 for s in solutions)


def test_exact_pool_distinctness_limits_and_zero_multiplicities():
    half = F(1, 2)
    witness, = mrnd.search_offset_pool(
        [(1, 0), (0, 1)], [0, 2], pool=(0, half, half), pin_origin=True)
    assert witness.regions == 3 and witness.offsets_by_dir == ((), (0, half))
    assert mrnd.solve_minimal_nd([(1, 0), (0, 1)], [0, 0]).regions == 1
    with pytest.raises(ValueError, match="exceed"):
        mrnd.search_offset_pool([(1,)], [30], pool=range(60), max_configs=10)
    for count in (-1, F(1, 2)):
        with pytest.raises(ValueError, match="multiplicity"):
            geometry.merge_normals([(1,)], [count])


def test_rational_directions_in_minimum_search():
    assert geometry.normalize_normal((F(-1, 2), F(1, 3))) == (3, -2)
    solver = mrnd.GreedyCutAllSolverND([(F(-1, 2), F(1, 3)), (0, 1)], (2, 2))
    assert solver.solve_all()[(2, 2)].regions == 9
