"""General-dimensional affine flats, chamber counts and search routines."""

from fractions import Fraction
from itertools import combinations, product
from math import comb
import random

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
    normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 3), (3, 1, 2)]
    offsets = [(F(1),), (F(2),), (F(3),), (F(5),), (F(7),)]  # generic offsets
    N = len(normals)
    expected = sum(comb(N, k) for k in range(0, 4))  # 1 + 5 + 10 + 10 = 26
    assert geometry.chamber_count(normals, offsets) == expected


def test_planar_count_matches_mobius_inversion():
    rng = random.Random(0)
    normals = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for _ in range(40):
        offs = tuple(
            tuple(sorted(set(F(rng.randint(-2, 2)) for _ in range(rng.randint(0, 3)))))
            for _ in normals
        )
        assert geometry.chamber_count(normals, offs) == geometry.mobius_chamber_count(geometry.build_flats(normals, offs), 2)


def test_bounded_and_relative_counts_and_ambient_coefficients():
    point = geometry.chamber_profile([], [])
    assert point.coefficients == (1,) and point.bounded_regions == 1
    space = geometry.chamber_profile([], [], ell=3)
    assert space.coefficients == (1, 0, 0, 0)
    assert (space.rank, space.regions, space.bounded_regions, space.relatively_bounded_regions) == (0, 1, 0, 1)
    # Three distinct points on a line times a lineality space.
    slab = geometry.chamber_profile([(F(-1, 3), 0), (2, 0)], [[0, 1], [-6, 4]])
    assert slab.coefficients == (1, -3, 0) and slab.rank == 1
    assert (slab.regions, slab.bounded_regions, slab.relatively_bounded_regions) == (4, 0, 2)
    triangle = geometry.chamber_profile([(1, 0), (0, 1), (1, 1)], [[0], [0], [1]])
    assert triangle.coefficients == (1, -3, 3)
    assert triangle.regions == 7 and triangle.bounded_regions == 1
    with pytest.raises(ValueError):
        geometry.chamber_profile([(1, 0)], [[1]], ell=3)
    with pytest.raises(ValueError):
        geometry.chamber_profile([], [], ell=-1)


def test_integer_restriction_matches_affine_flats_and_mobius():
    rng = random.Random(7156)
    for d in range(1, 7):
        for _ in range(6):
            normals = [(1, *(rng.randrange(-2, 3) for _ in range(d-1))) for _ in range(4)]
            offsets = [[F(rng.randrange(-3, 4), rng.randrange(1, 4))] for _ in normals]
            normals.append(tuple(-3*x for x in normals[0]))
            offsets.append([-3*offsets[0][0], 10])
            profile = geometry.chamber_profile(iter(normals), map(iter, offsets))
            flats = geometry.build_flats(normals, offsets)
            assert profile.regions == geometry.mobius_chamber_count(flats, d)
            assert profile.rank == max(flat.rank for flat in flats)
            # Check each coefficient using the separate insertion algorithm.
            coeff = [0] * (d + 1)
            for key, w in geometry._weighted_flats(normals, offsets, d).items():
                coeff[len(key)] += w
            assert tuple(coeff) == profile.coefficients


def test_generic_planes_and_large_rotated_product():
    # Vandermonde rows with a right-hand side of the next degree.
    rows = [(1, i, i*i) for i in range(30)]
    p = geometry.chamber_profile(rows, [(i**3,) for i in range(30)])
    assert p.coefficients == tuple((-1)**k * comb(30, k) for k in range(4))
    assert p.bounded_regions == comb(29, 3)
    # Invertible change of coordinates hides the 18 independent factors.
    d = 18
    rows = [tuple(1 + int(i == j) for j in range(d)) for i in range(d)]
    profile = geometry.chamber_profile(rows, [(-1, 0, 1)] * d)
    assert profile.coefficients == tuple((-3)**k * comb(d, k) for k in range(d+1))
    assert profile.regions == 4**d and profile.bounded_regions == 2**d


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
        native = to_sage_affine(normals, offsets)
        profile = geometry.chamber_profile(normals, offsets)
        assert profile.regions == native.n_regions()
        assert profile.coefficients == tuple(reversed(native.characteristic_polynomial().list()))
        assert profile.bounded_regions == native.n_bounded_regions()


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


@pytest.mark.parametrize("pinned", [False, True])
def test_pool_bitmasks_match_every_assignment_and_all_ties(pinned):
    pool = [F(1, 2), F(-1, 3), F(0)]
    rows = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1), (1, -1, 0)]
    counts = [2, 1, 2, 1, 1, 0]
    choices = [list(combinations(pool, m)) for m in counts]
    if pinned:
        choices[0] = [g for g in choices[0] if 0 in g]
    expected = [(geometry.chamber_count(rows, off), off) for off in product(*choices)]
    assert list(mrnd._pool_arrangements(rows, choices)) == expected
    minimum = min(r for r, _ in expected)
    winners = [off for r, off in expected if r == minimum]
    answers = mrnd.search_offset_pool(rows, counts, pool=pool + pool, pin_origin=pinned,
                                      all_minimizers=True)
    assert [s.offsets_by_dir for s in answers] == winners
    assert mrnd.search_offset_pool(rows, counts, pool=pool, pin_origin=pinned) == answers[:1]


def test_pool_direct_fallback_and_no_active_direction(monkeypatch):
    assert mrnd.search_offset_pool([], [], pool=[])[0].regions == 1
    assert mrnd.search_offset_pool([(1,)], [0], pool=[])[0].offsets_by_dir == ((),)
    rows = [(1, 0), (0, 1), (1, -1)]
    opts = dict(pool=[F(1, 5), F(2, 5), F(-1, 5)], all_minimizers=True)
    expected = mrnd.search_offset_pool(rows, [1, 2, 2], **opts)

    def too_large(*args):
        raise mrnd._TableLimit("simulate an oversized precomputation")

    monkeypatch.setattr(mrnd, "_pool_masks", too_large)
    assert mrnd.search_offset_pool(rows, [1, 2, 2], **opts) == expected


def test_few_configurations_with_many_circuits_skip_the_table(monkeypatch):
    def unexpected(*args):
        pytest.fail("a three-configuration pool needs no circuit table")

    monkeypatch.setattr(mrnd, "_pool_masks", unexpected)
    rows = [(1, i) for i in range(100)]
    m = [2] + [3]*99
    best, = mrnd.search_offset_pool(rows, m, pool=range(3), all_minimizers=True)
    assert best.offsets_by_dir[0] == (0, 2)
    assert best.regions == geometry.chamber_count(rows, best.offsets_by_dir) == 25198


@pytest.mark.parametrize("m,pin", [((5, 1, 1), True), ((1, 4, 1), False), ((1, 1, 5), True)])
def test_eliminated_parallel_family_preserves_every_tie_in_order(m, pin):
    rows = [(1, 0), (0, 1), (1, -2)]
    pool = [4, 0, 6, -1, 3, 7, -2, -5, 8, 2]
    options = [list(combinations(pool, k)) for k in m]
    if pin:
        options[0] = [group for group in options[0] if 0 in group]

    # Independent planar oracle. Every concurrent triple saves one chamber.
    def hits(groups):
        xs, ys, levels = groups
        return sum(x-2*y in levels for x, y in product(xs, ys))

    best = max(map(hits, product(*options)))
    expected = [groups for groups in product(*options) if hits(groups) == best]
    solutions = mrnd.search_offset_pool(rows, m, pool=pool, pin_origin=pin, all_minimizers=True)
    assert [s.offsets_by_dir for s in solutions] == expected
    assert mrnd.search_offset_pool(rows, m, pool=pool, pin_origin=pin) == solutions[:1]
    assert solutions[0].regions == geometry.chamber_count(rows, expected[0])


def test_billions_of_pool_assignments_without_materializing_the_largest_family():
    rows = [(1, 0), (0, 1), (1, 1)]
    counts = (1, 12, 2)
    size = 24 * comb(24, 12) * comb(24, 2)
    best, = mrnd.search_offset_pool(rows, counts, pool=range(24), max_configs=size)
    assert best.regions == bounds.minchamber_n3(counts) == 52
    assert best.offsets_by_dir == ((0,), tuple(range(12)), (0, 1))
    with pytest.raises(ValueError, match="exceed"):
        mrnd.search_offset_pool(rows, counts, pool=range(24), max_configs=size-1)
    with pytest.raises(ValueError, match="max_configs"):
        mrnd.search_offset_pool(rows, counts, pool=range(24), max_configs=True)


def test_new_wall_through_existing_line_and_vertex_replaces_weights():
    rows = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1)]
    offsets = [(0,)] * 5
    weights = geometry._weighted_flats(rows, offsets, 3)
    assert [w for k, w in weights.items() if len(k) == 3] == [-4]
    assert sorted(w for k, w in weights.items() if len(k) == 2) == [1]*4 + [2]*2
    flats = geometry.build_flats(rows, offsets)
    assert geometry.mobius_chamber_count(reversed(flats)) == geometry.chamber_count(rows, offsets) == 18
    with pytest.raises(ValueError, match="dimension"):
        geometry.mobius_chamber_count(flats, 2)
    with pytest.raises(ValueError, match="duplicate"):
        geometry.mobius_chamber_count(flats + flats[:1])
    for incomplete in ([], flats[1:]):
        with pytest.raises(ValueError, match="ambient"):
            geometry.mobius_chamber_count(incomplete, 3)


def test_product_of_two_planar_circuits_uses_both_sum_tables(monkeypatch):
    # Independent non-coordinate planes, with six directions in dimension four.
    rows = [(1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1),
            (1, 0, -1, 0), (0, 1, 0, -1), (1, 1, -1, -1)]
    m = 100
    hits = m*(m+1)//2
    single = (1, -3*m, 3*m*m - hits)

    def unexpected(*args):
        pytest.fail("a product of circuits needs no four-dimensional recursion")

    monkeypatch.setattr(geometry, "_characteristic", unexpected)
    profile = geometry.chamber_profile(rows, [range(m)] * 6)
    assert profile.regions == sum(map(abs, single))**2
    assert profile.bounded_regions == sum(single)**2


def test_exact_incidence_rejects_implicit_binary_roundoff():
    rows = [(1, 0), (0, 1), (1, 1)]
    offsets = [[F(1, 10)], [F(1, 5)], [F(3, 10)]]
    assert geometry.chamber_count(rows, offsets) == 6
    assert geometry.intersection_multiplicities(iter(rows), iter(offsets)) == {3: 1}
    for value in (True, 0.1):
        with pytest.raises(TypeError, match="exact rational"):
            geometry.chamber_count(rows, [[value], *offsets[1:]])


def test_numpy_exact_scalars():
    np = pytest.importorskip("numpy")
    assert geometry.as_fraction(np.int64(3)) == 3
    for value in (np.float32(0.1), np.float64(0.1)):
        with pytest.raises(TypeError, match="exact rational"):
            geometry.as_fraction(value)


def test_sage_exact_scalars():
    require_sage()
    from sage.all import QQ, RDF, RR

    assert geometry.as_fraction(QQ(3)/5) == F(3, 5)
    for field in (RDF, RR):
        with pytest.raises(TypeError, match="exact rational"):
            geometry.as_fraction(field(0.1))


def test_default_seeds_extend_beyond_small_boxes_but_explicit_caps_hold():
    normals = [(1, 0), (0, 1)]
    sol = mrnd.solve_minimal_nd(normals, [14, 1])
    assert sol.regions == geometry.chamber_count(sol.normals, sol.offsets_by_dir) == 30
    assert len(sol.offsets_by_dir[0]) == 14
    with pytest.raises(RuntimeError, match="max_seed_radius"):
        mrnd.solve_minimal_nd(normals, [2, 1], max_seed_radius=0)
    with pytest.raises(ValueError, match="max_seed_radius"):
        mrnd.solve_minimal_nd(normals, [2, 1], max_seed_radius=True)
