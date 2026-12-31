"""Unrestricted real-offset certificates and attainable chamber counts."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod
import random

import pytest

from conftest import require_sage
from hyperplane_arrangements.chamber_bounds import (
    circuit_capacity, minchamber_n3, restriction_chamber_bound, subset_sum_capacity,
    triple_capacity,
)
from hyperplane_arrangements.chambers import build_flats, chamber_count, mobius_chamber_count
from hyperplane_arrangements.minimal_region_nd import (
    search_offset_pool, search_offset_space, two_plane_circuit_minima,
)


CUBE = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
OBLIQUE = [(1, 0), (0, 1), (1, 2), (2, 1)]


def check_witnesses(report, counts):
    for sol in report.witnesses:
        assert [len(set(g)) for g in sol.offsets_by_dir] == list(counts)
        assert all(isinstance(c, F) for g in sol.offsets_by_dir for c in g)
        assert sol.regions == chamber_count(sol.normals, sol.offsets_by_dir)


def test_default_pool_misses_the_unrestricted_minimum():
    normals = [(1, 0), (0, 1), (7, 8)]
    m = [2, 2, 2]
    # At most one of the four possible grid points has 7x+8y in 0..6.
    assert search_offset_pool(normals, m)[0].regions == 18
    report = search_offset_space(normals, m)
    assert report.status == "optimal" and report.nodes == 0
    assert report.exact_minimum == minchamber_n3(m) == 16
    assert report.spectrum is None
    check_witnesses(report, m)


def test_single_circuit_capacity_against_product_of_chains():
    for m in [(2, 2, 2), (1, 2, 3, 7), (2, 3, 3, 4), (2, 2, 3, 3, 3)]:
        freq = [0] * (1 + sum(a-1 for a in m))
        for assignment in product(*map(range, m)):
            freq[sum(assignment)] += 1
        assert circuit_capacity(iter(m)) == max(freq)
    assert circuit_capacity([4, 3, 2]) == triple_capacity(2, 3, 4)
    n = 10**8
    assert circuit_capacity([n]*4) == (2*n**3 + n)//3
    with pytest.raises(ValueError):
        circuit_capacity((2, 2))


def test_subset_sum_capacity_for_every_small_repetition_pattern():
    # Vary the order of the gap sizes relative to their repetition counts.
    # Every optimizing choice 1,...,s is present in this integer grid.
    best = {}
    for n in range(8):
        for gaps in combinations_with_replacement(range(1, 8), n):
            p = tuple(sorted(Counter(gaps).values()))
            frequencies = Counter(map(sum, product(*((0, u) for u in gaps))))
            best[p] = max(best.get(p, 0), max(frequencies.values()))
    for shape, value in best.items():
        assert subset_sum_capacity(iter(shape)) == value
    with pytest.raises(ValueError, match="multiplicity"):
        subset_sum_capacity([1, 0, 2])


@pytest.mark.parametrize("d,k", [(2, 2), (3, 1), (3, 2), (4, 1), (4, 3), (5, 2), (50, 2)])
def test_cube_cut_by_k_parallel_planes(d, k):
    axes = [tuple(int(i == j) for j in range(d)) for i in range(d)]
    # Unequal coefficients force the construction to use the dependency.
    normals = axes + [tuple((-1)**j * (j+1) for j in range(d))]
    counts = [2] * d + [k]
    levels = sorted((comb(d, j) for j in range(d+1)), reverse=True)
    expected = 3**d * (k+1) - 2**d * k - sum(levels[:k])
    report = search_offset_space(normals, counts, max_nodes=0)
    assert report.exact_minimum == restriction_chamber_bound(normals, counts) == expected
    check_witnesses(report, counts)


def test_cube_spectrum_has_a_hole():
    report = search_offset_space(CUBE, [2]*4, spectrum=True)
    assert report.status == "complete"
    # A plane can contain at most three cube vertices. If it does, all
    # three spacings are equal and the four level sizes are 1,3,3,1.
    # Two parallel planes can therefore hit 6 vertices but never exactly 5.
    assert report.spectrum == (59, 61, 62, 63, 64, 65)
    assert report.exact_minimum == 59
    check_witnesses(report, [2]*4)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8, 9, 50, 51])
def test_catalan_gap_for_two_planes_per_direction(n):
    # Nonessential, nonunit relation coefficients, mixed signs and scales.
    axes = [tuple((-1)**j * (j+1) * int(i == j) for i in range(n)) for j in range(n-1)]
    rows = [tuple(F((-1)**j, j+1) for j in range(n-1)) + (0,)] + axes
    first, second = two_plane_circuit_minima(iter(rows))
    assert first == search_offset_space(rows, [2]*n).solution
    m = n//2
    assert second.regions - first.regions == comb(2*m, m) // (m+1)
    for sol in (first, second):
        assert all(len(g) == 2 and g[0] < g[1] for g in sol.offsets_by_dir)
        assert chamber_count(sol.normals, sol.offsets_by_dir) == sol.regions
    if n <= 5:
        spectrum = search_offset_space(rows, [2]*n, spectrum=True).spectrum
        assert spectrum[:2] == (first.regions, second.regions)
        for sol in (first, second):
            flats = build_flats(sol.normals, sol.offsets_by_dir)
            assert mobius_chamber_count(flats) == sol.regions


@pytest.mark.parametrize("rows", [[], [(1, 0), (0, 1)], CUBE[:3], CUBE + [(1, 2, 3)],
                                  CUBE + [(-2, 0, 0)], CUBE[:3] + [(1, 1, 0)]])
def test_catalan_construction_requires_one_circuit(rows):
    with pytest.raises(ValueError, match="single circuit"):
        two_plane_circuit_minima(rows)


@pytest.mark.parametrize("n,hits", [
    (6, [*range(13), 14, 15, 20]),
    (7, [*range(19), 20, 21, 22, 24, 26, 30, 35]),
    (8, [*range(37), 38, 40, 42, 44, 46, 52, 56, 70]),
    (9, [*range(67), 69, 70, 71, 72, 75, 76, 78, 80, 84, 92, 98, 112, 126]),
])
def test_subset_sum_spectra_beyond_the_first_gap(n, hits):
    axes = [tuple(int(i == j) for i in range(n-1)) for j in range(n-1)]
    rows = axes + [tuple((-1)**i*(i+1) for i in range(n-1))]
    m = [2]*n
    report = search_offset_space(rows, m, spectrum=True, max_nodes=3000)
    assert report.spectrum == tuple(3**n - 2**n - h for h in reversed(hits))
    check_witnesses(report, m)
    short = search_offset_space(rows, m, spectrum=True, max_nodes=2)
    assert short.status == "node_limit" and short.spectrum is None
    assert short.exact_minimum == report.exact_minimum


def test_two_plane_spectrum_allows_singletons_and_checks_their_scale():
    # Four varying gaps still give the missing frequency 5 even with
    # singleton planes interspersed and a negative circuit coefficient.
    axes = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    rows = axes + [(2, 1, 3, -7, 4)]
    m = [1, 2, 2, 1, 2, 2]
    result = search_offset_space(rows, m, spectrum=True, max_circuits=20)
    upper = 2**2 * 3**4 - 2**4
    assert result.spectrum == tuple(upper - h for h in (6, 4, 3, 2, 1, 0))
    check_witnesses(result, m)


def test_sweep_of_a_large_parallel_family():
    # Eight critical levels can be made distinct and the other levels
    # chosen freely. The 4,950 same-family collision equations alone would
    # exceed the default budget for an explicit labelled search.
    counts = [2, 2, 2, 100]
    report = search_offset_space(CUBE, counts, spectrum=True, max_nodes=1)
    assert report.spectrum == tuple(range(1919, 1928))
    assert report.nodes == 1
    check_witnesses(report, counts)


def test_sweep_with_fewer_planes_than_exceptional_levels(monkeypatch):
    from hyperplane_arrangements import _offset_space
    from hyperplane_arrangements._chamber_circuits import _IndependentSets

    counts = [2, 2, 2, 4]
    reduced = search_offset_space(CUBE, counts, spectrum=True)
    assert reduced.spectrum == tuple(range(95, 104))
    check_witnesses(reduced, counts)

    def explicit(rows, sizes, max_circuits, spectrum):
        return _IndependentSets(rows, sizes, max_circuits=max_circuits), sizes, None

    monkeypatch.setattr(_offset_space, "_prepare", explicit)
    labelled = search_offset_space(CUBE, counts, spectrum=True)
    assert reduced.nodes < labelled.nodes
    assert labelled.spectrum == reduced.spectrum


def test_sweep_permutation_rational_levels_and_incidence_budget():
    rows = [(1, 0), (2, 3), (0, 1), (1, -2)]
    counts = [1, 4, 1, 1]
    # Four circuits for one probe and three comparisons of its levels.
    with pytest.raises(ValueError, match="max_circuits"):
        search_offset_space(rows, counts, spectrum=True, max_circuits=6)
    report = search_offset_space(rows, counts, spectrum=True, max_circuits=7)
    assert report.spectrum == (20, 21, 22, 23)
    assert search_offset_space(rows, counts, max_circuits=4).exact_minimum == 20
    check_witnesses(report, counts)
    assert any(c.denominator > 1 for s in report.witnesses for c in s.offsets_by_dir[1])


def test_sweep_with_overlapping_circuits_and_separated_ranges():
    rows = CUBE + [(1, -1, 0)]
    counts = [2, 2, 2, 50, 2]
    # The six vertical planes in x,y give a = 16,...,19 regions. Before
    # the 50 cuts there are 3a chambers. A generic cut adds a+14. The two
    # z levels together can save at most 2(a-7) for any one value of a.
    expected = tuple(r for a in range(16, 20)
                     for r in range(51*a + 714, 53*a + 701))
    report = search_offset_space(rows, counts, spectrum=True, max_nodes=10)
    assert report.spectrum == expected
    assert len(expected) == 88
    check_witnesses(report, counts)
    partial = search_offset_space(rows, counts, spectrum=True, max_nodes=1)
    assert partial.status == "node_limit" and partial.spectrum is None
    assert partial.lower_bound <= report.exact_minimum <= partial.upper_bound
    assert search_offset_space(rows, counts).exact_minimum == report.exact_minimum


def test_parallel_collisions_and_overlapping_circuits():
    for rows, start in [([(1, 0), (0, 1), (1, 1), (1, -1)], 25), (OBLIQUE, 26)]:
        report = search_offset_space(rows, [2]*4, spectrum=True)
        assert report.spectrum == tuple(range(start, 34))
        check_witnesses(report, [2]*4)
    # Circuits of sizes 3 and 4, with common planes.
    rows = CUBE + [(1, -1, 0)]
    m = [2, 2, 1, 2, 1]
    report = search_offset_space(rows, m, spectrum=True)
    assert report.spectrum == (56, 58, *range(60, 69))
    assert restriction_chamber_bound(rows, m) == 56
    check_witnesses(report, m)


@pytest.mark.parametrize("m,start,stop", [([3, 3, 2], 25, 30), ([3, 3, 3], 30, 37)])
def test_three_direction_interval(m, start, stop):
    report = search_offset_space([(1, 0), (0, 1), (1, 1)], m, spectrum=True, max_nodes=0)
    assert report.nodes == 0
    assert report.spectrum == tuple(range(start, stop+1))
    assert report.exact_minimum == minchamber_n3(m)
    check_witnesses(report, m)


@pytest.mark.parametrize("m", [(1, 1, 1, 1, 1), (1, 1, 8, 1, 1),
                                (2, 1, 3, 1, 1), (1, 4, 1, 6, 3), (3, 1, 2, 1, 15)])
def test_circuit_interval_with_singletons_and_nonunit_coefficients(m):
    axes = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    rows = axes + [(F(1, 3), -2, F(-7, 4), 3)]
    result = search_offset_space(rows, m, spectrum=True, max_circuits=1, max_nodes=0)
    independent = sum(prod(m[i] for i in s)
                      for r in range(5) for s in combinations(range(5), r))
    assert result.spectrum == tuple(range(independent - circuit_capacity(m), independent + 1))
    assert all(tuple(sorted(g)) == g for sol in result.witnesses for g in sol.offsets_by_dir)
    check_witnesses(result, m)


def test_large_three_family_interval_and_output_guard():
    rows = [(1, 0), (0, 1), (7, 8)]
    m = [40, 40, 40]
    report = search_offset_space(rows, m, spectrum=True)
    assert report.nodes == 0
    assert report.spectrum == tuple(range(3721, 4922))
    for sol in report.witnesses[::43]:
        assert sol.regions == chamber_count(sol.normals, sol.offsets_by_dir)
    with pytest.raises(ValueError, match="materialize"):
        search_offset_space(rows, [10**6]*3, spectrum=True)


def test_cartesian_product_spectrum_has_a_separate_output_guard(monkeypatch):
    from hyperplane_arrangements import minimal_region_nd

    rows = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0),
            (0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 1, 1)]
    monkeypatch.setattr(minimal_region_nd, "_SPECTRUM_ENTRIES", 16)
    assert search_offset_space(rows, [1]*6).exact_minimum == 36
    with pytest.raises(ValueError, match="product spectrum"):
        search_offset_space(rows, [1]*6, spectrum=True)


def test_interleaved_circuit_intervals_against_the_flat_poset():
    # Rows 0,2,4 live in the sum coordinates and 1,3,5 in the differences.
    rows = [(1, 0, 1, 0), (1, 0, -1, 0), (0, 1, 0, 1),
            (0, 1, 0, -1), (2, -3, 2, -3), (5, 1, -5, -1)]
    m = [2, 1, 2, 2, 2, 2]
    result = search_offset_space(rows, m, spectrum=True, max_nodes=0)
    # Two three-direction arrangements, with sizes 2,2,2 and 1,2,2.
    expected = {a*b for a in range(16, 20) for b in range(12, 15)}
    assert result.spectrum == tuple(sorted(expected))
    for sol in result.witnesses:
        assert list(map(len, sol.offsets_by_dir)) == m
        assert mobius_chamber_count(build_flats(rows, sol.offsets_by_dir)) == sol.regions


def test_bound_budget_is_separate_from_the_stratum_budget():
    rows = [(1, i, i*i) for i in range(20)]
    m = [2] * len(rows)
    partial = search_offset_space(rows, m, max_nodes=0)
    assert partial.nodes == 0 and partial.status == "node_limit"
    assert 1 < restriction_chamber_bound(rows, m, max_subproblems=1) <= partial.lower_bound
    assert partial.lower_bound <= partial.upper_bound
    with pytest.raises(ValueError, match="max_circuits"):
        search_offset_space(rows, m)
    with pytest.raises(ValueError, match="max_subproblems"):
        restriction_chamber_bound(rows, m, max_subproblems=0)


def test_initial_witness_is_recounted_and_validated():
    from dataclasses import replace

    m = [2]*4
    winner = search_offset_space(OBLIQUE, m).solution
    report = search_offset_space(OBLIQUE, m, initial=replace(winner, regions=1), max_nodes=0)
    assert report.exact_minimum == 26 and report.nodes == 0
    assert report.solution == winner
    with pytest.raises(ValueError, match="primitive"):
        search_offset_space(CUBE, m, initial=winner)
    with pytest.raises(ValueError, match="distinct"):
        search_offset_space(OBLIQUE, m, initial=replace(winner, offsets_by_dir=((0, 0),)*4))


def test_zero_nonessential_rescaled_and_product_factors():
    empty = search_offset_space([], [], spectrum=True)
    assert empty.spectrum == (1,) and empty.solution.normals == ()
    assert search_offset_space(CUBE, [0]*4).solution.offsets_by_dir == ((),) * 4
    rows = [(0, -1, 0, 0), (0, 0, 1, 0), (F(-1, 5), 0, 0, 0),
            (0, 0, 0, 1), (3, 3, 0, 0), (4, 0, 0, 0)]
    m = [2, 2, 1, 0, 2, 1]
    report = search_offset_space(iter(rows), iter(m), spectrum=True)
    assert report.spectrum == (48, 51, 54, 57)
    assert report.exact_minimum == restriction_chamber_bound(rows, m) == 48
    assert report.solution.normals[2] == (1, 0, 0, 0)
    check_witnesses(report, [2, 2, 2, 0, 2])
    # Two nontrivial factors. Equal products must have only one witness.
    rows = [(1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1),
            (1, 0, -1, 0), (0, 1, 0, -1), (1, 1, -1, -1)]
    report = search_offset_space(rows, [1]*6, spectrum=True)
    assert report.spectrum == (36, 42, 49)
    check_witnesses(report, [1]*6)


def test_truncation_and_precomputation_limits_are_honest():
    incomplete = search_offset_space(OBLIQUE, [2]*4, max_nodes=1)
    assert incomplete.status == "node_limit" and incomplete.nodes == 1
    assert incomplete.lower_bound <= 26 < incomplete.upper_bound
    assert incomplete.exact_minimum is None and incomplete.spectrum is None
    partial = search_offset_space(CUBE, [2]*4, spectrum=True, max_nodes=1)
    assert partial.status == "node_limit" and partial.spectrum is None
    assert partial.lower_bound <= 59 <= partial.upper_bound
    skipped = search_offset_space(CUBE, [2]*4, spectrum=True, max_nodes=0, max_circuits=1)
    assert skipped.status == "node_limit" and skipped.nodes == 0
    # The first factor consumes the whole node budget. Do not compile
    # the 20-equation second factor, which would exceed max_circuits.
    rows = [(x, y, 0, 0, 0) for x, y in OBLIQUE] + [(0, 0, *row) for row in CUBE]
    run = search_offset_space(rows, [1]*4 + [2]*4, spectrum=True, max_nodes=1, max_circuits=19)
    assert run.status == "node_limit" and run.nodes == 1
    check_witnesses(run, [1]*4 + [2]*4)
    done = search_offset_space(CUBE, [2]*4, spectrum=True)
    assert search_offset_space(CUBE, [2]*4, spectrum=True, max_nodes=done.nodes) == done
    truncated = search_offset_space(CUBE, [2]*4, spectrum=True, max_nodes=done.nodes-1)
    assert truncated.spectrum is None and truncated.exact_minimum == 59
    with pytest.raises(ValueError, match="max_circuits"):
        # 16 concurrent-tuple equations plus 4 forbidden parallel collisions.
        search_offset_space(CUBE, [2]*4, spectrum=True, max_circuits=19)
    for opts in ({"max_nodes": -1}, {"max_nodes": True}, {"max_circuits": 0}):
        with pytest.raises(ValueError):
            search_offset_space(CUBE, [2]*4, **opts)


def test_exhaustion_improves_on_restriction_bound():
    rows = CUBE + [(1, 2, 3)]
    m = [2, 2, 1, 1, 1]
    assert restriction_chamber_bound(rows, m) == 46
    partial = search_offset_space(rows, m, max_nodes=12)
    assert (partial.lower_bound, partial.upper_bound) == (46, 47)
    assert partial.status == "node_limit" and partial.exact_minimum is None
    complete = search_offset_space(rows, m)
    assert complete.status == "optimal" and complete.exact_minimum == 47
    assert search_offset_space(rows, m, spectrum=True).spectrum == tuple(range(47, 53))
    check_witnesses(complete, m)


def test_restriction_bounds_on_random_realizations():
    rng = random.Random(810)
    for _ in range(16):
        rows = CUBE + [tuple(rng.randint(-2, 2) for _ in range(2)) + (1,)]
        m = [rng.randint(1, 2) for a in rows]
        # Use distinct offsets even if the final row is parallel to another.
        offsets = [tuple(rng.sample(range(10*i+1, 10*i+9), a)) for i, a in enumerate(m)]
        assert restriction_chamber_bound(rows, m) <= chamber_count(rows, offsets)


def _sage_spectrum(rows, counts):
    """Independent labelled enumeration by a second matroid and Whitney's sum."""
    from sage.all import Matroid, QQ, matrix

    planes = [a for a, m in zip(rows, counts) for _ in range(m)]
    n = len(planes)
    coefficients = matrix(QQ, planes)
    matroid = Matroid(matrix=coefficients.transpose())
    circuits = [tuple(sorted(c)) for c in matroid.circuits()]
    forms = []
    for support in circuits:
        relation, = coefficients.matrix_from_rows(support).left_kernel().basis()
        row = [0] * n
        for i, a in zip(support, relation):
            row[i] = a
        forms.append(row)
    # Each flat of this second matroid represents a full set of coincident
    # circuits. Ignore any flat forcing two copies of the same wall to agree.
    offset_matroid = Matroid(matrix=matrix(QQ, forms).transpose())
    bad = {i for i, s in enumerate(circuits) if len(s) == 2}
    terms = {}
    for k in range(n+1):
        for subset in combinations(range(n), k):
            requirements = frozenset(i for i, s in enumerate(circuits) if set(s) <= set(subset))
            terms[requirements] = terms.get(requirements, 0) + (-1)**(k - matroid.rank(subset))
    return sorted({sum(sign for req, sign in terms.items() if req <= flat)
                   for r in range(offset_matroid.rank()+1)
                   for flat in offset_matroid.flats(r) if not bad.intersection(flat)})


def test_spectrum_against_sage_without_symmetry_reduction():
    require_sage()
    circuit = [tuple(int(i == j) for i in range(4)) for j in range(4)] + [(1, 2, -3, 7)]
    for rows, counts in [(OBLIQUE, [2, 1, 2, 1]), (OBLIQUE, [3, 1, 1, 1]),
                         (OBLIQUE, [4, 1, 1, 1]), (OBLIQUE, [4, 1, 1, 2]),
                         ([(1, 0), (0, 1), (1, 1), (1, -1)], [1, 2, 1, 4]),
                         (CUBE, [2, 2, 2, 2]),
                         (circuit, [1, 2, 2, 2, 2]), (circuit, [2]*5),
                         (CUBE + [(1, 2, 3)], [2, 2, 1, 1, 1]),
                         (CUBE + [(1, -1, 0)], [1, 2, 1, 1, 4]),
                         (CUBE + [(1, -1, 0)], [2, 1, 1, 2, 1])]:
        assert list(search_offset_space(rows, counts, spectrum=True).spectrum) == _sage_spectrum(rows, counts)


def test_exact_restriction_compares_original_cone_even_when_nonessential():
    require_sage()
    from sage.all import GF, QQ, matrix
    from hyperplane_arrangements import HyperplaneArrangement as HA

    large = HA.cone(CUBE, [(0, 1)]*4)
    report = large.search_restriction(method="exact", spectrum=True)
    assert report.certificate.exact_minimum == 59
    assert large.n_regions() == 122 and report.cone.n_regions() == 118
    assert report.matches_input is False and report.is_minimal is False
    assert report.cone.search_restriction(method="exact").is_minimal is True
    empty = HA.cone(matrix(QQ, 0, 3), [])
    assert empty.search_restriction(method="exact").cone.mat == empty.mat
    unknown = HA.cone(OBLIQUE, [(0, 1)]*4).search_restriction(method="exact", max_nodes=1)
    assert unknown.matches_input and unknown.is_minimal is None
    best = search_offset_space(OBLIQUE, [2]*4).solution
    original = HA.cone(OBLIQUE, best.offsets_by_dir)
    retained = original.search_restriction(method="exact", max_nodes=0)
    assert retained.is_minimal and retained.matches_input
    assert retained.certificate.exact_minimum == 26
    assert original.decone() == best
    with pytest.raises(ValueError):
        large.search_restriction(method="other")
    with pytest.raises(ValueError):
        large.search_restriction([1, 2, 3, 4], method="exact")
    with pytest.raises(TypeError):
        HA(matrix(GF(3), [[1, 0], [0, 1]])).search_restriction(method="exact")


def test_decone_noncoordinate_wall_matches_the_chart_and_restriction():
    require_sage()
    from hyperplane_arrangements import HyperplaneArrangement as HA

    arrangement = HA([[1, 0, 0], [0, 2, -1], [0, 1, 0], [0, 0, 1], [1, -2, 0]])
    chart = arrangement.decone(1)  # y = (1 + z)/2
    assert chart.normals == ((1, 0), (0, 1), (1, -1))
    assert chart.offsets_by_dir == ((0,), (-1, 0), (1,))
    assert chart.regions * 2 == arrangement.n_regions()
    assert arrangement.restriction(1).multiplicity == [1, 2, 1]
    scaled = arrangement.decone([0, -4, 2])
    assert scaled.offsets_by_dir == ((0,), (0, F(1, 2)), (F(-1, 2),))
    for i in range(arrangement.num_planes):
        assert 2 * arrangement.decone(i).regions == arrangement.n_regions()


def test_central_characteristic_polynomial_against_native_sage_matroid():
    require_sage()
    from sage.all import QQ, ZZ, PolynomialRing, matrix
    from hyperplane_arrangements import HyperplaneArrangement as HA
    from hyperplane_arrangements.chambers import chamber_profile

    T = PolynomialRing(ZZ, "t")
    t = T.gen()
    examples = [
        HA(matrix(QQ, 0, 3)),
        HA([[1, 0, 0, 0], [0, 2, 0, 0]]),
        HA([[0, -2, 1, 0], [0, 1, 0, 0], [0, 0, 3, 0], [1, 2, 0, 0], [1, 0, 0, 0]]),
        HA.cone(CUBE, [(0, 1)]*4),
    ]
    for A in examples:
        matroid = A._row_matroid()
        expected = t**(A.n - matroid.rank()) * matroid.characteristic_polynomial(t)
        assert A.characteristic_polynomial() == expected
        for row in A.mat.rows():
            chart = A.decone(-QQ(3)/2 * row)
            profile = chamber_profile(chart.normals, chart.offsets_by_dir, ell=A.n-1)
            assert (t-1) * T(list(reversed(profile.coefficients))) == expected


def test_box_sections_cover_plane_edge_and_point_contacts():
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from hyperplane_arrangements.arrangement_plotting import plot_box_sections

    ax = Figure().add_subplot(projection="3d")
    rows = [(1, 1, 1), (1, 1, 0), (-2, -2, -2)]
    # Two polygons, one edge, a corner, an exterior plane and a duplicate.
    plot_box_sections(rows, [[0, 1, F(3, 2), 4], [0], [-2]], ax=ax)
    polygons = [p for p in ax.collections if isinstance(p, Poly3DCollection)]
    assert len(polygons) == 2 and len(ax.lines) == 13
    with pytest.raises(ValueError, match="interval"):
        plot_box_sections([], [], box=((1, 1),)*3, ax=ax)
