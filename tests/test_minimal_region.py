"""Planar chamber counts, constructive generators, and solver interchange."""
from fractions import Fraction
from pathlib import Path

import pytest

from conftest import require_sage

from hyperplane_arrangements import chamber_bounds as bounds, chamber_io, chambers as geometry
from hyperplane_arrangements import minimal_region as mr


def _full(normals, m):
    """Minimal-chamber Solution at the full count ``m`` (matched as a multiset)."""
    results = mr.GreedyCutAllSolver(list(normals), list(m)).solve_all()
    target = sorted(m)
    return next(sol for counts, sol in results.items() if sorted(counts) == target)


def test_chamber_count_matches_solver():
    for normals, m in [
        ([(1, 0), (0, 1)], [3, 4]),
        ([(1, 0), (0, 1), (1, 1)], [2, 3, 2]),
        ([(1, 0), (0, 1), (1, 1), (1, -1)], [4, 4, 1, 1]),
    ]:
        sol = _full(normals, m)
        assert geometry.chamber_count(sol.normals, sol.offsets_by_dir) == sol.regions


def test_chamber_count_degenerate():
    assert geometry.chamber_count([(1, 0)], [()]) == 1                       # no lines
    assert geometry.chamber_count([(1, 0)], [(Fraction(0), Fraction(1))]) == 3  # 2 parallel lines


def test_minchamber_n2():
    for a1 in range(1, 5):
        for a2 in range(1, 5):
            sol = _full([(1, 0), (0, 1)], [a1, a2])
            assert sol.regions == bounds.minchamber_n2((a1, a2)) == (a1 + 1) * (a2 + 1)


def test_minchamber_n3():
    for m in [(1, 1, 1), (2, 2, 1), (3, 2, 2), (2, 2, 2), (3, 3, 1)]:
        sol = _full([(1, 0), (0, 1), (1, 1)], m)
        assert sol.regions == bounds.minchamber_n3(m)


def test_intersection_multiplicities_quasi_saturated():
    sol = _full([(1, 0), (0, 1), (1, 1), (1, -1)], [4, 4, 1, 1])  # p = 2
    assert geometry.intersection_multiplicities(sol.normals, sol.offsets_by_dir) == {2: 12, 3: 5, 4: 1}
    assert sol.regions == 36


def test_is_B2_type():
    B2 = [(1, 0), (0, 1), (1, 1), (1, -1)]
    assert geometry.is_B2_type(B2)
    assert geometry.is_B2_type([(2 * a + b, a + 3 * b) for a, b in B2])  # GL2 image (det 5)
    assert geometry.is_B2_type([B2[i] for i in (2, 0, 3, 1)])           # permutation
    assert geometry.is_B2_type([(-1, 0), (0, 1), (1, 1), (-1, 1)])      # sign variants
    assert not geometry.is_B2_type([(1, 0), (0, 1), (1, 1), (1, 3)])    # generic
    assert not geometry.is_B2_type([(1, 0), (0, 1), (1, 1)])            # only 3 directions


def test_is_quasi_saturated():
    qs = _full([(1, 0), (0, 1), (1, 1), (1, -1)], [4, 4, 1, 1])   # m=(2p,2p,1,1), p=2
    assert mr.is_quasi_saturated(qs.normals, qs.offsets_by_dir)
    sat = _full([(1, 0), (0, 1), (1, 1), (1, -1)], [3, 3, 1, 1])  # saturated, odd counts
    assert not mr.is_quasi_saturated(sat.normals, sat.offsets_by_dir)


def test_saturated_directions_P1_P2():
    # rem:m_not_enough: same m=(3,2,2,1), different direction sets.
    p1 = _full([(1, 0), (0, 1), (1, -1), (1, -2)], [3, 2, 2, 1])
    sat = mr.saturated_directions(p1.normals, p1.offsets_by_dir)
    assert sat and p1.normals[sat[0]] == (1, 0)
    assert p1.regions == 24
    p2 = _full([(1, 0), (0, 1), (1, -1), (3, -1)], [3, 2, 2, 1])
    assert mr.saturated_directions(p2.normals, p2.offsets_by_dir) == []
    assert p2.regions == 25


def test_s_invariant_matches_generator_size():
    for normals, m in [
        ([(1, 0), (0, 1), (1, 1)], [2, 2, 2]),
        ([(1, 0), (0, 1), (1, 1), (1, -1)], [4, 4, 1, 1]),
        ([(1, 0), (0, 1), (1, -1), (1, -2)], [3, 2, 2, 1]),
    ]:
        sol = _full(normals, m)
        assert mr.s_invariant(sol.normals, sol.offsets_by_dir) == sol.generator_size
        assert sol.generator_size >= 3  # |P| >= 3  (rem:s-ge-3)


def test_closed_form_values():
    assert bounds.saturation_lower_bound(8, 4) == Fraction(3)
    assert bounds.saturation_chamber(3, 8) == 24
    assert bounds.yoshinaga_bound(3, 5) == 24
    assert bounds.minchamber_n2((3, 4)) == 20
    assert bounds.minchamber_n3((2, 3, 2)) == 20


def test_cone_of_lines_freeness():
    require_sage()
    from hyperplane_arrangements import HyperplaneArrangement

    # P1 is saturated with nonzero offsets, so the -c sign in the cone matters.
    sol = _full([(1, 0), (0, 1), (1, -1), (1, -2)], [3, 2, 2, 1])
    cone = HyperplaneArrangement.cone(sol.normals, sol.offsets_by_dir)
    assert bool(cone.is_free)
    assert sorted(int(d) for d in cone.degrees()) == [1, 3, 5]  # exp (1, a, N-a) = (1, 3, 5)
    assert bounds.yoshinaga_bound(3, 5) == sol.regions == 24


def test_minimizer_records_its_constructive_generators():
    sol = _full([(1, 0), (0, 1), (1, 1)], [2, 2, 1])
    assert sol.alternatives == ()
    assert sol.generators_by_dir == mr.find_generators(sol.normals, sol.offsets_by_dir)


def test_default_cpp_solver_path_sits_next_to_the_module():
    """The wrapper must find the solver in an installed package, not only in a
    source checkout."""
    path = Path(mr._default_solver_path())
    assert path.name == "solver"
    assert path.parent.parts[-2:] == ("cpp", "minimal_region")


def test_geometric_count_uses_exact_equations_and_merges_coincident_lines():
    # x=1/3 appears three times under two different equations.
    lines = ((Fraction(1, 3), Fraction(1, 3)), (Fraction(-2, 3),), (0,))
    normals = ((1, 0), (-2, 0), (0, 1))
    assert geometry.chamber_count(normals, lines) == 4
    assert geometry.intersection_multiplicities(normals, lines) == {2: 1}
    with pytest.raises(ValueError, match="duplicate lines"):
        mr.find_generators(normals, lines)
    with pytest.raises(ValueError, match="same length"):
        geometry.chamber_count(normals, [()])
    with pytest.raises(ValueError, match="invalid"):
        geometry.chamber_count([(0, 0)], [(1,)])


def test_generators_with_many_mandatory_lines():
    # No third line crosses any grid vertex. All 48 lines are compulsory.
    grid = (tuple(range(24)), tuple(range(24)))
    assert mr.find_generators([(1, 0), (0, 1)], grid) == grid
    # The fourth line misses the triple point and is compulsory here.
    normals = ((1, 0), (0, 1), (1, 1))
    lines = ((0, 1), (0,), (0,))
    gens = mr.find_generators(normals, lines)
    assert len(gens[0]) + len(gens[1]) + len(gens[2]) == 3
    assert 1 in gens[0] and mr.generate_subarrangement(normals, lines, gens) == lines


def test_alternative_minimizers_survive_json_roundtrip(tmp_path):
    import json
    from dataclasses import replace
    sol = _full([(1, 0), (0, 1)], (1, 1))
    translated = mr.SolutionConfig(((Fraction(1),), (Fraction(0),)), (),
                                   ((Fraction(1),), (Fraction(0),)))
    sol = replace(sol, alternatives=(translated,))
    path = tmp_path / 'solutions.json'
    primary = mr.SolutionConfig(sol.offsets_by_dir, sol.seed_points, sol.generators_by_dir)
    redundant = replace(sol, alternatives=(primary, translated, translated))
    chamber_io.write_json(path, {(1, 1): redundant})
    raw, = json.loads(path.read_text())["results"]
    assert set(raw) == {"counts", "regions", "offsets_by_dir", "seed_points",
                        "generators_by_dir", "alternatives"}
    assert len(raw["alternatives"]) == 1
    assert chamber_io.read_json(path) == {(1, 1): sol}


def test_planar_measurements_accept_native_sage_rationals():
    require_sage()
    from sage.all import QQ, ZZ
    q = QQ(1) / 3
    normals = [(ZZ(2), ZZ(0)), (ZZ(0), ZZ(1)), (ZZ(1), ZZ(1))]
    offsets = [(2*q,), (q,), (2*q,)]
    assert geometry.line_intersection(normals[0], offsets[0][0], normals[1], offsets[1][0]) == (Fraction(1, 3),)*2
    assert geometry.intersection_multiplicities(normals, offsets) == {3: 1}
    assert geometry.chamber_count(normals, offsets) == 6


def test_native_and_python_solvers_match_three_direction_formula(tmp_path):
    import json
    import os
    import shutil
    import subprocess

    compiler = shutil.which("c++", path=os.defpath) or shutil.which("c++")
    if compiler is None:
        pytest.skip("native solver requires a C++17 compiler")
    binary = tmp_path / 'solver'
    source = Path(mr.__file__).parent / 'cpp' / 'minimal_region' / 'solver.cpp'
    subprocess.run([compiler, '-std=c++17', '-O2', '-pthread', str(source), '-o', str(binary)],
                   check=True)
    normals = [(1, 2), (2, 1), (3, 3)]
    counts = (2, 3, 2)
    python = mr.GreedyCutAllSolver(normals, counts).solve_all()
    # Independent exhaustive offset enumeration under translation of the
    # first two classes. The third class remains completely free on the pool.
    from itertools import combinations
    pool = range(-3, 4)
    directions = python[counts].normals
    exhaustive = min(geometry.chamber_count(directions, (u, v, w))
                     for u in combinations(pool, 2) if 0 in u
                     for v in combinations(pool, 3) if 0 in v
                     for w in combinations(pool, 2))
    assert exhaustive == python[counts].regions == bounds.minchamber_n3(counts)
    for threads, dedup in ((1, 'exact'), (2, 'exact'), (2, 'hash')):
        result = mr.CppGreedyCutAllSolver(normals, counts, threads=threads, dedup=dedup,
                                          split_depth=2, solver_path=binary).solve_all()
        assert {k: s.regions for k, s in result.items()} == {k: s.regions for k, s in python.items()}
        assert all(geometry.chamber_count(s.normals, s.offsets_by_dir) == s.regions
                   for s in result.values())
    # A positional output path receives finalized records as the search runs.
    # The stdout writer serializes the completed search. Thread scheduling may
    # select another primary witness from the same set of tied configurations.
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(dict(normals=normals, max_counts=counts, threads=2,
                                         split_depth=2, dedup="exact", return_all_minimal=True)))
    checkpoint, final = tmp_path / "checkpoint.json", tmp_path / "stdout.json"
    subprocess.run([binary, input_path, checkpoint], check=True)
    final.write_bytes(subprocess.check_output([binary, input_path]))

    def wire_records(path):
        records = {}
        for row in json.loads(path.read_text())["results"]:
            configs = [row, *row.get("alternatives", ())]
            witnesses = {(tuple(map(tuple, c["offsets_by_dir"])), tuple(map(tuple, c["seed_points"])))
                         for c in configs}
            assert len(witnesses) == len(configs)
            assert all(set(c) == {"offsets_by_dir", "seed_points"} for c in configs[1:])
            records[tuple(row["counts"])] = (row["regions"], witnesses)
        return records

    streamed = wire_records(checkpoint)
    assert any(len(witnesses) > 1 for _, witnesses in streamed.values())
    assert streamed == wire_records(final)
    assert {counts: sol.regions for counts, sol in chamber_io.read_json(checkpoint).items()} == {
        counts: sol.regions for counts, sol in python.items()}
    # A determinant outside the native coordinate range must be reported,
    # including when parallel execution is requested.
    with pytest.raises(subprocess.CalledProcessError):
        mr.CppGreedyCutAllSolver([(2**36, 1), (1, 2**36), (0, 1)], [1]*3,
                                 threads=2, solver_path=binary).solve_all()


@pytest.mark.parametrize("solver", [mr.GreedyCutAllSolver, mr.CppGreedyCutAllSolver])
def test_solver_rejects_invalid_multiplicity_before_merging(solver):
    with pytest.raises(ValueError, match="multiplicity"):
        solver([(0, 1), (0, -1)], [-1, 2])
    with pytest.raises(ValueError, match="multiplicity"):
        solver([(0, 1)], [1.5])



def test_oblique_single_family_and_empty_direction_set():
    family = mr.GreedyCutAllSolver([(2, 3)], [4]).solve_all()
    assert {counts: s.regions for counts, s in family.items()} == {(i,): i + 1 for i in range(1, 5)}
    assert mr.GreedyCutAllSolver([], []).solve_all() == {}


def test_rational_planar_normals_and_counts_share_one_geometry():
    normals = [(Fraction(1, 2), -1), (-3, 6), (1, 0)]
    offsets = [[Fraction(1, 2), 1], [-3], [0]]
    assert geometry.chamber_count(iter(normals), iter(offsets)) == 6
    assert geometry.mobius_region_count(geometry.build_flats(normals, offsets), 2) == 6
    solver = mr.GreedyCutAllSolver(normals, [1, 1, 1])
    assert solver.normals == ((1, -2), (1, 0))
    assert solver.solve_all()[(2, 1)].regions == 6


def test_csv_handles_any_number_of_directions(tmp_path):
    import csv
    import json
    path = tmp_path / 'search.csv'
    solutions = mr.GreedyCutAllSolver([(1, 1)], [2]).solve_all()
    chamber_io.write_csv(path, solutions)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [json.loads(row['multiplicities']) for row in rows] == [[1], [2]]
    assert [(int(r['regions']), int(r['generator_size'])) for r in rows] == [(2, 1), (3, 2)]
