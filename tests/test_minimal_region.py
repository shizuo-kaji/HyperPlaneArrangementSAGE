"""Planar chamber counts, constructive generators, and solver interchange."""
from fractions import Fraction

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


def test_quasi_saturation_counts_geometric_lines_in_each_direction():
    # The same four vertical lines are split between two input rows.
    # x=1 is repeated, and the last direction carries no lines.
    normals = [(1, 0), (-2, 0), (0, 1), (1, 1), (1, -1), (1, 2)]
    offsets = [(-2, -1, 1), (0, -2), (-2, -1, 0, 1), (0,), (0,), ()]
    assert mr.is_quasi_saturated(normals, offsets)


def test_saturated_directions_include_each_nonempty_parallel_row():
    # Both x=0 and x=1 are needed to cover the two crossings with y=0.
    normals = [(1, 0), (-2, 0), (0, 1), (3, 0)]
    offsets = [(0,), (-2,), (0,), ()]
    assert mr.saturated_directions(normals, offsets) == [0, 1, 2]
    # An extra crossing off the two vertical lines rules out both rows.
    assert mr.saturated_directions(normals + [(1, 1)], offsets + [(2,)]) == []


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
    path = mr._default_solver_path()
    assert path.stem == "solver"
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
    assert 1 in gens[0] and mr.constructive_closure(normals, lines, gens) == lines


def _require_cpp_solver():
    """Skip only an absent compiler. A broken build or solve must fail."""
    try:
        return mr.ensure_cpp_solver()
    except RuntimeError as exc:
        if not str(exc).startswith("No C++17 compiler found"):
            raise
        pytest.skip(str(exc))


def _witnesses(sol):
    return {(c.offsets_by_dir, c.seed_points) for c in (sol, *sol.alternatives)}


def _results(solutions):
    return {k: (sol.regions, _witnesses(sol)) for k, sol in solutions.items()}


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_solve_minimal_matches_default_and_three_direction_formula(backend):
    if backend == "cpp":
        _require_cpp_solver()
    normals = [(1, 0), (0, 1), (1, 1)]
    counts = (2, 2, 2)
    sol = mr.solve_minimal(normals, counts, backend=backend)
    assert sol.regions == bounds.minchamber_n3(counts)
    assert mr.solve_minimal(normals, counts).regions == sol.regions
    assert mr.solve_minimal(normals, [0, 0, 0]).regions == 1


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
    raw, = json.loads(path.read_text(encoding="utf-8"))["results"]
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


@pytest.fixture(scope="module")
def three_direction_solutions():
    normals = [(1, 2), (2, 1), (3, 3)]
    counts = (2, 3, 2)
    python = mr.GreedyCutAllSolver(
        normals, counts, backend="python", return_all_minimal=True
    ).solve_all()
    return normals, counts, python


def test_python_solver_matches_exhaustive_three_direction_count(three_direction_solutions):
    _, counts, python = three_direction_solutions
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


def test_native_witnesses_and_checkpoints_match_python(three_direction_solutions, tmp_path):
    import json
    import subprocess

    binary = _require_cpp_solver()
    normals, counts, python = three_direction_solutions
    for threads, dedup in ((1, 'exact'), (2, 'exact'), (2, 'hash')):
        result = mr.GreedyCutAllSolver(
            normals, counts, backend="cpp", threads=threads, dedup=dedup,
            split_depth=2, return_all_minimal=True, solver_path=binary
        ).solve_all()
        assert _results(result) == _results(python)
        assert all(geometry.chamber_count(s.normals, s.offsets_by_dir) == s.regions
                   for s in result.values())
    # A positional output path receives finalized records as the search runs.
    # The stdout writer serializes the completed search. Thread scheduling may
    # select another primary witness from the same set of tied configurations.
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(dict(normals=normals, max_counts=counts, threads=2,
                                         split_depth=2, dedup="exact", return_all_minimal=True)),
                          encoding="utf-8")
    checkpoint, final = tmp_path / "checkpoint.json", tmp_path / "stdout.json"
    subprocess.run([str(binary), str(input_path), str(checkpoint)], check=True)
    final.write_bytes(subprocess.check_output([str(binary), str(input_path)]))

    def wire_records(path):
        records = {}
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]:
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
        mr.GreedyCutAllSolver([(2**36, 1), (1, 2**36), (0, 1)], [1]*3,
                              backend="cpp", threads=2, solver_path=binary).solve_all()


def test_native_and_python_choose_the_same_seed_when_corner_is_blocked():
    binary = _require_cpp_solver()
    # x-y=0 blocks the first corner (-1,-1). Traversing the shell in a
    # different order changes even the number of tied witnesses.
    normals = [(1, -1), (1, 2), (2, 1)]
    counts = (2, 3, 3)

    def witnesses(backend):
        sol = mr.solve_minimal(normals, counts, backend=backend, threads=1,
                               return_all_minimal=True, dedup="exact", solver_path=binary)
        assert sol.regions == bounds.minchamber_n3(counts)
        return _witnesses(sol)

    assert witnesses("cpp") == witnesses("python")


def test_python_multiprocess_matches_single_process():
    normals = [(1, 0), (0, 1), (1, 1), (1, -1)]
    counts = (3, 3, 2, 1)
    single = mr.GreedyCutAllSolver(normals, counts, backend="python", threads=1, return_all_minimal=True).solve_all()
    multi = mr.GreedyCutAllSolver(normals, counts, backend="python", threads=2, return_all_minimal=True).solve_all()
    assert _results(single) == _results(multi)


def test_auto_backend_selection_and_fallback(monkeypatch, tmp_path):
    # Small / quasi-saturated cases choose Python even when C++ is present.
    assert mr.GreedyCutAllSolver([(1, 0), (0, 1), (1, 1)], (3, 3, 3)).resolved_backend == "python"
    assert mr.GreedyCutAllSolver([(1, 0), (0, 1), (1, 1), (1, -1)], (8, 8, 1, 1)).resolved_backend == "python"

    # Large cases prefer C++ when available and fall back cleanly to Python when unavailable.
    fake_bin = tmp_path / "fake_solver"
    fake_bin.write_bytes(b"not-a-binary")
    assert not mr._is_runnable_native_binary(fake_bin)

    monkeypatch.setattr(mr, "ensure_cpp_solver", lambda *a, **kw: fake_bin)
    large = mr.GreedyCutAllSolver([(1, 0), (0, 1), (1, 1), (1, -1)], (4, 2, 4, 2))
    assert large.resolved_backend == "cpp" and large.threads >= 1

    def missing(*a, **kw):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(mr, "ensure_cpp_solver", missing)
    fallback = mr.GreedyCutAllSolver([(1, 0), (0, 1), (1, 1), (1, -1)], (4, 2, 4, 2))
    assert fallback.resolved_backend == "python"
    with pytest.raises(RuntimeError, match="no compiler"):
        mr.GreedyCutAllSolver([(1, 0), (0, 1), (1, 1), (1, -1)], (4, 2, 4, 2), backend="cpp")


@pytest.mark.parametrize("backend", ["auto", "python", "cpp"])
def test_solver_rejects_invalid_multiplicity_before_merging(backend):
    with pytest.raises(ValueError, match="multiplicity"):
        mr.GreedyCutAllSolver([(0, 1), (0, -1)], [-1, 2], backend=backend)
    with pytest.raises(ValueError, match="multiplicity"):
        mr.GreedyCutAllSolver([(0, 1)], [1.5], backend=backend)
    with pytest.raises(ValueError, match="backend"):
        mr.GreedyCutAllSolver([(0, 1)], [1], backend="unknown")



def test_oblique_single_family_and_empty_direction_set():
    family = mr.GreedyCutAllSolver([(2, 3)], [4]).solve_all()
    assert {counts: s.regions for counts, s in family.items()} == {(i,): i + 1 for i in range(1, 5)}
    assert mr.GreedyCutAllSolver([], []).solve_all() == {}


def test_rational_planar_normals_and_counts_share_one_geometry():
    normals = [(Fraction(1, 2), -1), (-3, 6), (1, 0)]
    offsets = [[Fraction(1, 2), 1], [-3], [0]]
    assert geometry.chamber_count(iter(normals), iter(offsets)) == 6
    assert geometry.mobius_chamber_count(geometry.build_flats(normals, offsets), 2) == 6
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
