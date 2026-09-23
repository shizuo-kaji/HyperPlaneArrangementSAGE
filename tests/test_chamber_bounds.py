"""Exact lower bounds: geometry, relaxation constraints, and search certificates."""
import importlib.util
import random
import sys
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "src/hyperplane_arrangements/minimal_region.py"
_spec = importlib.util.spec_from_file_location("_minimal_region_bounds", _PATH)
mr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mr
_spec.loader.exec_module(mr)


def test_triple_capacity_against_interval_constructions():
    # Independent additive-combinatorial count, not the closed-form formula.
    for a, b, c in combinations(range(1, 9), 3):
        frequencies = [sum(x + y == t for x in range(b) for y in range(c))
                       for t in range(b + c - 1)]
        attained = sum(sorted(frequencies, reverse=True)[:a])
        for order in permutations((a, b, c)):
            assert mr.triple_capacity(*order) == attained
    assert mr.triple_capacity(2, 2, 2) == 3
    assert mr.triple_capacity(3, 3, 3) == 7


@pytest.mark.parametrize("m,expected", [([], 1), ([5], 6), ([3, 4], 20),
                                        ([2, 3, 2], 20), ([3, 3, 3], 30)])
def test_small_exact_minima(m, expected):
    for method in ("linear", "integer"):
        bound = mr.chamber_lower_bound(m, method=method)
        assert bound.lower_bound == bound.exact_minimum == expected
        assert bound.is_unconditional
        assert bound.status == "optimal"


def test_ordinary_floor_exceptions_and_infinity():
    assert mr.ordinary_point_lower_bound([2] * 6) == 6
    assert mr.ordinary_point_lower_bound([2] * 4) == 5
    assert mr.ordinary_point_lower_bound([2] * 3) == 3  # h=7 exception
    assert mr.ordinary_point_lower_bound([3, 1, 1, 1, 1]) == 0
    assert mr.ordinary_point_lower_bound([100]) == 0
    assert mr.ceiling_chamber_bound([2] * 6, 3) == 55
    assert mr.ceiling_chamber_bound([2] * 4, 3) == 27


def test_integer_improvement_and_early_termination():
    kwargs = dict(max_multiplicity=3, allowed_supports=list(combinations(range(5), 3)))
    linear = mr.chamber_lower_bound([2] * 6, method="linear", **kwargs)
    integer = mr.chamber_lower_bound([2] * 6, **kwargs)
    limited = mr.chamber_lower_bound([2] * 6, max_nodes=1, **kwargs)
    assert linear.omega_upper_bound == Fraction(40, 3)
    assert linear.lower_bound == 60
    assert integer.omega_upper_bound == integer.omega_feasible == 12
    assert integer.lower_bound == 61 and integer.status == "optimal"
    assert limited.status == "node_limit" and limited.nodes == 1
    assert limited.omega_feasible <= 12 <= limited.omega_upper_bound
    assert limited.lower_bound <= integer.lower_bound
    assert limited.component_bounds["capacity"] == 73 - int(limited.omega_upper_bound)
    assert limited.lower_bound != 73 - limited.omega_feasible  # wrong bound direction
    for bound in (linear, integer, limited):
        assert not bound.is_unconditional
        assert bound.gap_lower_bound is None
        assert bound.exact_minimum is None


def test_search_bounds_improve_with_budget():
    kwargs = dict(max_multiplicity=3, allowed_supports=list(combinations(range(5), 3)))
    bounds = [mr.chamber_lower_bound([2] * 6, max_nodes=n, **kwargs) for n in (1, 2, 4, 8)]
    assert all(a.omega_upper_bound >= b.omega_upper_bound for a, b in zip(bounds, bounds[1:]))
    assert all(a.omega_feasible <= b.omega_feasible for a, b in zip(bounds, bounds[1:]))
    assert bounds[-1].status == "optimal"


def test_support_counts_satisfy_all_necessary_conditions():
    for method in ("linear", "integer"):
        m = (2, 3, 1, 2, 1)
        result = mr.chamber_lower_bound(m, method=method, max_nodes=10)
        x = result.support_counts
        assert all(value >= 0 for value in x.values())
        if method == "integer":
            assert all(value.denominator == 1 for value in x.values())
        for i, j in combinations(range(len(m)), 2):
            assert sum(v for s, v in x.items() if {i, j} <= set(s)) == m[i] * m[j]
        for ijk in combinations(range(len(m)), 3):
            assert sum(v for s, v in x.items() if set(ijk) <= set(s)) <= mr.triple_capacity(*(m[i] for i in ijk))
        p2 = sum(v for s, v in x.items() if len(s) == 2)
        assert p2 >= mr.ordinary_point_lower_bound(m)
        assert p2 >= 3 + sum(m) - 2 * len(m) + sum((len(s) - 3) * v for s, v in x.items() if len(s) >= 4)
        assert sum(comb(len(s) - 1, 2) * v for s, v in x.items()) == result.omega_feasible
        for r in range(3, len(m) + 1):
            if sum(m) < 3 * r - 3:
                assert sum(v for s, v in x.items() if len(s) >= r) <= 2


def test_four_double_geometry_and_gap():
    b2 = ((1, 0), (0, 1), (1, 1), (1, -1))
    other = ((0, 1), (1, 0), (1, 2), (2, 1))
    offsets = ((-1, 0), (0, 2), (-2, 0), (-1, 0))
    for normals, expected in ((b2, 25), (other, 26)):
        for order in permutations(normals):
            assert mr.minchamber_four_double(order) == expected
        transformed = [(2 * a + b, a + 3 * b) for a, b in normals]
        assert mr.minchamber_four_double(transformed) == expected
        result = mr.chamber_lower_bound([2] * 4, normals=normals)
        assert result.lower_bound == result.exact_minimum == expected
        assert result.gap_lower_bound == expected - 25
    assert mr.chamber_count(other, offsets) == 26
    assert mr.chamber_count(b2, ((0, 1),) * 4) == 25
    abstract = mr.chamber_lower_bound([2] * 4)
    assert abstract.lower_bound == 25 and abstract.exact_minimum is None


def test_bounds_never_exceed_small_realizations():
    rng = random.Random(723)
    normals = ((1, 0), (0, 1), (1, 1), (1, -1), (1, 2))
    for n in range(2, 6):
        for _ in range(5):
            m = tuple(rng.randint(1, 3) for _ in range(n))
            offsets = tuple(tuple(Fraction(x) for x in sorted(rng.sample(range(-3, 4), a))) for a in m)
            regions = mr.chamber_count(normals[:n], offsets)
            ceiling = max(mr.intersection_multiplicities(normals[:n], offsets))
            result = mr.chamber_lower_bound(m, normals=normals[:n], max_multiplicity=ceiling, max_nodes=5)
            assert result.lower_bound <= regions


def test_packing_solver_against_exhaustive_oracle():
    rng = random.Random(53)
    for _ in range(20):
        rows = [[int(i == j) for j in range(3)] for i in range(3)]
        rhs = [3, 3, 3]
        rows += [[rng.randint(0, 4) for _ in range(3)] for _ in range(3)]
        rhs += [rng.randint(2, 8) for _ in range(3)]
        weights = [rng.randint(1, 4) for _ in range(3)]
        feasible = [x for x in product(range(4), repeat=3)
                    if all(sum(a * v for a, v in zip(row, x)) <= b for row, b in zip(rows, rhs))]
        optimum = max(sum(c * v for c, v in zip(weights, x)) for x in feasible)
        upper, lower, _, _, status = mr._packing_integer_bound(rows, rhs, weights, 100)
        assert upper == lower == optimum and status == "optimal"
        for budget in (1, 2):
            upper, lower, _, _, _ = mr._packing_integer_bound(rows, rhs, weights, budget)
            assert lower <= optimum <= upper
    # Exact fractional optimum, and infeasible lower-bound shifts.
    assert mr._packing_lp([[2, 1], [1, 2]], [4, 4], [1, 1], [0, 0], [None, None]) == (Fraction(8, 3), (Fraction(4, 3), Fraction(4, 3)))
    assert mr._packing_lp([[1]], [2], [1], [3], [None]) is None
    assert mr._packing_lp([[1]], [2], [1], [1], [0]) is None


def test_double_only_supports_and_restriction_flags():
    result = mr.chamber_lower_bound([2] * 6, allowed_supports=[])
    assert result.lower_bound == 73 and result.omega_upper_bound == 0
    assert not result.is_unconditional and result.gap_lower_bound is None
    assert mr.chamber_lower_bound([2] * 4, max_multiplicity=4).is_unconditional
    assert mr.chamber_lower_bound([2], exponents=(0, 2)).lower_bound == 3
    assert mr.chamber_lower_bound([2, 3, 1], exponents=(3, 3)).component_bounds["yoshinaga"] == 16


@pytest.mark.parametrize("m,kwargs", [
    ([0, 2], {}), ([2.0, 2], {}), ([True, 2], {}), ([-1, 2], {}),
    ([2] * 4, {"method": "mip"}), ([2] * 4, {"max_nodes": 0}),
    ([2] * 4, {"max_multiplicity": 5}), ([2] * 4, {"max_multiplicity": 1}),
    ([2] * 4, {"max_variables": 1}), ([2] * 4, {"exponents": (3, 5)}),
    ([3, 2], {"exponents": (2, 2)}), ([2], {"exponents": (1, 1)}),
    ([2] * 4, {"normals": [(1, 0), (-2, 0), (0, 1), (1, 1)]}),
    ([2] * 4, {"normals": [(0, 0), (1, 0), (0, 1), (1, 1)]}),
    ([2] * 4, {"normals": [(1.0, 0), (1, 0), (0, 1), (1, 1)]}),
    ([2] * 4, {"allowed_supports": [(0, 1)]}),
    ([2] * 4, {"allowed_supports": [(0, 1, 4)]}),
    ([2] * 4, {"allowed_supports": [(0, 1, 1)]}),
    ([2] * 4, {"allowed_supports": [(0, 1, 2, 3)], "max_multiplicity": 3}),
])
def test_invalid_inputs(m, kwargs):
    with pytest.raises(ValueError):
        mr.chamber_lower_bound(m, **kwargs)
