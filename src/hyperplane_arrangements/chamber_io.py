"""Read and write planar chamber search results, including the C++ solver's JSON format."""
from __future__ import annotations

import csv
from fractions import Fraction
from operator import index
from typing import Dict, Tuple
import json

from .chambers import Normal
from .minimal_region import Solution, SolutionConfig, find_generators


def _distinct_alternatives(primary, alternatives):
    """A geometry and its seed history identify a configuration in the native search."""
    seen = {(primary.offsets_by_dir, primary.seed_points)}
    for config in alternatives:
        key = (config.offsets_by_dir, config.seed_points)
        if key not in seen:
            seen.add(key)
            yield config


def write_json(path: str, results: Dict[Tuple[int, ...], Solution]) -> None:
    r"""
    Write results to a JSON file.
    """
    items = sorted(results.items())
    normals: Tuple[Normal, ...] = ()
    if items:
        normals = items[0][1].normals
        for _, sol in items[1:]:
            if sol.normals != normals:
                raise ValueError("All solutions must use the same normals")

    def config_data(config):
        return {
            "seed_points": [[str(x), str(y)] for x, y in config.seed_points],
            "offsets_by_dir": [[str(c) for c in group] for group in config.offsets_by_dir],
            "generators_by_dir": [[str(c) for c in group] for group in config.generators_by_dir],
        }

    payload = {"normals": [list(n) for n in normals], "results": []}
    for counts, sol in items:
        entry = {"counts": list(counts), "regions": sol.regions, **config_data(sol)}
        alternatives = [config_data(alt) for alt in _distinct_alternatives(sol, sol.alternatives)]
        if alternatives:
            entry["alternatives"] = alternatives
        payload["results"].append(entry)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_json(path: str) -> Dict[Tuple[int, ...], Solution]:
    r"""
    Read results from a JSON file.
    """
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    # Keep the equation exactly as written: dividing a normal by its content
    # without scaling its offsets changes the configuration.
    normals = tuple((index(nx), index(ny)) for nx, ny in payload.get("normals", []))
    generator_cache = {}

    def parse_config(entry):
        lines = tuple(tuple(Fraction(c) for c in group) for group in entry["offsets_by_dir"])
        if len(lines) != len(normals):
            raise ValueError("offsets_by_dir and normals must have the same length")
        seeds = tuple((Fraction(x), Fraction(y)) for x, y in entry.get("seed_points", []))
        raw = entry.get("generators_by_dir")
        if raw is None:
            if lines not in generator_cache:
                generator_cache[lines] = find_generators(normals, lines)
            generators = generator_cache[lines]
        else:
            generators = tuple(tuple(Fraction(c) for c in group) for group in raw)
            if len(generators) != len(lines):
                raise ValueError("generators_by_dir and offsets_by_dir must have the same length")
        return SolutionConfig(lines, seeds, generators)

    results: Dict[Tuple[int, ...], Solution] = {}
    for entry in payload.get("results", []):
        counts = tuple(int(x) for x in entry["counts"])
        if all(c == 0 for c in counts):
            continue
        primary = parse_config(entry)
        variants = (parse_config(c) for c in entry.get("alternatives", ()))
        alternatives = tuple(_distinct_alternatives(primary, variants))
        results[counts] = Solution(primary.offsets_by_dir, primary.seed_points,
                                   primary.generators_by_dir, int(entry["regions"]),
                                   normals, alternatives)

    return dict(sorted(results.items()))


def write_csv(path, results) -> None:
    """Write one summary row per multiplicity tuple. Offsets and ties are saved by write_json."""
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("multiplicities", "regions", "generator_size", "seed_points", "alternatives"))
        for counts, solution in sorted(results.items()):
            writer.writerow((json.dumps(counts), solution.regions, solution.generator_size,
                             len(solution.seed_points), len(solution.alternatives)))
