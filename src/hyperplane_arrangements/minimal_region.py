"""Legal-move search and constructive generators for planar arrangements."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import gcd
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from .chambers import (
    ZERO, Normal, Point, _equations, _integer, _line_data, _point_masks, as_fraction,
    intersection_multiplicities, is_B2_type, merge_normals, normalize_normal,
)

ORIGIN = (ZERO, ZERO)

_VALID_BACKENDS = ("auto", "python", "cpp")


@dataclass(frozen=True)
class SolutionConfig:
    """Offsets, chosen seeds and a minimum constructive generating set."""
    offsets_by_dir: tuple[tuple[Fraction, ...], ...]
    seed_points: tuple[Point, ...]
    generators_by_dir: tuple[tuple[Fraction, ...], ...]

    @property
    def generator_size(self):
        return sum(map(len, self.generators_by_dir))


@dataclass(frozen=True)
class Solution(SolutionConfig):
    """One planar minimizer and any additional tied configurations returned by the solver."""
    regions: int
    normals: tuple[Normal, ...]
    alternatives: tuple[SolutionConfig, ...] = ()


# --------------------------------------------------------------------------- #
# Native C++ binary discovery & on-demand build
# --------------------------------------------------------------------------- #

def _cpp_source_path() -> Path:
    return Path(__file__).resolve().parent / "cpp" / "minimal_region" / "solver.cpp"


def _default_solver_path() -> Path:
    """Default location of the pre-built native solver next to this module."""
    exe = "solver.exe" if sys.platform == "win32" else "solver"
    return Path(__file__).resolve().parent / "cpp" / "minimal_region" / exe


def _is_runnable_native_binary(path: Path) -> bool:
    """Return True if *path* exists, is executable (on POSIX), and matches the host binary format."""
    try:
        if not path.is_file():
            return False
        if sys.platform != "win32" and not os.access(path, os.X_OK):
            return False
        with path.open("rb") as stream:
            magic = stream.read(4)
    except OSError:
        return False

    if len(magic) < 4:
        return False
    if sys.platform == "win32":
        return magic[:2] == b"MZ"
    if sys.platform.startswith("linux"):
        return magic == b"\x7fELF"
    if sys.platform == "darwin":
        return magic in (
            b"\xcf\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xca\xfe\xba\xbe",
            b"\xbe\xba\xfe\xca",
        )
    return True


def _find_cpp_compiler() -> Optional[str]:
    for name in ("c++", "g++", "clang++"):
        found = shutil.which(name)
        if found:
            return found
    return shutil.which("c++", path=os.defpath) or shutil.which("g++", path=os.defpath)


def ensure_cpp_solver(
    solver_path: Optional[str | Path] = None,
    *,
    auto_build: bool = True,
) -> Path:
    """Locate a runnable native planar-chamber solver, building one in a temp cache if needed."""
    if solver_path is not None:
        explicit = Path(solver_path)
        if _is_runnable_native_binary(explicit):
            return explicit
        raise RuntimeError(f"C++ solver executable not found or not runnable at {explicit}.")

    source = _cpp_source_path()
    default = _default_solver_path()
    if _is_runnable_native_binary(default):
        if not source.is_file() or default.stat().st_mtime >= source.stat().st_mtime:
            return default

    if not source.is_file():
        raise RuntimeError(f"C++ solver binary not found at {default} and source missing at {source}.")

    digest = sha256(source.read_bytes()).hexdigest()[:12]
    ext = ".exe" if sys.platform == "win32" else ""
    arch = platform.machine() or "unknown"
    cached = Path(tempfile.gettempdir()) / f"ha_planar_solver_{sys.platform}_{arch}_{digest}{ext}"
    if _is_runnable_native_binary(cached):
        return cached

    if not auto_build:
        raise RuntimeError(f"C++ solver executable not found or not runnable at {default}.")

    compiler = _find_cpp_compiler()
    if compiler is None:
        raise RuntimeError("No C++17 compiler found to build the native planar-chamber solver.")

    fd, tmp_name = tempfile.mkstemp(prefix="ha_solver_", suffix=ext, dir=cached.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        subprocess.run(
            [compiler, "-O3", "-DNDEBUG", "-std=c++17", "-pthread", str(source), "-o", str(tmp_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.replace(tmp_path, cached)
    except (OSError, subprocess.CalledProcessError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile C++ solver with {compiler}: {exc}") from exc

    if not _is_runnable_native_binary(cached):
        raise RuntimeError(f"Compiled C++ solver at {cached} is not runnable on {sys.platform}.")
    return cached


# --------------------------------------------------------------------------- #
# High-speed pure-Python bitmask + layered-BFS search engine
# --------------------------------------------------------------------------- #

def _norm_pair(num: int, den: int) -> Tuple[int, int]:
    if num == 0:
        return (0, 1)
    if den < 0:
        num, den = -num, -den
    g = gcd(num, den)
    if g > 1:
        num //= g
        den //= g
    return (num, den)


class _FastPlanarTable:
    """Interns rational offsets and crossing points into integer IDs and bitmasks."""

    def __init__(self, normals: Tuple[Normal, ...]) -> None:
        self.normals = normals
        self.m = len(normals)
        self.off_map: List[Dict[Tuple[int, int], int]] = [{} for _ in range(self.m)]
        self.off_list: List[List[Tuple[int, int]]] = [[] for _ in range(self.m)]
        self.pt_map: Dict[Tuple[int, int, int, int], int] = {}
        self.pt_list: List[Tuple[int, int, int, int]] = []
        self.pt_proj: List[Tuple[int, ...]] = []
        self.pair_coeffs: List[List[Optional[Tuple[int, int, int, int, int]]]] = [
            [None] * self.m for _ in range(self.m)
        ]
        for i in range(self.m):
            a1, b1 = normals[i]
            for j in range(i + 1, self.m):
                a2, b2 = normals[j]
                self.pair_coeffs[i][j] = (a1, b1, a2, b2, a1 * b2 - a2 * b1)
        # inter[i][j][oi][oj] -> (1 << pid, pt_proj[pid]) or None for parallel lines
        self.inter: List[List[List[Dict[int, Optional[Tuple[int, Tuple[int, ...]]]]]]] = [
            [[] for _ in range(self.m)] for _ in range(self.m)
        ]

    def intern_off(self, i: int, num: int, den: int) -> int:
        key = _norm_pair(num, den)
        mp = self.off_map[i]
        oid = mp.get(key)
        if oid is None:
            oid = len(self.off_list[i])
            mp[key] = oid
            self.off_list[i].append(key)
            for j in range(self.m):
                self.inter[i][j].append({})
        return oid

    def intern_pt(self, xn: int, xd: int, yn: int, yd: int) -> int:
        xn, xd = _norm_pair(xn, xd)
        yn, yd = _norm_pair(yn, yd)
        key = (xn, xd, yn, yd)
        pid = self.pt_map.get(key)
        if pid is None:
            pid = len(self.pt_list)
            self.pt_map[key] = pid
            self.pt_list.append(key)
            den = xd * yd
            self.pt_proj.append(
                tuple(
                    1 << self.intern_off(i, a * xn * yd + b * yn * xd, den)
                    for i, (a, b) in enumerate(self.normals)
                )
            )
        return pid

    def calc_inter(self, i: int, oi: int, j: int, oj: int) -> Optional[Tuple[int, Tuple[int, ...]]]:
        if i < j:
            coeffs = self.pair_coeffs[i][j]
            cn1, cd1 = self.off_list[i][oi]
            cn2, cd2 = self.off_list[j][oj]
        else:
            coeffs = self.pair_coeffs[j][i]
            cn1, cd1 = self.off_list[j][oj]
            cn2, cd2 = self.off_list[i][oi]
        assert coeffs is not None
        a1, b1, a2, b2, det = coeffs
        if det == 0:
            self.inter[i][j][oi][oj] = None
            self.inter[j][i][oj][oi] = None
            return None
        cd = cd1 * cd2 * det
        pid = self.intern_pt(
            cn1 * cd2 * b2 - cn2 * cd1 * b1,
            cd,
            a1 * cn2 * cd1 - a2 * cn1 * cd2,
            cd,
        )
        val = (1 << pid, self.pt_proj[pid])
        self.inter[i][j][oi][oj] = val
        self.inter[j][i][oj][oi] = val
        return val

    def next_seed_pid(self, lines: Tuple[int, ...]) -> int:
        m = self.m
        pt_proj = self.pt_proj
        radius = 0
        while True:
            if radius == 0:
                cands = [(0, 0)]
            else:
                cands = (
                    [(x, -radius) for x in range(-radius, radius + 1)]
                    + [(x, radius) for x in range(-radius, radius + 1)]
                    + [(-radius, y) for y in range(-radius + 1, radius)]
                    + [(radius, y) for y in range(-radius + 1, radius)]
                )
            for cx, cy in cands:
                pid = self.intern_pt(cx, 1, cy, 1)
                pb = pt_proj[pid]
                if not any(lines[i] & pb[i] for i in range(m)):
                    return pid
            radius += 1

    def encode_state(self, raw_state) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
        lines_rat, projs_rat, seeds_rat, reg = raw_state
        m = self.m
        lines_m = tuple(sum(1 << self.intern_off(i, n, d) for n, d in lines_rat[i]) for i in range(m))
        projs_m = tuple(sum(1 << self.intern_off(i, n, d) for n, d in projs_rat[i]) for i in range(m))
        seeds_m = sum(1 << self.intern_pt(*pt) for pt in seeds_rat)
        return (lines_m, projs_m, seeds_m, reg)

    def decode_lines_seeds(self, lines: Tuple[int, ...], seeds: int):
        lines_rat = tuple(
            tuple(sorted(self.off_list[i][b] for b in range(lines[i].bit_length()) if (lines[i] >> b) & 1))
            for i in range(self.m)
        )
        seeds_rat = tuple(
            sorted(self.pt_list[b] for b in range(seeds.bit_length()) if (seeds >> b) & 1)
        )
        return (lines_rat, seeds_rat)

    def serialize_state(self, lines: Tuple[int, ...], projs: Tuple[int, ...], seeds: int, reg: int):
        lines_rat = tuple(
            tuple(self.off_list[i][b] for b in range(lines[i].bit_length()) if (lines[i] >> b) & 1)
            for i in range(self.m)
        )
        projs_rat = tuple(
            tuple(self.off_list[i][b] for b in range(projs[i].bit_length()) if (projs[i] >> b) & 1)
            for i in range(self.m)
        )
        seeds_rat = tuple(self.pt_list[b] for b in range(seeds.bit_length()) if (seeds >> b) & 1)
        return (lines_rat, projs_rat, seeds_rat, reg)


def _record_best_mask(best: dict, counts: Tuple[int, ...], regions: int, lines: Tuple[int, ...], seeds: int, return_all: bool) -> None:
    cur = best.get(counts)
    if cur is None or regions < cur[0]:
        best[counts] = (regions, [(lines, seeds)])
    elif return_all and regions == cur[0]:
        cur[1].append((lines, seeds))


def _step_bfs_layer(
    tbl: _FastPlanarTable,
    layer: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]],
    max_counts: Tuple[int, ...],
    best: dict,
    return_all: bool,
) -> Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]]:
    m = tbl.m
    inter = tbl.inter
    calc_inter = tbl.calc_inter
    pt_proj = tbl.pt_proj
    nxt: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]] = {}

    for state_key, (projs, regions) in layer.items():
        lines = state_key[:-1]
        seeds = state_key[-1]
        counts = tuple(x.bit_count() for x in lines)
        _record_best_mask(best, counts, regions, lines, seeds, return_all)

        active = [i for i in range(m) if counts[i] < max_counts[i]]
        if not active:
            continue

        has_legal = False
        for i in active:
            li = lines[i]
            cand = projs[i] & ~li
            if not cand:
                continue
            has_legal = True
            others = [j for j in range(m) if j != i and lines[j]]
            inter_i = inter[i]
            while cand:
                lsb = cand & -cand
                cand ^= lsb
                clines = lines[:i] + (li | lsb,) + lines[i + 1:]
                ckey = (*clines, seeds)
                if ckey in nxt:
                    continue
                oi = lsb.bit_length() - 1
                pts_mask = 0
                cproj = list(projs)
                for j in others:
                    row_ij = inter_i[j][oi]
                    mj = lines[j]
                    while mj:
                        bl = mj & -mj
                        mj ^= bl
                        oj = bl.bit_length() - 1
                        val = row_ij.get(oj)
                        if val is None:
                            val = calc_inter(i, oi, j, oj)
                        if val is None:
                            continue
                        pbit, pb = val
                        if not (pts_mask & pbit):
                            pts_mask |= pbit
                            for k in range(m):
                                cproj[k] |= pb[k]
                nxt[ckey] = (tuple(cproj), regions + pts_mask.bit_count() + 1)

        if not has_legal:
            spid = tbl.next_seed_pid(lines)
            ns = seeds | (1 << spid)
            ckey = (*lines, ns)
            if ckey not in nxt:
                pb = pt_proj[spid]
                nxt[ckey] = (tuple(projs[k] | pb[k] for k in range(m)), regions)

    return nxt


def _python_bfs_worker(args):
    normals, max_counts, return_all, raw_batch = args
    tbl = _FastPlanarTable(normals)
    layer: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]] = {}
    for raw_state in raw_batch:
        lines, projs, seeds, reg = tbl.encode_state(raw_state)
        layer[(*lines, seeds)] = (projs, reg)

    best: dict = {}
    while layer:
        layer = _step_bfs_layer(tbl, layer, max_counts, best, return_all)

    decoded: Dict[Tuple[int, ...], Tuple[int, List[Tuple]]] = {}
    for counts, (reg, cfg_masks) in best.items():
        if return_all:
            seen = set()
            cfgs = []
            for lines_m, seeds_m in cfg_masks:
                dec = tbl.decode_lines_seeds(lines_m, seeds_m)
                if dec not in seen:
                    seen.add(dec)
                    cfgs.append(dec)
            decoded[counts] = (reg, cfgs)
        else:
            decoded[counts] = (reg, [tbl.decode_lines_seeds(*cfg_masks[0])])
    return decoded


def _solve_python(
    normals: Tuple[Normal, ...],
    max_counts: Tuple[int, ...],
    *,
    threads: int = 1,
    return_all_minimal: bool = False,
) -> Dict[Tuple[int, ...], Solution]:
    m = len(normals)
    tbl = _FastPlanarTable(normals)
    orig = tbl.intern_pt(0, 1, 0, 1)
    layer: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], int]] = {
        (*((0,) * m), 1 << orig): (tbl.pt_proj[orig], 1)
    }
    best_masks: dict = {}

    if threads <= 1:
        while layer:
            layer = _step_bfs_layer(tbl, layer, max_counts, best_masks, return_all_minimal)
        raw_best = {
            counts: (
                reg,
                list(dict.fromkeys(tbl.decode_lines_seeds(lm, sm) for lm, sm in cfgs))
                if return_all_minimal
                else [tbl.decode_lines_seeds(*cfgs[0])],
            )
            for counts, (reg, cfgs) in best_masks.items()
        }
    else:
        frontier_target = max(threads * 64, 2048)
        while layer and len(layer) < frontier_target:
            layer = _step_bfs_layer(tbl, layer, max_counts, best_masks, return_all_minimal)

        raw_best: Dict[Tuple[int, ...], Tuple[int, List[Tuple]]] = {
            counts: (
                reg,
                list(dict.fromkeys(tbl.decode_lines_seeds(lm, sm) for lm, sm in cfgs))
                if return_all_minimal
                else [tbl.decode_lines_seeds(*cfgs[0])],
            )
            for counts, (reg, cfgs) in best_masks.items()
        }

        if layer:
            serialized = [
                tbl.serialize_state(key[:-1], projs, key[-1], reg)
                for key, (projs, reg) in layer.items()
            ]
            n_workers = min(threads, len(serialized))
            batches = [serialized[w::n_workers] for w in range(n_workers)]
            mp_ctx = mp.get_context("fork") if sys.platform.startswith("linux") else None
            pool_kwargs = {"mp_context": mp_ctx} if mp_ctx is not None else {}
            with ProcessPoolExecutor(max_workers=n_workers, **pool_kwargs) as executor:
                tasks = [(normals, max_counts, return_all_minimal, batch) for batch in batches]
                for part in executor.map(_python_bfs_worker, tasks):
                    for counts, (reg, cfgs) in part.items():
                        cur = raw_best.get(counts)
                        if cur is None or reg < cur[0]:
                            raw_best[counts] = (reg, list(cfgs))
                        elif return_all_minimal and reg == cur[0]:
                            existing = set(cur[1])
                            for cfg in cfgs:
                                if cfg not in existing:
                                    existing.add(cfg)
                                    cur[1].append(cfg)

    generator_cache: Dict[Tuple[Tuple[Fraction, ...], ...], Tuple[Tuple[Fraction, ...], ...]] = {}
    results: Dict[Tuple[int, ...], Solution] = {}
    for counts, (regions, cfgs) in sorted(raw_best.items()):
        if all(c == 0 for c in counts):
            continue
        configs: List[SolutionConfig] = []
        seen_configs = set()
        for lines_rat, seeds_rat in cfgs:
            lines_sorted = tuple(
                tuple(sorted(Fraction(n, d) for n, d in grp))
                for grp in lines_rat
            )
            seed_points = tuple(
                sorted(
                    pt for pt in ((Fraction(xn, xd), Fraction(yn, yd)) for xn, xd, yn, yd in seeds_rat)
                    if pt != ORIGIN
                )
            )
            dedup_key = (lines_sorted, seed_points)
            if dedup_key in seen_configs:
                continue
            seen_configs.add(dedup_key)
            gens = generator_cache.get(lines_sorted)
            if gens is None:
                gens = find_generators(normals, lines_sorted)
                generator_cache[lines_sorted] = gens
            configs.append(SolutionConfig(lines_sorted, seed_points, gens))
        primary = configs[0]
        alternatives = tuple(configs[1:]) if return_all_minimal else ()
        results[counts] = Solution(
            primary.offsets_by_dir,
            primary.seed_points,
            primary.generators_by_dir,
            int(regions),
            normals,
            alternatives,
        )
    return results


def _prefer_cpp(max_counts: Tuple[int, ...], threads: Optional[int], progress: bool) -> bool:
    """Heuristic selecting C++ for large/multithreaded searches and Python for small/medium ones."""
    nonzero = sorted((c for c in max_counts if c > 0), reverse=True)
    if len(nonzero) < 2:
        return False
    if (threads is not None and threads > 1) or progress:
        return True
    boxes = 1
    for c in nonzero:
        boxes *= c + 1
    return len(nonzero) >= 3 and nonzero[2] >= 2 and boxes >= 160


class GreedyCutAllSolver:
    r"""Find low-chamber planar configurations by legal-move search.

    The solver starts from a trivial arrangement and incrementally adds lines
    in available directions (up to ``max_counts``) through existing intersection
    points, introducing generic seed points only when saturated.

    Supports both an interned-bitmask pure-Python backend (``backend="python"``)
    and a multithreaded native C++ backend (``backend="cpp"``). By default,
    ``backend="auto"`` picks whichever is faster for the workload and falls back
    cleanly to Python when no native C++ binary or compiler is available.
    """

    def __init__(
        self,
        normals: Iterable[Tuple[int, int]],
        max_counts: Iterable[int],
        *,
        backend: str = "auto",
        threads: Optional[int] = None,
        split_depth: int = 0,
        return_all_minimal: bool = False,
        progress: bool = False,
        dedup: str = "hash",
        solver_path: Optional[str | Path] = None,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
        if dedup not in ("hash", "exact"):
            raise ValueError('dedup must be "hash" or "exact"')
        if threads is not None:
            threads = _integer(threads, "threads", 1)
        split_depth = _integer(split_depth, "split_depth")

        merged_normals, merged_counts = merge_normals(normals, max_counts, dimension=2)
        self.normals: Tuple[Normal, ...] = tuple(merged_normals)
        self.max_counts: Tuple[int, ...] = tuple(merged_counts)
        self.m = len(self.normals)
        self.backend = backend
        self.split_depth = split_depth
        self.return_all_minimal = bool(return_all_minimal)
        self.progress = bool(progress)
        self.dedup = dedup

        self._resolved_solver_path: Optional[Path] = None
        if backend == "python":
            self.resolved_backend = "python"
            self.threads = 1 if threads is None else threads
        elif backend == "cpp":
            self._resolved_solver_path = ensure_cpp_solver(
                solver_path, auto_build=(solver_path is None)
            )
            self.resolved_backend = "cpp"
            self.threads = min(os.cpu_count() or 1, 16) if threads is None else threads
        else:  # "auto"
            if _prefer_cpp(self.max_counts, threads, self.progress):
                try:
                    self._resolved_solver_path = ensure_cpp_solver(
                        solver_path, auto_build=(solver_path is None)
                    )
                    self.resolved_backend = "cpp"
                    self.threads = min(os.cpu_count() or 1, 16) if threads is None else threads
                except RuntimeError:
                    if solver_path is not None:
                        raise
                    self.resolved_backend = "python"
                    self.threads = 1 if threads is None else threads
            else:
                self.resolved_backend = "python"
                self.threads = 1 if threads is None else threads

    def solve_all(self) -> Dict[Tuple[int, ...], Solution]:
        r"""
        Return the best configurations reached while exploring the supplied caps.

        Intermediate count vectors depend on when a seed is legal. To ask
        about a particular target, pass its counts as the caps.
        """
        if self.resolved_backend == "python":
            return _solve_python(
                self.normals,
                self.max_counts,
                threads=self.threads,
                return_all_minimal=self.return_all_minimal,
            )

        from .chamber_io import read_json

        assert self._resolved_solver_path is not None
        input_data = {
            "normals": self.normals,
            "max_counts": self.max_counts,
            "threads": self.threads,
            "split_depth": self.split_depth,
            "return_all_minimal": self.return_all_minimal,
            "progress": self.progress,
            "dedup": self.dedup,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            in_path = os.path.join(temp_dir, "input.json")
            out_path = os.path.join(temp_dir, "output.json")
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump(input_data, f)
            subprocess.run([str(self._resolved_solver_path), in_path, out_path], check=True)
            return read_json(out_path)


def _closure_mask(initial_mask: int, point_masks: Tuple[int, ...]) -> int:
    active = initial_mask
    changed = True
    while changed:
        changed = False
        for point_mask in point_masks:
            if (active & point_mask).bit_count() < 2:
                continue
            expanded = active | point_mask
            if expanded != active:
                active = expanded
                changed = True
    return active


def _mask_to_offsets_by_dir(
    mask: int,
    line_entries: Tuple[Tuple[int, Fraction], ...],
    num_dirs: int,
) -> Tuple[Tuple[Fraction, ...], ...]:
    grouped: List[List[Fraction]] = [[] for _ in range(num_dirs)]
    for idx, (i, c) in enumerate(line_entries):
        if mask & (1 << idx):
            grouped[i].append(c)
    return tuple(tuple(group) for group in grouped)


def constructive_closure(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
    subset_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> Tuple[Tuple[Fraction, ...], ...]:
    r"""
    Compute the constructive closure of ``subset_by_dir`` inside ``offsets_by_dir``.
    """
    if len(normals) != len(offsets_by_dir):
        raise ValueError("normals and offsets_by_dir must have the same length")
    if len(subset_by_dir) != len(offsets_by_dir):
        raise ValueError("subset_by_dir and offsets_by_dir must have the same length")

    line_entries, equations = _line_data(normals, offsets_by_dir)
    index_by_line = {line: j for j, line in enumerate(line_entries)}
    point_masks = [mask for mask in _point_masks(equations) if mask.bit_count() >= 3]
    initial_mask = 0
    for i, offsets in enumerate(subset_by_dir):
        for c in offsets:
            idx = index_by_line.get((i, as_fraction(c)))
            if idx is None:
                raise ValueError("subset_by_dir must be a subset of offsets_by_dir")
            initial_mask |= 1 << idx

    closed_mask = _closure_mask(initial_mask, point_masks)
    return _mask_to_offsets_by_dir(closed_mask, line_entries, len(offsets_by_dir))


def find_generators(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> Tuple[Tuple[Fraction, ...], ...]:
    r"""
    Find generators for the given arrangement.
    """
    if len(normals) != len(offsets_by_dir):
        raise ValueError("normals and offsets_by_dir must have the same length")

    line_entries, equations = _line_data(normals, offsets_by_dir)
    if not line_entries:
        return tuple(tuple() for _ in range(len(offsets_by_dir)))

    point_masks = [mask for mask in _point_masks(equations) if mask.bit_count() >= 3]
    full_mask = (1 << len(line_entries)) - 1
    closure_cache: Dict[int, int] = {}

    def closure(mask: int) -> int:
        r"""
        Compute the closure of the given indices.
        """
        cached = closure_cache.get(mask)
        if cached is not None:
            return cached
        closed_mask = _closure_mask(mask, point_masks)
        closure_cache[mask] = closed_mask
        return closed_mask

    mandatory = full_mask
    for point_mask in point_masks:
        mandatory &= ~point_mask
    queue = deque([mandatory])
    parent: Dict[int, Tuple[Optional[int], Optional[int]]] = {mandatory: (None, None)}
    while queue and full_mask not in parent:
        closed = queue.popleft()
        candidates = [
            idx
            for idx in range(len(line_entries))
            if not (closed & (1 << idx))
        ]
        candidates.sort(
            key=lambda idx: (
                -(closure(closed | (1 << idx)) ^ closed).bit_count(),
                idx,
            )
        )
        for idx in candidates:
            next_closed = closure(closed | (1 << idx))
            if next_closed in parent:
                continue
            parent[next_closed] = (closed, idx)
            if next_closed == full_mask:
                break
            queue.append(next_closed)

    if full_mask not in parent:
        raise RuntimeError("failed to find generators")

    chosen_mask = mandatory
    state = full_mask
    while True:
        prev_state, idx = parent[state]
        if prev_state is None or idx is None:
            break
        chosen_mask |= 1 << idx
        state = prev_state
    return _mask_to_offsets_by_dir(chosen_mask, line_entries, len(offsets_by_dir))


def saturated_directions(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> List[int]:
    r"""Indices ``i`` for which the arrangement is *saturated* in direction
    ``normals[i]`` (``def:saturated``): every crossing point lies on one of the
    lines of that direction.

    Parallel input rows contribute to one direction. Return the original
    index of each nonempty row in a saturated direction. Coincident lines
    are invalid in this labelled arrangement. When the arrangement has no
    crossing at all the condition is vacuous, so every nonempty direction
    qualifies (the mathematically correct degenerate answer).
    """
    line_entries, equations = _line_data(normals, offsets_by_dir)
    point_masks = _point_masks(equations)
    directions = {}
    direction_masks = {}
    for idx, (i, _) in enumerate(line_entries):
        if i not in directions:
            directions[i] = normalize_normal(normals[i])
        direction = directions[i]
        direction_masks[direction] = direction_masks.get(direction, 0) | (1 << idx)
    saturated = {direction for direction, mask in direction_masks.items()
                 if all(mask & crossing for crossing in point_masks)}
    return [i for i, direction in directions.items() if direction in saturated]


def s_invariant(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> int:
    r"""The illegal-move number ``s(A)`` = size of a minimum constructive
    generating subset (``prop:s-equals-illegal``).  Equal to
    :attr:`Solution.generator_size` of a :class:`Solution` carrying the same lines.
    """
    return sum(len(offsets) for offsets in find_generators(normals, offsets_by_dir))


def is_quasi_saturated(
    normals: Tuple[Normal, ...],
    offsets_by_dir: Tuple[Tuple[Fraction, ...], ...],
) -> bool:
    r"""Whether the arrangement is *quasi-saturated* (``def:quasi-saturated``):
    four ``B_2`` directions with multiplicities ``(2p, 2p, 1, 1)`` (``p >= 2``)
    and crossing profile ``(p_2, p_3, p_4) = (4(p^2 - p + 1), 4p - 3, 1)``.
    Count distinct lines per direction, merging parallel input rows.
    """
    families = {}
    for _, _, direction, c in _equations(normals, offsets_by_dir, 2, deduplicate=True):
        families.setdefault(direction, []).append(c)
    counts = sorted(map(len, families.values()))
    if len(counts) != 4:
        return False
    if counts[0] != 1 or counts[1] != 1 or counts[2] != counts[3]:
        return False
    twop = counts[2]
    if twop < 4 or twop % 2 != 0:
        return False
    if not is_B2_type(families):
        return False
    p = twop // 2
    expected = {2: 4 * (p * p - p + 1), 3: 4 * p - 3, 4: 1}
    return intersection_multiplicities(tuple(families), tuple(families.values())) == expected


def solve_minimal(
    normals: Iterable[Tuple[int, int]],
    max_counts: Iterable[int],
    *,
    backend: str = "auto",
    **kwargs,
) -> Solution:
    """Return a minimal-chamber planar witness for the full multiplicity vector."""
    solver = GreedyCutAllSolver(normals, max_counts, backend=backend, **kwargs)
    target = tuple(solver.max_counts)
    if not any(target):
        return Solution(tuple(() for _ in solver.normals), (),
                        tuple(() for _ in solver.normals), 1, tuple(solver.normals))
    result = solver.solve_all().get(target)
    if result is None:
        raise RuntimeError("solver did not reach the full count vector")
    return result
