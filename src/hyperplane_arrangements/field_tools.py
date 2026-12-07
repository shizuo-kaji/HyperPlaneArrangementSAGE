"""Numerical helpers for vector-field reconstruction notebooks."""

from __future__ import annotations

from itertools import combinations
from operator import index
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.path import Path as MplPath


def _rng(seed) -> np.random.Generator:
    """Build a NumPy generator, tolerating Sage integers as seeds.

    Under the SageMath kernel the preparser turns integer literals into Sage
    ``Integer`` objects, which ``np.random.default_rng`` rejects outright
    (``SeedSequence expects int or sequence of ints``).  Coercing here means
    callers can write ``seed=4321`` in a notebook without wrapping every literal.
    An existing ``Generator`` is returned as is, so a caller that owns a random
    stream can keep drawing from it.
    """
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(int(seed))


def polygon_outline(vertices: Sequence[Sequence[float]]) -> np.ndarray:
    """Return polygon vertices with the first vertex repeated at the end."""
    poly = np.asarray(vertices, dtype=float)
    return np.vstack([poly, poly[0]])


def point_in_polygon(point: Sequence[float], vertices: Sequence[Sequence[float]]) -> bool:
    """Return whether ``point`` lies inside the polygon."""
    return bool(MplPath(np.asarray(vertices, dtype=float)).contains_point(np.asarray(point, dtype=float)))


def distance_to_segment(point: Sequence[float], v0: Sequence[float], v1: Sequence[float]) -> float:
    """Return the Euclidean distance from ``point`` to the segment ``v0``-``v1``."""
    point = np.asarray(point, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    segment = v1 - v0
    seg_len_sq = float(segment.dot(segment))
    if seg_len_sq == 0:
        return float(np.linalg.norm(point - v0))
    t = float(np.clip((point - v0).dot(segment) / seg_len_sq, 0.0, 1.0))
    projection = v0 + t * segment
    return float(np.linalg.norm(point - projection))


def min_distance_to_boundary(point: Sequence[float], vertices: Sequence[Sequence[float]]) -> float:
    """Return the nearest distance from ``point`` to any polygon edge."""
    vertices = np.asarray(vertices, dtype=float)
    return min(
        distance_to_segment(point, vertices[i], vertices[(i + 1) % len(vertices)])
        for i in range(len(vertices))
    )


def sample_random_points_in_polygon(
    vertices: Sequence[Sequence[float]],
    n_points: int,
    seed: Optional[int] = None,
    min_dist_from_boundary: float = 0.0,
    min_dist_between_points: float = 0.0,
    max_attempts_factor: int = 3000,
) -> np.ndarray:
    """Sample random points inside a polygon by rejection from its bounding box.

    ``seed`` may also be a NumPy ``Generator``, which is then drawn from directly.
    """
    vertices = np.asarray(vertices, dtype=float)
    n_points = index(n_points)
    if n_points < 0:
        raise ValueError("n_points must be nonnegative")
    rng = _rng(seed)
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    path = MplPath(vertices)
    points = []
    attempts = 0
    max_attempts = max_attempts_factor * n_points

    while len(points) < n_points and attempts < max_attempts:
        attempts += 1
        candidate = rng.uniform(mins, maxs)
        if not path.contains_point(candidate):
            continue
        if min_dist_from_boundary > 0 and min_distance_to_boundary(candidate, vertices) < min_dist_from_boundary:
            continue
        if min_dist_between_points > 0 and points:
            nearest = min(np.linalg.norm(candidate - np.asarray(existing)) for existing in points)
            if nearest < min_dist_between_points:
                continue
        points.append(candidate)

    if len(points) < n_points:
        raise RuntimeError(f"Only sampled {len(points)} of {n_points} requested points inside the polygon.")
    return np.asarray(points, dtype=float).reshape(-1, 2)


def coefficient_table(polynomial, n_spatial: int) -> List[Tuple[float, Tuple[int, ...]]]:
    """``[(coefficient, spatial exponents)]`` for fast repeated evaluation.

    The homogenising variable is dropped, which is the same as setting it to 1:
    an affine field never involves it with a positive exponent.
    """
    terms = []
    for exps, coefficient in polynomial.monomial_coefficients().items():
        # Univariate Sage rings index monomials by degree instead of an exponent tuple.
        powers = (exps,) if not hasattr(exps, '__iter__') else exps[:n_spatial]
        terms.append((float(coefficient), tuple(int(e) for e in powers)))
    return terms


def evaluate_terms(terms, points: np.ndarray) -> np.ndarray:
    """Evaluate a :func:`coefficient_table` on an ``(N, d)`` array of points.

    Substituting through Sage once per point dominates the cost as soon as a
    notebook evaluates a field on a plotting grid -- tens of thousands of calls
    into the symbolic layer for a polynomial with a handful of terms.  Reading
    the coefficients out once and evaluating with NumPy turns that into a few
    array operations per term.
    """
    out = np.zeros(points.shape[0], dtype=float)
    for coefficient, exps in terms:
        term = np.full(points.shape[0], coefficient, dtype=float)
        for q, e in enumerate(exps):
            if e:
                term = term * points[:, q] ** e
        out += term
    return out


def evaluate_affine_field(vf, point: Sequence[float], variables, chart=None) -> np.ndarray:
    """Evaluate an affine vector field at one point, in floating point.

    The field's first ``len(variables)`` components are polynomials in
    ``variables``; ``chart`` is the cone variable, set to ``1`` when given.
    This single-point path substitutes through Sage; use
    ``ConvexPolyhedralDomain.evaluate`` for many points.
    """
    d = len(variables)
    subs = {variables[q]: float(point[q]) for q in range(d)}
    if chart is not None:
        subs[chart] = 1
    return np.array([float(comp.subs(subs) if hasattr(comp, 'subs') else comp)
                     for comp in list(vf)[:d]], dtype=float)


def evaluate_planar_field(A, vf, point: Sequence[float]) -> np.ndarray:
    """Evaluate a 2-D affine vector field at ``point``."""
    gens = A.S.gens()
    return evaluate_affine_field(vf, point, gens[:2], gens[2] if len(gens) > 2 else None)


def _planar_points(points):
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1 and pts.size == 0:
        return pts.reshape(0, 2)
    pts = np.atleast_2d(pts)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("expected planar points of shape (n, 2)")
    return pts


def _planar_values(component, gens, points):
    # Restrict the cone coordinate to one. Numeric coefficients often live in
    # an RDF polynomial ring with the same variables as the arrangement's QQ ring.
    if (len(gens) in (2, 3) and hasattr(component, 'monomial_coefficients')
            and component.parent().variable_names() == tuple(str(g) for g in gens)):
        return evaluate_terms(coefficient_table(component, 2), points)
    if not hasattr(component, 'subs'):
        return np.full(len(points), float(component))
    # Symbolic expressions and fields with extra coordinates retain Sage's
    # substitution semantics (only the third variable is fixed by this chart).
    chart = {gens[2]: 1} if len(gens) > 2 else {}
    return np.asarray([float(component.subs({**chart, gens[0]: x, gens[1]: y}))
                       for x, y in points])


def evaluate_planar_field_batch(A, vf, points: Sequence[Sequence[float]]) -> np.ndarray:
    """Evaluate both velocity components on a batch with the cone chart fixed to one."""
    pts = _planar_points(points)
    return np.column_stack([_planar_values(vf[q], A.S.gens(), pts) for q in range(2)])


def evaluate_planar_vorticity(A, vf, point: Sequence[float]) -> float:
    """Evaluate scalar vorticity ``dv/dx - du/dy`` for a 2-D vector field."""
    return float(evaluate_planar_vorticity_batch(A, vf, [point])[0])


def evaluate_planar_vorticity_batch(A, vf, points: Sequence[Sequence[float]]) -> np.ndarray:
    """Evaluate scalar vorticity at many points.

    The curl is a property of the field, not of the sample, so it is formed once
    and then substituted.  Differentiating inside the loop instead -- as an
    earlier version did -- dominates the cost as soon as the notebooks evaluate
    on a grid.
    """
    from sage.all import diff

    pts = _planar_points(points)
    gens = A.S.gens()
    curl = diff(vf[1], gens[0]) - diff(vf[0], gens[1])
    return _planar_values(curl, gens, pts)


def grid_inside_polygon(
    vertices: Sequence[Sequence[float]],
    nx: int = 90,
    ny: int = 90,
    pad_fraction: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``x``/``y`` grid coordinates and a mask for points inside the polygon."""
    vertices = np.asarray(vertices, dtype=float)
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    pad = pad_fraction * (maxs - mins)
    xs = np.linspace(mins[0] - pad[0], maxs[0] + pad[0], nx)
    ys = np.linspace(mins[1] - pad[1], maxs[1] + pad[1], ny)
    xx, yy = np.meshgrid(xs, ys)
    mask = MplPath(vertices).contains_points(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
    return xs, ys, mask


def field_on_grid(
    evaluator: Callable[[np.ndarray], np.ndarray],
    xs: Sequence[float],
    ys: Sequence[float],
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a planar vector-field callback on a masked grid."""
    xx, yy = np.meshgrid(xs, ys)
    vx = np.full(xx.shape, np.nan, dtype=float)
    vy = np.full(xx.shape, np.nan, dtype=float)
    valid_points = np.column_stack((xx[mask], yy[mask]))
    if len(valid_points):
        values = evaluator(valid_points)
        vx[mask] = values[:, 0]
        vy[mask] = values[:, 1]
    speed = np.hypot(vx, vy)
    return vx, vy, speed


def _polygon_geometry(vertices):
    """Ordered vertices, nonzero edges and twice the oriented polygon area."""
    verts = np.asarray(vertices, dtype=float)
    if verts.ndim != 2 or verts.shape[1] != 2 or not np.isfinite(verts).all():
        raise ValueError("vertices must be finite planar coordinates")
    # Accept explicitly closed polygons and repeated successive vertices.
    if len(verts):
        verts = verts[np.any(verts != np.roll(verts, -1, axis=0), axis=1)]
    if len(verts) < 3:
        raise ValueError("need at least three vertices for a polygon")
    edges = np.roll(verts, -1, axis=0) - verts
    local = verts - verts[0]
    area2 = np.sum(local[:, 0] * edges[:, 1] - local[:, 1] * edges[:, 0])
    if area2 == 0:
        raise ValueError("polygon vertices must be non-collinear and enclose area")
    return verts, edges, area2


def boundary_samples(vertices: Sequence[Sequence[float]], samples_per_edge: int = 120):
    """Sample points, outward unit normals, and arclength in input traversal order."""
    verts, edges, area2 = _polygon_geometry(vertices)
    count = index(samples_per_edge)
    if count < 0:
        raise ValueError("samples_per_edge must be nonnegative")
    lengths = np.linalg.norm(edges, axis=1)
    normals = np.sign(area2) * np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    t = np.linspace(0, 1, count, endpoint=False)
    points = verts[:, None, :] + t[None, :, None] * edges[:, None, :]
    cumulative = np.r_[0., np.cumsum(lengths)]
    arclength = (cumulative[:-1, None] + lengths[:, None] * t) / cumulative[-1]
    return points.reshape(-1, 2), np.repeat(normals, count, axis=0), arclength.ravel()


def monomial_exponents(degree: int, dimension: int = 2):
    """Exponent tuples of the monomials of total degree at most ``degree``.

    Ordered by total degree, then lexicographically, so that columns built from
    them are grouped by degree (``ConvexPolyhedralDomain.boundary_matrix`` relies
    on this).  ``dimension == 0`` gives the single empty tuple, which the
    ``d = 1`` facet restrictions need.
    """
    if dimension < 0:
        raise ValueError("dimension must be non-negative")
    if degree < 0:
        return []
    if dimension == 0:
        return [()]
    out = []
    for total in range(degree + 1):
        # stars and bars: the bar positions determine the exponents
        for bars in combinations(range(total + dimension - 1), dimension - 1):
            previous = -1
            exps = []
            for bar in bars:
                exps.append(bar - previous - 1)
                previous = bar
            exps.append(total + dimension - 1 - previous - 1)
            out.append(tuple(exps))
    return out


def monomial_matrix(points: Sequence[Sequence[float]], degree: int) -> np.ndarray:
    """Evaluate all bivariate monomials up to ``degree`` on ``points``."""
    pts = np.asarray(points, dtype=float)
    return np.column_stack([(pts[:, 0] ** a) * (pts[:, 1] ** b) for a, b in monomial_exponents(degree, 2)])


def velocity_design_matrix(points: Sequence[Sequence[float]], degree: int) -> np.ndarray:
    """Return the least-squares design matrix for unconstrained planar velocity fitting."""
    mon = monomial_matrix(points, degree)
    num_points, num_terms = mon.shape
    design = np.zeros((2 * num_points, 2 * num_terms), dtype=float)
    design[0::2, :num_terms] = mon
    design[1::2, num_terms:] = mon
    return design


def fit_unconstrained_polynomial(points, vectors, degree: int) -> np.ndarray:
    """Fit an unconstrained bivariate polynomial vector field by least squares."""
    mon = monomial_matrix(points, degree)
    rhs = np.asarray(vectors, dtype=float).reshape(-1, 2)
    # The old block-diagonal design had twice as many rows and columns.
    cutoff = 2 * max(mon.shape) * np.finfo(float).eps
    coeffs = np.linalg.lstsq(mon, rhs, rcond=cutoff)[0]
    return coeffs.T.ravel()


def evaluate_polynomial_field(coeffs, points, degree: int) -> np.ndarray:
    """Evaluate coefficients from ``fit_unconstrained_polynomial`` at points."""
    mon = monomial_matrix(points, degree)
    num_terms = mon.shape[1]
    coeffs = np.asarray(coeffs, dtype=float)
    return np.column_stack((mon @ coeffs[:num_terms], mon @ coeffs[num_terms:]))


def vorticity_on_grid(evaluator: Callable[[np.ndarray], np.ndarray], xs, ys, mask) -> np.ndarray:
    """Evaluate a scalar vorticity callback on a masked grid."""
    xx, yy = np.meshgrid(xs, ys)
    vort = np.full(xx.shape, np.nan, dtype=float)
    valid_points = np.column_stack((xx[mask], yy[mask]))
    if len(valid_points):
        vort[mask] = evaluator(valid_points)
    return vort


def rk4_trajectories(velocity, seeds, t_end: float, step: float, stop=None) -> np.ndarray:
    """Integrate particles in a steady field by the classical Runge-Kutta method.

    ``velocity`` maps an ``(N, d)`` array of positions to velocities.  The
    result has shape ``(N, steps + 1, d)`` with ``steps = round(t_end / step)``.
    ``stop`` maps positions to a boolean mask; a particle for which it is true
    stays where it is from then on, which keeps particles that have left a
    domain from being carried through a field that is meaningless outside.
    """
    points = np.array(seeds, dtype=float)
    moving = np.ones(len(points), dtype=bool)
    track = [points.copy()]
    for _ in range(int(round(t_end / step))):
        k1 = velocity(points)
        k2 = velocity(points + 0.5 * step * k1)
        k3 = velocity(points + 0.5 * step * k2)
        k4 = velocity(points + step * k3)
        points = points + np.where(moving[:, None], step / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
        if stop is not None:
            moving &= ~np.asarray(stop(points), dtype=bool)
        track.append(points.copy())
    return np.stack(track, axis=1)


def sample_points_in_polyhedron(vertices, n: int, seed: Optional[int] = None) -> np.ndarray:
    """Uniformly sample points inside a 3-D convex polyhedron by rejection."""
    from scipy.spatial import Delaunay

    verts = np.asarray(vertices, dtype=float)
    n = index(n)
    if n < 0:
        raise ValueError("n must be nonnegative")
    rng = _rng(seed)
    tri = Delaunay(verts)
    lo, hi = verts.min(0), verts.max(0)
    out = []
    while len(out) < n:
        batch = rng.uniform(lo, hi, size=(max(4 * n, 1024), 3))
        out.extend(batch[tri.find_simplex(batch) >= 0])
    return np.asarray(out[:n], dtype=float).reshape(-1, 3)
