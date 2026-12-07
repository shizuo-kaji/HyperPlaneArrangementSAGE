"""Synthetic tangential vector fields on convex polygons for testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.path import Path

from .field_tools import _polygon_geometry, _rng, sample_random_points_in_polygon


@dataclass
class Vortex:
    """Simple Rankine vortex used in the synthetic flow."""

    center: np.ndarray
    gamma: float
    core_radius: float


class ConvexPolygonFlow:
    r"""
    Generate a tangential vector field inside a convex polygon via a simple
    vortex-based fluid simulation.

    The simulation consists of advecting a handful of Rankine vortices and
    evaluating the induced velocity field with a slip boundary projection. The
    boundary projection changes the divergence of the raw vortex field.
    Velocities can be sampled in the interior and on the exterior walls.

    INPUT:

    - ``vertices`` -- iterable of ``(x, y)`` coordinates describing a convex
      polygon (counter-clockwise orientation is enforced automatically).
    - ``n_vortices`` -- number of vortices to seed (default: 4).
    - ``gamma_range`` -- tuple ``(min, max)`` controlling vortex strengths.
    - ``core_radius`` -- radius parameter for each Rankine vortex.
    - ``projection_length`` -- characteristic length scale (in the same units as
      the polygon) used when projecting the velocity onto the boundary tangent;
      the projection weight decays exponentially with distance to the boundary.
    - ``n_steps`` -- number of explicit Euler advection steps applied to the
      vortices (default: 25).
    - ``dt`` -- time step for the vortex advection.
    - ``seed`` -- optional integer used to seed NumPy's RNG for reproducible
      samples.

    """

    def __init__(
        self,
        vertices: Sequence[Tuple[float, float]],
        *,
        n_vortices: int = 4,
        gamma_range: Tuple[float, float] = (-3.0, 3.0),
        core_radius: float = 0.05,
        projection_length: float = 0.05,
        n_steps: int = 25,
        dt: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        r"""
        Initialize the object.
        """
        verts, _, area2 = _polygon_geometry(vertices)
        self.rng = _rng(seed)
        self.vertices = verts if area2 > 0 else verts[::-1]
        if core_radius < 0 or not np.isfinite(core_radius):
            raise ValueError("core_radius must be finite and nonnegative")
        self.path = Path(self.vertices)
        self.bounds = np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])
        self.centroid = self.vertices.mean(axis=0)
        self.projection_length = projection_length
        self.edges = self._precompute_edges(self.vertices)
        self._normals = np.asarray([normal for normal, _, _ in self.edges])
        self._wall_tol = 16 * np.finfo(float).eps * np.max(np.ptp(verts, axis=0))
        if any(max(self._signed_distances(p)) > self._wall_tol for p in verts):
            raise ValueError("vertices must describe a convex polygon in boundary order")
        self.vortices: List[Vortex] = self._seed_vortices(n_vortices, gamma_range, core_radius)
        self._advect_vortices(n_steps=n_steps, dt=dt)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def velocity(self, point: Tuple[float, float]) -> np.ndarray:
        """Return the tangential velocity at ``point``."""
        point_arr = np.array(point, dtype=float)
        distances = self._signed_distances(point_arr)
        if not np.all(distances <= self._wall_tol):
            raise ValueError("point lies outside the polygon")
        if self._corner_directions(distances) is not None:
            return np.zeros(2)  # the common tangent space at a corner
        j = int(np.argmax(distances))
        normal = self._normals[j]
        value = self._raw_velocity(point_arr)
        weight = np.exp(min(distances[j], 0.0) / max(self.projection_length, 1e-6))
        return value - weight * normal.dot(value) * normal

    def _signed_distances(self, point):
        return np.einsum('ij,ij->i', self._normals, point - self.vertices)

    def _corner_directions(self, distances):
        active = self._normals[distances >= -self._wall_tol]
        if len(active) < 2:
            return None
        tangent = np.array([active[0, 1], -active[0, 0]])
        angles = np.abs(active @ tangent)
        j = int(np.argmax(angles))
        if angles[j] > 16 * np.finfo(float).eps:
            return np.array([tangent, [active[j, 1], -active[j, 0]]])
        return None

    def _velocity_jacobian(self, point, h):
        """Finite differences along two independent feasible directions."""
        if not np.isfinite(h) or h <= 0:
            raise ValueError("h must be finite and positive")
        point = np.asarray(point, dtype=float)
        distances = self._signed_distances(point)
        if not np.all(distances <= self._wall_tol):
            raise ValueError("point lies outside the polygon")
        slack = np.maximum(-distances, 0)
        # Cartesian coordinate lines can miss both sides of an oblique corner.
        directions = self._corner_directions(distances)
        if directions is None:
            directions = np.eye(2)

        derivatives = []
        for direction in directions:
            slope = self._normals @ direction
            # Roundoff in an edge's own normal/tangent dot product is zero.
            axis_tol = 16 * np.finfo(float).eps
            plus, minus = slope > axis_tol, slope < -axis_tol
            forward = np.min(slack[plus] / slope[plus])
            backward = np.min(-slack[minus] / slope[minus])
            if min(forward, backward) >= h:
                diff = self.velocity(point + h * direction) - self.velocity(point - h * direction)
                deriv = diff / (2 * h)
            else:
                step = min(h, max(forward, backward) / 2)
                if backward > forward:
                    step = -step
                shift = step * direction
                deriv = (-3 * self.velocity(point) + 4 * self.velocity(point + shift)
                         - self.velocity(point + 2 * shift)) / (2 * step)
            derivatives.append(deriv)
        return np.linalg.solve(directions, derivatives)

    def vorticity(self, point: Tuple[float, float], h: float = 1e-4) -> float:
        """Scalar vorticity ∂v/∂x - ∂u/∂y, using interior stencils near walls."""
        jac = self._velocity_jacobian(point, h)
        return float(jac[0, 1] - jac[1, 0])

    def divergence(self, point: Tuple[float, float], h: float = 1e-4) -> float:
        """Divergence ∂u/∂x + ∂v/∂y, using interior stencils near walls."""
        return float(np.trace(self._velocity_jacobian(point, h)))

    def sample_random_points(self, n: int) -> np.ndarray:
        """Sample ``n`` points uniformly inside the polygon via rejection."""
        return sample_random_points_in_polygon(self.vertices, n, seed=self.rng,
                                               max_attempts_factor=20)

    def sample_velocity(self, n: int, noise: float = 0.0) -> Dict[Tuple[float, float], np.ndarray]:
        """Return ``n`` random points mapped to their velocity vectors."""
        points = self.sample_random_points(n)
        result: Dict[Tuple[float, float], np.ndarray] = {}
        for pt in points:
            vel = self.velocity(tuple(pt))
            if noise > 0:
                vel += self.rng.normal(scale=noise, size=2)
            result[(float(pt[0]), float(pt[1]))] = vel
        return result

    # ------------------------------------------------------------------
    # simulation helpers
    # ------------------------------------------------------------------
    def _seed_vortices(
        self,
        n_vortices: int,
        gamma_range: Tuple[float, float],
        core_radius: float,
    ) -> List[Vortex]:
        r"""
        Internal helper method `_seed_vortices`.
        """
        centers = self.sample_random_points(n_vortices)
        gammas = self.rng.uniform(gamma_range[0], gamma_range[1], size=n_vortices)
        return [Vortex(center=center, gamma=float(gamma), core_radius=core_radius)
                for center, gamma in zip(centers, gammas)]

    def _advect_vortices(self, n_steps: int, dt: float) -> None:
        r"""
        Internal helper method `_advect_vortices`.
        """
        if n_steps <= 0:
            return
        for _ in range(n_steps):
            updates: List[np.ndarray] = []
            for idx, vort in enumerate(self.vortices):
                vel = self._raw_velocity(vort.center, skip_index=idx)
                updates.append(vel)
            for vort, vel in zip(self.vortices, updates):
                new_center = vort.center + dt * vel
                vort.center = self._project_inside(new_center)

    # ------------------------------------------------------------------
    # geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _precompute_edges(verts: np.ndarray) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        r"""
        Internal helper method `_precompute_edges`.
        """
        edges: List[Tuple[np.ndarray, float, np.ndarray]] = []
        n = verts.shape[0]
        for i in range(n):
            p1 = verts[i]
            p2 = verts[(i + 1) % n]
            tangent = p2 - p1
            length = np.linalg.norm(tangent)
            if length == 0:
                continue
            tangent /= length
            normal = np.array([tangent[1], -tangent[0]])
            c = -normal.dot(p1)
            edges.append((normal, c, tangent))
        return edges

    def _project_inside(self, point: np.ndarray) -> np.ndarray:
        r"""
        Internal helper method `_project_inside`.
        """
        if self.path.contains_point(point):
            return point
        direction = self.centroid - point
        for alpha in np.linspace(0.1, 1.0, 10):
            candidate = point + alpha * direction
            if self.path.contains_point(candidate):
                return candidate
        return self.centroid.copy()

    # ------------------------------------------------------------------
    # field evaluation helpers
    # ------------------------------------------------------------------
    def _raw_velocity(self, point: np.ndarray, skip_index: Optional[int] = None) -> np.ndarray:
        r"""
        Internal helper method `_raw_velocity`.
        """
        vel = np.zeros(2)
        for idx, vort in enumerate(self.vortices):
            if skip_index is not None and idx == skip_index:
                continue
            vel += self._rankine_velocity(point, vort)
        return vel

    @staticmethod
    def _rankine_velocity(point: np.ndarray, vort: Vortex) -> np.ndarray:
        r"""
        Internal helper method `_rankine_velocity`.
        """
        delta = point - vort.center
        denominator = max(float(delta @ delta), vort.core_radius ** 2)
        if denominator == 0:
            return np.zeros(2)
        return (vort.gamma / (2 * np.pi * denominator)) * np.array([-delta[1], delta[0]])


__all__ = ['ConvexPolygonFlow', 'Vortex']
