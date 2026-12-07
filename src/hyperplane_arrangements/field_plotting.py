"""Matplotlib panels and PyVista glyphs for field-reconstruction figures."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon as PolygonPatch

from .field_tools import field_on_grid, polygon_outline, vorticity_on_grid


def plot_polygon(ax, vertices: Sequence[Sequence[float]], **kwargs) -> None:
    """Draw a closed polygon outline on a Matplotlib axis."""
    outline = polygon_outline(vertices)
    style = {"color": "black", "linewidth": 1.5}
    style.update(kwargs)
    ax.plot(outline[:, 0], outline[:, 1], **style)


def plot_stream_panel(
    ax,
    vertices: Sequence[Sequence[float]],
    xs: Sequence[float],
    ys: Sequence[float],
    mask: np.ndarray,
    evaluator: Callable[[np.ndarray], np.ndarray],
    title: str,
    obs_points: Optional[Sequence[Sequence[float]]] = None,
    obs_vectors: Optional[Sequence[Sequence[float]]] = None,
    density: float = 1.05,
) -> None:
    """Plot clipped streamlines for a planar vector field on a polygon."""
    vx, vy, speed = field_on_grid(evaluator, xs, ys, mask)
    vx_masked = np.ma.array(vx, mask=~mask)
    vy_masked = np.ma.array(vy, mask=~mask)
    speed_masked = np.ma.array(speed, mask=~mask)

    stream = ax.streamplot(
        xs,
        ys,
        vx_masked,
        vy_masked,
        color=speed_masked,
        cmap="viridis",
        density=density,
        linewidth=1.15,
        arrowsize=0.9,
    )
    clip_patch = PolygonPatch(np.asarray(vertices, dtype=float), closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(clip_patch)
    stream.lines.set_clip_path(clip_patch)
    stream.arrows.set_clip_path(clip_patch)

    plot_polygon(ax, vertices)
    if obs_points is not None and obs_vectors is not None:
        pts = np.asarray(obs_points, dtype=float)
        vecs = np.asarray(obs_vectors, dtype=float)
        ax.quiver(pts[:, 0], pts[:, 1], vecs[:, 0], vecs[:, 1], color="r")
        sing_points = pts[(vecs**2).sum(axis=1) < 1e-10]
        if len(sing_points) > 0:
            ax.scatter(sing_points[:, 0], sing_points[:, 1], marker="*", c="r", s=100)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def plot_vorticity_panel(
    ax,
    vertices,
    xs,
    ys,
    mask,
    evaluator,
    title: str,
    obs_points=None,
    obs_values=None,
    norm=None,
    cmap: str = "RdBu_r",
):
    """Plot scalar vorticity contours clipped to a polygon."""
    vort = vorticity_on_grid(evaluator, xs, ys, mask)
    vort_masked = np.ma.array(vort, mask=~mask)

    if norm is None:
        vmax = np.ma.abs(vort_masked).max()
        if vmax == 0:
            vmax = 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    cf = ax.contourf(xs, ys, vort_masked, levels=50, cmap=cmap, norm=norm, extend="both")
    ax.contour(xs, ys, vort_masked, levels=10, colors="black", linewidths=0.5, alpha=0.3)
    plot_polygon(ax, vertices)

    if obs_points is not None and obs_values is not None:
        ax.scatter(
            obs_points[:, 0],
            obs_points[:, 1],
            c=obs_values,
            cmap=cmap,
            norm=norm,
            s=40,
            edgecolors="black",
            linewidths=0.5,
            zorder=3,
        )

    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    return cf


def pv_polyhedron_mesh(vertices):
    """Create a PyVista triangular surface mesh for a convex 3-D polyhedron."""
    from scipy.spatial import ConvexHull
    import pyvista as pv

    verts = np.asarray(vertices, dtype=float)
    hull = ConvexHull(verts)
    faces = []
    for simplex in hull.simplices:
        faces.extend([3, *simplex])
    return pv.PolyData(verts, faces=faces)


def add_arrows(plotter, origins, vectors, color="viridis", scale=1.0, scalar_name="speed", opacity=0.7, clim=None):
    """Add a PyVista arrow-glyph layer."""
    import pyvista as pv

    origins = np.asarray(origins, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    speed = np.linalg.norm(vectors, axis=1)
    cloud = pv.PolyData(origins)
    cloud["vectors"] = vectors * scale
    cloud[scalar_name] = speed
    arrows = cloud.glyph(orient="vectors", scale="vectors", factor=1.0)
    if isinstance(color, str) and color in ["viridis", "plasma", "coolwarm", "RdBu_r"]:
        plotter.add_mesh(arrows, scalars=scalar_name, cmap=color, opacity=opacity, clim=clim, show_scalar_bar=False)
    else:
        plotter.add_mesh(arrows, color=color, opacity=opacity, show_scalar_bar=False)


def add_observation_arrows(plotter, obs_dict, scale: float = 1.0) -> None:
    """Overlay observation arrows in red and singular observations as red points."""
    import pyvista as pv

    pts = np.array(list(obs_dict.keys()), dtype=float)
    vecs = np.array(list(obs_dict.values()), dtype=float)
    speed_sq = (vecs**2).sum(axis=1)

    nonzero = speed_sq > 1e-10
    if nonzero.any():
        add_arrows(plotter, pts[nonzero], vecs[nonzero], color="red", scale=scale, opacity=1.0)

    singular = ~nonzero
    if singular.any():
        sing_cloud = pv.PolyData(pts[singular])
        plotter.add_mesh(sing_cloud, color="red", point_size=100 * scale, render_points_as_spheres=True, opacity=0.5)
