r"""Continuous piecewise polynomial tangential fields on non-convex domains.

A convex polyhedron is the natural domain for the divisibility conditions of
:mod:`~hyperplane_arrangements.polyhedral_domain`, but most real containers are
not convex.  This module implements the extension of the paper: decompose the
domain `\mathcal Q` into convex cells `\Delta = \{\mathcal P_1, \ldots,
\mathcal P_C\}` meeting face to face, impose tangency **only at the exterior
facets** of each cell, and then glue by matching polynomial traces on the shared
faces.

Concretely, for each cell put

.. math::

    V_{c,k} = \{\xi \in R_{\le k}^d : h_i \mid \xi[h_i] \text{ for } i \in \mathrm{ext}(c)\},

which is the tangential model of the convex domain cut out by the *exterior*
facets alone -- a cell with no exterior facet simply gets all of `R_{\le k}^d`.
The continuity conditions are collected by

.. math::

    \Gamma_k : \bigoplus_c V_{c,k} \longrightarrow
    \bigoplus_{c < c'} \bigl[(R/I(F_{cc'}))_{\le k}\bigr]^d,
    \qquad (\xi_c)_c \longmapsto (\xi_c - \xi_{c'} \bmod I(F_{cc'})),

where `F_{cc'} = \mathcal P_c \cap \mathcal P_{c'}` and `I(F)` is the ideal of
its affine hull.  The space of continuous piecewise fields of degree at most `k`
on `\mathcal Q`, tangent to the exterior boundary, is `W_k(\Delta) = \ker
\Gamma_k`.

Interior facets are **matching interfaces, not walls**: no tangency is imposed
there, so the flow passes between cells.  Every common face is used, of any
dimension, which is why no connectivity hypothesis on the decomposition is
needed -- a pair of cells meeting only in a vertex still has its one matching
condition imposed.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from operator import index
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sage.matrix.constructor import matrix, zero_matrix
from sage.misc.cachefunc import cached_method
from sage.modules.free_module_element import vector
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from .polyhedral_domain import (
    ConvexPolyhedralDomain,
    _sample_facet,
    _to_field,
)
from .field_tools import _rng, coefficient_table, evaluate_terms, monomial_exponents as _monomial_exponents
from .fit import (FitReport, InterpolationData, _fit_basis, _is_exact_scalar,
                  _project_velocity, _velocity_residual_floor)
from .vector_field import VectorField, VectorFieldModule

__all__ = [
    'PolyhedralComplex',
    'PiecewiseField',
    'l_shape',
    'square_annulus',
    'irregular_annulus',
    'plus_shape',
]


# ----------------------------------------------------------------------------
@dataclass
class _Cell:
    """One convex cell, split into its exterior and interior facets."""

    index: int
    polyhedron: object                     # a Sage Polyhedron
    facets: object                         # all facet rows, m x (d+1)
    exterior: Tuple[int, ...]
    domain: ConvexPolyhedralDomain         # the exterior facets only

    def vertices(self) -> List[Tuple[float, ...]]:
        return [tuple(float(c) for c in v) for v in self.polyhedron.vertices_list()]


class PiecewiseField:
    """A continuous piecewise polynomial field: one local field per cell.

    Evaluation picks any cell containing the point; the traces match, so the
    answer does not depend on which one.
    """

    def __init__(self, complex_: 'PolyhedralComplex', fields: Sequence[VectorField]):
        self.complex = complex_
        self.fields = list(fields)

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, item):
        return self.fields[item]

    def __iter__(self):
        return iter(self.fields)

    def evaluate(self, points) -> np.ndarray:
        """Evaluate at one point or at many, cell by cell.

        Points outside the domain come back as ``nan``, which is what a masked
        contour or streamline plot wants.
        """
        return self._batch(points, lambda local, d: [c for c in list(local)[:d]])

    def _batch(self, points, select, cell=None) -> np.ndarray:
        d = self.complex.d
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if cell is None:
            owner = self.complex.cells_containing(pts)
        else:
            cell = index(cell)
            if not 0 <= cell < len(self.fields):
                raise ValueError('cell index is outside the complex')
            owner = np.where(self.complex._cell_slack(cell, pts) <= 1e-9, cell, -1)
        polynomials = [select(local, d) for local in self.fields]
        width = len(polynomials[0]) if polynomials else 0
        out = np.full((pts.shape[0], width), np.nan, dtype=float)
        for c in range(len(self.fields)):
            mask = owner == c
            if not mask.any():
                continue
            block = pts[mask]
            for q in range(width):
                out[mask, q] = evaluate_terms(coefficient_table(polynomials[c][q], d), block)
        return out

    def interface_mismatch(self, samples_per_face: int = 40, seed=None,
                           order: int = 0) -> float:
        """The largest sampled jump of the field across a shared face.

        ``order=0`` is the jump in the values, which is round-off for any
        element of `W_k(\\Delta)`.  ``order=r`` is the largest jump among the
        partial derivatives of order exactly `r`, so the profile over
        `r = 0, 1, 2, ...` reads off how smooth the field actually is: a field
        glued with ``smoothness=s`` has round-off up to `r = s` and a jump at
        `r = s + 1`.
        """
        return self.complex.interface_mismatch(self, samples_per_face, seed=seed, order=order)

    def smoothness_profile(self, max_order: int = 3, samples_per_face: int = 25,
                           seed=None) -> List[float]:
        """``[interface_mismatch(order=r) for r in range(max_order + 1)]``."""
        return [self.interface_mismatch(samples_per_face, seed=seed, order=r)
                for r in range(int(max_order) + 1)]

    def vorticity(self, points, *, cell=None) -> np.ndarray:
        """Scalar vorticity ``d(xi_2)/dx - d(xi_1)/dy`` at one point or many.

        On a merely continuous interface the two values can differ. Pass a
        cell index to select its one-sided trace. Points outside the selected
        cell return NaN.
        """
        if self.complex.d != 2:
            raise NotImplementedError('scalar vorticity is planar only')
        return self._batch(points, lambda local, _d: [local.curl()], cell=cell)[:, 0]

    def divergence(self, points, *, cell=None) -> np.ndarray:
        """Cellwise divergence, optionally selecting a one-sided interface trace."""
        return self._batch(points, lambda local, _d: [local.divergence()], cell=cell)[:, 0]

    def boundary_leakage(self, samples_per_facet: int = 120, seed=None) -> np.ndarray:
        """Sampled `|\\xi \\cdot n|` on the exterior boundary of the domain."""
        return self.complex.boundary_leakage(self, samples_per_facet, seed=seed)

    def _repr_(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        degrees = [int(f.degree()) if any(c != 0 for c in f) else -1 for f in self.fields]
        return f'Piecewise field on {len(self.fields)} cells, local degrees {degrees}'


# ----------------------------------------------------------------------------
class PolyhedralComplex:
    r"""A face-to-face decomposition of a polyhedral domain into convex cells.

    INPUT:

    - ``cells`` -- cell closures as vertex lists or Sage ``Polyhedron``
      objects, or their Sage ``interior()`` objects. Traces and boundary
      observations are taken on the closures.
    - ``base_field`` -- default ``QQ``; exact arithmetic keeps the rank of
      `\Gamma_k`, and hence the reported dimension, exact.

    A facet of a cell counts as **interior** when some other cell meets it in a
    face of dimension `d-1`; every other facet is exterior and carries the
    tangency condition.  This is read off the decomposition, so the caller does
    not have to label the facets by hand.

    EXAMPLES:

    The L-shaped domain of the paper, at degree 3::

        sage: from hyperplane_arrangements.piecewise import l_shape
        sage: X = l_shape()
        sage: X.local_dimensions(3)
        [12, 9, 9]
        sage: X.gluing_matrix(3).rank()
        12
        sage: X.dimension(3)
        18
    """

    def __init__(self, cells, *, base_field=QQ):
        from sage.geometry.polyhedron.constructor import Polyhedron

        self.K = base_field
        polyhedra = []
        for cell in cells:
            if hasattr(cell, 'closure'):
                cell = cell.closure()
            if hasattr(cell, 'Hrepresentation'):
                polyhedra.append(cell)
            else:
                polyhedra.append(Polyhedron(vertices=[[_to_field(c, base_field) for c in v]
                                                      for v in cell], base_ring=base_field))
        if not polyhedra:
            raise ValueError('a decomposition needs at least one cell')
        dims = {p.ambient_dim() for p in polyhedra}
        if len(dims) != 1:
            raise ValueError('all cells must live in the same ambient space')
        self.d = dims.pop()
        for p in polyhedra:
            if p.dim() != self.d:
                raise ValueError('every cell must be full-dimensional')

        self._faces = []
        self._interfaces = []
        interior = [set() for _ in polyhedra]
        for c, c2 in itertools.combinations(range(len(polyhedra)), 2):
            left, right = polyhedra[c], polyhedra[c2]
            shared = left.intersection(right)
            if shared.is_empty():
                continue
            if shared.dim() == self.d:
                raise ValueError(f'cells {c} and {c2} have overlapping interiors')
            point = shared.representative_point()
            active = self._face_facets(left, right, point)
            active2 = self._face_facets(right, left, point)
            self._faces.append((c, c2, shared))
            if shared.dim() == self.d - 1:
                i, = active
                j, = active2
                interior[c].add(i)
                interior[c2].add(j)
                self._interfaces.append((c, c2, i, j))

        self.cells: List[_Cell] = []
        facet_rows = [self._facet_rows(p) for p in polyhedra]
        for c, (poly, rows) in enumerate(zip(polyhedra, facet_rows)):
            exterior = tuple(i for i in range(rows.nrows()) if i not in interior[c])
            if exterior:
                domain = ConvexPolyhedralDomain([list(rows.row(i)) for i in exterior],
                                                base_field=base_field)
            else:
                domain = ConvexPolyhedralDomain.whole_space(self.d, base_field=base_field)
            domain._vertices = [] if poly.n_lines() else [tuple(v) for v in poly.vertices_list()]
            self.cells.append(_Cell(c, poly, rows, exterior, domain))

        self._basis_cache: Dict[Tuple[int, str, int, Optional[str]], List[PiecewiseField]] = {}
        # Float copies of the facet rows.  ``cell_containing`` is called once per
        # plotted grid point, and converting Sage rationals inside that loop was
        # costing more than every polynomial evaluation put together.
        self._facet_normals = [
            np.asarray([[float(cell.facets[i, q]) for q in range(self.d)]
                        for i in range(cell.facets.nrows())], dtype=float)
            for cell in self.cells]
        self._facet_offsets = [
            np.asarray([float(cell.facets[i, self.d])
                        for i in range(cell.facets.nrows())], dtype=float)
            for cell in self.cells]

    # -- construction helpers ---------------------------------------------
    def _facet_rows(self, polyhedron):
        r"""Facet rows `(\alpha, \ell)` with `\langle\alpha,x\rangle+\ell \le 0` inside.

        Sage writes its inequalities as `b + \langle a, x\rangle \ge 0`, so the
        sign is flipped to match the convention of
        :class:`ConvexPolyhedralDomain`.
        """
        rows = []
        for ieq in polyhedron.inequalities_list():
            offset, normal = ieq[0], ieq[1:]
            rows.append([-self.K(c) for c in normal] + [-self.K(offset)])
        return matrix(self.K, len(rows), self.d + 1, rows)

    @staticmethod
    def _face_facets(own, other, point):
        """Facet indices through a relative interior point of the intersection."""
        facets = own.inequalities()
        active = [i for i, facet in enumerate(facets) if facet.eval(point) == 0]
        # The intersection must be the entire face cut out by these equations.
        # Test its generators, including directions at infinity for unbounded cells.
        for generator in own.Vrepresentation():
            if all(facets[i].eval(generator) == 0 for i in active):
                if not all(facet.contains(generator) for facet in other.inequalities()):
                    raise ValueError('cells must meet face-to-face')
        return active

    # -- the local and global model spaces ---------------------------------
    @cached_method
    def homogeneous_generators(self, smoothness: int = 0) -> VectorFieldModule:
        """Generate the graded kernel of the simultaneous matching equations.

        Each homogeneous generator has d spatial components per cell in cell
        order, in the common cone ring (homogenizing variable last). Reuse
        the module at multiple degrees via ``basis(k, method='global-syzygy',
        smoothness=r)``. This optional Singular computation can be expensive.
        """
        from ._graded_piecewise import homogeneous_generators

        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        return homogeneous_generators(self, smoothness)

    def local_basis(self, degree: int, method: str = 'restriction', *,
                    constraint=None) -> List[VectorFieldModule]:
        """Local exterior-tangent bases, optionally in a differential kernel.

        The constraint names are those of `ConvexPolyhedralDomain.basis`.
        Taking its kernel cell by cell before matching gives the same space as
        imposing the differential equations on the assembled piecewise basis.
        """
        degree = index(degree)
        local_method = 'syzygy' if method == 'global-syzygy' else method
        return [cell.domain.basis(degree, constraint=constraint or 'tangential', method=local_method)
                for cell in self.cells]

    def local_dimensions(self, degree: int, method: str = 'restriction', *,
                         constraint=None) -> List[int]:
        """`\\dim V_{c,degree}` for each cell."""
        return [len(b) for b in self.local_basis(degree, method=method, constraint=constraint)]

    def gluing_matrix(self, degree: int, method: str = 'restriction', smoothness: int = 0,
                      *, constraint=None):
        r"""The matrix of `\Gamma_k`.

        Columns are the concatenated local bases, in cell order.  The row block
        of a pair `(c, c')` expresses `\xi_c - \xi_{c'} \equiv 0 \pmod{I(F)}`
        componentwise, realised by restricting to a parameterisation of the
        affine hull of `F` and reading off coefficients.  A shared vertex gives
        one row per component; a shared facet gives `\binom{k+d-1}{d-1}` of them.

        ``smoothness=r`` additionally matches every partial derivative of order
        at most `r` across each shared face, giving a `C^r` piecewise field
        rather than a merely continuous one.  Across a shared facet with
        equation `h = 0` that is exactly divisibility of each component of
        `\xi_c - \xi_{c'}` by `h^{r+1}` -- the usual matching condition of
        spline theory.  The default `r = 0` is plain continuity.
        """
        degree = index(degree)
        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        bases = self.local_basis(degree, method=method, constraint=constraint)
        return self._glue(bases, degree, smoothness)

    def _glue(self, bases, k, smoothness):
        widths = [len(b) for b in bases]
        offsets = np.concatenate(([0], np.cumsum(widths))).astype(int)
        total = int(offsets[-1])
        if total == 0:
            return zero_matrix(self.K, 0, 0)

        blocks = []
        for c, c2, face in self._faces:
            trace_c = self._trace_coefficients(bases[c], face, k, smoothness)
            trace_c2 = self._trace_coefficients(bases[c2], face, k, smoothness)
            n_rows = trace_c.nrows()
            block = zero_matrix(self.K, n_rows, total)
            if widths[c]:
                block.set_block(0, int(offsets[c]), trace_c)
            if widths[c2]:
                block.set_block(0, int(offsets[c2]), -trace_c2)
            blocks.append(block)

        if not blocks:
            return zero_matrix(self.K, 0, total)
        out = zero_matrix(self.K, sum(b.nrows() for b in blocks), total)
        row = 0
        for block in blocks:
            out.set_block(row, 0, block)
            row += block.nrows()
        return out

    def _trace_coefficients(self, basis: VectorFieldModule, face, k: int,
                            smoothness: int = 0):
        r"""Coefficients of the traces of ``basis`` on the affine hull of ``face``.

        The affine hull is parameterised as `x = p_0 + \sum_j t_j w_j`; each
        component is pulled back to `K[t_1, \ldots, t_r]` and expanded in the
        monomials of degree at most `k`.  For a shared vertex `r = 0` and the
        trace is plain evaluation.

        Taylor coefficients transverse to the face through order `s` determine
        the class modulo the `(s+1)`st power of its affine ideal. Only those
        derivatives are needed since each trace is already a polynomial in all
        tangent coordinates. A derivative of order `j` has degree at most `k-j`.
        """
        origin, directions = self._affine_hull(face)
        r = len(directions)
        # The tangential directions are in row echelon form. Unit vectors at
        # the nonpivot coordinates complete them to an affine coordinate frame.
        pivots = {next(q for q, value in enumerate(w) if value) for w in directions}
        transverse = [q for q in range(self.d) if q not in pivots]
        orders = _monomial_exponents(min(smoothness, k), len(transverse))
        indices = {j: {e: i for i, e in enumerate(_monomial_exponents(k - j, r))}
                   for j in range(min(smoothness, k) + 1)}
        n_rows = self.d * sum(len(indices[sum(alpha)]) for alpha in orders)
        out = zero_matrix(self.K, n_rows, len(basis))
        if not basis:
            return out

        S = basis[0].S
        T = PolynomialRing(self.K, 't', max(r, 1))
        t = T.gens()
        images = []
        for q in range(self.d):
            image = T(origin[q])
            for j in range(r):
                image += T(directions[j][q]) * t[j]
            images.append(image)
        images.append(T.one())          # the homogenising variable goes to 1
        phi = S.hom(images, T)

        spatial = S.gens()[:self.d]
        offset = 0
        for alpha in orders:
            row_index = indices[sum(alpha)]
            for j, g in enumerate(basis):
                for q in range(self.d):
                    component = g[q]
                    for axis, order in zip(transverse, alpha):
                        for _ in range(order):
                            component = component.derivative(spatial[axis])
                    if component == 0:
                        continue
                    pulled = phi(component)
                    if pulled == 0:
                        continue
                    for exps, coeff in pulled.monomial_coefficients().items():
                        key = tuple(int(e) for e in exps[:r]) if r else ()
                        out[offset + row_index[key] * self.d + q, j] = coeff
            offset += self.d * len(row_index)
        return out

    def _affine_hull(self, face):
        """A base point and a basis of the direction space of ``aff(face)``."""
        vertices = [vector(self.K, [self.K(c) for c in v]) for v in face.vertices_list()]
        rays = [vector(self.K, [self.K(c) for c in v]) for v in face.rays_list()]
        lines = [vector(self.K, [self.K(c) for c in v]) for v in face.lines_list()]
        if not vertices:
            raise ValueError('a shared face with no vertex is not supported')
        origin = vertices[0]
        spanning = [v - origin for v in vertices[1:]] + rays + lines
        if not spanning:
            return origin, []
        M = matrix(self.K, spanning)
        basis = [row for row in M.row_space().basis()]
        return origin, basis

    def basis(self, degree: int, method: str = 'restriction', smoothness: int = 0, *,
              constraint=None) -> List[PiecewiseField]:
        r"""A basis of `W_k(\Delta) = \ker \Gamma_k`.

        ``smoothness=r`` asks for `C^r` matching rather than plain continuity;
        see :meth:`gluing_matrix`. With ``method='global-syzygy'``, use the
        cached all-degree module from :meth:`homogeneous_generators`.
        """
        degree = index(degree)
        smoothness = index(smoothness)
        if smoothness < 0:
            raise ValueError('smoothness must be a nonnegative integer')
        key = (degree, method, smoothness, constraint)
        # A user-supplied operator can depend on mutable parameters.
        cached = None if callable(constraint) else self._basis_cache.get(key)
        if cached is not None:
            return cached
        if method == 'global-syzygy':
            from ._graded_piecewise import affine_component

            if constraint is not None and constraint not in ('tangential',):
                raise ValueError("use method='syzygy' or 'restriction' for differential constraints")
            out = affine_component(self, self.homogeneous_generators(smoothness), degree)
            self._basis_cache[key] = out
            return out
        bases = self.local_basis(degree, method=method, constraint=constraint)
        widths = [len(b) for b in bases]
        offsets = np.concatenate(([0], np.cumsum(widths))).astype(int)
        gluing = self._glue(bases, degree, smoothness)
        if gluing.nrows() == 0:
            kernel_rows = matrix.identity(self.K, int(offsets[-1])).rows()
        else:
            kernel_rows = gluing.right_kernel().matrix().rows()

        out = []
        for row in kernel_rows:
            fields = []
            for c, base in enumerate(bases):
                S = self.cells[c].domain.S
                comps = [S.zero()] * self.d
                for j, g in enumerate(base):
                    coeff = row[int(offsets[c]) + j]
                    if coeff:
                        for q in range(self.d):
                            comps[q] += coeff * g[q]
                fields.append(VectorField(vector(S, comps), S))
            out.append(PiecewiseField(self, fields))
        if not callable(constraint):
            self._basis_cache[key] = out
        return out

    def dimension(self, degree: int, method: str = 'restriction', smoothness: int = 0,
                  *, constraint=None) -> int:
        r"""`\dim W_k(\Delta) = \sum_c \dim V_{c,k} - \operatorname{rank}\Gamma_k`."""
        degree = index(degree)
        if method == 'global-syzygy':
            return len(self.basis(degree, method, smoothness, constraint=constraint))
        gluing = self.gluing_matrix(degree, method=method, smoothness=smoothness,
                                    constraint=constraint)
        return int(gluing.ncols() - gluing.rank())

    def cross_check(self, degree: int, *, smoothness: int = 0) -> bool:
        """Assert that the restriction and syzygy constructions agree at ``degree``."""
        degree = index(degree)
        smoothness = index(smoothness)
        by_restriction = self.basis(degree, method='restriction', smoothness=smoothness)
        by_syzygy = self.basis(degree, method='syzygy', smoothness=smoothness)
        expected = self.dimension(degree, smoothness=smoothness)
        assert len(by_restriction) == len(by_syzygy) == expected
        for field in (*by_restriction, *by_syzygy):
            for c, cell in enumerate(self.cells):
                assert cell.domain.is_tangential(field[c])
            for r in range(smoothness + 1):
                assert field.interface_mismatch(samples_per_face=8, order=r) < 1e-9
        return True

    # -- geometry ----------------------------------------------------------
    def incident_cells(self, point) -> Tuple[int, ...]:
        """All cells whose closures contain the point, in cell order.

        Exact coordinates use the defining inequalities over the base field.
        For floating-point coordinates, use the same tolerance as batch lookup.
        """
        point = tuple(point)
        if len(point) != self.d:
            raise ValueError(f'expected {self.d} coordinates')
        if not all(_is_exact_scalar(v) for v in point):
            p = np.asarray([point], dtype=float)
            return tuple(c for c in range(len(self.cells)) if self._cell_slack(c, p)[0] <= 1e-9)
        return tuple(cell.index for cell in self.cells if cell.polyhedron.contains(point))

    def _cell_slack(self, c, points):
        normals, offsets = self._facet_normals[c], self._facet_offsets[c]
        if normals.size == 0:
            return np.full(len(points), -1.0)
        return (points @ normals.T + offsets).max(axis=1)

    def cell_containing(self, point) -> Optional[int]:
        """The index of a cell containing ``point``, or ``None``."""
        if all(_is_exact_scalar(v) for v in point):
            owners = self.incident_cells(point)
            return owners[0] if owners else None
        owner = self.cells_containing([point])[0]
        return None if owner < 0 else int(owner)

    def cells_containing(self, points) -> np.ndarray:
        """Cell index per point, ``-1`` outside the domain.

        A point on a shared face belongs to both cells; the one with the most
        slack is chosen, and since the traces match the answer does not depend
        on that choice.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        best = np.full(pts.shape[0], -1, dtype=int)
        best_slack = np.full(pts.shape[0], np.inf, dtype=float)
        for c in range(len(self.cells)):
            slack = self._cell_slack(c, pts)
            take = (slack <= 1e-9) & (slack < best_slack)
            best[take] = c
            best_slack[take] = slack[take]
        return best

    def contains(self, point) -> bool:
        return self.cell_containing(point) is not None

    def exterior_facets(self) -> List[Tuple[int, int]]:
        """``(cell, facet index)`` pairs lying on the boundary of the domain."""
        return [(c, i) for c, cell in enumerate(self.cells) for i in cell.exterior]

    def interior_faces(self) -> List[Tuple[int, int, object]]:
        """``(cell, cell, shared face)`` triples, as used to build `\\Gamma_k`."""
        return list(self._faces)

    # -- fitting -----------------------------------------------------------
    def fit(self, data, degree: int, *, method: str = 'restriction', smoothness: int = 0,
            basis: Optional[Sequence[PiecewiseField]] = None, exact_ranks: bool = True,
            constraint=None, vorticity=()) -> FitReport:
        """Fit velocity observations and optional planar vorticities by least squares.

        Returns a FitReport containing the fitted field and its rank and residual. Use
        ``constraint='divergence-free'`` for a cellwise divergence-free fit, or pass an
        explicit ``basis``.
        Each vorticity observation is ``(point, omega)`` or ``(point, omega, cell)``.
        A shared point requires a cell index for vorticity when smoothness is zero.
        Pass an empty velocity list for vorticity-only fitting.
        """
        degree = index(degree)
        if basis is not None and constraint is not None:
            raise ValueError('supply either a basis or a differential constraint')
        model = (self.basis(degree, method=method, smoothness=smoothness, constraint=constraint)
                 if basis is None else list(basis))
        return _fit_basis(self, data, degree, model, smoothness=smoothness,
                          vorticity=vorticity, exact_ranks=exact_ranks)

    def fit_table(self, data, scenarios: Iterable[Tuple[int, int]], *,
                  method: str = 'restriction', smoothness: int = 0,
                  constraint=None) -> List[FitReport]:
        """One :class:`FitReport` per ``(degree, number of observations)`` pair."""
        data = InterpolationData.from_pairs(data)
        return [self.fit(data[:n], deg, method=method, smoothness=smoothness, constraint=constraint)
                for deg, n in scenarios]

    def fit_legendre(self, data, degree, *, smoothness=0):
        """Fit velocities on bounded planar cells in locally scaled Legendre coordinates."""
        from .legendre_fit import fit_legendre
        return fit_legendre(self, data, degree, smoothness=smoothness)

    def select_degree(self, data, degrees, *, method='restriction', smoothness=0,
                      constraint=None):
        """Select a degree by leaving out one complete velocity observation at a time."""
        from .degree_selection import select_degree
        return select_degree(self, data, degrees, method=method, smoothness=smoothness,
                             constraint=constraint)

    def fit_to_tolerance(self, data, tolerance, *, method='restriction', smoothness=0,
                         constraint=None, max_degree=None, exact=None):
        """Fit at the least degree attaining the velocity SSE at this matching order."""
        from .degree_selection import fit_to_tolerance
        return fit_to_tolerance(self, data, tolerance, method=method, smoothness=smoothness,
                                constraint=constraint, max_degree=max_degree, exact=exact)

    # -- evaluation and diagnostics ---------------------------------------
    def evaluate(self, field: PiecewiseField, points) -> np.ndarray:
        """Evaluate a piecewise field at one point or an array of points."""
        return field.evaluate(points)

    def vorticity(self, field: PiecewiseField, points, *, cell=None) -> np.ndarray:
        """Evaluate scalar vorticity of a planar piecewise field."""
        return field.vorticity(points, cell=cell)

    def divergence(self, field: PiecewiseField, points, *, cell=None) -> np.ndarray:
        """Evaluate cellwise divergence of a piecewise field."""
        return field.divergence(points, cell=cell)

    def is_compatible(self, data, tolerance: float = 0.0) -> bool:
        """Whether every prescribed velocity is tangent to all incident exterior walls."""
        for point, velocity in InterpolationData.from_pairs(data):
            cells = self.incident_cells(point)
            if not cells:
                raise ValueError(f'sample point {point} is outside the domain')
            if len(velocity) != self.d:
                raise ValueError(f'expected {self.d} velocity components')
            for c in cells:
                domain = self.cells[c].domain
                for i in domain.active_facets(point):
                    row = domain.facets.row(i)
                    pairing = sum(row[q] * _to_field(velocity[q], self.K) for q in range(self.d))
                    if tolerance:
                        if abs(float(pairing)) > tolerance:
                            return False
                    elif pairing != 0:
                        return False
        return True

    def project_to_tangent_space(self, point, velocity) -> np.ndarray:
        """Orthogonal projection of ``velocity`` onto the common tangent space at ``point``."""
        return _project_velocity(self.tangent_space(point), velocity)

    def sample_boundary(self, samples_per_facet: int = 120, seed=None) -> Tuple[np.ndarray, np.ndarray]:
        """Exterior boundary sample points and outward unit normals across all cells."""
        rng = _rng(seed)
        pts_list, normals_list = [], []
        for cell in self.cells:
            if not cell.exterior:
                continue
            pts, norms = cell.domain.sample_boundary(samples_per_facet, seed=rng)
            if len(pts):
                pts_list.append(pts)
                normals_list.append(norms)
        if not pts_list:
            return np.zeros((0, self.d)), np.zeros((0, self.d))
        return np.vstack(pts_list), np.vstack(normals_list)

    # -- diagnostics -------------------------------------------------------
    def residual_floor(self, data, *, exact=False):
        """Minimum velocity SSE over all degrees, including scatter at repeated sites."""
        return _velocity_residual_floor(self, data, exact=exact)

    def interface_mismatch(self, field: PiecewiseField, samples_per_face: int = 40,
                           seed=None, order: int = 0) -> float:
        r"""Largest sampled jump of ``field`` across the interior faces.

        ``order=0`` compares values; ``order=r`` compares every partial
        derivative of order exactly `r`.  A field glued with ``smoothness=s``
        has round-off up to `r = s` and a genuine jump at `r = s + 1`, so
        sweeping `r` measures the smoothness that was actually achieved rather
        than the smoothness that was asked for.
        """
        from .field_tools import _rng

        rng = _rng(seed)
        samples_per_face = int(samples_per_face)   # Sage Integers are not NumPy sizes
        order = int(order)
        alphas = [a for a in _monomial_exponents(order, self.d) if sum(a) == order]

        def _derivatives(cell_index):
            local = field.fields[cell_index]
            spatial = self.cells[cell_index].domain.x
            out = []
            for alpha in alphas:
                for q in range(self.d):
                    component = local[q]
                    for axis, times in enumerate(alpha):
                        for _ in range(times):
                            component = component.derivative(spatial[axis])
                    out.append(component)
            return out

        worst = 0.0
        for c, c2, face in self._faces:
            vertices = np.asarray([[float(x) for x in v] for v in face.vertices_list()],
                                  dtype=float)
            samples = _sample_facet(vertices, samples_per_face, rng, endpoint=True)
            left_parts, right_parts = _derivatives(c), _derivatives(c2)
            left_domain, right_domain = self.cells[c].domain, self.cells[c2].domain
            for point in samples:
                left_subs = {left_domain.x[q]: float(point[q]) for q in range(self.d)}
                left_subs[left_domain.x0] = 1
                right_subs = {right_domain.x[q]: float(point[q]) for q in range(self.d)}
                right_subs[right_domain.x0] = 1
                jump = [float(l.subs(left_subs)) - float(r.subs(right_subs))
                        for l, r in zip(left_parts, right_parts)]
                worst = max(worst, float(np.linalg.norm(jump)))
        return worst

    def boundary_leakage(self, field: PiecewiseField, samples_per_facet: int = 120,
                         seed=None) -> np.ndarray:
        """Sampled `|\\xi \\cdot n|` over every exterior facet of the domain."""
        rng = _rng(seed)
        values = []
        for c, cell in enumerate(self.cells):
            if not cell.exterior:
                continue
            leak = cell.domain.boundary_leakage(field.fields[c], samples_per_facet,
                                                seed=rng)
            values.append(leak)
        return np.concatenate(values) if values else np.zeros(0)

    def tangent_space(self, point):
        """Rows spanning the common tangent space of every incident exterior wall."""
        from ._interpolation import common_tangent_space
        return common_tangent_space(self, point)

    def interpolation_degree_bound(self, data, *, smoothness: int = 0,
                                   divergence_free: bool = False) -> int:
        """Constructive degree bound for distinct sites in the domain closure.

        On a facet-connected partition this is the bound of the paper. At
        isolated vertex or edge contacts the bound includes any extra affine
        factors used to match derivatives there.
        """
        from ._interpolation import degree_bound
        return degree_bound(self, data, smoothness, divergence_free)

    def lagrange_interpolant(self, data, direction=None, *, smoothness: int = 0,
                             divergence_free: bool = False) -> PiecewiseField:
        """Interpolate compatible velocities exactly with the prescribed matching order.

        Each site contributes a field on all incident cells. Normalized wall
        and interface factors enforce the boundary and matching conditions.
        The computation uses the geometry's coefficient field for the sites and
        velocities. The divergence-free construction applies in dimensions two
        and above.
        """
        from ._interpolation import lagrange_interpolant
        return lagrange_interpolant(self, data, direction, smoothness, divergence_free)

    def exterior_outline(self) -> List[np.ndarray]:
        """Exterior facet segments, for drawing the domain (``d = 2`` only)."""
        if self.d != 2:
            raise NotImplementedError('outlines are planar only')
        segments = []
        for c, i in self.exterior_facets():
            cell = self.cells[c]
            row = cell.facets.row(i)
            on = [v for v in cell.polyhedron.vertices_list()
                  if sum(row[q] * self.K(v[q]) for q in range(self.d)) + row[self.d] == 0]
            if len(on) == 2:
                segments.append(np.asarray([[float(x) for x in p] for p in on], dtype=float))
        return segments

    def interior_outline(self) -> List[np.ndarray]:
        """Interior interface segments, for drawing (``d = 2`` only)."""
        if self.d != 2:
            raise NotImplementedError('outlines are planar only')
        segments = []
        for _, _, face in self._faces:
            verts = face.vertices_list()
            if len(verts) == 2:
                segments.append(np.asarray([[float(x) for x in p] for p in verts], dtype=float))
        return segments

    # -- display -----------------------------------------------------------
    def _repr_(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        exterior = sum(len(c.exterior) for c in self.cells)
        return (f'Polyhedral complex in R^{self.d}: {len(self.cells)} cells, '
                f'{exterior} exterior facets, {len(self._faces)} shared faces')


# ----------------------------------------------------------------------------
def l_shape(base_field=QQ) -> PolyhedralComplex:
    r"""The L-shaped domain of the paper, as three unit squares.

    `\mathcal P_1 = [0,1]^2`, `\mathcal P_2 = [1,2]\times[0,1]` and
    `\mathcal P_3 = [0,1]\times[1,2]`.  Cells 2 and 3 meet only in the vertex
    `(1,1)`, so this is also the example where the vertex matching condition
    matters -- though here it already follows through `\mathcal P_1`.

    At degree 3 the local dimensions are `12, 9, 9`, the gluing matrix has rank
    `12`, and `\dim W_3(\Delta) = 18`.
    """
    squares = [
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(1, 0), (2, 0), (2, 1), (1, 1)],
        [(0, 1), (1, 1), (1, 2), (0, 2)],
    ]
    return PolyhedralComplex(squares, base_field=base_field)


def _unit_square(i, j):
    return [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]


def square_annulus(base_field=QQ) -> PolyhedralComplex:
    r"""The square ring `[0,3]^2 \setminus (1,2)^2`, as the eight cells of a
    `3 \times 3` grid with the middle one removed.

    The interesting one: the domain is not only non-convex but **not simply
    connected**, so the tangency condition applies to two separate boundary
    components and the flow is forced to circulate around the hole rather than
    to stagnate.  Each of the eight cells carries exactly two exterior facets --
    twelve on the outer square and four on the hole -- and the four cells
    diagonal to each other meet only at a hole corner, so four of the twelve
    shared faces are single vertices.

    No convex domain, and hence no single application of
    :class:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain`,
    can express this: the construction needs the decomposition.
    """
    cells = [_unit_square(i, j) for j in range(3) for i in range(3) if (i, j) != (1, 1)]
    return PolyhedralComplex(cells, base_field=base_field)


def irregular_annulus(base_field=QQ) -> PolyhedralComplex:
    r"""An irregular hexagonal ring: a hexagon with a hexagonal hole, six cells.

    The outer boundary has vertices

    .. math::

        (0,1),\ (3,-1),\ (7,2),\ (6,6),\ (2,7),\ (-1,4),

    and the hole has vertices `(2,\tfrac94), (3,\tfrac32), (4,\tfrac52),
    (4,4), (\tfrac52,5), (\tfrac32,\tfrac72)`.  The `i`-th cell is the quadrilateral spanned by the
    `i`-th and `(i+1)`-st vertex of each, so the six cells meet face to face
    along the six segments joining a hole vertex to the outer vertex beyond it.

    Like :func:`square_annulus` the domain is not simply connected, so tangency
    applies to two boundary components.  Unlike it, **the geometry is generic**:
    the twelve exterior facets realise ten different normal directions, only one
    of which is axis aligned, no cell has two parallel exterior facets, and the
    domain has no symmetry.  None of the local models therefore collapses to a
    divisibility in a single coordinate, which is what makes it the honest test
    of the construction -- every other named decomposition has geometry special
    enough to shorten the algebra by hand.

    Each cell carries exactly two exterior facets, one on the outer hexagon and
    one on the hole, and exactly two interior ones.  Every shared face is a
    facet, so unlike :func:`square_annulus` and :func:`l_shape` there is no
    vertex-only matching condition here.
    """
    outer = [(0, 1), (3, -1), (7, 2), (6, 6), (2, 7), (-1, 4)]
    hole = [(2, QQ(9) / 4), (3, QQ(3) / 2), (4, QQ(5) / 2), (4, 4),
            (QQ(5) / 2, 5), (QQ(3) / 2, QQ(7) / 2)]
    cells = [[outer[i], outer[(i + 1) % 6], hole[(i + 1) % 6], hole[i]]
             for i in range(6)]
    return PolyhedralComplex(cells, base_field=base_field)


def plus_shape(base_field=QQ) -> PolyhedralComplex:
    r"""A plus sign: the centre square `[1,2]^2` with four unit arms.

    The cell to look at is the centre one.  Every one of its facets is shared
    with an arm, so it has **no exterior facet at all**, and its local model is
    the unconstrained `R_{\le k}^2`.  That degenerate case is covered by the
    construction and is easy to drop when implementing it, so this is the
    example that exercises it.

    The four arms meet each other only at the four corners of the centre square,
    giving four vertex-only shared faces on top of the four shared facets.
    """
    cells = [_unit_square(1, 1), _unit_square(0, 1), _unit_square(2, 1),
             _unit_square(1, 0), _unit_square(1, 2)]
    return PolyhedralComplex(cells, base_field=base_field)
