"""Velocity and vorticity observation models for polynomial vector fields."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, List, Tuple

import numpy as np
from scipy.linalg import lstsq
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.rings.rational_field import QQ
from sage.rings.real_double import RDF

from .field_tools import coefficient_table, evaluate_terms
from .vector_field import VectorField

if TYPE_CHECKING:
    from .legendre_fit import LocalLegendreField
    from .piecewise import PiecewiseField


@dataclass
class InterpolationData:
    """Observations ``(x_s, u_s)`` with the bookkeeping the paper's tables need.

    Point and velocity coordinates retain their input precision for rank computations.
    """

    points: List[Tuple]
    velocities: List[Tuple]

    def __post_init__(self):
        if len(self.points) != len(self.velocities):
            raise ValueError('each point must have one observed velocity')

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self):
        return iter(zip(self.points, self.velocities))

    def __getitem__(self, key):
        if isinstance(key, slice):
            return InterpolationData(self.points[key], self.velocities[key])
        return self.points[key], self.velocities[key]

    @classmethod
    def from_pairs(cls, data):
        """Accept observations as a mapping or iterable, retaining repeated sites."""
        if isinstance(data, cls):
            return data
        items = data.items() if isinstance(data, Mapping) else data
        points, velocities = [], []
        for point, velocity in items:
            points.append(tuple(point))
            velocities.append(tuple(velocity))
        return cls(points, velocities)


@dataclass
class FitReport:
    """The outcome of a bounded-degree fit, with exact rank diagnostics.

    Attributes
    ----------
    degree, dimension
        The degree bound ``k`` and ``dim Poly_d(P)_{<=k}``.
    rank, augmented_rank
        Ranks of the evaluation matrix ``A`` and of ``[A | b]``.  Exact
        (rational) whenever the data and the basis are rational.
    interpolates
        ``rank == augmented_rank``: the data lie in the image of the evaluation
        map, so the minimum of the fitting error is exactly zero.
    unique
        ``rank == dimension``: the evaluation map is injective on the model, so
        the minimiser is unique.
    residual
        Sum of squared observation errors of the fitted field.
    field
        Polynomial field in the trial space used for the fit.
    exact
        Whether the two ranks were computed over the exact coefficient field.
    """

    degree: int
    dimension: int
    rank: int
    augmented_rank: int
    residual: float
    field: VectorField | PiecewiseField | LocalLegendreField
    exact: bool = True

    @property
    def interpolates(self) -> bool:
        return self.rank == self.augmented_rank

    @property
    def unique(self) -> bool:
        return self.rank == self.dimension

    def __repr__(self) -> str:
        bits = [
            f'degree {self.degree}',
            f'dim {self.dimension}',
            f'rank A {self.rank}',
            f'rank [A|b] {self.augmented_rank}',
            'interpolates' if self.interpolates else 'no exact interpolation',
        ]
        bits.append(f'residual {float(self.residual):.3e}')
        if not self.exact:
            bits.append('(numerical ranks)')
        return 'FitReport(' + ', '.join(bits) + ')'

    def row(self) -> Tuple[int, int, int, int]:
        """``(k, dim, rank A, rank [A|b])`` -- one row of the paper's tables."""
        return (self.degree, self.dimension, self.rank, self.augmented_rank)


def _is_exact_scalar(value):
    """Whether an input scalar carries exact precision before coercion."""
    if isinstance(value, (float, np.floating)):
        return False
    parent = getattr(value, 'parent', None)
    return parent is None or parent().is_exact()


def _exact_scalar_in_field(value, field):
    """Preserve an IEEE measurement's binary value when lifting to an exact field."""
    if not _is_exact_scalar(value):
        if hasattr(value, 'exact_rational'):
            value = value.exact_rational()
        else:
            value = QQ(value.as_integer_ratio())
    return field(value)


def _project_velocity(tangent, velocity):
    """Orthogonal projection using a row basis of an admissible velocity space."""
    u = np.asarray(velocity, dtype=float)
    if tangent.nrows() == 0:
        return np.zeros_like(u)
    q, _ = np.linalg.qr(np.asarray(tangent.rows(), dtype=float).T)
    return q @ (q.T @ u)


def _velocity_residual_floor(domain, data, *, exact=False):
    """Sum the scatter around the best admissible common velocity at each site."""
    grouped = {}
    for point, velocity in InterpolationData.from_pairs(data):
        if len(point) != domain.d or len(velocity) != domain.d:
            raise ValueError('each point and velocity must have the spatial dimension of the domain')
        if exact:
            point = tuple(_exact_scalar_in_field(c, domain.K) for c in point)
            velocity = tuple(_exact_scalar_in_field(c, domain.K) for c in velocity)
        grouped.setdefault(tuple(point), []).append(velocity)
    total = domain.K.zero() if exact else 0.0
    if exact and not domain.K.is_exact():
        raise ValueError('an exact residual floor requires an exact coefficient field')
    for point, velocities in grouped.items():
        if exact:
            samples = [vector(domain.K, u) for u in velocities]
            mean = sum(samples) / len(samples)
            tangent = domain.tangent_space(point)
            projected = mean.parent().zero()
            if tangent.nrows():
                coords = (tangent * tangent.T).solve_right(tangent * mean)
                projected = tangent.T * coords
            total += sum((u - projected).dot_product(u - projected) for u in samples)
            continue
        values = np.asarray(velocities, dtype=float)
        projected = _project_velocity(domain.tangent_space(point), values.mean(axis=0))
        total += float(np.sum((values - projected) ** 2))
    return total


def _observation_blocks(geometry, data, smoothness, vorticity):
    """Group observations by cell/operator, retaining their original row offsets."""
    data = InterpolationData.from_pairs(data)
    blocks = defaultdict(list)
    target = []
    exact_inputs = geometry.K.is_exact()

    def add(point, values, kind, side=None):
        nonlocal exact_inputs
        point = tuple(point)
        if len(point) != geometry.d or (kind == 'velocity' and len(values) != geometry.d):
            raise ValueError('point and velocity dimensions must match the spatial dimension')
        scalars = point + tuple(values)
        if not all(np.isfinite(float(x)) for x in scalars):
            raise ValueError('observation coordinates and values must be finite')
        if exact_inputs:
            exact_inputs = all(_is_exact_scalar(x) for x in scalars)
            if exact_inputs:
                try:
                    point = tuple(geometry.K(x) for x in point)
                    values = tuple(geometry.K(x) for x in values)
                except (TypeError, ValueError, ZeroDivisionError):
                    # An exact real coordinate or target can lie outside the
                    # coefficient field (for instance an irrational over QQ).
                    exact_inputs = False

        if hasattr(geometry, 'cells'):
            incident = geometry.incident_cells(point)
        else:
            incident = (0,) if geometry.contains(point) else ()
        if not incident:
            raise ValueError(f'observation at {point} lies outside the domain')
        if side is None:
            if kind == 'vorticity' and smoothness == 0 and len(incident) > 1:
                raise ValueError('a vorticity observation on a C^0 interface needs a cell index')
            cell = incident[0]
        else:
            cell = index(side)
            if cell not in incident:
                raise ValueError(f'cell {cell} does not contain the observation at {point}')
        blocks[cell, kind].append((len(target), point))
        target.extend(values)

    for point, velocity in data:
        add(point, velocity, 'velocity')
    observations = vorticity.items() if isinstance(vorticity, Mapping) else vorticity
    for observation in observations:
        if geometry.d != 2:
            raise ValueError('scalar vorticity observations require a planar domain')
        if len(observation) not in (2, 3):
            raise ValueError('expected (point, vorticity) or (point, vorticity, cell)')
        point, omega, *side = observation
        add(point, (omega,), 'vorticity', side[0] if side else None)
    return blocks, target, exact_inputs


def evaluation_matrix(geometry, data, basis, *, smoothness=0, vorticity=(), exact=True):
    """Return the design matrix, target vector and whether the entries are exact.

    Velocity data are (point, vector) pairs. Each observation contributes one
    block of d consecutive rows, including on interfaces. Scalar vorticity
    rows follow, supplied as (point, omega) or (point, omega, cell_index).
    At a shared point a side is required for vorticity when smoothness is zero.
    Repeated observations retain separate rows. The basis and smoothness must
    describe the same trial space.
    """
    if index(smoothness) < 0:
        raise ValueError('smoothness must be nonnegative')
    blocks, target, exact_inputs = _observation_blocks(geometry, data, smoothness, vorticity)
    piecewise = hasattr(geometry, 'cells')
    basis = list(basis)
    local_fields = [local for field in basis for local in field] if piecewise else basis
    if any(len(field) != geometry.d for field in local_fields):
        raise ValueError('basis fields must have the spatial dimension of the domain')
    if any(f.S.ngens() not in (geometry.d, geometry.d + 1) for f in local_fields):
        raise ValueError('basis polynomials need spatial coordinates and an optional cone coordinate')
    exact = bool(exact and exact_inputs and all(f.S.base_ring().is_exact()
                 and geometry.K.has_coerce_map_from(f.S.base_ring()) for f in local_fields))
    shape = (len(target), len(basis))
    design = np.empty(shape, dtype=object if exact else float)
    ring = geometry.K if exact else RDF
    for (cell, kind), observations in blocks.items():
        starts, points = zip(*observations)
        starts = np.asarray(starts)
        if exact:
            cone_points = [p + (ring.one(),) for p in points]
        else:
            points = np.asarray(points, dtype=float)

        for column, field in enumerate(basis):
            local = field[cell] if piecewise else field
            polynomials = local if kind == 'velocity' else (local.curl(),)
            if exact:
                # The package bases live in a cone chart (t = 1). A prescribed
                # affine basis may already live in the spatial ring alone.
                args = cone_points if local.S.ngens() > geometry.d else points
            for component, polynomial in enumerate(polynomials):
                if exact:
                    values = [polynomial(*p) for p in args]
                else:
                    values = evaluate_terms(coefficient_table(polynomial, geometry.d), points)
                design[starts + component, column] = values
    return (matrix(ring, *shape, design.ravel().tolist()), vector(ring, target), exact)


def _design_array(design):
    """Float array preserving both dimensions of an empty Sage matrix."""
    if not hasattr(design, 'base_ring'):
        return np.asarray(design, dtype=float)
    if design.base_ring() is RDF:
        return design.numpy()
    return np.asarray(design.list(), dtype=float).reshape(design.nrows(), design.ncols())


def _solve_design(design, rhs, exact):
    """Minimum-norm least squares and consistent rank diagnostics for this system."""
    X = _design_array(design)
    y = np.asarray(rhs, dtype=float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError('design matrix and observations must be finite')
    if X.size:
        cutoff = np.finfo(float).eps * max(X.shape)
        coeffs, _, rank, singular = lstsq(X, y, cond=cutoff)
        error = X @ coeffs - y
        scale = np.linalg.norm(y) + singular[0] * np.linalg.norm(coeffs)
        augmented = rank + int(np.linalg.norm(error) > cutoff * scale)
    else:
        coeffs = np.zeros(X.shape[1])
        error = -y
        rank, augmented = 0, int(np.any(y != 0))
    if exact:
        rank = design.rank()
        augmented = design.augment(rhs.column()).rank()
    return coeffs, float(error @ error), int(rank), int(augmented)


def _affine_combination(basis, coeffs, ring, dimension):
    if not basis:
        return VectorField(vector(ring, [0] * dimension), ring)
    return VectorField(matrix([g.v for g in basis]).transpose() * vector(coeffs))


def _model_field(geometry, basis, coeffs):
    if not hasattr(geometry, 'cells'):
        return _affine_combination(basis, coeffs, geometry.S, geometry.d)

    from .piecewise import PiecewiseField
    # Keep polynomial gluing and tangency identities exact even for a numerical fit.
    weights = [_exact_scalar_in_field(c, geometry.K) for c in coeffs]
    fields = [_affine_combination([g[i] for g in basis], weights, cell.domain.S, geometry.d)
              for i, cell in enumerate(geometry.cells)]
    return PiecewiseField(geometry, fields)


def _fit_basis(geometry, data, degree, basis, *, smoothness=0, vorticity=(), exact_ranks=True):
    design, rhs, exact = evaluation_matrix(geometry, data, basis, smoothness=smoothness,
                                           vorticity=vorticity, exact=exact_ranks)
    coeffs, residual, rank, augmented = _solve_design(design, rhs, exact)
    field = _model_field(geometry, basis, coeffs)
    return FitReport(degree, len(basis), rank, augmented, residual, field, exact)
