r"""
Velocity and vorticity observations for polynomial vector fields

Use :meth:`InterpolationData.from_pairs` to store vector observations
in their original order. The geometry supplies the trial space via
its ``basis`` method. :func:`evaluation_matrix` combines velocity rows
and optional planar curl rows in one linear system.

A constant field can fit one velocity exactly. A different velocity
at the same point makes the equations inconsistent. The augmented
rank detects this even though the least-squares fit is unique.

EXAMPLES::

    sage: from hyperplane_arrangements import ConvexPolyhedralDomain
    sage: P = ConvexPolyhedralDomain.whole_space(2)
    sage: from hyperplane_arrangements import InterpolationData
    sage: data = InterpolationData.from_pairs([((1, 2), (3, 4)),
    ....:                                      ((1, 2), (3, 6))])
    sage: P.fit(data[:1], 0).row()
    (0, 2, 2, 2)
    sage: report = P.fit(data, 0)
    sage: report.row()
    (0, 2, 2, 3)
    sage: report.exact, report.interpolates, report.unique
    (True, False, True)
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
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
    r"""
    A sequence of point and velocity pairs.

    INPUT:

    - ``points`` -- list of coordinate tuples

    - ``velocities`` -- list of velocity tuples in the same order, one
      per site

    Indexing returns a pair. Slicing returns another instance with the
    selected observations. The constructor keeps the coordinates as
    supplied. Using rationals allows :func:`evaluation_matrix` to
    calculate both ranks over `\QQ` for a rational model.

    EXAMPLES::

        sage: from hyperplane_arrangements import InterpolationData
        sage: data = InterpolationData([(0, 0), (1/3, 0)], [(1, 0), (0, 2)])
        sage: data[1]
        ((1/3, 0), (0, 2))
        sage: list(data[:1])
        [((0, 0), (1, 0))]

    TESTS::

        sage: from hyperplane_arrangements import InterpolationData
        sage: InterpolationData([(0, 0)], [])
        Traceback (most recent call last):
        ...
        ValueError: each point must have one observed velocity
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
        r"""
        Collect velocity observations without rounding the entries.

        INPUT:

        - ``data`` -- mapping from points to velocities, iterable of
          ``(point, velocity)`` pairs or an :class:`InterpolationData` object

        OUTPUT: an :class:`InterpolationData` object

        An iterable can record several measurements at the same point.
        An existing data object is returned unchanged.

        EXAMPLES::

            sage: from hyperplane_arrangements import InterpolationData
            sage: p = (1/3, 0)
            sage: rows = [(p, (1, 0)), (p, (0, 1))]
            sage: data = InterpolationData.from_pairs(rows)
            sage: data.points
            [(1/3, 0), (1/3, 0)]
            sage: InterpolationData.from_pairs(data) is data
            True
        """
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
    r"""
    The fitted field and the ranks of its observation system.

    The ``fit`` method of a domain or a complex returns this record.
    Write `A` for the observation matrix and `b` for the target vector.

    INPUT:

    - ``degree`` -- degree bound on the trial fields

    - ``dimension`` -- number of basis fields, hence columns of `A`

    - ``rank`` -- rank of `A`

    - ``augmented_rank`` -- rank of `[A\mid b]`

    - ``residual`` -- sum of squared observation errors

    - ``field`` -- fitted field on the domain or its cells

    - ``exact`` -- boolean (default: ``True``) recording whether the two
      ranks were computed over an exact field

    The properties :attr:`interpolates` and :attr:`unique` test
    consistency and injectivity, respectively. When ``exact`` is false
    these tests use numerical ranks. The usual ``fit`` methods compute
    the minimizing coefficients numerically even with exact ranks.

    EXAMPLES::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: P = ConvexPolyhedralDomain.whole_space(2)
        sage: r = P.fit([((0, 0), (1, -1))], 1)
        sage: r.row()
        (1, 6, 2, 2)
        sage: r.exact, r.interpolates, r.unique
        (True, True, False)
        sage: P.fit([((0, 0), (1, -1))], 1, exact_ranks=False).exact
        False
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
        r"""
        Return whether the ranks of `A` and `[A\mid b]` agree.

        With exact ranks this is equivalent to solvability of `Ac=b`.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: P.fit([((0, 0), (1, 2)), ((0, 0), (1, 3))], 1).interpolates
            False
        """
        return self.rank == self.augmented_rank

    @property
    def unique(self) -> bool:
        r"""
        Return whether the observation matrix has full column rank.

        For a basis of independent fields, this tests uniqueness of the
        least-squares minimizer, even when interpolation is impossible.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: data = [((0, 0), (1, 0)), ((1, 0), (2, 0))]
            sage: P.fit(data, 0).unique, P.fit(data, 1).unique
            (True, False)
        """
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
        r"""
        Return the degree, dimension, rank and augmented rank as a tuple.

        EXAMPLES::

            sage: from hyperplane_arrangements import ConvexPolyhedralDomain
            sage: P = ConvexPolyhedralDomain.whole_space(2)
            sage: P.fit([((0, 0), (1, 2))], 0).row()
            (0, 2, 2, 2)
        """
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
    records = []

    def add(point, values, kind, side=None):
        nonlocal exact_inputs
        point = tuple(point)
        if len(point) != geometry.d or (kind == 'velocity' and len(values) != geometry.d):
            raise ValueError('point and velocity dimensions must match the spatial dimension')
        scalars = point + tuple(values)
        if not all(isfinite(float(x)) for x in scalars):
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

        records.append((len(target), point, kind, side))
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
    # Keep rational sites exact even if a different row or target is noisy.
    # Batch just the measured sites. The first incident cell owns an
    # unspecified trace, including a point within tolerance of two facets.
    incidents = _incident_cells(geometry, records)
    for (start, point, kind, side), incident in zip(records, incidents):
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
        blocks[cell, kind].append((start, point))
    return blocks, target, exact_inputs


def _incident_cells(geometry, records):
    """Locate a batch while retaining all possible one-sided traces."""
    piecewise = hasattr(geometry, 'cells')

    @lru_cache(maxsize=None, typed=True)
    def locate(*point):
        if piecewise:
            return geometry.incident_cells(point)
        return (0,) if geometry.contains(point) else ()

    result = [None] * len(records)
    measured = []
    for i, (_, point, _, _) in enumerate(records):
        if not piecewise or all(_is_exact_scalar(x) for x in point):
            result[i] = locate(*point)
        else:
            measured.append(i)
            result[i] = []
    if measured:
        points = np.asarray([records[i][1] for i in measured], dtype=float)
        for cell in range(len(geometry.cells)):
            for j in np.flatnonzero(geometry._cell_slack(cell, points) <= 1e-9):
                result[measured[j]].append(cell)
    return result


def _exact_evaluator(points, ring):
    """Share each monomial across fields, specializing the cone variable to 1.

    Keep the values as lists of Sage scalars. In particular, NumPy object
    operations with a rational scalar can silently use a floating coercion.
    Bound both caches for user-supplied fields with many distinct monomials.
    """
    coordinates = tuple(zip(*points))
    ones = [ring.one()] * len(points)

    @lru_cache(maxsize=64)
    def powers(axis, degree):
        column = coordinates[axis]
        return column if degree == 1 else [x**degree for x in column]

    @lru_cache(maxsize=64)
    def monomial(exponents):
        values = None
        for i, power in enumerate(exponents):
            if power:
                factor = powers(i, power)
                values = factor if values is None else [a*b for a, b in zip(values, factor)]
        return ones if values is None else values

    def evaluate(poly):
        result = None
        for exps, coeff in poly.monomial_coefficients().items():
            # Univariate rings use an integer index. In a cone the last
            # exponent disappears on dehomogenization.
            key = tuple(exps[:len(coordinates)]) if hasattr(exps, '__iter__') else (exps,)
            terms = monomial(key)
            if result is None:
                result = terms if coeff == 1 else [coeff*t for t in terms]
            else:
                result = [a + coeff*t for a, t in zip(result, terms)]
        return result

    return evaluate


def evaluation_matrix(geometry, data, basis, *, smoothness=0, vorticity=(), exact=True):
    r"""
    Assemble the linear system for velocity and planar curl observations.

    INPUT:

    - ``geometry`` -- a convex polyhedral domain or polyhedral complex

    - ``data`` -- velocity observations as in
      :meth:`InterpolationData.from_pairs`

    - ``basis`` -- iterable of vector fields on ``geometry``, in column
      order. Use one piecewise field per column for a complex.

    - ``smoothness`` -- nonnegative integer (default: `0`) giving the
      matching order of the supplied basis on shared faces

    - ``vorticity`` -- optional mapping or iterable of ``(point, omega)``
      pairs. For a complex, a triple ``(point, omega, cell)`` specifies
      the trace from one cell. At a shared point this index is required
      for `C^0` matching. The planar sign convention is `v_x-u_y`.

    - ``exact`` -- boolean (default: ``True``). Request exact arithmetic
      when the geometry, observations and basis admit it.

    OUTPUT:

    A triple ``(A, b, is_exact)`` consisting of a Sage matrix, a target
    vector and a boolean. Each velocity contributes `d` successive rows in
    component order, including repeated sites. Each vorticity contributes
    one row after the velocities. If exact assembly is unavailable or
    disabled, both `A` and `b` have base ring ``RDF``.

    ALGORITHM:

    Group rows by cell and operator. For exact data, form the vectors of
    monomial values once per block and combine them with each polynomial's
    coefficients. The cone coordinate, if present, is evaluated at one.
    Floating-point sites in a complex are located together, retaining all
    incident cells for the choice of a vorticity trace.

    EXAMPLES:

    Constant fields have zero curl, so a nonzero vorticity raises the
    augmented rank::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: from hyperplane_arrangements.fit import evaluation_matrix
        sage: P = ConvexPolyhedralDomain.whole_space(2)
        sage: data = [((0, 0), (1, 2))]
        sage: A, b, exact = evaluation_matrix(P, data, P.basis(0),
        ....:                                 vorticity=[((0, 0), 3)])
        sage: A
        [1 0]
        [0 1]
        [0 0]
        sage: b, exact, A.augment(b.column()).rank()
        ((1, 2, 3), True, 3)

    A floating-point measurement switches assembly to double precision::

        sage: noisy = [((0, 0), (1, float(2)))]
        sage: A, b, exact = evaluation_matrix(P, noisy, P.basis(0))
        sage: A.base_ring() is RDF, exact
        (True, False)
    """
    design, target, is_exact = _observation_system(
        geometry, data, basis, smoothness, vorticity, exact)
    if is_exact:
        return design, target, True
    return matrix(RDF, design), vector(RDF, target), False


def _observation_system(geometry, data, basis, smoothness, vorticity, exact):
    """Use Sage for exact systems. Keep a numerical design in NumPy for SciPy."""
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
    ring = geometry.K if exact else RDF
    if exact:
        design = [[ring.zero()] * len(basis) for _ in target]
    else:
        design = np.zeros(shape, dtype=float)
    for (cell, kind), observations in blocks.items():
        starts, points = zip(*observations)
        if exact:
            evaluate = _exact_evaluator(points, ring)
        else:
            starts = np.asarray(starts)
            points = np.asarray(points, dtype=float)

        for column, field in enumerate(basis):
            local = field[cell] if piecewise else field
            polynomials = local if kind == 'velocity' else (local.curl(),)
            for component, polynomial in enumerate(polynomials):
                if not polynomial:
                    continue
                if exact:
                    for start, value in zip(starts, evaluate(polynomial)):
                        design[start + component][column] = value
                else:
                    terms = coefficient_table(polynomial, geometry.d)
                    design[starts + component, column] = evaluate_terms(terms, points)
    if exact:
        return matrix(ring, *shape, design), vector(ring, target), True
    return design, target, False


def _design_array(design):
    """Float array preserving both dimensions of an empty Sage matrix."""
    if not hasattr(design, 'base_ring'):
        return np.asarray(design, dtype=float)
    if design.base_ring() is RDF:
        return design.numpy()
    # NumPy probes every Sage scalar for array protocols in asarray(list).
    m, n = design.dimensions()
    return np.fromiter(map(float, design.list()), dtype=float, count=m*n).reshape(m, n)


def _solve_design(design, rhs, exact):
    """Minimum-norm least squares and consistent rank diagnostics for this system."""
    X = _design_array(design)
    y = np.fromiter(map(float, rhs), dtype=float, count=len(rhs))
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError('design matrix and observations must be finite')
    if X.size:
        cutoff = np.finfo(float).eps * max(X.shape)
        coeffs, _, rank, singular = lstsq(X, y, cond=cutoff)
        error = X @ coeffs - y
        if rank == X.shape[0]:
            augmented = rank
        else:
            scale = np.linalg.norm(y) + singular[0] * np.linalg.norm(coeffs)
            augmented = rank + int(np.linalg.norm(error) > cutoff * scale)
    else:
        coeffs = np.zeros(X.shape[1])
        error = -y
        rank, augmented = 0, int(np.any(y != 0))
    if exact:
        m, n = design.dimensions()
        if m <= n:
            # Row reduction of a wide rational matrix can generate a huge
            # nonpivot block. Transpose first and stop at full row rank.
            transpose = design.transpose()
            rank = transpose.rank()
            augmented = rank if rank == m else transpose.stack(rhs.row()).rank()
        else:
            # A final pivot in the target column is precisely inconsistency.
            pivots = design.augment(rhs.column()).pivots()
            augmented = len(pivots)
            rank = augmented - int(n in pivots)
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
    design, rhs, exact = _observation_system(geometry, data, basis, smoothness,
                                              vorticity, exact_ranks)
    coeffs, residual, rank, augmented = _solve_design(design, rhs, exact)
    field = _model_field(geometry, basis, coeffs)
    return FitReport(degree, len(basis), rank, augmented, residual, field, exact)
