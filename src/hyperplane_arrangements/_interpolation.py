"""Exact cardinal-polynomial constructions for tangential interpolation."""

from operator import index
from typing import NamedTuple

from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector

from .fit import InterpolationData, _exact_scalar_in_field, _is_exact_scalar
from .polyhedral_domain import ConvexPolyhedralDomain, _to_field
from .vector_field import VectorField


class _Patch(NamedTuple):
    cells: tuple
    active_normals: list
    missing_walls: list
    matching_factors: list


def _incident_walls(geometry, point):
    if isinstance(geometry, ConvexPolyhedralDomain):
        if geometry.contains(point):
            return (0,), geometry.facets.rows()
    else:
        cells = geometry.incident_cells(point)
        if cells:
            walls = [row for c in cells for row in geometry.cells[c].domain.facets.rows()]
            return cells, walls
    raise ValueError(f'sample point {point} is outside the domain')


def _matching_factors(geometry, cells, point):
    """Cut off the patch to matching order on every shared face it leaves."""
    rows = [geometry.cells[c].facets.row(i) for c, other, i, _ in geometry._interfaces
            if (c in cells) != (other in cells)]

    # With facet-connected incidence every lower-dimensional contact at the
    # patch boundary lies in one of the interface hyperplanes above. The
    # complex also accepts isolated vertex/edge contacts and matches their
    # jets. If needed, add a hyperplane through that contact missing the site.
    for c, other, face in geometry.interior_faces():
        if face.dim() == geometry.d - 1 or (c in cells) == (other in cells):
            continue
        equations = matrix(geometry.K, [h[1:] + h[:1] for h in face.equations_list()])
        hull_equations = equations.row_space()
        if any(row in hull_equations for row in rows):
            continue
        row = next(h for h in equations.rows() if h[:-1].dot_product(point) + h[-1] != 0)
        rows.append(row)
    return [(row, row[:-1].dot_product(point) + row[-1]) for row in rows]


def _site_patch(geometry, point):
    cells, walls = _incident_walls(geometry, point)
    active, missing = [], []
    for row in walls:
        value = row[:-1].dot_product(point) + row[-1]
        if value == 0:
            active.append(row[:-1])
        else:
            missing.append((row, value))
    matching = [] if isinstance(geometry, ConvexPolyhedralDomain) else _matching_factors(
        geometry, cells, point)
    return _Patch(cells, active, missing, matching)


def common_tangent_space(geometry, point):
    # Wall equations can be evaluated at exact points in a field extension.
    point = vector([c if _is_exact_scalar(c) else _to_field(c, geometry.K) for c in point])
    if len(point) != geometry.d:
        raise ValueError(f'expected {geometry.d} coordinates per point')
    _, walls = _incident_walls(geometry, point)
    active = [row[:-1] for row in walls if row[:-1].dot_product(point) + row[-1] == 0]
    return matrix(geometry.K, len(active), geometry.d, active).right_kernel().matrix()


def _prepare(geometry, data, smoothness, divergence_free, *, bound_only=False):
    smoothness = index(smoothness)
    if smoothness < 0:
        raise ValueError('smoothness must be a nonnegative integer')
    if divergence_free and geometry.d < 2:
        raise ValueError('divergence-free interpolation requires dimension at least two')
    data = InterpolationData.from_pairs(data)
    points = ([tuple(p) for p in data.points] if bound_only else
              [tuple(_exact_scalar_in_field(c, geometry.K) for c in p) for p in data.points])
    if any(len(p) != geometry.d for p in points):
        raise ValueError(f'expected {geometry.d} coordinates per point')
    if len(set(points)) != len(points):
        raise ValueError('sample points must be distinct')
    sites = [vector(p) for p in points]
    patches = [_site_patch(geometry, p) for p in sites]
    return data, sites, patches, smoothness + 1 + int(divergence_free)


def degree_bound(geometry, data, smoothness, divergence_free):
    """Degree of the cardinal factor plus the largest patch-boundary product."""
    _, sites, patches, exponent = _prepare(geometry, data, smoothness, divergence_free, bound_only=True)
    if not sites:
        return 0
    return (1 + int(divergence_free)) * (len(sites) - 1) + max(
        len(p.missing_walls) + exponent * len(p.matching_factors) for p in patches)


def _directions(domain, n):
    # Try sparse axes first. On (1,t,...,t^(d-1)) each pair of sites
    # excludes at most d-1 values of t over a real field.
    for q in range(domain.d):
        yield vector(domain.K, [int(j == q) for j in range(domain.d)])
    pairs = n * (n - 1) // 2
    for t in range(1, 2 + (domain.d - 1) * pairs):
        yield vector(domain.K, [t ** q for q in range(domain.d)])


def _cardinals(domain, sites, direction):
    if direction is None:
        directions = _directions(domain, len(sites))
    else:
        a = vector(domain.K, [_exact_scalar_in_field(c, domain.K) for c in direction])
        if len(a) != domain.d:
            raise ValueError(f'direction must have {domain.d} coordinates')
        directions = [a]

    for a in directions:
        values = [a.dot_product(p) for p in sites]
        if len(set(values)) == len(sites):
            break
    else:
        raise ValueError('no separating direction: the projection must separate the sample points')
    linear = sum(c * x for c, x in zip(a, domain.x))
    for s, value in enumerate(values):
        cardinal = domain.S.one()
        for t, other in enumerate(values):
            if t != s:
                cardinal *= (linear - other) / (value - other)
        yield cardinal


def _normalized_product(domain, factors):
    out = domain.S.one()
    for row, value in factors:
        out *= (sum(c * x for c, x in zip(row, domain.x)) + row[-1]) / value
    return out


def _divergence_free_lift(domain, point, velocity, b):
    """Row-wise divergence of b (v y^T - y v^T), divided by d-1."""
    y = vector(domain.S, [x - p for x, p in zip(domain.x, point)])
    grad = vector(domain.S, [b.derivative(x) for x in domain.x])
    return b * velocity + (y.dot_product(grad) * velocity
                           - velocity.dot_product(grad) * y) / (domain.d - 1)


def lagrange_interpolant(geometry, data, direction, smoothness, divergence_free):
    data, sites, patches, exponent = _prepare(geometry, data, smoothness, divergence_free)
    single = isinstance(geometry, ConvexPolyhedralDomain)
    domain = geometry if single else geometry.cells[0].domain
    fields = [vector(domain.S, [0] * domain.d) for _ in range(1 if single else len(geometry.cells))]
    cardinals = _cardinals(domain, sites, direction)
    for p, u, patch, cardinal in zip(sites, data.velocities, patches, cardinals):
        velocity = vector(domain.K, [_exact_scalar_in_field(c, domain.K) for c in u])
        if len(velocity) != domain.d:
            raise ValueError(f'expected {domain.d} velocity components')
        if any(n.dot_product(velocity) != 0 for n in patch.active_normals):
            raise ValueError('the data are not compatible with the boundary: '
                             'some prescribed velocity is not tangent to an incident facet')
        walls = _normalized_product(domain, patch.missing_walls)
        matching = _normalized_product(domain, patch.matching_factors)
        weight = walls * matching ** exponent
        if divergence_free:
            term = _divergence_free_lift(domain, p, velocity, cardinal ** 2 * weight)
        else:
            term = (cardinal * weight) * velocity
        for c in patch.cells:
            fields[c] += term
    fields = [VectorField(v, domain.S) for v in fields]
    if single:
        return fields[0]
    from .piecewise import PiecewiseField
    return PiecewiseField(geometry, fields)
