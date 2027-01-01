"""Exact cardinal-polynomial constructions for tangential interpolation."""

from collections import defaultdict
from itertools import combinations
from operator import index
from typing import NamedTuple

from sage.matrix.constructor import matrix
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing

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
    point = vector([c if _is_exact_scalar(c) else _exact_scalar_in_field(c, geometry.K) for c in point])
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
    # The degree bound also accepts exact extension-field sites, but floating
    # inputs must describe the same binary points as in the construction.
    points = [tuple(c if bound_only and _is_exact_scalar(c) else
                    _exact_scalar_in_field(c, geometry.K) for c in p)
              for p in data.points]
    if any(len(p) != geometry.d for p in points):
        raise ValueError(f'expected {geometry.d} coordinates per point')
    if len(set(points)) != len(points):
        raise ValueError('sample points must be distinct')
    sites = [vector(p) for p in points]
    patches = [_site_patch(geometry, p) for p in sites]
    return data, sites, patches, smoothness + 1 + int(divergence_free)


def _neighbours(patches, local):
    """Sites which must be separated from each site in a given patch."""
    if not local:
        return dict.fromkeys((p.cells for p in patches), range(len(patches)))
    by_cell = defaultdict(set)
    for i, patch in enumerate(patches):
        for c in patch.cells:
            by_cell[c].add(i)
    return {cells: set().union(*(by_cell[c] for c in cells))
            for cells in {p.cells for p in patches}}


def degree_bound(geometry, data, smoothness, divergence_free, *, local=False):
    """Largest sum of cardinal degree and patch-boundary degree at one site."""
    _, _, patches, exponent = _prepare(geometry, data, smoothness, divergence_free, bound_only=True)
    neighbours = _neighbours(patches, local)
    return max(((1 + int(divergence_free)) * (len(neighbours[p.cells]) - 1)
                + len(p.missing_walls) + exponent * len(p.matching_factors)
                for p in patches), default=0)


def _directions(domain, n):
    # Try sparse axes first. On (1,t,...,t^(d-1)) each pair of sites
    # excludes at most d-1 values of t over a real field.
    for q in range(domain.d):
        yield vector(domain.K, [int(j == q) for j in range(domain.d)])
    pairs = n * (n - 1) // 2
    for t in range(1, 2 + (domain.d - 1) * pairs):
        yield vector(domain.K, [t ** q for q in range(domain.d)])


def _projection(domain, sites, patches, direction, local):
    """Find a linear coordinate separating the sites on each required cell."""
    if direction is None:
        directions = _directions(domain, len(sites))
    else:
        a = vector(domain.K, [_exact_scalar_in_field(c, domain.K) for c in direction])
        if len(a) != domain.d:
            raise ValueError(f'direction must have {domain.d} coordinates')
        directions = [a]

    for a in directions:
        values = [a.dot_product(p) for p in sites]
        if local:
            markers = [(c, v) for p, v in zip(patches, values) for c in p.cells]
        else:
            markers = values
        if len(set(markers)) == len(markers):
            return a.dot_product(vector(domain.S, domain.x)), values
    raise ValueError('no separating direction: the projection must separate the sample points')


def _weighted_sum(t, terms, power):
    r"""
    Combine univariate cardinal numerators using a balanced product tree.

    Return `P = \prod_i (t-t_i)^p` and the components of
    `\sum_i w_i P / (t-t_i)^p`. At a split the numerator for either
    child needs just one multiplication by the other child's product.
    """
    if len(terms) == 1:
        value, weights = terms[0]
        return (t - value)**power, tuple(t.parent()(w) for w in weights)
    m = len(terms) // 2
    left, u = _weighted_sum(t, terms[:m], power)
    right, v = _weighted_sum(t, terms[m:], power)
    return left * right, tuple(a * right + b * left for a, b in zip(u, v))


def _factor_rows(factors):
    return tuple(tuple(row) for row, _ in factors)


def _factor_product(domain, rows):
    return prod([sum(c * x for c, x in zip(row, domain.x)) + row[-1] for row in rows],
                domain.S.one())


def _compose(polys, linear):
    """Substitute a homogeneous linear form once per power across components.

    Different powers have disjoint monomials. Share each homogeneous
    expansion instead of multiplying growing dense polynomials in Horner
    evaluation.
    """
    S = linear.parent()
    terms = [{} for f in polys]
    power = S.one()
    for k in range(1 + max((f.degree() for f in polys), default=-1)):
        if k:
            power *= linear
        current = power.dict()
        for f, result in zip(polys, terms):
            scale = f[k]
            if scale:
                result.update((e, scale * c) for e, c in current.items())
    return [S(row) for row in terms]


def _group_field(domain, linear, terms, outside, weight, divergence_free):
    """Expand a common patch contribution only after univariate summation."""
    t = PolynomialRing(domain.K, 't').gen()
    power = 2 if divergence_free else 1
    _, sums = _weighted_sum(t, terms, power)
    other = prod([t - v for v in outside], t.parent().one())**power
    polys = _compose([f * other for f in sums], linear)
    if not divergence_free:
        return weight * vector(domain.S, polys)

    # The row divergence of a skew potential is divergence-free. For
    # each site, its (i,j) entry is u_i (x_j-p_j) - u_j (x_i-p_i).
    # Summing u and the constant skew part separately allows one
    # differentiation per entry for the whole patch.
    x = domain.x
    result = [domain.S.zero()] * domain.d
    for (i, j), offset in zip(combinations(range(domain.d), 2), polys[domain.d:]):
        potential = weight * (polys[i] * x[j] - polys[j] * x[i] + offset)
        result[i] += potential.derivative(x[j])
        result[j] -= potential.derivative(x[i])
    return vector(domain.S, result) / (domain.d - 1)


def lagrange_interpolant(geometry, data, direction, smoothness, divergence_free, *, local=False):
    """Construct the field, grouping sites with identical supporting factors."""
    data, sites, patches, exponent = _prepare(geometry, data, smoothness, divergence_free)
    single = isinstance(geometry, ConvexPolyhedralDomain)
    domain = geometry if single else geometry.cells[0].domain
    fields = [vector(domain.S, [0] * domain.d) for _ in range(1 if single else len(geometry.cells))]
    neighbours = _neighbours(patches, local)
    groups = defaultdict(list)
    coefficients = []
    for p, u, patch in zip(sites, data.velocities, patches):
        velocity = vector(domain.K, [_exact_scalar_in_field(c, domain.K) for c in u])
        if len(velocity) != domain.d:
            raise ValueError(f'expected {domain.d} velocity components')
        if any(n.dot_product(velocity) != 0 for n in patch.active_normals):
            raise ValueError('the data are not compatible with the boundary: '
                             'some prescribed velocity is not tangent to an incident facet')

        # Include the actual rows: sites sharing cells may have different
        # active walls or different cutoffs at a lower-dimensional contact.
        key = (patch.cells, _factor_rows(patch.missing_walls), _factor_rows(patch.matching_factors))
        groups[key].append(len(coefficients))
        values = list(velocity)
        if divergence_free:
            values.extend(p[i] * velocity[j] - p[j] * velocity[i]
                          for i, j in combinations(range(domain.d), 2))
        coefficients.append(values)

    linear, projected = _projection(domain, sites, patches, direction, local)
    for (cells, missing, matching), indices in groups.items():
        on_patch = neighbours[cells]
        terms = []
        for i in indices:
            patch = patches[i]
            denominator = prod([projected[i] - projected[j] for j in on_patch if j != i],
                               domain.K.one())
            if divergence_free:
                denominator *= denominator
            denominator *= prod([v for _, v in patch.missing_walls])
            denominator *= prod([v for _, v in patch.matching_factors])**exponent
            terms.append((projected[i], [v / denominator for v in coefficients[i]]))
        outside = [projected[j] for j in set(on_patch).difference(indices)]
        weight = _factor_product(domain, missing) * _factor_product(domain, matching)**exponent
        term = _group_field(domain, linear, terms, outside, weight, divergence_free)
        for c in cells:
            fields[c] += term

    fields = [VectorField(v, domain.S) for v in fields]
    if single:
        return fields[0]
    from .piecewise import PiecewiseField
    return PiecewiseField(geometry, fields)
