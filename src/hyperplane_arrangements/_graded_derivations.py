"""Homogeneous logarithmic derivations from normal-direction coefficients.

For a wall h with multiplicity m we need h**m to divide v[h]. Replace one
variable x_p by t + u, where u solves h=0 and t=h/a_p. It suffices to set
the coefficients of t**q, 0 <= q < m, in v[h] to zero. These are polynomial
coefficients (Hasse derivatives), so there is no division by a factorial
and the same construction works in positive characteristic.
"""
from itertools import islice
from math import comb

from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing

from .utils import homogeneous_exponents
from .vector_field import VectorFieldModule


def _normal_coefficients(arrangement, normal, order, degree):
    """Return a map from an exponent to the terms of its truncated expansion."""
    K = arrangement.K
    if order > degree:
        # Divisibility forces the whole homogeneous polynomial to be zero.
        return lambda exponent: ((exponent, K.one()),)

    p = min(normal)
    x = arrangement.v
    u = -sum(a*x[j] for j, a in normal.items() if j != p) * (K.one()/normal[p])
    powers = [(u**r).dict() for r in range(degree + 1)]
    coefficients = [[K(comb(r, q)) for q in range(min(r+1, order))]
                    for r in range(degree + 1)]

    def terms(exponent):
        r = exponent[p]
        base = list(exponent)
        for q, factor in enumerate(coefficients[r]):
            if not factor:
                continue
            base[p] = q
            for extra, a in powers[r-q].items():
                yield tuple(i+j for i, j in zip(base, extra)), factor*a

    return terms


def _system(arrangement, degree, weights):
    """Return the trace matrix and its (component, monomial) column labels."""
    n = arrangement.n
    coordinate_orders = [0] * n
    walls = []
    for row, order in zip(arrangement.mat.rows(), weights):
        if not order:
            continue
        normal = row.dict()
        if len(normal) == 1:
            # For h=x_i, omit the forbidden monomials of component i.
            coordinate_orders[next(iter(normal))] = order
        else:
            walls.append((normal, order))

    columns, blocks = [], []
    for e in homogeneous_exponents(degree, n):
        block = {}
        for i, power in enumerate(e):
            if power >= coordinate_orders[i]:
                block[i] = len(columns)
                columns.append((i, e))
        if block:
            blocks.append((e, block))

    entries = {}
    start = 0
    for normal, order in walls:
        terms = _normal_coefficients(arrangement, normal, order, degree)
        rows = {}
        for exponent, block in blocks:
            active = [(col, normal[i]) for i, col in block.items() if i in normal]
            if not active:
                continue
            for power, value in terms(exponent):
                row = rows.setdefault(power, start + len(rows))
                for col, a in active:
                    entries[row, col] = a*value
        start += len(rows)
    # Sage's dense elimination wins on small, dense rational systems. Sparse
    # elimination avoids filling a quadratic array on reflection arrangements.
    sparse = 16 * len(entries) <= start * len(columns)
    return matrix(arrangement.K, start, len(columns), entries, sparse=sparse), columns


def _kernel(constraints, columns):
    """Sparse lifts of the free coordinates, in component/monomial labels."""
    constraints.echelonize()
    pivots = constraints.pivots()
    one = constraints.base_ring().one()
    fields = {j: {columns[j]: one} for j in constraints.nonpivots()}
    for (row, j), value in constraints.dict().items():
        if j in fields:
            fields[j][columns[pivots[row]]] = -value
    return {columns[j]: field for j, field in fields.items()}


def _field(S, coefficients):
    components = [{} for _ in S.gens()]
    for (i, e), value in coefficients.items():
        components[i][e] = value
    return vector(S, [S(terms) for terms in components])


def graded_piece(arrangement, degree, weighted, *, dimension_only):
    """Solve in the original coordinates without auxiliary quotient variables."""
    n, S = arrangement.n, arrangement.S
    if degree < 0 or not n:
        return 0 if dimension_only else VectorFieldModule([])
    weights = (arrangement.multiplicity if weighted and arrangement.multiplicity is not None
               else (1,) * arrangement.num_planes)
    active = [i for i, m in enumerate(weights) if m]
    if n == 1:
        # Native univariate Sage rings index monomials by an integer.
        present = not active or weights[active[0]] <= degree
        if dimension_only:
            return int(present)
        return VectorFieldModule([vector(S, [S.gen()**degree])] if present else [])
    if degree == 0:
        normals = arrangement.mat.matrix_from_rows(active)
        if dimension_only:
            return n - normals.rank()
        return VectorFieldModule(vector(S, list(v)) for v in normals.right_kernel().basis())

    if dimension_only and len(active) <= n:
        # Independent walls become coordinate walls after an invertible
        # change of basis. Count monomials without constructing any matrix.
        if arrangement.mat.matrix_from_rows(active).rank() == len(active):
            free = (n - len(active)) * comb(n+degree-1, degree)
            return free + sum(comb(n+degree-weights[i]-1, n-1)
                              for i in active if weights[i] <= degree)

    constraints, columns = _system(arrangement, degree, weights)
    if dimension_only:
        return len(columns) - constraints.rank()

    return VectorFieldModule(_field(S, v) for v in _kernel(constraints, columns).values())


def _new_generators(K, n, previous, current):
    """Complement the span of x_j D_{k-1} in the free coordinates of D_k.

    Restriction to the free coordinates is an isomorphism on D_k, taking
    its kernel basis to the unit vectors. The rows below are the restricted
    multiples. Unit vectors at nonpivot columns complement their row space.
    """
    if not previous or not current:
        return current.values()
    position = {label: i for i, label in enumerate(current)}
    entries = {}
    for r, field in enumerate(previous.values()):
        for (component, e), c in field.items():
            for j in range(n):
                power = e[:j] + (e[j]+1,) + e[j+1:]
                col = position.get((component, power))
                if col is not None:
                    entries[n*r+j, col] = c
    multiples = matrix(K, n*len(previous), len(current), entries, sparse=True)
    fields = list(current.values())
    return (fields[j] for j in multiples.nonpivots())


def _full_rank(arrangement, fields, active):
    """At the target degree, det = c Q_m. Determine whether c is nonzero."""
    K = arrangement.K
    if not K.is_exact():
        return False
    # On (1,t,...,t^(n-1)) each wall excludes at most n-1 parameters.
    # Away from the walls a single evaluation decides both outcomes.
    n = arrangement.n
    normals = arrangement.mat.matrix_from_rows(active)
    trials = len(active)*(n-1) + 1
    if K.is_finite():
        parameters = islice(K, trials)
    else:
        # In positive characteristic try each prime-field element at most once.
        p = K.characteristic()
        parameters = map(K, range(2, 2 + min(trials, p or trials)))
    for t in parameters:
        point = vector(K, [t**j for j in range(n)])
        if all(normals * point):
            return bool(matrix(K, [[f(*point) for f in row] for row in fields]).det())
    # A small field can be covered by its walls. The same curve with formal
    # t always avoids every wall over K(t), since the monomials are distinct.
    R = PolynomialRing(K, "t")
    evaluate = arrangement.S.hom([R.gen()**j for j in range(n)], R)
    return bool(matrix(R, [[evaluate(f) for f in row] for row in fields]).det())


def _independent_generators(arrangement, normals, active, weights, max_degree):
    """Split the normal map into its constant kernel and dual directions.

    If h_i(v_j) = delta_ij, every derivation has a unique decomposition
    into a kernel field and sum f_i v_i. Logarithmicity just requires
    h_i**m_i to divide f_i. Never expand a power beyond the cutoff.
    """
    S = arrangement.S
    fields = [vector(S, list(v)) for v in normals.right_kernel().basis()]
    duals = normals.solve_right(matrix.identity(arrangement.K, len(active))).columns()
    forms = arrangement.linear_forms()
    for i, dual in sorted(zip(active, duals), key=lambda pair: weights[pair[0]]):
        if max_degree is not None and weights[i] > max_degree:
            break
        fields.append(vector(S, list(dual)) * forms[i]**weights[i])
    return VectorFieldModule(fields)


def linear_generators(arrangement, max_degree, weights):
    """Build polynomials only for new generators, one homogeneous piece at a time."""
    n, S = arrangement.n, arrangement.S
    weighted = weights is not None
    if weights is None:
        weights = (1,) * arrangement.num_planes
    if not any(weights):
        return VectorFieldModule(matrix.identity(S, n).rows())
    if n == 1:
        if max_degree is not None and weights[0] > max_degree:
            return VectorFieldModule([])
        return VectorFieldModule([vector(S, [S.gen()**weights[0]])])
    total = sum(weights)
    active = [i for i, m in enumerate(weights) if m]
    if len(active) <= n:
        normals = arrangement.mat.matrix_from_rows(active)
        if normals.rank() == len(active):
            return _independent_generators(arrangement, normals, active, weights, max_degree)
    previous = {}
    result = []
    degree_sum = 0
    # In a free basis no single degree could exceed the total. This just
    # bounds the search for a free basis, not the degrees in a nonfree list.
    for k in range((total if max_degree is None else max_degree) + 1):
        current = _kernel(*_system(arrangement, k, weights))
        before = len(result)
        result.extend(_field(S, v) for v in _new_generators(arrangement.K, n, previous, current))
        degree_sum += k * (len(result) - before)
        # Saito's criterion. The weighted product divides every determinant
        # of n logarithmic fields. At equal degree it can only differ by a
        # scalar, which must be proved nonzero before stopping.
        if (before < len(result) == n and degree_sum == total
                and (max_degree is None or k < max_degree)
                and _full_rank(arrangement, result, active)):
            return VectorFieldModule(result)
        # A free basis would have n elements with degree sum total. Any
        # missing generators must have degree at least k+1. Switch as soon
        # as this is impossible, including n fields with zero determinant.
        missing = n - len(result)
        if max_degree is None and (missing <= 0 or degree_sum + missing*(k+1) > total):
            break
        previous = current
    if max_degree is None:
        # Minimal homogeneous generators project to a basis modulo the
        # positive-degree ideal. Thus the pieces through k can be replaced
        # independently of the higher-degree ones (graded Nakayama).
        full = arrangement.minimal_generators(method="basis", weighted=weighted)
        result.extend(g for g in full if g.degree() > k)
    return VectorFieldModule(result)
