"""Degree selection for velocity fits by block leave-one-observation-out CV."""
from operator import index

import numpy as np
from scipy.linalg import lstsq, qr

from .fit import (FitReport, InterpolationData, _design_array, _exact_scalar_in_field,
                  _is_exact_scalar, _model_field, _observation_system, evaluation_matrix)


def block_loo_scores(design, targets, dimension):
    r"""
    Block leave-one-out scores for every column of ``targets``.

    Rows must be ordered by observation, then component. Each column of
    ``targets`` is one right-hand side, for instance one noise realization,
    and all of them share one QR factorization. The score of a column is the
    RMS norm of its held-out velocity errors, one whole velocity per deletion.
    A rank-deficient training matrix after any deletion makes every score
    infinite. A model with zero columns predicts the zero vector in every fold.

    INPUT:

    - ``design`` -- a matrix with one row per observed velocity component

    - ``targets`` -- matrix of data vectors as columns

    - ``dimension`` -- number of components per velocity

    OUTPUT: One floating-point score per column.

    EXAMPLES::

        sage: from hyperplane_arrangements import block_loo_scores
        sage: scores = block_loo_scores([[1],[1]], [[0,1],[2,1]], 1)
        sage: scores.round(8).tolist()
        [2.0, 0.0]
    """
    d = index(dimension)
    A, Y = _design_array(design), np.asarray(targets, dtype=float)
    if (d <= 0 or A.ndim != 2 or Y.ndim != 2 or Y.shape[0] != A.shape[0]
            or not Y.shape[0] or Y.shape[0] % d):
        raise ValueError('expected a nonempty design and target with one complete block per velocity')
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(Y)):
        raise ValueError('design matrix and velocities must be finite')
    rows, undefined = Y.shape[0], np.full(Y.shape[1], np.inf)
    n = rows // d
    if A.shape[1] == 0:
        return np.linalg.norm(Y, axis=0) / np.sqrt(n)
    if A.shape[1] > rows - d:
        return undefined

    scales = np.linalg.norm(A, axis=0)
    if np.any(scales == 0):
        return undefined
    A = A / scales
    Q, R, _ = qr(A, mode='economic', pivoting=True)
    if np.linalg.matrix_rank(R) < A.shape[1]:
        return undefined
    residual = Y - Q @ (Q.T @ Y)
    # Factor the d-by-d deletion systems in batches. Cap the number of
    # simultaneously stored entries, including for higher-dimensional data.
    blocks = Q.reshape(n, d, -1)
    errors = residual.reshape(n, d, Y.shape[1])
    eye = np.eye(d)
    tolerance = np.sqrt(np.finfo(float).eps)
    squared_error = np.zeros(Y.shape[1])
    chunk = max(1, (1 << 18) // (d*d))  # 2 MiB for float64 complements
    for first in range(0, n, chunk):
        batch = blocks[first:first + chunk]
        complement = eye - batch @ batch.transpose(0, 2, 1)
        regular = np.linalg.eigvalsh(complement)[:, 0] > tolerance
        if regular.any():
            rhs = errors[first:first + chunk][regular]
            error = np.linalg.solve(complement[regular], rhs)
            squared_error += np.sum(error**2, axis=(0, 1))
        # Near-unit leverage makes the small subtraction unreliable. Refit
        # the remaining rows to distinguish a singular fold from a valid one.
        for i in np.flatnonzero(~regular):
            start = (first + i) * d
            block = slice(start, start + d)
            keep = np.ones(A.shape[0], dtype=bool)
            keep[block] = False
            coeffs, _, rank, _ = lstsq(A[keep], Y[keep], cond=np.finfo(float).eps * max(A.shape))
            if rank < A.shape[1]:
                return undefined
            error = Y[block] - A[block] @ coeffs
            squared_error += np.sum(error**2, axis=0)
    return np.sqrt(squared_error / n)


def block_loo_score(design, target, dimension):
    r"""
    RMS norm of the held-out velocity errors, one whole velocity per deletion.

    Rows must be ordered by observation, then component. The QR formula uses
    one factorization for all observation blocks. A rank-deficient training
    matrix after any deletion makes the score infinite. A model with zero
    columns predicts the zero vector in every fold. Use
    :func:`block_loo_scores` for several right-hand sides at once.

    INPUT:

    - ``design`` -- a matrix with one row per observed velocity component

    - ``target`` -- one data vector

    - ``dimension`` -- number of components per velocity

    EXAMPLES::

        sage: from hyperplane_arrangements import block_loo_score
        sage: block_loo_score([[1],[1]], [0,2], 1)    # abs tol 1e-12
        2.0
    """
    y = np.asarray(target, dtype=float)
    if y.ndim != 1:
        raise ValueError('expected a nonempty design and target with one complete block per velocity')
    return float(block_loo_scores(design, y[:, None], dimension)[0])


def select_degree(domain, data, degrees, *, method='restriction', smoothness=0, constraint=None):
    r"""
    Return the lowest minimising candidate degree and a dict of velocity LOO scores.

    Candidates with rank loss on deletion receive infinity. If all candidates
    have an undefined score, raise ValueError. The fitted model is available
    through the usual domain fit at the selected degree.

    INPUT:

    - ``domain`` -- convex domain or polyhedral complex

    - ``data`` -- velocity observations or point and velocity pairs

    - ``degrees`` -- iterable of candidate nonnegative degrees

    - ``method`` -- basis construction (default: ``'restriction'``)

    - ``smoothness`` -- continuity order for a complex (default: 0)

    - ``constraint`` -- additional differential constraint (default: ``None``)

    EXAMPLES::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: from hyperplane_arrangements.degree_selection import select_degree
        sage: P = ConvexPolyhedralDomain.whole_space(2)
        sage: select_degree(P, [((0,0),(1,2)), ((1,1),(1,2))], [0,1])[0]
        0
    """
    matching = {'smoothness': smoothness} if hasattr(domain, 'cells') else {}
    data = InterpolationData.from_pairs(data)
    candidates = sorted({index(k) for k in degrees})
    if not candidates or candidates[0] < 0:
        raise ValueError('supply at least one candidate degree, all nonnegative')
    scores = {}
    remaining_rows = domain.d * (len(data) - 1)
    for i, k in enumerate(candidates):
        model = domain.basis(k, method=method, constraint=constraint, **matching)
        A, b, _ = _observation_system(domain, data, model, smoothness, (), False)
        scores[k] = block_loo_score(A, b, domain.d)
        if not callable(constraint) and len(model) > remaining_rows:
            # All built-in spaces are nested by total degree. Once a fold
            # has fewer rows than unknowns, larger degrees cannot recover
            # full column rank. Keep every requested key in the report.
            scores.update(dict.fromkeys(candidates[i+1:], np.inf))
            break
    best = min(candidates, key=scores.get)
    if not np.isfinite(scores[best]):
        raise ValueError('no candidate has full column rank after every observation deletion')
    return best, scores


def _certified_fit(domain, data, degree, threshold, options):
    """Test the exact distance to im(A); construct A^+ b only upon acceptance."""
    from sage.modules.free_module_element import vector
    basis = domain.basis(degree, **options)
    A, b, exact = evaluation_matrix(domain, data, basis, smoothness=options.get('smoothness', 0))
    if not exact:
        raise ValueError('could not assemble an exact evaluation matrix')
    if threshold == 0:
        # Exact interpolation needs only consistency. In particular, avoid
        # forming a Gram matrix at every degree rejected by the search.
        augmented = A.augment(b.column())
        reduced = augmented.echelon_form()
        pivots = reduced.pivots()
        if A.ncols() in pivots:
            return None
        rank = len(pivots)
        residual = domain.K.zero()
        fitted = b
        if rank == len(basis):
            weights = reduced.column(rank)[:rank]
    else:
        columns = A.pivots()
        rank = len(columns)
        image = A.matrix_from_columns(columns)
        if rank:
            weights = (image.T * image).solve_right(image.T * b)
            fitted = image * weights
        else:
            fitted = b.parent().zero()
        error = b - fitted
        residual = error.dot_product(error)
        if residual > threshold:
            return None

    if not rank:
        coeffs = vector(domain.K, [0] * len(basis))
    elif rank == len(basis):
        coeffs = weights
    else:
        # The minimum-norm minimizer is the unique c in row(A) with Ac=fitted.
        rows = A.T.pivots()
        R = A.matrix_from_rows(rows)
        coeffs = R.T * (R * R.T).solve_right(vector(domain.K, [fitted[i] for i in rows]))
    field = _model_field(domain, basis, coeffs)
    return FitReport(degree, len(basis), rank, rank + int(residual != 0), residual, field, True)


def fit_to_tolerance(domain, data, tolerance, *, method='restriction', smoothness=0,
                     constraint=None, max_degree=None, exact=None):
    r"""
    First degree attaining a velocity SSE tolerance, starting at zero.

    Repeated samples retain their individual target values. The constructive
    bound uses distinct sites. Exact inputs in the coefficient field get an
    exact minimum-norm fit. For measured data the default tests numerical SSE.
    Pass exact=True to certify each degree using the represented binary values.
    At zero tolerance, check every degree exactly when the geometry and
    observations admit it, including binary measurements.

    INPUT:

    - ``domain`` -- convex domain or polyhedral complex

    - ``data`` -- velocity observations or point and velocity pairs

    - ``tolerance`` -- nonnegative upper bound for the sum of squared errors

    - ``method`` -- basis construction (default: ``'restriction'``)

    - ``smoothness`` -- continuity order for a complex (default: 0)

    - ``constraint`` -- additional differential constraint (default: ``None``)

    - ``max_degree`` -- upper search limit (default: use an interpolation bound)

    - ``exact`` -- force exact checks or use numerical errors (default: infer from
      data)

    OUTPUT: Fit report for the first passing degree.

    EXAMPLES::

        sage: from hyperplane_arrangements import ConvexPolyhedralDomain
        sage: from hyperplane_arrangements.degree_selection import fit_to_tolerance
        sage: P = ConvexPolyhedralDomain.whole_space(2)
        sage: fit_to_tolerance(P, [((0,0),(1,2)), ((1,1),(1,2))], 0).degree
        0
    """
    if not np.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    if max_degree is not None:
        max_degree = index(max_degree)
        if max_degree < 0:
            raise ValueError('max_degree must be nonnegative')
    matching = {'smoothness': smoothness} if hasattr(domain, 'cells') else {}
    options = dict(method=method, constraint=constraint, **matching)
    data = InterpolationData.from_pairs(data)
    if not all(np.isfinite(float(v)) for p, u in data for v in (*p, *u)):
        raise ValueError('observation coordinates and velocities must be finite')
    if exact is True and not domain.K.is_exact():
        raise ValueError('exact tolerance search requires an exact coefficient field')
    # A numerical rank test can miss the least interpolating degree when sites
    # are close. At zero tolerance use the same exact sites throughout the search.
    certify = (tolerance == 0 or exact is True or
               (exact is None and all(_is_exact_scalar(v) for p, u in data for v in (*p, *u))))
    lifted = None
    if domain.K.is_exact() and certify:
        def row(values):
            return tuple(_exact_scalar_in_field(v, domain.K) for v in values)
        try:
            lifted = InterpolationData([row(p) for p in data.points], [row(u) for u in data.velocities])
        except (TypeError, ValueError) as exc:
            if exact is True:
                raise ValueError('exact observations must lie in the geometry coefficient field') from exc
    exact = lifted is not None
    cert_threshold = (tolerance if _is_exact_scalar(tolerance) else
                      _exact_scalar_in_field(tolerance, domain.K)) if exact else None

    # The bound depends on the sites alone. The floor and each design matrix
    # use the entire sample, preserving repeated observations and their SSE.
    source = lifted if exact else data
    sites = dict(zip(map(tuple, source.points), source.velocities))
    if constraint in (None, 'tangential', 'divergence-free'):
        # A piecewise cardinal only needs zeros at the other sites on its patch.
        bound_options = dict(matching, local=True) if matching else {}
        bound = domain.interpolation_degree_bound(
            sites, divergence_free=constraint == 'divergence-free', **bound_options)
    else:
        if max_degree is None:
            raise ValueError('max_degree is required for general differential constraints')
        bound = max_degree
    floor = domain.residual_floor(source, exact=exact)
    if exact:
        impossible = cert_threshold < floor
    else:
        # QR projection and scatter accumulate roundoff even at the true floor.
        energy = sum(float(v)**2 for _, u in data for v in u)
        eps = np.finfo(float).eps
        impossible = floor - float(tolerance) > 32 * eps * (floor + eps * energy)
    if impossible:
        raise ValueError(f'tolerance is below the attainable residual floor ({floor})')

    limit = bound if max_degree is None else min(bound, max_degree)
    for k in range(limit + 1):
        if exact:
            result = _certified_fit(domain, lifted, k, cert_threshold, options)
            if result is not None:
                return result
            continue
        report = domain.fit(data, k, exact_ranks=False, **options)
        if report.residual <= tolerance:
            return report
    raise ValueError(f'no degree through {limit} attained the requested tolerance')
