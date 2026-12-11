"""Degree selection for velocity fits by block leave-one-observation-out CV."""
from operator import index

import numpy as np
from scipy.linalg import lstsq, qr, solve

from .fit import (FitReport, InterpolationData, _design_array, _exact_scalar_in_field,
                  _is_exact_scalar, _model_field, evaluation_matrix)


def block_loo_scores(design, targets, dimension):
    """Block leave-one-out scores for every column of ``targets``.

    Rows must be ordered by observation, then component. Each column of
    ``targets`` is one right-hand side, for instance one noise realization,
    and all of them share one QR factorization. The score of a column is the
    RMS norm of its held-out velocity errors, one whole velocity per deletion.
    A rank-deficient training matrix after any deletion makes every score
    infinite. A model with zero columns predicts the zero vector in every fold.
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
    eye = np.eye(d)
    tolerance = np.sqrt(np.finfo(float).eps)
    squared_error = np.zeros(Y.shape[1])
    for start in range(0, rows, d):
        block = slice(start, start + d)
        Qs = Q[block]
        complement = eye - Qs @ Qs.T
        if np.linalg.eigvalsh(complement)[0] > tolerance:
            error = solve(complement, residual[block], assume_a='pos')
        else:
            # Subtracting near-unit leverage from 1 loses precision. Check the
            # deletion itself to distinguish a singular fold from a valid fit.
            keep = np.ones(rows, dtype=bool)
            keep[block] = False
            coeffs, _, rank, _ = lstsq(A[keep], Y[keep], cond=np.finfo(float).eps * max(A.shape))
            if rank < A.shape[1]:
                return undefined
            error = Y[block] - A[block] @ coeffs
        squared_error += np.sum(error**2, axis=0)
    return np.sqrt(squared_error / n)


def block_loo_score(design, target, dimension):
    """RMS norm of the held-out velocity errors, one whole velocity per deletion.

    Rows must be ordered by observation, then component. The QR formula uses
    one factorization for all observation blocks. A rank-deficient training
    matrix after any deletion makes the score infinite. A model with zero
    columns predicts the zero vector in every fold. Use
    :func:`block_loo_scores` for several right-hand sides at once.
    """
    y = np.asarray(target, dtype=float)
    if y.ndim != 1:
        raise ValueError('expected a nonempty design and target with one complete block per velocity')
    return float(block_loo_scores(design, y[:, None], dimension)[0])


def select_degree(domain, data, degrees, *, method='restriction', smoothness=0, constraint=None):
    """Return the lowest minimising candidate degree and a dict of velocity LOO scores.

    Candidates with rank loss on deletion receive infinity. If all candidates
    have an undefined score, raise ValueError. The fitted model is available
    through the usual domain fit at the selected degree.
    """
    matching = {'smoothness': smoothness} if hasattr(domain, 'cells') else {}
    data = InterpolationData.from_pairs(data)
    candidates = sorted({index(k) for k in degrees})
    if not candidates or candidates[0] < 0:
        raise ValueError('supply at least one candidate degree, all nonnegative')
    scores = {}
    for k in candidates:
        model = domain.basis(k, method=method, constraint=constraint, **matching)
        A, b, _ = evaluation_matrix(domain, data, model, smoothness=smoothness, exact=False)
        scores[k] = block_loo_score(A, b, domain.d)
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
    """First degree attaining a velocity SSE tolerance, starting at zero.

    Repeated samples retain their individual target values. The constructive
    bound uses distinct sites. Exact inputs in the coefficient field get an
    exact minimum-norm fit. For measured data the default tests numerical SSE.
    Pass exact=True to certify each degree using the represented binary values.
    A zero numerical tolerance uses exact verification on candidate degrees
    when the geometry and observations admit it.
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
    exact_inputs = all(_is_exact_scalar(v) for p, u in data for v in (*p, *u))
    lifted = None
    if domain.K.is_exact() and (exact is True or exact_inputs or tolerance == 0):
        def row(values):
            return tuple(_exact_scalar_in_field(v, domain.K) for v in values)
        try:
            lifted = InterpolationData([row(p) for p in data.points], [row(u) for u in data.velocities])
        except (TypeError, ValueError) as exc:
            if exact is True:
                raise ValueError('exact observations must lie in the geometry coefficient field') from exc
    if exact is None:
        exact = exact_inputs and lifted is not None
    cert_threshold = (tolerance if _is_exact_scalar(tolerance) else
                      _exact_scalar_in_field(tolerance, domain.K)) if exact else None

    # The bound depends on the sites alone. The floor and each design matrix
    # use the entire sample, preserving repeated observations and their SSE.
    source = lifted if exact else data
    sites = dict(zip(map(tuple, source.points), source.velocities))
    if constraint in (None, 'tangential'):
        bound = domain.interpolation_degree_bound(sites, **matching)
    elif constraint == 'divergence-free':
        bound = domain.interpolation_degree_bound(sites, divergence_free=True, **matching)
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
        if tolerance == 0 and lifted is not None:
            if report.interpolates or k == bound:
                certified = _certified_fit(domain, lifted, k, 0, options)
                if certified is not None:
                    return certified
        elif report.residual <= tolerance:
            return report
    raise ValueError(f'no degree through {limit} attained the requested tolerance')
