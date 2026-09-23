"""Fitting vector fields to data."""
import numpy as np
from scipy.linalg import lstsq
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RR
from .vector_field import VectorField, VectorFieldModule

def _max_abs_coefficient(polynomials):
    """Largest absolute coefficient over the given polynomials, or ``0``."""
    max_coeff = 0
    for poly in polynomials:
        coeffs = poly.coefficients()
        if coeffs:
            max_coeff = max(max_coeff, max(abs(c) for c in coeffs))
    return max_coeff


def _rescale(vf):
    """Divide a vector field by its largest absolute coefficient.

    Basis elements of ``D(A)`` can carry wildly different coefficient sizes,
    which makes the least-squares design matrix badly conditioned; rescaling
    each basis element to unit sup-norm of coefficients fixes that without
    changing the span.  Returns ``(rescaled_field, factor)``.
    """
    try:
        factor = _max_abs_coefficient(vf)
    except (AttributeError, TypeError):
        return vf, 1
    if factor == 0:
        return vf, 1
    return VectorField([comp / factor for comp in vf]), factor


def evaluation_matrix(basis, points, velocities, *, base_field=QQ, exact=True):
    r"""Return the evaluation matrix ``A`` and right-hand side ``b`` of the fit.

    With a basis ``phi^1, ..., phi^N`` of the model space, the least-squares
    problem of the paper is ``min_c ||Ac - b||^2`` where

    .. math::

        A_{(s,q),j} = \phi^j_q(x_s), \qquad b_{(s,q)} = (u_s)_q,

    the row index running over ``(sample, component)`` pairs with the component
    varying fastest.  Two rank conditions on this matrix answer the questions a
    residual cannot:

    - ``rank A == rank [A | b]``  -- the data are exactly interpolable;
    - ``rank A == N``             -- the minimiser is unique.

    ``exact=True`` builds the matrix over ``base_field`` (rational by default)
    so those ranks are decided by exact arithmetic rather than by a numerical
    threshold; it falls back to ``RDF`` and reports ``exact=False`` when a
    sample point or a basis coefficient will not coerce.

    OUTPUT:

    - a triple ``(A, b, exact)``.
    """
    from sage.rings.real_double import RDF

    gens = basis.gens if isinstance(basis, VectorFieldModule) else list(basis)
    if not gens:
        ring = base_field if exact else RDF
        return matrix(ring, 0, 0), vector(ring, []), bool(exact)

    n_components = len(gens[0])
    ambient = gens[0].S
    variables = ambient.gens()
    n_spatial = min(n_components, len(variables))

    def _build(ring, coerce):
        rows, rhs = [], []
        for point, velocity in zip(points, velocities):
            substitution = {variables[q]: coerce(point[q]) for q in range(n_spatial)}
            if len(variables) > n_spatial:
                substitution[variables[n_spatial]] = ring.one()
            values = [[coerce(g[q].subs(substitution)) for g in gens]
                      for q in range(n_spatial)]
            rows.extend(values)
            rhs.extend(coerce(velocity[q]) for q in range(n_spatial))
        return matrix(ring, rows), vector(ring, rhs)

    if exact:
        try:
            return (*_build(base_field, base_field), True)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    return (*_build(RDF, lambda c: RDF(float(c))), False)


def fit_vf(A, Obs, mod_gens, verbose=True):
    r"""
    Fit a polynomial vector field to velocity data by least squares.

    INPUT:

    - ``A`` -- the :class:`HyperplaneArrangement` supplying the ambient
      polynomial ring; the spatial dimension is ``A.n - 1``.
    - ``Obs`` -- a dict mapping a point to the observed velocity vector there.
    - ``mod_gens`` -- a :class:`VectorFieldModule` (or a list of generators)
      whose affine basis spans the search space.

    OUTPUT:

    - a pair ``(fitted VectorField, sum of squared residuals)``.
    """
    if isinstance(mod_gens, VectorFieldModule):
        basis = mod_gens.affine_basis()
    else:
        basis = VectorFieldModule(mod_gens).affine_basis()

    G = [_rescale(vf)[0] for vf in basis.gens]
    if verbose:
        print(f'Basis dimension: {len(G)}')

    try:
        # evaluation_matrix() evaluates the basis exactly; each entry is rounded
        # to a float once, here.
        design, rhs, _ = evaluation_matrix(G, list(Obs.keys()), list(Obs.values()))
        X = np.array([[float(c) for c in row] for row in design.rows()], dtype=np.float64)
        Y = np.array([float(c) for c in rhs], dtype=np.float64)

        # drop the samples at which some basis field is not finite
        n_spatial = A.n - 1
        finite = np.isfinite(X).all(axis=1).reshape(-1, n_spatial).all(axis=1)
        rows = np.repeat(finite, n_spatial)
        X, Y = X[rows], Y[rows]
        if X.shape[0] == 0:
            raise ValueError("No valid observations after evaluation; check filtering or data.")

        x, _, _, _ = lstsq(X, Y)
        res = float(np.sum((X.dot(x) - Y)**2))

        derivation = (matrix([g.v for g in G]).transpose()) * vector(x.ravel())
        return VectorField(derivation), res

    except Exception as e:
        raise ValueError(f"Error in fitting: {str(e)}") from e

def fit_vorticity(A, Obs, mod_gens, verbose=True):
    r"""
    Fit a polynomial vector field to scalar vorticity data by least squares.

    INPUT:

    - ``A`` -- the :class:`HyperplaneArrangement`; only ``A.n - 1 == 2`` is
      supported, since the vorticity of a planar field is a scalar.
    - ``Obs`` -- a dict mapping a point to the observed vorticity
      ``dv/dx - du/dy`` there.
    - ``mod_gens`` -- a :class:`VectorFieldModule` (or a list of generators).

    OUTPUT:

    - a pair ``(fitted VectorField, sum of squared residuals)``.  The fit is
      determined only up to a curl-free field; the returned representative is
      the least-squares solution in the chosen basis.
    """
    if A.n - 1 != 2:
        raise NotImplementedError('vorticity fitting currently supports only 2D domains')

    v1 = A.S.gens()
    if isinstance(mod_gens, VectorFieldModule):
        basis = mod_gens.affine_basis().gens
    else:
        basis = VectorFieldModule(mod_gens).affine_basis().gens

    if verbose:
        print(f'Basis dimension: {len(basis)}')

    # curl of a planar field: dv/dx - du/dy, matching field_tools and
    # ConvexPolygonFlow.vorticity.
    vort_basis = [vf.curl() for vf in basis]

    # Rescale each (basis element, its curl) pair jointly so the design matrix
    # stays well-conditioned while the recovered field still refers to the
    # original basis.
    normalized_vort_basis = []
    normalized_basis = []
    for i, vort_expr in enumerate(vort_basis):
        norm_factor = 1
        try:
            norm_factor = _max_abs_coefficient([vort_expr]) or 1
        except (AttributeError, TypeError) as e:
            if verbose:
                print(f"Vorticity basis[{i}] normalization failed: {e}")
        if norm_factor != 1:
            vort_expr = vort_expr / norm_factor
        normalized_vort_basis.append(vort_expr)
        normalized_basis.append(basis[i] * (1 / norm_factor) if norm_factor != 1 else basis[i])

    vort_basis = normalized_vort_basis
    basis = normalized_basis

    rows = []
    rhs = []
    for point, omega in Obs.items():
        if len(point) != A.n - 1:
            raise ValueError('each observation key must match the spatial dimension of the arrangement')
        try:
            subs_q = {v1[i]: QQ(point[i]) for i in range(A.n - 1)}
        except Exception:
            subs_q = {v1[i]: RR(point[i]) for i in range(A.n - 1)}
        subs_q.setdefault(v1[A.n - 1], 1)

        row_vals = []
        finite_row = True
        for vort_expr in vort_basis:
            val = vort_expr.subs(subs_q)
            try:
                num = float(val)
            except Exception:
                try:
                    num = float(RR(val))
                except Exception:
                    finite_row = False
                    break
            if not np.isfinite(num):
                finite_row = False
                break
            row_vals.append(num)

        if not finite_row:
            continue

        rows.append(np.array(row_vals, dtype=np.float64))
        rhs.append(float(omega))

    if not rows:
        raise ValueError('no valid vorticity observations for fitting')

    X = np.vstack(rows)
    y = np.array(rhs, dtype=np.float64)

    coeffs, _, _, _ = lstsq(X, y)
    residual = float(np.sum((X.dot(coeffs) - y) ** 2))

    derivation = (matrix([g.v for g in basis]).transpose()) * vector(coeffs)
    return VectorField(derivation), residual


def given_min_error(A, P, e0, verbose=True, max_degree=20):
    r"""
    Return the lowest-degree fit whose residual meets the threshold ``e0``.

    Walks up the graded components of ``D_0(A)`` (the minimal generators with
    the Euler field removed) and returns the first ``(field, residual, degree)``
    with ``residual <= e0``.  ``max_degree`` bounds the search so that an
    unreachable threshold raises instead of looping forever.
    """
    G = VectorFieldModule(A.minimal_generators().gens[1:])  # exclude Euler
    k = min(g.degree() for g in G.gens)
    if verbose:
        print(f'Starting with degree {k}')

    while k <= max_degree:
        mod_gens = G.graded_component(k).gens
        u, err = fit_vf(A, P, mod_gens, verbose=verbose)
        if err <= e0:
            return u, err, k
        k += 1
        if verbose:
            print(f'Trying degree {k}')

    raise ValueError(
        f'no fit with residual <= {e0} was found up to degree {max_degree}; '
        'raise max_degree or relax the threshold'
    )
