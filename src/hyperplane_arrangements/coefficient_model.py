"""Floating-point models of exactly computed spaces of polynomial vector fields.

An exact basis from the syzygy or the restriction route has rational
coefficients that can differ by many orders of magnitude.  For repeated
least-squares fits the space is therefore stored as a coefficient tensor in
monomials and, when requested, replaced by an orthonormal basis of the same
coefficient space.  This changes the basis, not the space, so a fit with full
column rank does not depend on it.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lstsq

__all__ = ['PolynomialModel', 'least_squares', 'orthonormal_rowspace']


def orthonormal_rowspace(M, prec=256):
    r"""
    Orthonormal float basis (columns) of the row space of an exact matrix.

    ``M`` must have full row rank.  The orthogonal projector
    ``M^T (M M^T)^{-1} M`` has entries of modulus at most one, so rounding it
    is accurate even when the rows of ``M`` are far from orthogonal.  It is
    formed in ball arithmetic with ``prec`` bits and diagonalized in double
    precision.  Raises ``numpy.linalg.LinAlgError`` if the eigenvalues do
    not separate into ``M.nrows()`` ones and zeros.

    INPUT:

    - ``M`` -- exact matrix over the rationals with full row rank

    - ``prec`` -- ball precision in bits (default: 256)

    EXAMPLES::

        sage: from hyperplane_arrangements.coefficient_model import orthonormal_rowspace
        sage: V = orthonormal_rowspace(matrix(QQ, [[3,4,0]]))
        sage: V.shape
        (3, 1)
    """
    from sage.rings.complex_arb import ComplexBallField

    if M.nrows() == 0:
        return np.zeros((M.ncols(), 0))
    CB = ComplexBallField(prec)
    Mb = M.change_ring(CB)
    X = (Mb * Mb.transpose()).solve_right(Mb)
    P = Mb.transpose() * X
    Pf = np.array([[float(z.real().mid()) for z in row] for row in P.rows()])
    w, V = np.linalg.eigh((Pf + Pf.T) / 2)
    keep = w > 0.5
    if (int(keep.sum()) != M.nrows() or np.any(np.abs(w[keep] - 1) >= 1e-10)
            or np.any(np.abs(w[~keep]) >= 1e-10)):
        raise np.linalg.LinAlgError(
            f'projector of rank {int(keep.sum())} for {M.nrows()} rows; increase prec')
    return V[:, keep]


def least_squares(design, targets):
    r"""
    Least squares for every column of ``targets``, with unit-norm design columns.

    Scaling the columns first keeps the singular value cutoff of the solver
    independent of the normalization of the basis.  A rank-deficient system
    gets the solution of minimum norm in the scaled coordinates.

    INPUT:

    - ``design`` -- two-dimensional array of observations of basis fields

    - ``targets`` -- one vector or a matrix of right-hand sides

    OUTPUT: An array with one row per coefficient.

    EXAMPLES::

        sage: from hyperplane_arrangements.coefficient_model import least_squares
        sage: least_squares([[1],[1]], [1,3]).round(8).tolist()
        [2.0]
    """
    A = np.asarray(design, dtype=float)
    B = np.asarray(targets, dtype=float)
    scales = np.linalg.norm(A, axis=0)
    scales[scales == 0] = 1.0
    X, *_ = lstsq(A / scales, B)
    return X / (scales[:, None] if X.ndim == 2 else scales)


class PolynomialModel:
    r"""
    Polynomial vector fields on `R^d` as a monomial coefficient tensor.

    INPUT:

    - ``fields`` -- exact fields with at least ``dimension`` components, for
      instance a basis from
      :meth:`~hyperplane_arrangements.polyhedral_domain.ConvexPolyhedralDomain.basis`.
      The first
      ``dimension`` variables of their ring are the coordinates.  A further
      homogenizing variable is set to one.

    - ``dimension`` -- the number `d` of coordinates and of components.

    - ``orthonormal`` -- boolean (default: ``False``), replace the fields by an orthonormal basis of their
      span in coefficient space (:func:`orthonormal_rowspace`).  The fields
      must then be linearly independent with rational coefficients.

    - ``prec`` -- working precision in bits for the projector (default: 256)

    The tensor ``M`` has shape ``(monomials, d, dim)``.  Rows of the matrices
    below are ordered by point, then component, which is the order expected by
    :func:`~hyperplane_arrangements.degree_selection.block_loo_scores`.

    EXAMPLES::

        sage: from hyperplane_arrangements import PolynomialModel
        sage: R.<x,y> = PolynomialRing(QQ)
        sage: M = PolynomialModel([(-y,x), (x,y)], 2)
        sage: M.values([(1,2)]).tolist()
        [[[-2.0, 1.0], [1.0, 2.0]]]
    """

    def __init__(self, fields, dimension, *, orthonormal=False, prec=256):
        d = int(dimension)
        self.d = d
        self.fields = list(fields)
        tables = []
        for field in self.fields:
            components = list(field)[:d]
            if len(components) != d:
                raise ValueError(f'expected {d} field components')
            table = []
            for component in components:
                terms = {}
                for exps, coeff in component.dict().items():
                    # Sage's univariate rings use a degree as the monomial key.
                    powers = exps[:d] if hasattr(exps, '__iter__') else (exps,)
                    key = tuple(int(e) for e in powers)
                    terms[key] = terms.get(key, 0) + coeff
                table.append(terms)
            tables.append(table)
        keys = sorted({key for table in tables for terms in table for key in terms})
        index = {key: i for i, key in enumerate(keys)}
        self.exps = np.asarray(keys, dtype=float).reshape(len(keys), d)
        if not tables:
            self.M = np.zeros((0, d, 0))
        elif orthonormal:
            from sage.matrix.constructor import matrix
            from sage.rings.rational_field import QQ

            exact = matrix(QQ, len(tables), len(keys) * d)
            for j, table in enumerate(tables):
                for q, terms in enumerate(table):
                    for key, coeff in terms.items():
                        exact[j, index[key] * d + q] = coeff
            self.M = orthonormal_rowspace(exact, prec).reshape(len(keys), d, -1)
        else:
            self.M = np.zeros((len(keys), d, len(tables)))
            for j, table in enumerate(tables):
                for q, terms in enumerate(table):
                    for key, coeff in terms.items():
                        self.M[index[key], q, j] = float(coeff)

    @property
    def dim(self):
        r"""
        Number of basis fields.

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.dim
            2
        """
        return self.M.shape[2]

    def _monomials(self, points, derivative=None):
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if derivative is None:
            return np.prod(pts[:, None, :] ** self.exps[None, :, :], axis=2)
        power = self.exps[:, derivative]
        lowered = self.exps.copy()
        lowered[:, derivative] = np.maximum(power - 1, 0)
        return power[None, :] * np.prod(pts[:, None, :] ** lowered[None, :, :], axis=2)

    def values(self, points):
        r"""
        Basis values, shape ``(len(points), d, dim)``.

        INPUT:

        - ``points`` -- array of evaluation points, one point per row

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.values([(1,2)]).shape
            (1, 2, 2)
        """
        V = self._monomials(points)
        m, d, dim = self.M.shape
        return (V @ self.M.reshape(m, d * dim)).reshape(len(V), d, dim)

    def velocity_matrix(self, points):
        r"""
        Velocity design matrix with rows (point, component).

        INPUT:

        - ``points`` -- array of evaluation points, one point per row

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.velocity_matrix([(1,2)]).tolist()
            [[-2.0, 1.0], [1.0, 2.0]]
        """
        values = self.values(points)
        return values.reshape(len(values) * self.d, self.dim)

    def normal_matrix(self, points, normals):
        r"""
        Normal components of the basis fields at points with unit normals.

        INPUT:

        - ``points`` -- array of evaluation points, one point per row

        - ``normals`` -- one unit normal per point

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.normal_matrix([(1,2)], [(1,0)]).tolist()
            [[-2.0, 1.0]]
        """
        return np.einsum('nqj,nq->nj', self.values(points), np.asarray(normals, dtype=float))

    def divergence_matrix(self, points):
        r"""
        Divergence of every basis field at the points.

        INPUT:

        - ``points`` -- array of evaluation points, one point per row

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.divergence_matrix([(1,2)]).tolist()
            [[0.0, 2.0]]
        """
        return sum(self._monomials(points, q) @ self.M[:, q, :] for q in range(self.d))

    def curl_matrix(self, points):
        r"""
        Planar curl ``d u_2/dx - d u_1/dy`` of every basis field at the points.

        INPUT:

        - ``points`` -- array of evaluation points, one point per row

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.curl_matrix([(1,2)]).tolist()
            [[2.0, 0.0]]
        """
        if self.d != 2:
            raise NotImplementedError('the scalar curl is planar')
        return (self._monomials(points, 0) @ self.M[:, 1, :]
                - self._monomials(points, 1) @ self.M[:, 0, :])

    def velocity(self, coefficients):
        r"""
        The field with the given coefficients, as a function of an ``(N, d)`` array.

        INPUT:

        - ``coefficients`` -- one scalar per basis field

        EXAMPLES::

            sage: from hyperplane_arrangements import PolynomialModel
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: M = PolynomialModel([(-y,x), (x,y)], 2)
            sage: M.velocity([1,1])([(1,2)]).tolist()
            [[-1.0, 3.0]]
        """
        Mc = np.tensordot(self.M, np.asarray(coefficients, dtype=float), axes=([2], [0]))
        return lambda points: self._monomials(points) @ Mc
