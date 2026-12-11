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
    """Orthonormal float basis (columns) of the row space of an exact matrix.

    ``M`` must have full row rank.  The orthogonal projector
    ``M^T (M M^T)^{-1} M`` has entries of modulus at most one, so rounding it
    is accurate even when the rows of ``M`` are far from orthogonal.  It is
    formed in ball arithmetic with ``prec`` bits and diagonalized in double
    precision.  Raises :exc:`numpy.linalg.LinAlgError` if the eigenvalues do
    not separate into ``M.nrows()`` ones and zeros.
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
    """Least squares for every column of ``targets``, with unit-norm design columns.

    Scaling the columns first keeps the singular value cutoff of the solver
    independent of the normalization of the basis.  A rank-deficient system
    gets the solution of minimum norm in the scaled coordinates.
    """
    A = np.asarray(design, dtype=float)
    B = np.asarray(targets, dtype=float)
    scales = np.linalg.norm(A, axis=0)
    scales[scales == 0] = 1.0
    X, *_ = lstsq(A / scales, B)
    return X / (scales[:, None] if X.ndim == 2 else scales)


class PolynomialModel:
    """Polynomial vector fields on `R^d` as a monomial coefficient tensor.

    INPUT:

    - ``fields`` -- exact fields with at least ``dimension`` components, for
      instance a basis from :meth:`ConvexPolyhedralDomain.basis`.  The first
      ``dimension`` variables of their ring are the coordinates.  A further
      homogenizing variable is set to one.
    - ``dimension`` -- the number `d` of coordinates and of components.
    - ``orthonormal`` -- replace the fields by an orthonormal basis of their
      span in coefficient space (:func:`orthonormal_rowspace`).  The fields
      must then be linearly independent with rational coefficients.

    The tensor ``M`` has shape ``(monomials, d, dim)``.  Rows of the matrices
    below are ordered by point, then component, which is the order expected by
    :func:`~hyperplane_arrangements.degree_selection.block_loo_scores`.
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
                    key = tuple(int(e) for e in exps)[:d]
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
        """Number of basis fields."""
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
        """Basis values, shape ``(len(points), d, dim)``."""
        V = self._monomials(points)
        m, d, dim = self.M.shape
        return (V @ self.M.reshape(m, d * dim)).reshape(len(V), d, dim)

    def velocity_matrix(self, points):
        """Velocity design matrix with rows (point, component)."""
        values = self.values(points)
        return values.reshape(len(values) * self.d, self.dim)

    def normal_matrix(self, points, normals):
        """Normal components of the basis fields at points with unit normals."""
        return np.einsum('nqj,nq->nj', self.values(points), np.asarray(normals, dtype=float))

    def divergence_matrix(self, points):
        """Divergence of every basis field at the points."""
        return sum(self._monomials(points, q) @ self.M[:, q, :] for q in range(self.d))

    def curl_matrix(self, points):
        """Planar curl ``d u_2/dx - d u_1/dy`` of every basis field at the points."""
        if self.d != 2:
            raise NotImplementedError('the scalar curl is planar')
        return (self._monomials(points, 0) @ self.M[:, 1, :]
                - self._monomials(points, 1) @ self.M[:, 0, :])

    def velocity(self, coefficients):
        """The field with the given coefficients, as a function of an ``(N, d)`` array."""
        Mc = np.tensordot(self.M, np.asarray(coefficients, dtype=float), axes=([2], [0]))
        return lambda points: self._monomials(points) @ Mc
