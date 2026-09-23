"""Sage utilities for logarithmic vector fields on hyperplane arrangements."""
# ruff: noqa
# pylint: skip-file
import itertools
import warnings
from copy import copy
from fractions import Fraction
from typing import List, Tuple, Union, Optional, Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, QhullError

# Sage imports
from sage.all import Rational, factor
from sage.structure.sage_object import SageObject
from sage.misc.cachefunc import cached_method
from sage.rings.integer_ring import ZZ
from sage.rings.integer import Integer
from sage.rings.rational_field import QQ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.ideal import Ideal
from sage.matrix.constructor import matrix, zero_matrix
from sage.modules.free_module_element import vector
from sage.arith.functions import lcm
from sage.arith.misc import gcd
from sage.functions.other import binomial
from sage.functions.generalized import sgn
from sage.misc.latex import latex
from sage.libs.singular.function_factory import singular_function, lib as singular_lib
from sage.modules.free_module_element import FreeModuleElement_generic_dense as module_elem
from sage.structure.element import Vector
from sage.structure.sequence import Sequence

from sage.misc.misc_c import prod

from .utils import (
    minbase,
    is_distinct_planes,
    remove_duplicate_planes,
    sk_expo,
    exponent_to_polynomial,
    coef_map,
    module_intersection,
)
from .vector_field import VectorField, VectorFieldModule
from .minimal_region_nd import _to_fraction as _mr_to_fraction

singular_lib('presolve.lib')
syz = singular_function("syz")
ideal = Ideal

from collections import namedtuple

MinimalArrangementResult = namedtuple(
    'MinimalArrangementResult',
    ['normals', 'offsets_by_dir', 'A_min', 'regions', 'chamber', 'is_A_minimal', 'solution'],
)

class HyperplaneArrangement(SageObject):
    r"""
    The main class for the logarithmic derivation module of a central arrangement.
    ...
    """

    def __init__(self, mat=None, *, vertices=None, multiplicity=None, Q=None,
                 base_field=QQ, vertex_max_denominator=10**6):
        r"""
        Initialize the object.
        """
        provided = sum(x is not None for x in (mat, Q, vertices))
        if provided != 1:
            raise ValueError('provide exactly one of ``mat``, ``vertices``, or defining polynomial ``Q``.')

        if vertices is not None:
            mat = self._matrix_from_vertices(vertices, base_field=base_field,
                                             max_denominator=vertex_max_denominator)

        if mat is not None and Q is None:
            # arrangement from matrix
            if hasattr(mat, 'nrows') and hasattr(mat, 'base_ring'):
                self.mat = mat
            else:
                self.mat = matrix(base_field, mat)
            if not is_distinct_planes(self.mat):
                raise ValueError('the given arrangement contains duplicated planes!')
            self.K = self.mat.base_ring()
            self.n = self.mat.ncols()
            self.S = PolynomialRing(self.K, 'x', self.n)
            self.v = self.S.gens()
            self.Q = prod([sum(u[j]*self.v[j] for j in range(self.n)) for u in self.mat.rows()]) # defining polynomial
        elif mat is None and Q is not None:
            # arrangement from the defining polynomial
            self.Q = Q
            self.S = Q.parent()
            self.v = self.S.gens()
            self.K = self.S.base_ring()
            self.n = len(self.v)
            try:
                QF = Q.factor()
            except Exception:
                # If factorization fails, treat Q as a single factor
                QF = [(Q, 1)]
            B = []
            for linear_factor, exponent in QF:
                if linear_factor.parent() != self.S:
                    continue
                # Skip constant factors
                if not hasattr(linear_factor, 'degree'):
                    continue
                if linear_factor.degree() == 0:
                    continue
                # Extract coefficients for linear factors
                B.append([linear_factor.coefficient(self.v[i]) for i in range(self.n)])
            self.mat = matrix(self.K, B)
        else:
            raise ValueError('provide either matrix ``mat`` or defining polynomial ``Q``.')

        if not self.K.is_field():
            raise ValueError("The base ring must be a field.")

        ## parameters
        self.multiplicity = multiplicity
        self.num_planes = self.mat.nrows() # number of hyperplanes in the arrangement

    @classmethod
    def cone_of_lines(cls, normals, lines_by_dir, base_field=QQ):
        r"""Construct the central cone ``coning(A)`` of a 2D affine line
        arrangement as a rank-3 :class:`HyperplaneArrangement`.

        The affine arrangement is given in the pure-Python representation used
        by :mod:`hyperplane_arrangements.minimal_region`: ``normals`` is a list
        of integer direction vectors ``(a, b)`` and ``lines_by_dir[i]`` lists
        the offsets ``c`` of the lines ``a*x + b*y = c`` of direction
        ``normals[i]``.  Each such line cones to the plane ``a*x + b*y - c*z = 0``
        (note the sign: the offset sits on the right-hand side), and the line at
        infinity ``z = 0`` is appended.

        For a free affine arrangement the cone is free with exponents
        ``(1, d_1, d_2)`` -- recoverable via :meth:`degrees` -- which is the
        Yoshinaga setting ``chamber(A) = (1 + d_1)(1 + d_2)``.
        """
        normals = list(normals)
        lines_by_dir = list(lines_by_dir)
        if len(normals) != len(lines_by_dir):
            raise ValueError('normals and lines_by_dir must have the same length')
        rows = []
        for (a, b), offsets in zip(normals, lines_by_dir):
            for c in offsets:
                cc = Fraction(c)
                rows.append([
                    base_field(int(a)),
                    base_field(int(b)),
                    base_field(-cc.numerator) / base_field(cc.denominator),
                ])
        rows.append([base_field(0), base_field(0), base_field(1)])  # H_infty: z = 0
        return cls(matrix(base_field, rows))

    @classmethod
    def cone_of_arrangement(cls, normals, offsets_by_dir, base_field=QQ):
        r"""Central cone ``c(B)`` in ``R^{ell+1}`` of an affine arrangement ``B`` in ``R^ell``.

        General-dimension analogue of :meth:`cone_of_lines`.  ``B`` is given in the
        pure-Python representation of :mod:`minimal_region_nd`: ``normals[i]`` is an
        integer ``ell``-vector ``alpha`` and ``offsets_by_dir[i]`` lists the offsets
        ``c`` of the hyperplanes ``{alpha . x = c}``.

        Each such hyperplane cones to the central hyperplane in ``R^{ell+1}``

        .. math:: -c\,x_0 + \alpha_1 x_1 + \dots + \alpha_\ell x_\ell = 0,

        with the cone coordinate ``x_0`` **prepended**, and the infinity hyperplane
        ``H_0 = \{x_0 = 0\}`` is appended.  With this convention ``x_0`` is exactly
        the restriction coordinate, so

            ``cone_of_arrangement(P, B).restriction(0)``  recovers  ``(P, m)``,

        matching the setup of ``doc/minimumregion_conjecture.tex``.  Consequently
        ``chamber(c(B)) = 2 * r(B)`` where ``r(B)`` is the number of regions of ``B``.
        """
        normals = list(normals)
        offsets_by_dir = list(offsets_by_dir)
        if len(normals) != len(offsets_by_dir):
            raise ValueError('normals and offsets_by_dir must have the same length')
        if not normals:
            raise ValueError('at least one direction is required')
        ell = len(tuple(normals[0]))
        rows = []
        for alpha, offsets in zip(normals, offsets_by_dir):
            for c in offsets:
                cc = _mr_to_fraction(c)
                x0_coeff = base_field(-cc.numerator) / base_field(cc.denominator)
                rows.append([x0_coeff] + [base_field(int(a)) for a in alpha])
        rows.append([base_field(1)] + [base_field(0)] * ell)  # H_0 = {x_0 = 0}
        return cls(matrix(base_field, rows))

    @classmethod
    def n_regions_of_arrangement(cls, normals, offsets_by_dir, base_field=QQ):
        r"""Number of regions ``r(B)`` of the affine arrangement ``B`` in ``R^ell``
        via Sage's built-in ``HyperplaneArrangements.n_regions()``.

        Independent cross-check for :func:`minimal_region_nd.region_count_nd`.
        Note ``chamber(c(B)) = 2 * r(B)`` (cf. :meth:`cone_of_arrangement`).
        """
        from sage.geometry.hyperplane_arrangement.arrangement import HyperplaneArrangements
        normals = list(normals)
        offsets_by_dir = list(offsets_by_dir)
        ell = len(tuple(normals[0]))
        Hs = HyperplaneArrangements(base_field, tuple('x%d' % i for i in range(ell)))
        gens = Hs.gens()
        planes = []
        for alpha, offsets in zip(normals, offsets_by_dir):
            lin = sum(base_field(int(a)) * g for a, g in zip(alpha, gens))
            for c in offsets:
                cc = _mr_to_fraction(c)
                const = base_field(cc.numerator) / base_field(cc.denominator)
                planes.append(lin - const)
        if not planes:
            return 1
        return int(Hs(planes).n_regions())

    def n_regions(self, base_field=None):
        r"""Number of chambers of this (central) arrangement via Sage's
        ``HyperplaneArrangements.n_regions()``.

        For a central arrangement ``A = c(B)`` this equals ``chamber(A) = 2 r(B)``;
        used by :meth:`minimal_arrangement` to test whether ``A`` is minimal.
        """
        return int(self._sage_arrangement(base_field=base_field).n_regions())

    @cached_method
    def _sage_arrangement(self, base_field=None):
        r"""Convert this arrangement to a native Sage HyperplaneArrangements object.
        
        Issues a warning if the arrangement has multiplicities, because native
        Sage HyperplaneArrangements generally do not support multi-arrangements
        in most combinatorial operations.
        """
        if self.multiplicity is not None and any(m > 1 for m in self.multiplicity):
            warnings.warn(
                "This arrangement has multiplicities > 1. "
                "Native Sage HyperplaneArrangements combinatorial methods "
                "may ignore these multiplicities.",
                UserWarning
            )

        from sage.geometry.hyperplane_arrangement.arrangement import HyperplaneArrangements
        K = base_field if base_field is not None else self.K
        Hs = HyperplaneArrangements(K, tuple(str(v) for v in self.v))
        gens = Hs.gens()
        planes = [sum(self.mat[i, j] * gens[j] for j in range(self.n))
                  for i in range(self.num_planes)]
        if not planes:
            return Hs([])
        return Hs(planes)

    # --- Wrapper methods for native Sage functionality ---
    
    def matroid(self):
        r"""
        Return the matroid by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().matroid()
        
    def orlik_solomon_algebra(self, *args, **kwargs):
        r"""
        Return the orlik_solomon_algebra by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().orlik_solomon_algebra(*args, **kwargs)
        
    def orlik_terao_algebra(self, *args, **kwargs):
        r"""
        Return the orlik_terao_algebra by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().orlik_terao_algebra(*args, **kwargs)
        
    def poincare_polynomial(self):
        r"""
        Return the poincare_polynomial by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().poincare_polynomial()
        
    def primitive_eulerian_polynomial(self, *args, **kwargs):
        r"""
        Return the primitive_eulerian_polynomial by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().primitive_eulerian_polynomial(*args, **kwargs)
        
    def whitney_number(self, *args, **kwargs):
        r"""
        Return the whitney_number by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().whitney_number(*args, **kwargs)
        
    def doubly_indexed_whitney_number(self, *args, **kwargs):
        r"""
        Return the doubly_indexed_whitney_number by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().doubly_indexed_whitney_number(*args, **kwargs)
        
    def varchenko_matrix(self, *args, **kwargs):
        r"""
        Return the varchenko_matrix by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().varchenko_matrix(*args, **kwargs)
        
    def is_essential(self):
        r"""
        Return the is_essential by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().is_essential()
        
    def essentialization(self):
        r"""
        Return the essentialization by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().essentialization()
        
    def is_simplicial(self):
        r"""
        Return the is_simplicial by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().is_simplicial()
        
    def is_formal(self):
        r"""
        Return the is_formal by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().is_formal()
        
    def center(self):
        r"""
        Return the center by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().center()
        
    def has_good_reduction(self):
        r"""
        Return the has_good_reduction by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().has_good_reduction()
        
    def regions(self):
        r"""
        Return the regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().regions()
        
    def bounded_regions(self):
        r"""
        Return the bounded_regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().bounded_regions()
        
    def unbounded_regions(self):
        r"""
        Return the unbounded_regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().unbounded_regions()
        
    def n_bounded_regions(self):
        r"""
        Return the n_bounded_regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().n_bounded_regions()
        
    def poset_of_regions(self):
        r"""
        Return the poset_of_regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().poset_of_regions()
        
    def closed_faces(self):
        r"""
        Return the closed_faces by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().closed_faces()
        
    def face_vector(self):
        r"""
        Return the face_vector by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().face_vector()
        
    def distance_between_regions(self, u, v):
        r"""
        Return the distance_between_regions by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().distance_between_regions(u, v)
        
    def sign_vector(self, p):
        r"""
        Return the sign_vector by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().sign_vector(p)
        
    def is_separating_hyperplane(self, H, u, v):
        r"""
        Return the is_separating_hyperplane by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._sage_arrangement().is_separating_hyperplane(H, u, v)

    @classmethod
    def yoshinaga_multi_bound(cls, normals, lines_by_dir, base_field=QQ):
        r"""Compute the Yoshinaga multi-arrangement bound ``(1 + d_1)(1 + d_2)``.

        Builds the 2D central multi-arrangement from ``normals`` with multiplicities
        given by the lengths of offsets in ``lines_by_dir``, computes its multi-minimal
        generators, and returns the bound from their degrees ``d_1, d_2``.
        """
        normals = list(normals)
        lines_by_dir = list(lines_by_dir)
        if len(normals) != len(lines_by_dir):
            raise ValueError('normals and lines_by_dir must have the same length')
        rows = [[base_field(int(a)), base_field(int(b))] for a, b in normals]
        counts = [len(offsets) for offsets in lines_by_dir]
        arr = cls(matrix(base_field, rows), multiplicity=counts)
        d1, d2 = arr.compute_multi_minimal_generators().degrees()
        return (1 + int(d1)) * (1 + int(d2))

    @cached_method
    def euler(self):
        r"""
        Return the Euler vector field.

        OUTPUT:

        - A :class:`VectorField` representing the Euler vector field.
        """
        return VectorField(vector(self.v), self.S)

    @cached_method
    def jacob_I(self):
        r"""
        Return the Jacobian ideal of the defining polynomial.

        OUTPUT:

        - An ideal generated by the partial derivatives of the defining polynomial.
        """
        return ideal(*[self.Q.derivative(self.v[j]) for j in range(self.n)])

    @cached_method
    def syz(self):
        r"""
        Return the syzygy module of the Jacobian ideal.
        """
        M = self.minimal_generators()[0].v.parent()
        return M.submodule(self.jacob_I().syzygy_module())

    @cached_method
    def minimal_generators(self):
        # compute minimal generators of D(A) by D(A) \cong <Euler> \oplus Syz(J_Q)
        r"""
        Return the minimal generators of the logarithmic derivation module D(A).

        OUTPUT:

        - A :class:`VectorFieldModule` containing the minimal generators.

        EXAMPLES::

        sage: from hyperplane_arrangements.arrangement import HyperplaneArrangement
        sage: A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        sage: len(A.minimal_generators())
        3
        """
        gens = [self.euler()] + [self.euler_complement(u) for u in minbase(self.jacob_I().syzygy_module())]
        return VectorFieldModule(gens)

    @cached_method
    def tangential_generators(self):
        r"""
        Return the minimal generators of ``D(A)`` with the Euler field removed.

        This is the module ``M(Q) = {theta in D(A) : theta_0 = 0}`` of the Euler
        splitting ``D(Q) = S*E + M(Q)``: dehomogenising its degree-``k`` part
        gives exactly the affine vector fields of degree at most ``k`` that are
        tangent to every hyperplane.  ``minimal_generators()`` always puts the
        Euler field first, so this is ``minimal_generators()[1:]``; the named
        accessor keeps that ordering assumption in one place instead of spread
        across the notebooks.

        OUTPUT:

        - A :class:`VectorFieldModule`.

        EXAMPLES::

        sage: from hyperplane_arrangements.arrangement import HyperplaneArrangement
        sage: A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        sage: len(A.tangential_generators())
        2
        """
        return self.minimal_generators()[1:]

    @cached_method
    def vf_dimension(self, k):
        r"""
        Compute the vector field dimension at a given degree.

        INPUT:

        - ``k`` -- Integer degree.

        OUTPUT:

        - The dimension of the vector field module at degree ``k``.
        """
        fr = self.syz().graded_free_resolution()
        d = self.n - 1
        dim = 0
        for i in range(1, fr._length + 1):
            term_sum = 0
            for deg, mult in fr.betti(i).items():
                if k - deg >= 0:
                    term_sum += mult * binomial(k - deg + d, d)
            dim -= ((-1)**i) * term_sum
        return ZZ(dim)

    @cached_method
    def degrees(self):
        r"""
        Return the degrees (exponents) of the minimal generators.

        OUTPUT:

        - A tuple of integers representing the degrees.

        EXAMPLES::

        sage: from hyperplane_arrangements.arrangement import HyperplaneArrangement
        sage: A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        sage: A.degrees()
        (1, 1, 1)
        """
        return self.minimal_generators().degrees()

    @property
    def is_free(self):
        r"""
        Return whether the arrangement is free.

        An arrangement is free if its logarithmic derivation module D(A) is a free module.

        OUTPUT:

        - ``True`` if free, ``False`` otherwise.
        """
        return len(self.degrees()) == self.n

    @cached_method
    def linear_forms(self):
        r"""
        Return the linear forms defining the hyperplanes.

        OUTPUT:

        - A list of linear forms.
        """
        return [sum(self.mat[i, j]*self.v[j] for j in range(self.n)) for i in range(self.num_planes)]

    @staticmethod
    def _matrix_from_vertices(vertices, *, base_field=QQ, max_denominator=10**6):
        r"""
        Internal helper method `_matrix_from_vertices`.
        """
        if ConvexHull is None:
            raise ImportError('scipy.spatial.ConvexHull is required for vertex initialisation')
        try:
            vertex_list = [list(v) for v in vertices]
        except TypeError as exc:
            raise ValueError('``vertices`` must be an iterable of coordinate iterables') from exc
        if not vertex_list:
            raise ValueError('``vertices`` cannot be empty')
        dim = len(vertex_list[0])
        if dim < 1:
            raise ValueError('vertices must have at least one coordinate')
        for idx, vertex in enumerate(vertex_list):
            if len(vertex) != dim:
                raise ValueError(f'vertex {idx} has dimension {len(vertex)}, expected {dim}')

        try:
            points = np.array([[float(coord) for coord in vertex]
                               for vertex in vertex_list], dtype=float)
        except Exception as exc:
            raise ValueError('vertices must contain numeric entries') from exc

        if points.shape[0] <= dim:
            raise ValueError('need at least dim+1 vertices to determine a convex hull')

        try:
            hull = ConvexHull(points)
        except QhullError as exc:
            raise ValueError('convex hull construction failed; check for degeneracy or repeated points') from exc

        if hull.equations.size == 0:
            raise ValueError('convex hull has no supporting planes')

        rows = []
        seen = set()
        for eq in hull.equations:
            coeffs = [HyperplaneArrangement._coerce_vertex_scalar(val, base_field, max_denominator)
                      for val in eq[:-1]]
            coeffs.append(HyperplaneArrangement._coerce_vertex_scalar(eq[-1], base_field, max_denominator))
            coeffs = HyperplaneArrangement._normalise_plane_row(coeffs, base_field)
            key = tuple(coeffs)
            if key not in seen:
                seen.add(key)
                rows.append(coeffs)

        if not rows:
            raise ValueError('no hyperplanes constructed from vertices')

        n_homog = len(rows[0])
        h_inf = [base_field(0)] * (n_homog - 1) + [base_field(1)]
        rows.insert(0, h_inf)

        return matrix(base_field, rows)

    @staticmethod
    def _coerce_vertex_scalar(value, base_field, max_denominator):
        r"""
        Internal helper method `_coerce_vertex_scalar`.
        """
        if hasattr(value, 'parent'):
            try:
                return base_field(value)
            except (TypeError, ValueError):
                pass
        if base_field == QQ and isinstance(value, (float, np.floating)):
            frac = Fraction(float(value)).limit_denominator(max_denominator)
            return QQ(frac.numerator) / QQ(frac.denominator)
        return base_field(value)

    @staticmethod
    def _normalise_plane_row(coeffs, base_field):
        r"""
        Internal helper method `_normalise_plane_row`.
        """
        if base_field != QQ:
            return coeffs

        denominators = [c.denominator() for c in coeffs if c]
        scale = 1
        for d in denominators:
            scale = lcm(scale, d)
        scaled = [c * scale for c in coeffs]
        numerators = [c.numerator() for c in scaled]

        gcd_val = 0
        for num in numerators:
            if num != 0:
                gcd_val = num if gcd_val == 0 else gcd(gcd_val, num)
        if gcd_val == 0:
            gcd_val = 1

        numerators = [num // gcd_val for num in numerators]

        sign = 1
        for num in numerators:
            if num != 0:
                sign = 1 if num > 0 else -1
                break

        return [base_field(sign * num) for num in numerators]

    def is_in_DA(self, gv):
        r"""
        Check if a given vector field is in D(A).

        INPUT:

        - ``gv`` -- The vector field to check.

        OUTPUT:

        - ``True`` if it belongs to D(A), ``False`` otherwise.
        """
        for i in range(self.num_planes):
            gva = sum([self.mat[i, j]*gv[j] for j in range(len(gv))])
            if gva not in Ideal(self.linear_forms()[i]):
                return False
        return True

    def compute_multi_minimal_generators(self):
        r"""
        Compute minimal generators for a multi-arrangement.

        OUTPUT:

        - A :class:`VectorFieldModule` containing the minimal generators.
        """
        S1 = self.S**1
        M = []
        for alpha, m in zip(self.linear_forms(), self.multiplicity):
            if m == 0:
                continue
            RM = Sequence([module_elem(S1, (alpha.derivative(self.v[j]),))
                           for j in range(self.n)] + [module_elem(S1, (alpha**m,))])
            M.append(matrix([u[:-1] for u in syz(RM)]))
        return VectorFieldModule(list(module_intersection(M)))

    def free_resolution(self):
        r"""
        Compute the graded free resolution of D(A).
        """
        M = self.minimal_generators()[0].v.parent()
        return M.submodule([g.v for g in self.minimal_generators()]).graded_free_resolution()

    def relations(self):
        r"""
        Return the relations (syzygies) among the minimal generators of D(A).
        """
        mg = [g.v for g in self.minimal_generators()]
        return syz(Sequence([module_elem(self.S**self.n, tuple(mg[i]))
                             for i in range(len(mg))]))

    def euler_complement(self, g, alpha=None):
        r"""
        Return the complement of the Euler vector field.
        """
        if alpha is None:
            ag = self.v[-1]
        elif isinstance(alpha, Vector):  # alpha as a covector
            ag = self.euler().dot_product(alpha)
        elif isinstance(alpha, (int, Integer)):
            ag = self.v[int(alpha)]
        else:
            try:
                ag = self.v[int(alpha)]
            except Exception:
                ag = self.v[-1]
        return VectorField(g - ag(*tuple(g)) // ag * self.euler().v, self.S)

    def restriction(self, ind_or_H):
        r"""
        Return the restricted arrangement A^H.

        INPUT:

        - ``ind_or_H`` -- Index or normal vector of the hyperplane to restrict to.

        OUTPUT:

        - A :class:`HyperplaneArrangement` representing the restriction.
        """
        B = copy(self.mat)
        if isinstance(ind_or_H, (int, Integer)):
            H = B[ind_or_H]
        elif isinstance(ind_or_H, list):
            H = vector(ind_or_H)
        else:
            H = ind_or_H
        # we will restrict to H
        piv = np.where(np.array(H) != 0)[0][0] # first non-zero coord
        for t in range(B.nrows()):
            B[t] = H[piv]*B[t] - B[t, piv]*H
        B = B.delete_columns([piv])#.delete_rows([i])
        B, multiplicity = remove_duplicate_planes(B)
        for t in range(B.nrows()):
            B[t] /= gcd(B[t])
            c = np.where(np.array(B[t]) != 0)[0][0]
            B[t] *= sgn(B[t, c])
        return HyperplaneArrangement(B, multiplicity=multiplicity)

    def minimal_arrangement(self, H=0, *, max_seed_radius=6, base_field=None):
        r"""Find a minimal configuration for the restriction ``(P, m) = A^H``.

        Given this central arrangement ``A`` in ``R^{ell+1}`` and a restriction
        plane ``H`` (index or normal vector; default the first hyperplane,
        intended to be ``H_0 = \{x_0 = 0\}``), compute the restriction
        multi-arrangement ``(P, m) = A^H``, search ``Arr(P, m)`` for a
        minimal-chamber affine arrangement ``B_min`` in ``R^ell``, and return its
        cone ``A_min = c(B_min)`` together with whether the *given* ``A`` is
        itself minimal.

        Implements the setup of ``doc/minimumregion_conjecture.tex``.  The heavy
        combinatorics live in the pure-Python :mod:`minimal_region_nd`; this
        method only marshals the Sage data (restriction, cone, region count).

        Returns a :class:`MinimalArrangementResult` with fields ``normals``,
        ``offsets_by_dir`` (of ``B_min``), ``A_min`` (a
        :class:`HyperplaneArrangement`), ``regions`` ``= r(B_min)``, ``chamber``
        ``= 2 * regions = chamber(A_min)``, ``is_A_minimal``
        (``chamber(A) == chamber(A_min)``), and the underlying ``solution``.

        Note: for ``ell >= 3`` the search is a heuristic (see
        :class:`minimal_region_nd.GreedyCutAllSolverND`); the returned ``chamber``
        is an upper bound on ``minchamber(P, m)`` -- validate small instances with
        :func:`minimal_region_nd.assert_greedy_optimal`.
        """
        from . import minimal_region_nd as _mrnd

        P = self.restriction(H)
        normals = [tuple(int(x) for x in row) for row in P.mat.rows()]
        if P.multiplicity is not None:
            max_counts = [int(x) for x in P.multiplicity]
        else:
            max_counts = [1] * P.num_planes

        sol = _mrnd.solve_minimal_nd(normals, max_counts, max_seed_radius=max_seed_radius)

        bf = base_field if base_field is not None else self.K
        A_min = HyperplaneArrangement.cone_of_arrangement(
            sol.normals, sol.offsets_by_dir, base_field=bf
        )
        chamber = 2 * sol.regions
        is_A_minimal = (self.n_regions(base_field=bf) == chamber)
        return MinimalArrangementResult(
            normals=sol.normals,
            offsets_by_dir=sol.offsets_by_dir,
            A_min=A_min,
            regions=sol.regions,
            chamber=chamber,
            is_A_minimal=is_A_minimal,
            solution=sol,
        )

    def localisation(self, L):
        r"""
        Return the localization of the arrangement.
        """
        I = Ideal(*[a.dot_product(self.euler().v) for a in self.mat[L, :]])
        indices = []
        for i, a in enumerate(self.mat):
            if a.dot_product(self.euler().v) in I:
                indices.append(i)
        return HyperplaneArrangement(self.mat[indices, :])

    def deletion(self, L):
        r"""
        Return the deletion of the arrangement by the given rows.

        INPUT:

        - ``L`` -- Indices of the hyperplanes to delete.
        """
        return HyperplaneArrangement(self.mat.delete_rows(L))

    def _coerce_hyperplane_indices(self, subset) -> Tuple[int, ...]:
        r"""
        Internal helper method `_coerce_hyperplane_indices`.
        """
        if isinstance(subset, (int, Integer)):
            indices = [int(subset)]
        else:
            try:
                indices = [int(i) for i in subset]
            except TypeError as exc:
                raise TypeError('subset must be an int or an iterable of ints.') from exc

        normalised = []
        seen = set()
        for index in indices:
            if index < 0 or index >= self.num_planes:
                raise IndexError(f'hyperplane index {index} is out of range for {self.num_planes} planes.')
            if index not in seen:
                normalised.append(index)
                seen.add(index)
        return tuple(sorted(normalised))

    def _subarrangement_from_indices(self, indices: Iterable[int]):
        r"""
        Internal helper method `_subarrangement_from_indices`.
        """
        rows = list(indices)
        multiplicity = None if self.multiplicity is None else [self.multiplicity[i] for i in rows]
        if not rows:
            return HyperplaneArrangement(matrix(self.K, 0, self.n), multiplicity=multiplicity)
        return HyperplaneArrangement(self.mat[rows, :], multiplicity=multiplicity)

    def flat_closure(self, indices) -> Tuple[int, Tuple[int, ...]]:
        r"""Rank and carriers of the flat cut out by the hyperplanes ``indices``.

        Returns ``(r, J)``: ``r`` is the rank of the rows ``indices`` (the
        codimension of their intersection ``X``) and ``J`` lists, in order, every
        hyperplane of the arrangement containing ``X`` -- exactly those whose
        normal lies in the row space of ``indices``.  The empty set gives
        ``(0, ())``.
        """
        key = list(indices)
        if not key:
            return 0, tuple()
        submat = self.mat[key, :]
        rank = submat.rank()
        if rank == 0:
            return 0, tuple()
        row_space = submat.row_space()
        return rank, tuple(i for i, row in enumerate(self.mat.rows()) if row in row_space)

    @cached_method
    def _hyperplanes_containing_independent_flat(self, indices: Tuple[int, ...]) -> Tuple[int, ...]:
        r"""The carriers of :meth:`flat_closure`, provided ``indices`` are independent.

        Independent ``indices`` of length ``k`` span a rank-``k`` flat; ``()`` is
        returned when they are dependent (they then span a lower-rank flat, which
        is not the rank-``k`` flat being enumerated).
        """
        rank, carriers = self.flat_closure(indices)
        return carriers if rank == len(indices) else tuple()

    def _resolve_closure_rank(self, k: Optional[int]) -> int:
        r"""Default the closure rank ``k`` to ``n - 1`` and validate it."""
        if k is None:
            k = self.n - 1
        k = int(k)
        if k < 0:
            raise ValueError('k must be a non-negative integer')
        return k

    def constructive_closure_indices(self, subset, k: Optional[int] = None) -> Tuple[int, ...]:
        r"""Indices of the constructive closure ``\langle B \rangle_A`` using ``L_k``.

        ``\langle B \rangle_A`` is the smallest set with ``B \subseteq \langle B
        \rangle_A`` such that for every rank-``k`` flat ``X \in L_k(\langle B
        \rangle_A)`` and every ``H \in A`` with ``X \subset H`` one has ``H \in
        \langle B \rangle_A`` (the closure of ``doc/minimumregion_conjecture.tex``,
        which uses ``k = 2``).

        ``k`` defaults to ``n - 1`` (the historical behaviour, which coincides
        with the doc's ``L_2`` only when ``n = 3``).  **Pass ``k = 2`` for the
        minimal-region conjecture in any dimension.**
        """
        k = self._resolve_closure_rank(k)
        current = set(self._coerce_hyperplane_indices(subset))

        if k <= 0 or len(current) < k:
            return tuple(sorted(current))

        while True:
            snapshot = tuple(sorted(current))
            updated = set(current)
            for flat_indices in itertools.combinations(snapshot, k):
                updated.update(self._hyperplanes_containing_independent_flat(flat_indices))
                if len(updated) == self.num_planes:
                    return tuple(range(self.num_planes))
            if updated == current:
                return tuple(sorted(current))
            current = updated

    def constructive_closure(self, subset, return_indices: bool = False, k: Optional[int] = None):
        r"""Return the constructive closure ``\langle B \rangle_A`` (using ``L_k``)."""
        indices = self.constructive_closure_indices(subset, k=k)
        closure = self._subarrangement_from_indices(indices)
        if return_indices:
            return closure, indices
        return closure

    def constructively_generates(self, subset, k: Optional[int] = None) -> bool:
        r"""Whether ``subset`` constructively generates the full arrangement (``L_k``)."""
        return self.constructive_closure_indices(subset, k=k) == tuple(range(self.num_planes))

    def minimal_constructive_subset_indices(self, max_size: Optional[int] = None,
                                            k: Optional[int] = None) -> Tuple[int, ...]:
        r"""A minimum-cardinality subset ``B`` with ``A = \langle B \rangle_A`` (using ``L_k``)."""
        k = self._resolve_closure_rank(k)
        full_indices = tuple(range(self.num_planes))
        if self.num_planes == 0:
            return full_indices

        # A subset smaller than k carries no rank-k flat, so its closure is itself;
        # hence a generating set has size >= k (or is the whole arrangement).
        if k <= 1 or self.num_planes < k:
            min_size = self.num_planes
        else:
            min_size = k

        upper = self.num_planes if max_size is None else min(int(max_size), self.num_planes)
        if upper < min_size:
            raise ValueError(f'no constructively generating subset can have size <= {upper}.')

        for size in range(min_size, upper + 1):
            for subset in itertools.combinations(full_indices, size):
                if self.constructive_closure_indices(subset, k=k) == full_indices:
                    return subset

        raise ValueError(f'no constructively generating subset found up to size {upper}.')

    def minimal_constructive_subset(self, max_size: Optional[int] = None,
                                    return_indices: bool = False, k: Optional[int] = None):
        r"""A minimum-cardinality constructive generating subarrangement (using ``L_k``)."""
        indices = self.minimal_constructive_subset_indices(max_size=max_size, k=k)
        subset = self._subarrangement_from_indices(indices)
        if return_indices:
            return subset, indices
        return subset

    def s_invariant(self, k: Optional[int] = None, max_size: Optional[int] = None) -> int:
        r"""Return ``s_k(A)``: the minimum size of a subset generating ``A`` under the
        ``L_k`` constructive closure.

        ``s(A)`` of ``doc/minimumregion_conjecture.tex`` is ``s_2(A)`` -- call
        ``A.s_invariant(2)``.  ``k`` defaults to ``n - 1`` (historical behaviour,
        equal to ``L_2`` only when ``n = 3``), so existing no-argument calls are
        unchanged.
        """
        return len(self.minimal_constructive_subset_indices(max_size=max_size, k=k))

    def addition(self, mat):
        r"""
        Return the addition of a hyperplane to the arrangement.
        """
        if isinstance(mat, list):
            return HyperplaneArrangement(self.mat.stack(vector(mat)))
        else:
            return HyperplaneArrangement(self.mat.stack(mat))

    def intersection_lattice(self):
        r"""
        Return the intersection lattice of the arrangement as a Sage poset.

        Each lattice element is represented by a tuple of hyperplane indices:
        the indices of hyperplanes containing the corresponding flat.
        The order is set inclusion on these index tuples, which corresponds to
        reverse inclusion on geometric intersections.
        """
        from sage.combinat.posets.posets import Poset

        if self.num_planes == 0:
            return Poset({tuple(): []})

        closure_cache = {tuple(): tuple()}
        rank_cache = {tuple(): 0}

        def closure(indices):
            r"""Memoised :meth:`flat_closure`, recording the rank of each flat."""
            key = tuple(sorted(indices))
            if key in closure_cache:
                return closure_cache[key]
            rk, cl = self.flat_closure(key)
            closure_cache[key] = cl
            rank_cache[cl] = rk
            return cl

        flats = {tuple()}
        queue = [tuple()]

        while queue:
            current = queue.pop()
            current_set = set(current)
            for i in range(self.num_planes):
                if i in current_set:
                    continue
                nxt = closure(current + (i,))
                if nxt not in flats:
                    flats.add(nxt)
                    queue.append(nxt)

        # Keep a deterministic order; rank is codimension in this representation.
        elements = tuple(sorted(flats, key=lambda f: (rank_cache.get(f, len(f)), len(f), f)))
        return Poset((elements, lambda a, b: set(a).issubset(set(b))))

    def characteristic_polynomial(self):
        r"""
        Return the characteristic polynomial of the arrangement.
        
        The characteristic polynomial is defined as
        `\chi_A(t) = \sum_{X \in L(A)} \mu(\hat{0}, X) t^{\dim X}`,
        where `L(A)` is the intersection lattice and `\mu` is its Möbius function.
        """
        L = self.intersection_lattice()
        
        R = PolynomialRing(ZZ, 't')
        t = R.gen()
        
        if not L:
            return R.zero()
            
        zero = L.bottom()
        poly = R.zero()
        
        for x in L:
            mu = L.moebius_function(zero, x)
            if mu == 0:
                continue
            rk = self.mat[list(x), :].rank() if x else 0
            dim = self.n - rk
            poly += mu * t**dim
            
        return poly

    @cached_method
    def is_spog(self) -> Union[bool, List[int]]:
        r"""
        Check if the arrangement is SPOG.
        """
        fr = self.free_resolution()
        if fr._length != 2:
            return False
        if len(fr.betti(2)) != 1:
            return False

        level = -1
        for deg, multiplicity in fr.betti(2).items():
            if multiplicity != 1:
                return False
            else:
                level = deg - 1

        if level not in fr.betti(1).keys():
            return False

        degs = []
        for deg, multiplicity in fr.betti(1).items():
            if deg == level:
                degs.extend([deg]*(multiplicity - 1))
            else:
                degs.extend([deg]*multiplicity)
        return sorted(degs) + [level]

    def level_coeff(self):
        r"""
        Return the level coefficients.
        """
        spog_res = self.is_spog()
        if not spog_res:
            raise ValueError('the given arrangement is not SPOG.')
        LHS = None
        RHS = []
        for g in self.relations():
            if 1 in [c.degree() for c in g]: # find degree one
                for i, c in enumerate(g):
                    if LHS is None and c.degree() == 1:
                        LHS = (c, i)  # c*MG[i]
                    elif c != 0:
                        RHS.append((-c, i)) # the relation
        return (LHS, RHS)

    def search_free_addition(self, a_range=range(-10, 10), b_range=range(-10, 10), verbose=True):
        r"""
        Search for a hyperplane whose addition makes the arrangement free.

        Scans the candidate normals ``[c, a, b, 0, ..., 0]`` for ``c`` in
        ``{0, 1}`` and ``(a, b)`` in ``a_range x b_range``.  Returns the first
        such normal as a list, or ``None`` if the scan finds none.
        """
        from .notebook import get_tqdm

        tqdm = get_tqdm(quiet=True)
        found = None
        for a in tqdm(a_range):
            if found is not None:
                break
            for b in b_range:
                if found is not None:
                    break
                for c in [0, 1]:
                    plane = [c, a, b] + [0]*(self.n - 3)
                    try:
                        B = self.addition(plane)
                    except Exception:
                        # duplicate or otherwise invalid plane; skip it
                        continue
                    if B.is_free:
                        if verbose:
                            print("plane: ", vector(plane), "degrees: ", B.degrees())
                        found = plane
                        break
        if found is None and verbose:
            print("No planes found")
        return found

    def delta_I(self, I=None, generators=None):
        r"""
        Compute the signed maximal minors `\Delta_I` and Saito coefficients `g_I`.

        For a `p \times \ell` derivation matrix `M` with rows `\theta_1, \ldots, \theta_p`,
        and a subset `I = \{i_1 < \cdots < i_\ell\} \subseteq [p]` (0-indexed),
        define

        .. math::

            \Delta_I = (-1)^{\sigma(I)} \det(M_I), \qquad
            \sigma(I) = \sum_{k=1}^{\ell}(i_k - k) + \ell

        where `M_I` is the submatrix of rows indexed by `I`.
        Since each `\theta_i \in D(\mathcal{A})`, `\Delta_I` is divisible by `Q`,
        and we write `\Delta_I = g_I \cdot Q`.

        In the SPOG case (`p = \ell + 1`), we use the simplified notation
        `\Delta_i = (-1)^i \det(M_{[p] \setminus \{i\}})` (0-indexed `i`).

        Parameters
        ----------
        I : list of int or list of lists, optional
            A subset (or list of subsets) of row indices (0-indexed).
            If ``None``, all `\binom{p}{\ell}` subsets are computed.
        generators : list of VectorField, optional
            Custom generators to use instead of ``self.minimal_generators()``.

        Returns
        -------
        dict
            A dictionary mapping each tuple `I` to a pair `(\Delta_I, g_I)`.
        """
        if generators is not None:
            m = self._to_matrix(generators)
        else:
            m = self._to_matrix(self.minimal_generators())
        p = m.nrows()
        ell = self.n

        if I is not None:
            # allow a single subset
            if isinstance(I[0], (int, Integer)):
                subsets = [tuple(sorted(I))]
            else:
                subsets = [tuple(sorted(s)) for s in I]
        else:
            subsets = list(itertools.combinations(range(p), ell))

        result = {}
        for sub in subsets:
            # sigma(I) = sum_k (i_k - k) + ell, exactly as documented above.
            # The trailing ``+ ell`` is what makes the SPOG specialisation read
            # ``Delta_i = (-1)^i det(M_{[p] \ {i}})`` and makes ``delta_I`` agree
            # with :meth:`saito_coefficients` term by term.
            sigma = sum(sub[k] - k for k in range(ell)) + ell
            sign = (-1) ** sigma
            det_val = sign * m[list(sub), :].det()
            g = det_val // self.Q
            result[sub] = (det_val, g)
        return result

    @staticmethod
    def _to_matrix(generators):
        """Convert generators to a matrix, accepting VectorField objects, vectors, or lists."""
        if hasattr(generators, 'gens'):  # VectorFieldModule
            return matrix([g.v for g in generators])
        rows = []
        for g in generators:
            if isinstance(g, VectorField):
                rows.append(g.v)
            elif hasattr(g, 'parent'):  # Sage vector
                rows.append(g)
            else:
                rows.append(vector(g))
        return matrix(rows)

    def saito_coefficients(self, generators=None, *, as_dict=False, signed=False):
        r"""
        Compute scaled maximal minors of a logarithmic derivation matrix.

        For a list ``G`` of ``p >= ell`` derivations, this computes
        ``det(M_I[G]) / Q(A)`` for every ``ell``-subset ``I`` of rows, in
        the sense of Definition ``def:scaled-minor-ideal``.

        For the historical SPOG case ``p = ell + 1``, the default return
        value remains the signed cofactor list
        ``[g_0, g_1, ..., g_ell]`` satisfying
        ``sum_i g_i theta_i = 0``.  Pass ``as_dict=True`` to get the
        definition-level dictionary for this case too.

        Parameters
        ----------
        generators : list, optional
            A list of VectorField objects, Sage vectors, or plain lists.
            If ``None``, uses ``self.minimal_generators()``.
        as_dict : bool
            If ``True``, return a dictionary mapping each row subset
            ``I`` to ``det(M_I) / Q(A)``.  If ``False`` and ``p=ell+1``,
            return the signed cofactor list.
        signed : bool
            Only used with ``as_dict=True``.  If ``True``, multiply each
            determinant by ``(-1)^{sum_k (i_k - k)}``.  This is the sign
            convention of :meth:`scaled_minor_tensor` (and hence of
            :meth:`scaled_minor_matrix`); it differs from :meth:`delta_I` by the
            global factor ``(-1)^ell``.  Signs are immaterial for the scaled
            minor ideal, and the ``p = ell + 1`` list returned by default
            already matches :meth:`delta_I` term by term.

        Returns
        -------
        list or dict
            A signed list in the ``p=ell+1`` default case; otherwise a
            dictionary ``{I: det(M_I)/Q(A)}``.
        """
        if generators is not None:
            m = self._to_matrix(generators)
        else:
            m = self._to_matrix(self.minimal_generators())
        p = m.nrows()
        ell = self.n

        if p < ell:
            raise ValueError(f'saito_coefficients requires p >= ell, got p={p}, ell={ell}')

        if p == ell + 1 and not as_dict:
            coeffs = []
            for i in range(p):
                rows = [j for j in range(p) if j != i]
                det_val = (-1) ** i * m[rows, :].det()
                g = det_val // self.Q
                coeffs.append(g)

            # Verify the cofactor relation in the ell+1 case.
            relation = sum(coeffs[i] * m[i] for i in range(p))
            assert relation == 0, f"Relation check failed: {relation}"

            return coeffs

        coeffs = {}
        for sub in itertools.combinations(range(p), ell):
            det_val = m[list(sub), :].det()
            if signed:
                sign = (-1) ** sum(sub[k] - k for k in range(ell))
                det_val = sign * det_val
            g = det_val // self.Q
            coeffs[sub] = g

        return coeffs

    def scaled_minor_ideal(self, generators=None):
        r"""
        Return the scaled minor ideal ``I_A(G)``.

        For ``p >= ell`` candidate derivations, this is the ideal
        generated by ``det(M_I[G]) / Q(A)`` for all row subsets
        ``I`` with ``|I| = ell``.  If every scaled minor vanishes, the
        zero ideal is returned.
        """
        coeffs = self.saito_coefficients(generators, as_dict=True)
        coeffs = coeffs.values()
        nonzero = [c for c in coeffs if c != 0]
        if not nonzero:
            return self.S.ideal(self.S.zero())
        return self.S.ideal(nonzero)

    def scaled_minor_ideal_height(self, generators=None):
        r"""
        Return ``ht I_\mathcal{A}(G)``.

        Convention: if the ideal is improper (i.e. equal to ``S``), return
        ``+infinity`` to signal that the height hypothesis of
        Theorem 1.1 is violated by improperness rather than by low height.
        """
        I = self.scaled_minor_ideal(generators)
        if I.is_one():
            return float('inf')
        return self.n - I.dimension()

    def candidate_generates(self, generators):
        r"""
        Verify whether the given candidates generate ``D(\mathcal{A})``.

        Returns ``True`` iff every minimal generator of ``D(\mathcal{A})``
        is an ``S``-linear combination of ``generators``.  The check is
        performed via Singular's ``reduce`` against a standard basis of
        the submodule generated by the candidates.
        """
        from sage.all import singular as _sing
        _sing.eval('ring Rcg = 0,(' + ','.join(str(v) for v in self.v) + '),dp;')
        mod_body = ','.join(
            '[' + ','.join(str(c) for c in self._to_vector(g)) + ']'
            for g in generators
        )
        _sing.eval('module Mcg = ' + mod_body)
        _sing.eval('Mcg = std(Mcg)')
        for g in self.minimal_generators():
            v_str = '[' + ','.join(str(c) for c in g.v) + ']'
            red = _sing.eval('string(reduce(' + v_str + ', Mcg))')
            entries = red.strip().lstrip('[').rstrip(']').split(',')
            if not all(e.strip() == '0' for e in entries):
                return False
        return True

    @staticmethod
    def _to_vector(g):
        r"""
        Internal helper method `_to_vector`.
        """
        if isinstance(g, VectorField):
            return g.v
        if hasattr(g, 'parent'):
            return g
        return vector(g)

    def check_generalized_saito(self, generators=None, verify=True, verbose=True):
        r"""
        Check the hypotheses of "Saito-type generator criterion for nonfree arrangements".

        For ``\ell+1`` homogeneous derivations
        ``G = (\theta_1, \ldots, \theta_{\ell+1})`` in ``D(\mathcal{A})``:
        compute the signed scaled minors ``g_i`` and the ideal
        ``I_\mathcal{A}(G) = (g_1, \ldots, g_{\ell+1})``.  The criterion
        says: if ``I_\mathcal{A}(G)`` is proper and ``ht I_\mathcal{A}(G)
        \ge 3``, then ``G`` generates ``D(\mathcal{A})`` and its syzygy
        module is freely generated by ``(g_1,\ldots,g_{\ell+1})``.
        Additionally, if all ``g_i`` have positive degree and one is
        linear, ``G`` is minimal and ``\mathcal{A}`` is SPOG.

        Parameters
        ----------
        generators : iterable, optional
            ``\ell + 1`` candidate derivations.  If ``None``, use
            ``self.minimal_generators()``.
        verify : bool
            If ``True``, also independently check (by submodule equality)
            whether ``G`` actually generates ``D(\mathcal{A})``.
        verbose : bool
            Print a human-readable summary.

        Returns
        -------
        dict with keys
            ``coefficients``, ``ideal``, ``is_proper``, ``height``,
            ``criterion_applies``, ``all_positive_degree``,
            ``has_linear``, ``predicts_minimal_spog``,
            ``actually_generates`` (if ``verify=True``),
            ``counterexample`` (True if criterion applies but
            ``G`` does not generate ``D(\mathcal{A})`` -- which the
            theorem says should never happen).
        """
        if generators is None:
            gens = self.minimal_generators()
        else:
            gens = generators
        m = self._to_matrix(gens)
        if m.nrows() != self.n + 1:
            raise ValueError(
                f'check_generalized_saito requires ell + 1 generators, '
                f'got {m.nrows()} for ell={self.n}'
            )

        coeffs = self.saito_coefficients(gens)
        I = self.scaled_minor_ideal(gens)

        is_proper = not I.is_one()
        if is_proper:
            ht = self.n - I.dimension()
        else:
            ht = float('inf')

        criterion_applies = is_proper and ht >= 3

        nonzero = [c for c in coeffs if c != 0]
        all_pos_deg = bool(nonzero) and all(c.degree() > 0 for c in nonzero)
        has_linear = any(c.degree() == 1 for c in nonzero)
        predicts_minimal_spog = criterion_applies and all_pos_deg and has_linear

        # Check: g_1,...,g_ell have no common divisor mod g_{ell+1}
        # Compute gcd of g_rest modulo g_last
        ell = self.n
        g_last = coeffs[ell]
        g_rest = coeffs[:ell]
        I_mod = ideal(g_last)
        g_mod = [self.S(g).reduce(I_mod.groebner_basis()) for g in g_rest]
        common = gcd(g_mod)

        result = {
            'coefficients': coeffs,
            'ideal': I,
            'is_proper': is_proper,
            'height': ht,
            'criterion_applies': criterion_applies,
            'all_positive_degree': all_pos_deg,
            'has_linear': has_linear,
            'predicts_minimal_spog': predicts_minimal_spog,
            'common_divisor_mod': common,
        }

        if verify:
            actually = self.candidate_generates(gens)
            result['actually_generates'] = actually
            result['counterexample'] = criterion_applies and not actually

        if verbose:
            print(f"  scaled minors (g_i):")
            for i, g in enumerate(coeffs):
                print(f"    g_{i} = {g}  (deg {g.degree() if g != 0 else -1})")
            print(f"  proper:                     {is_proper}")
            print(f"  ht I_A(G):                  {ht}")
            print(f"  criterion applies (ht>=3):  {criterion_applies}")
            print(f"  all g_i of positive degree: {all_pos_deg}")
            print(f"  some g_i is linear:         {has_linear}")
            print(f"  predicts minimal SPOG:      {predicts_minimal_spog}")
            print(f"g_{{ell+1}} = {coeffs[ell]}")
            for i, g in enumerate(g_rest):
                print(f"  g_{i} = {g} (degree {g.degree() if g != 0 else -1})")
            print(f"  gcd(g_0,...,g_{{ell-1}}) mod g_{{ell}} = {common}")
            if verify:
                print(f"  actually generates D(A):    {result['actually_generates']}")
                if result['counterexample']:
                    print("  *** COUNTEREXAMPLE: criterion satisfied but G does not generate ***")

        return result

    def scaled_minor_tensor(self, generators=None, *, signed=True):
        r"""
        Return the alternating ``(p-ell)``-tensor of scaled maximal minors.

        For ``p = ell + k`` candidate derivations ``G`` with derivation
        matrix ``M``, this is the element

        .. math::

            \tilde g \;=\; \sum_{|T|=k}\,(-1)^{\sigma(T)}\,
                           g_{[p]\setminus T}\,e_{t_1}\wedge\cdots\wedge e_{t_k}
            \;\in\; \bigwedge^{k} S^{p},

        where ``g_I = det(M_I)/Q`` is the scaled ``ell``-minor and
        ``\sigma(T) = \sum_j t_j - j`` is the ``signed=True`` sign convention
        used by :meth:`saito_coefficients` (that of :meth:`delta_I` differs by
        the global factor ``(-1)^\ell``, which is immaterial here).

        With this convention, ``\tilde g`` satisfies the cofactor identity:
        contracting with the columns of ``M`` annihilates ``\tilde g`` in the
        sense that, for ``k = 2``, the antisymmetric matrix
        ``\tilde g`` (see :meth:`scaled_minor_matrix`) satisfies
        ``\tilde g \cdot M = 0`` identically.  More generally, every contraction
        of ``\tilde g`` with ``k - 1`` rows of ``M`` lies in the syzygy module
        of ``G``.

        Parameters
        ----------
        generators : iterable, optional
            Candidate derivations.  Defaults to ``self.minimal_generators()``.
        signed : bool
            If ``True`` (default), include the Hodge-star sign
            ``(-1)^{\sigma(T)}``.  If ``False``, return ``g_{[p]\setminus T}``
            with no extra sign.

        Returns
        -------
        dict
            ``{T: \tilde g_T}`` keyed by ``k``-subsets ``T \subset [p]``.
        """
        m = self._to_matrix(generators if generators is not None else self.minimal_generators())
        p = m.nrows()
        ell = self.n
        k = p - ell
        if k < 0:
            raise ValueError(f'scaled_minor_tensor requires p >= ell, got p={p}, ell={ell}')

        unsigned = self.saito_coefficients(generators=generators, as_dict=True, signed=False)

        tensor = {}
        for T in itertools.combinations(range(p), k):
            I = tuple(i for i in range(p) if i not in T)
            if signed:
                sigma_T = sum(T[j] - j for j in range(k))
                tensor[T] = (-1) ** sigma_T * unsigned[I]
            else:
                tensor[T] = unsigned[I]
        return tensor

    def scaled_minor_matrix(self, generators=None):
        r"""
        Antisymmetric ``p \times p`` matrix view of :meth:`scaled_minor_tensor`
        in the case ``p = ell + 2``.

        Entries: ``M[a, b] = (-1)^{a+b+1} g_{[p]\setminus\{a,b\}}`` for
        ``a < b`` and ``M[b, a] = -M[a, b]`` (zero diagonal).  Equivalently,
        ``M[a, b]`` is the signed scaled minor from
        :meth:`saito_coefficients` with ``as_dict=True, signed=True`` for the
        ``\ell``-subset ``[p] \setminus \{a, b\}``.

        Cofactor identity: ``self.scaled_minor_matrix(G) * M_G == 0`` holds
        identically (no hypotheses on ``G``), where ``M_G`` is the derivation
        matrix.  This is the reason the rows of ``\tilde g`` are
        automatically syzygies of ``G``.

        Raises ``ValueError`` unless ``p = ell + 2``.
        """
        m = self._to_matrix(generators if generators is not None else self.minimal_generators())
        p = m.nrows()
        ell = self.n
        if p != ell + 2:
            raise ValueError(
                f'scaled_minor_matrix requires p = ell + 2, got p={p}, ell={ell}'
            )

        tensor = self.scaled_minor_tensor(generators=generators, signed=True)
        mat = matrix(self.S, p, p)
        for T, value in tensor.items():
            a, b = T
            mat[a, b] = value
            mat[b, a] = -value
        return mat

    def plucker_relations(self, generators=None):
        r"""
        Evaluate the Grassmann--Plücker quadrics on :meth:`scaled_minor_tensor`.

        For each pair ``(T_1, T_2)`` with ``|T_1| = k + 1`` and ``|T_2| = k - 1``
        (where ``k = p - ell``), the Plücker quadric is

        .. math::

            Q(T_1, T_2) \;=\; \sum_{r=0}^{k}\,(-1)^r\,
                              \tilde g_{T_1\setminus\{j_r\}}\,
                              \tilde g_{T_2 \cup \{j_r\}}^{\rm signed}

        where ``T_1 = (j_0 < \cdots < j_k)`` and ``\tilde g_{T_2 \cup \{j_r\}}^{\rm signed}``
        denotes the signed component of ``\tilde g`` at the (canonically
        reordered) ``k``-subset ``T_2 \cup \{j_r\}`` (zero if ``j_r \in T_2``).

        ``\tilde g`` is **decomposable** (i.e., ``\tilde g = n_1 \wedge \cdots
        \wedge n_k`` for some ``n_i \in S^p``) iff every ``Q(T_1, T_2)``
        vanishes identically in ``S``.  See :meth:`is_plucker_decomposable`.

        For ``k \le 1`` the relations are vacuous (empty dict): every
        ``0``- or ``1``-tensor is decomposable.

        Returns
        -------
        dict
            ``{(T_1, T_2): Q(T_1, T_2)}`` of evaluated quadrics.
        """
        m = self._to_matrix(generators if generators is not None else self.minimal_generators())
        p = m.nrows()
        ell = self.n
        k = p - ell
        if k < 2:
            return {}

        tensor = self.scaled_minor_tensor(generators=generators, signed=True)

        def signed_component(T):
            """Signed component \\tilde g_T for any (possibly unordered or
            repeating) k-tuple T.  Returns 0 if T has duplicates; otherwise
            sorts T and multiplies by the sign of the permutation."""
            if len(set(T)) != len(T):
                return self.S.zero()
            T_list = list(T)
            sign = 1
            for i in range(len(T_list)):
                for j in range(i + 1, len(T_list)):
                    if T_list[i] > T_list[j]:
                        sign = -sign
            return sign * tensor[tuple(sorted(T_list))]

        relations = {}
        for T1 in itertools.combinations(range(p), k + 1):
            for T2 in itertools.combinations(range(p), k - 1):
                value = self.S.zero()
                for r, j in enumerate(T1):
                    T1_minus = tuple(t for t in T1 if t != j)
                    T2_plus = tuple(list(T2) + [j])
                    value += (-1) ** r * tensor[T1_minus] * signed_component(T2_plus)
                relations[(T1, T2)] = value
        return relations

    def is_plucker_decomposable(self, generators=None):
        r"""
        Return ``True`` iff the scaled minor tensor :meth:`scaled_minor_tensor`
        is decomposable, equivalently all :meth:`plucker_relations` vanish.

        For ``p \le ell + 1`` (``k \le 1``) the tensor is *automatically*
        decomposable, so this returns ``True`` unconditionally.
        """
        return all(v == 0 for v in self.plucker_relations(generators=generators).values())

    def unified_saito_diagnostic(self, generators=None, verify=True, verbose=True):
        r"""
        Report the data of the unified Saito-type setup for any ``p \ge ell``.

        This method computes — and, if ``verify=True``, cross-checks — the two
        $g_I$-only invariants that arise in the unified Saito-type criterion:

        (i)  the height ``ht I_A(G)`` of the scaled minor ideal, and

        (ii) whether the scaled minor tensor ``\tilde g \in \bigwedge^{p-\ell} S^p``
             is **Plücker-decomposable**, i.e., factors as
             ``\tilde g = n_1 \wedge \cdots \wedge n_k`` (cf.
             :meth:`is_plucker_decomposable`).

        For ``k = p - \ell \le 1`` the second invariant is automatic, and
        ``(i)`` reproduces:

        * ``k = 0``: the principal ideal ``\langle\det M / Q\rangle``.  The
          condition ``ht \ge 3`` forces this to be the unit ideal — Saito's
          classical theorem for free arrangements.
        * ``k = 1``: ``\tilde g \in S^p`` is a $1$-vector, always decomposable;
          the height bound ``\ge 3`` is the hypothesis of the generalised
          Saito / SPOG criterion (cf. :meth:`check_generalized_saito`).

        For ``k \ge 2``, decomposability is a non-trivial Grassmann--Plücker
        quadric condition on the ``g_I``.  **It is necessary that
        $\tilde g$ be decomposable for $G$ to generate $D(\mathcal{A})$** — the
        rows of the antisymmetric matrix view (``k = 2``) are syzygies of $G$
        by the cofactor identity, and S-spanning rows force decomposability.
        However, the conjunction "(i) and (ii)" is **not sufficient** for
        $G$ to generate $D(\mathcal{A})$; :func:`library.boolean_non_reflexive_list`
        is an explicit ``\ell + 2``-generator counterexample, walked through in
        ``notebooks/Scaled_minor_ideal_paper_examples.ipynb``.  The status of a complete
        $g_I$-only sufficient condition for $k \ge 2$ is open.

        Parameters
        ----------
        generators : iterable, optional
            Candidate derivations.  Defaults to ``self.minimal_generators()``.
        verify : bool
            If ``True``, also independently check (via :meth:`candidate_generates`)
            whether $G$ actually generates $D(\mathcal{A})$.
        verbose : bool
            Print a human-readable summary.

        Returns
        -------
        dict with keys
            ``p``, ``ell``, ``k``, ``height``, ``is_proper``, ``height_ok``
            (truth value of ``ht \ge 3`` or ``ht = \infty``), ``decomposable``
            (truth value of (ii)), ``necessary_conditions_hold`` (``True`` iff
            both ``height_ok`` and ``decomposable`` hold), and, if
            ``verify=True``, ``actually_generates`` and ``mismatch`` (``True``
            iff ``necessary_conditions_hold`` but ``G`` does not generate —
            i.e., a known instance of the gap between necessity and
            sufficiency).
        """
        gens = list(generators if generators is not None else self.minimal_generators())
        m = self._to_matrix(gens)
        p = m.nrows()
        ell = self.n
        if p < ell:
            raise ValueError(f'unified_saito_diagnostic requires p >= ell, got p={p}, ell={ell}')
        k = p - ell

        I_ideal = self.scaled_minor_ideal(gens)
        is_proper = not I_ideal.is_one()
        ht = self.scaled_minor_ideal_height(gens)
        height_ok = (ht == float('inf')) or (isinstance(ht, (int, Integer)) and ht >= 3)

        decomposable = self.is_plucker_decomposable(generators=gens)
        necessary = height_ok and decomposable

        result = {
            'p': p,
            'ell': ell,
            'k': k,
            'is_proper': is_proper,
            'height': ht,
            'height_ok': height_ok,
            'decomposable': decomposable,
            'necessary_conditions_hold': necessary,
        }

        if verify:
            actually = self.candidate_generates(gens)
            result['actually_generates'] = actually
            result['mismatch'] = necessary and not actually

        if verbose:
            print(f"  p = {p}, ell = {ell}, k = p - ell = {k}")
            print(f"  ht I_A(G):                       {ht}")
            print(f"  is_proper:                       {is_proper}")
            print(f"  (i)  ht >= 3 or improper:        {height_ok}")
            if k <= 1:
                print(f"  (ii) tilde g decomposable:       True (vacuous for k <= 1)")
            else:
                rels = self.plucker_relations(generators=gens)
                n_total = len(rels)
                n_zero = sum(1 for v in rels.values() if v == 0)
                print(f"  (ii) tilde g decomposable:       {decomposable}  "
                      f"({n_zero}/{n_total} Pluecker quadrics vanish)")
            print(f"  (i) and (ii) (necessary, not sufficient for k >= 2): {necessary}")
            if verify:
                print(f"  actually generates D(A):         {result['actually_generates']}")
                if result['mismatch']:
                    print("  >>> Necessary conditions hold but G does NOT generate;")
                    print("      this is a known gap between necessity and sufficiency for k >= 2.")

        return result

    # ------------------------------------------------------------------
    # Structural constructions used by the scaled-minor-ideal examples
    # ------------------------------------------------------------------

    def product(self, other):
        r"""Return the product arrangement ``self x other``.

        If ``self`` lives in ``K^a`` and ``other`` in ``K^b``, the product is
        the arrangement in ``K^{a+b}`` whose normals are the rows of the block
        matrix ``diag(self.mat, other.mat)``.  On derivation modules,

        .. math::

            D(\mathcal{A} \times \mathcal{B})
            \cong \bigl(D(\mathcal{A}) \otimes_{S_a} S\bigr)
            \oplus \bigl(D(\mathcal{B}) \otimes_{S_b} S\bigr),

        so ``pd`` is the maximum of the two projective dimensions while the
        non-free locus is the *union* of the two (pulled back) non-free loci.
        This is the construction behind the example that separates the local
        bound ``ht p >= pd M_p + 2`` from its global analogue.
        """
        if self.K != other.K:
            raise ValueError('product requires both arrangements over the same field')
        a, b = self.n, other.n
        rows = [list(r) + [self.K.zero()] * b for r in self.mat.rows()]
        rows += [[self.K.zero()] * a + list(r) for r in other.mat.rows()]
        return HyperplaneArrangement(matrix(self.K, rows))

    def localisation_at_prime(self, prime):
        r"""Return the localisation ``A_p = {H : alpha_H \in p}``.

        This is the subarrangement that controls ``D(A)_p``: for
        ``H \notin A_p`` the form ``alpha_H`` is a unit in ``S_p``, so
        ``D(A)_p = D(A_p)_p``.  Consequently

        ``pd_{S_p} D(A)_p = pd_S D(A_p)``,

        which is what :meth:`local_projective_dimension` returns.

        ``prime`` may be a Sage ideal or any iterable of polynomials.
        """
        P = prime if hasattr(prime, 'gens') else self.S.ideal(list(prime))
        indices = [i for i, L in enumerate(self.linear_forms()) if L in P]
        if not indices:
            raise ValueError('no hyperplane of the arrangement lies in the given prime')
        return HyperplaneArrangement(self.mat[indices, :])

    def local_projective_dimension(self, prime) -> int:
        r"""Return ``pd_{S_p} D(A)_p`` for a prime ``p`` of ``S``.

        Computed as ``pd_S D(A_p)`` via :meth:`localisation_at_prime`; see the
        note there for why the two agree.
        """
        return self.localisation_at_prime(prime).projective_dimension()

    def nonfree_locus(self, generators=None):
        r"""Return the minimal primes of ``I_A(G)`` with their heights.

        For a *generating* list ``G``, ``V(I_A(G))`` is the non-free locus of
        ``D(A)``, independently of ``G``.  The return value is a list of pairs
        ``(p, ht p)``, sorted by increasing height; it is empty when
        ``I_A(G) = S``, i.e. when ``A`` is free.
        """
        I = self.scaled_minor_ideal(generators)
        if I.is_one():
            return []
        primes = [(P, self.n - P.dimension()) for P in I.minimal_associated_primes()]
        return sorted(primes, key=lambda t: t[1])

    def local_height_pd_report(self, generators=None, verbose=True):
        r"""Check ``ht p >= pd_{S_p} D(A)_p + 2`` on the non-free locus.

        The *local* inequality holds at every prime containing ``I_A(G)``
        (reflexivity gives ``depth D(A)_p >= 2``; Auslander--Buchsbaum does the
        rest).  Its *global* analogue ``ht I_A(G) >= pd_S D(A) + 2`` can fail,
        because the global projective dimension need not be attained at a
        minimal prime of ``I_A(G)``; :meth:`product` builds such examples.

        Returns a dict with keys ``is_proper``, ``height``, ``global_pd``,
        ``global_bound_holds``, ``components`` (a list of per-minimal-prime
        dicts ``{'prime', 'height', 'local_pd', 'ok'}``) and ``local_bound_holds``.
        """
        I = self.scaled_minor_ideal(generators)
        is_proper = not I.is_one()
        height = self.scaled_minor_ideal_height(generators)
        global_pd = self.projective_dimension()

        components = []
        for P, ht in self.nonfree_locus(generators):
            local_pd = self.local_projective_dimension(P)
            components.append({
                'prime': P,
                'height': ht,
                'local_pd': local_pd,
                'ok': ht >= local_pd + 2,
            })

        result = {
            'is_proper': is_proper,
            'height': height,
            'global_pd': global_pd,
            'global_bound_holds': (not is_proper) or height >= global_pd + 2,
            'components': components,
            'local_bound_holds': all(c['ok'] for c in components),
        }

        if verbose:
            print(f"  ht I_A(G) = {height},  pd_S D(A) = {global_pd}")
            print(f"  global bound ht >= pd + 2:   {result['global_bound_holds']}")
            for c in components:
                mark = 'OK' if c['ok'] else 'FAILS'
                print(f"    p = {list(c['prime'].gens())}")
                print(f"      ht p = {c['height']},  pd D(A)_p = {c['local_pd']}"
                      f"  ->  ht >= pd + 2: {mark}")
            print(f"  local bound at every minimal prime: {result['local_bound_holds']}")

        return result

    # ------------------------------------------------------------------
    # Syzygies of an arbitrary candidate list; normalised Hilbert--Burch
    # ------------------------------------------------------------------

    def syzygy_matrix(self, generators=None):
        r"""Return the syzygy matrix ``N`` of a candidate list ``G``.

        The rows of ``N`` generate ``Syz_S(G) \subseteq S^p``, so
        ``N * M[G] = 0``.  Unlike :meth:`relations`, this accepts an arbitrary
        list of derivations rather than only ``self.minimal_generators()``.
        """
        m = self._to_matrix(generators if generators is not None else self.minimal_generators())
        rows = [module_elem(self.S ** self.n, tuple(m[i])) for i in range(m.nrows())]
        rel = syz(Sequence(rows))
        if not rel:
            return matrix(self.S, 0, m.nrows())
        return matrix(self.S, [list(r) for r in rel])

    def syzygy_minor_ideal(self, generators=None):
        r"""Return the ideal of maximal minors of the syzygy matrix ``N``.

        With ``p`` candidates and ``s = p - ell`` this is ``I_s(N)``.  By the
        normalised Hilbert--Burch theorem it equals ``I_A(G)`` whenever ``G``
        generates ``D(A)`` and ``pd_S D(A) <= 1``; see
        :meth:`check_normalised_hilbert_burch`.
        """
        N = self.syzygy_matrix(generators)
        s = N.ncols() - self.n
        if s <= 0 or N.nrows() < s:
            return self.S.ideal(self.S.zero())
        minors = [N[list(R), list(C)].det()
                  for R in itertools.combinations(range(N.nrows()), s)
                  for C in itertools.combinations(range(N.ncols()), s)]
        nonzero = [f for f in minors if f != 0]
        if not nonzero:
            return self.S.ideal(self.S.zero())
        return self.S.ideal(nonzero)

    def check_normalised_hilbert_burch(self, generators=None, verbose=True):
        r"""Verify the normalised Hilbert--Burch theorem for ``G``.

        For ``p = ell + s`` candidates whose syzygy module ``Z`` is *free* of
        rank ``s`` with matrix ``N``, the theorem states that the scaled minors
        of ``M[G]`` are the maximal minors of ``N`` up to one global constant:

        .. math::

            \det M_K[G] = c\,Q(\mathcal{A})\,\varepsilon(K)\,n_{[p]\setminus K},
            \qquad
            \varepsilon(K) = (-1)^{\sum_j (i_j - j)},

        so that ``I_A(G) = I_s(N)``, and the degree bookkeeping reads
        ``deg n_T = e = \sum_i d_i - |A|``.  The hypothesis that ``Z`` be free
        holds exactly when it is generated by ``s`` elements; this is checked
        and reported rather than assumed.

        Returns a dict with keys ``p``, ``s``, ``syzygy_is_free``,
        ``constant`` (the ``c`` above, or ``None``), ``minors_match``,
        ``ideals_match``, ``e``, ``degree_ok``.
        """
        G = list(generators if generators is not None else self.minimal_generators())
        m = self._to_matrix(G)
        p, ell = m.nrows(), self.n
        s = p - ell
        if s < 1:
            raise ValueError(f'check_normalised_hilbert_burch requires p > ell, got p={p}, ell={ell}')

        N = self.syzygy_matrix(G)
        syzygy_is_free = (N.nrows() == s)

        e = sum(self._homogeneous_degree(g) for g in G) - self.num_planes

        degs = [self._homogeneous_degree(g) for g in G]
        constant = None
        minors_match = False
        degree_ok = False
        if syzygy_is_free:
            ratios = set()
            ok = True
            degrees_ok = True
            for K in itertools.combinations(range(p), ell):
                T = [j for j in range(p) if j not in K]
                eps = (-1) ** sum(K[j] - j for j in range(ell))
                nT = N[:, T].det()
                gK = m[list(K), :].det() // self.Q
                if nT == 0:
                    if gK != 0:
                        ok = False
                    continue
                ratios.add(self.S.fraction_field()(gK) / (eps * nT))
                # deg n_T = e - sum_{i in T} d_i, the graded form of e = sum d_i - |A|.
                if nT.degree() != e - sum(degs[i] for i in T):
                    degrees_ok = False
            if ok and len(ratios) == 1:
                constant = ratios.pop()
                minors_match = (constant.denominator().degree() == 0
                                and constant.numerator().degree() == 0)
            elif ok and not ratios:
                minors_match = True
            degree_ok = degrees_ok

        ideals_match = self.syzygy_minor_ideal(G) == self.scaled_minor_ideal(G)

        result = {
            'p': p,
            's': s,
            'syzygy_is_free': syzygy_is_free,
            'constant': constant,
            'minors_match': minors_match,
            'ideals_match': ideals_match,
            'e': e,
            'degree_ok': degree_ok,
        }

        if verbose:
            print(f"  p = {p}, ell = {ell}, s = p - ell = {s}")
            print(f"  Syz(G) free of rank s:                    {syzygy_is_free}")
            print(f"  det M_K = c Q eps(K) n_{{[p]\\K}}:           {minors_match}"
                  + (f"   (c = {constant})" if constant is not None else ""))
            print(f"  I_A(G) = I_s(N):                          {ideals_match}")
            print(f"  e = sum d_i - |A| = {e};  deg n_T = e - sum_{{i in T}} d_i: {degree_ok}")
        return result

    @staticmethod
    def _homogeneous_degree(g):
        r"""Return the (common) polynomial degree of a homogeneous derivation."""
        v = HyperplaneArrangement._to_vector(g)
        degs = {f.degree() for f in v if f != 0}
        if len(degs) != 1:
            raise ValueError(f'derivation is not homogeneous: component degrees {sorted(degs)}')
        return int(degs.pop())

    def fitting_ideal(self, j, generators=None):
        r"""Return the Fitting ideal ``Fitt_j(E)`` of the module ``E = S G``.

        With ``p`` generators and syzygy matrix ``N`` (a presentation
        ``S^{rows} --N^T--> S^p --> E``), ``Fitt_j(E) = I_{p-j}(N^T)``.  For a
        generating list ``G`` this is ``Fitt_j(D(A))``.

        ``Fitt_ell(D(A))`` and ``I_A(G)`` always have the same radical -- both
        define the non-free locus -- and coincide when ``pd_S D(A) <= 1``, but
        they differ in general.
        """
        N = self.syzygy_matrix(generators)
        p = N.ncols()
        size = p - int(j)
        if size <= 0:
            return self.S.ideal(self.S.one())
        if size > min(N.nrows(), p):
            return self.S.ideal(self.S.zero())
        minors = [N[list(R), list(C)].det()
                  for R in itertools.combinations(range(N.nrows()), size)
                  for C in itertools.combinations(range(p), size)]
        nonzero = [f for f in minors if f != 0]
        if not nonzero:
            return self.S.ideal(self.S.zero())
        return self.S.ideal(nonzero)

    def generation_defect(self, generators, verbose=True):
        r"""Measure the failure of ``G`` to generate ``D(A)``.

        Returns data on the obstruction module ``D(A)/E``, where ``E = S G``:
        its Krull dimension and, when that is zero, its dimension as a
        ``K``-vector space.  Under the hypothesis ``ht I_A(G) >= 3`` one has
        ``E^{**} = D(A)``, so ``D(A)/E \cong E^{**}/E`` is exactly the
        obstruction to reflexivity of ``E``.

        The quotient is presented through Singular's ``modulo``; the
        conventions are ``dim = -1`` and ``vdim = 0`` for the zero module,
        i.e. when ``G`` does generate.

        Returns a dict with keys ``generates``, ``dimension``, ``vdim``.
        """
        from sage.all import singular as _sing
        _sing.eval('ring Rdefect = 0,(' + ','.join(str(v) for v in self.v) + '),dp;')

        def _module(name, vecs):
            body = ','.join(
                '[' + ','.join(str(c) for c in self._to_vector(g)) + ']' for g in vecs
            )
            _sing.eval(f'module {name} = {body};')

        _module('Ecand', list(generators))
        _module('Mfull', list(self.minimal_generators()))
        _sing.eval('module Qdefect = std(modulo(Mfull, Ecand));')
        dim = int(_sing.eval('string(dim(Qdefect))'))
        vdim_raw = _sing.eval('string(vdim(Qdefect))')
        vdim = int(vdim_raw) if vdim_raw.strip().lstrip('-').isdigit() else None
        generates = (dim == -1)

        result = {'generates': generates, 'dimension': dim, 'vdim': vdim}
        if verbose:
            if generates:
                print("  G generates D(A):  D(A)/SG = 0")
            else:
                print(f"  G does not generate: dim D(A)/SG = {dim}, "
                      f"dim_K D(A)/SG = {vdim if vdim is not None else 'infinite'}")
        return result

    # ------------------------------------------------------------------
    # Euler restriction
    # ------------------------------------------------------------------

    def euler_restriction(self, ind_or_H, generators=None):
        r"""Return ``(A^H, [rho_H(theta)])`` for the Euler restriction map.

        For ``H = ker(alpha_H) \in A`` the Euler restriction
        ``rho_H: D(A) -> D(A^H)`` sends ``theta`` to the derivation it induces
        on ``H``; it is well defined because ``theta(alpha_H) \in (alpha_H)``.

        Concretely, let ``piv`` be the first index with ``alpha_H``-coefficient
        ``h_piv \ne 0``.  Then ``(x_j)_{j \ne piv}`` are coordinates on ``H``
        -- exactly the ones :meth:`restriction` uses -- and for
        ``theta = \sum_i f_i \partial_{x_i}``,

        ``rho_H(theta) = \sum_{j \ne piv} \bar f_j \partial_{x_j}``,

        the bar denoting substitution of
        ``x_piv = -(1/h_piv) \sum_{j \ne piv} h_j x_j``.

        The returned derivations live over the ring of ``A^H``; together with
        one extra ``eta \in D(A^H)`` they form the lists ``G_H`` to which the
        generator criterion applies over ``S/(alpha_H)``.
        """
        if isinstance(ind_or_H, (int, Integer)):
            h = self.mat[int(ind_or_H)]
        elif isinstance(ind_or_H, (list, tuple)):
            h = vector(self.K, ind_or_H)
        else:
            h = ind_or_H
        piv = next((j for j in range(self.n) if h[j] != 0), None)
        if piv is None:
            raise ValueError('the restricting hyperplane has zero normal vector')

        AH = self.restriction(ind_or_H)
        keep = [j for j in range(self.n) if j != piv]
        y = AH.S.gens()
        image = [None] * self.n
        for idx, j in enumerate(keep):
            image[j] = y[idx]
        image[piv] = -sum(AH.K(h[j]) * y[idx] for idx, j in enumerate(keep)) / AH.K(h[piv])

        gens = list(generators if generators is not None else self.minimal_generators())
        restricted = []
        for g in gens:
            f = self._to_vector(g)
            restricted.append(
                VectorField(vector(AH.S, [AH.S(f[j](*image)) for j in keep]), AH.S)
            )
        return AH, restricted

    def determinant_ideal(self, verbose=False):
        r"""
        Return the determinant ideal.
        """
        m = matrix([g.v for g in self.minimal_generators()])
        I = []
        for i in range(self.n - 1, m.nrows()):
            I0 = I.copy()
            for J in itertools.combinations(range(i), self.n - 1):
                determinant = m[J + (i,), :].det() // self.Q
                if verbose:
                    print(J + (i,))
                if determinant:
                    I.append(determinant)
                    if verbose:
                        print(latex(factor(determinant)))
                else:
                    if verbose:
                        print('dependent')
            if i > self.n - 1:
                if verbose:
                    print(f'{i}: increased?', Ideal(I0) != Ideal(I))
        return I

    def plot(self, u=None, xlim=None, ylim=None, Obs=None, ax=None, levels=0,
             quiver=True, cmap="coolwarm", nx=30, ny=30, scale=None, legend=True, offset=5):
        r"""
        Plot the arrangement.
        """
        if self.n not in [2, 3]:
            raise ValueError('plot works only for two or three dimensional arrangements')

        if ax is None:
            fig, ax = plt.subplots(1, 1)
        ax.set_aspect('equal')
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)

        latex_str = [latex(s) for s in self.linear_forms()]
        for i in range(self.num_planes):
            l = self._line_ends(self.mat[i], xlim=xlim, ylim=ylim)
            if l is not None:
                ax.axline(*l, label=f'${latex_str[i]}$')
                if legend:
                    ax.annotate(f'${latex_str[i]}$', l[1], xytext=(-offset, -1.5*offset),
                               textcoords='offset points')

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        if levels > 0:
            px = np.linspace(xlim[0], xlim[1], max(nx, 100))
            py = np.linspace(ylim[0], ylim[1], max(ny, 100))
            xv_contour, yv_contour = np.meshgrid(px, py)
            Z = []
            if self.n == 3:
                for x, y in zip(xv_contour.ravel(), yv_contour.ravel()):
                    Z.append(self.Q(Rational(x), Rational(y), 1))
            elif self.n == 2:
                for x, y in zip(xv_contour.ravel(), yv_contour.ravel()):
                    Z.append(self.Q(Rational(x), Rational(y)))
            Z = np.array(Z).reshape(*xv_contour.shape)
            ax.contour(px, py, Z, levels=levels)

        if Obs is not None:
            points = np.array(list(Obs.keys()))
            vects = np.array(list(Obs.values()))
            ax.quiver(points[:, 0], points[:, 1], vects[:, 0], vects[:, 1], color='r')
            sing_points = points[(vects**2).sum(axis=1) < 1e-10]
            ax.scatter(sing_points[:, 0], sing_points[:, 1], marker='*', c='r')

        if u is not None:
            px = np.linspace(xlim[0], xlim[1], nx)
            py = np.linspace(ylim[0], ylim[1], ny)
            xv, yv = np.meshgrid(px, py)
            vx, vy = [], []

            u_v = u.v if isinstance(u, VectorField) else u

            if len(u_v) == 3:
                u_c = self.euler_complement(u_v, -1)
                u_c = u_c.v if isinstance(u_c, VectorField) else u_c
                for x, y in zip(xv.ravel(), yv.ravel()):
                    vx.append(u_c[0](Rational(x), Rational(y), 1))
                    vy.append(u_c[1](Rational(x), Rational(y), 1))
            elif len(u_v) == self.n - 1 and self.n == 3:
                u_c = u_v
                subs_template = {self.v[2]: 1}
                for x, y in zip(xv.ravel(), yv.ravel()):
                    subs_q = {self.v[0]: Rational(x), self.v[1]: Rational(y), **subs_template}
                    vx.append(u_v[0].subs(subs_q))
                    vy.append(u_v[1].subs(subs_q))
            else:
                u_c = u_v
                for x, y in zip(xv.ravel(), yv.ravel()):
                    vx.append(u_v[0](Rational(x), Rational(y)))
                    vy.append(u_v[1](Rational(x), Rational(y)))

            vx = np.array(vx).reshape(*xv.shape)
            vy = np.array(vy).reshape(*yv.shape)
            mgn = np.sqrt(vx*vx + vy*vy)

            if quiver:
                ax.quiver(xv, yv, vx, vy, mgn, cmap=cmap, scale=scale)
            else:
                ax.streamplot(xv, yv, vx, vy, color=mgn, linewidth=2, cmap=cmap,
                             density=[float(0.5), float(1.)])

            title = f'${latex(u_c)}$'
            if len(title) < 80 and legend:
                ax.set_title(title)
            else:
                ax.set_title("")
        else:
            if legend:
                Qstr = "".join([f"({x})" for x in latex_str])
                ax.set_title(f'${Qstr}$')

        ax.set_aspect('equal')
        ax.axis('off')
        return ax

    def _line_ends(self,alpha,xlim=None,ylim=None):
        r"""
        Internal helper method `_line_ends`.
        """
        if xlim is None:
            xlim=(-1,1)
        if ylim is None:
            ylim=(-1,1)
        if len(alpha)==2:
            a,b = alpha
            c = 0
        else:
            a,b,c = alpha
        if (a==0 and b==0):
            return(None)
        if (a*b !=0) and ((-c-a*xlim[1])/b < ylim[0] or (-c-a*xlim[1])/b > ylim[1]):
            xlim = (xlim[0], -(b*ylim[0]+c)/a)
        return [(-c/a,q) if b==0 else (p,(-c-a*p)/b) for p,q in zip(xlim,(ylim[1],ylim[0]))]

    def projective_dimension(self) -> int:
        r"""Return ``pd_S D(A)``, read off the minimal free resolution.

        ``0`` means free, ``1`` means plus-one generated, and by
        ``pd D(A) <= ell - 2`` the value is bounded by the rank.
        """
        return self.free_resolution()._length - 1

    def freeness_class(self) -> str:
        r"""One-word classification of ``D(A)``: ``'free'``, ``'SPOG'`` or ``'pd=k'``.

        The three notebooks each grew their own copy of this ``if/elif/else``;
        it lives here so the labels stay identical across them.
        """
        if self.is_free:
            return 'free'
        if self.is_spog():
            return 'SPOG'
        return f'pd={self.projective_dimension()}'

    def deletion_survey(self, indices=None, *, pairs=True, skip_free=True,
                        extended=False):
        r"""Survey the single and double deletions of this arrangement.

        This is the structured form of the "list all minus-two" sweeps that the
        notebooks run: for each hyperplane ``H_i`` it records the deletion
        ``A \setminus \{H_i\}`` and the restriction ``A^{H_i}``, and then, unless
        the single deletion is already free, every pair deletion
        ``A \setminus \{H_i, H_j\}`` with ``j > i``.

        INPUT:

        - ``indices`` -- hyperplanes to survey; defaults to all of them.
        - ``pairs`` -- if ``False``, stop after the single deletions.
        - ``skip_free`` -- if ``True`` (the default, matching the notebooks), do
          not expand the pairs under an ``H_i`` whose single deletion is free.
        - ``extended`` -- also record, for each pair, the localisation
          ``A_{ij}`` and the two iterated restrictions ``A_i^j`` and ``A_j^i``
          together with their multi-arrangement degrees.  This is markedly
          slower, so it is off by default.

        OUTPUT:

        A list of dicts, one per surveyed ``i``, with keys ``index``,
        ``deletion_degrees``, ``deletion_class``, ``deletion_is_free``,
        ``restriction_degrees``, ``restriction_is_free``,
        ``restriction_class`` and ``pairs`` -- itself a list of dicts keyed by
        ``indices``, ``degrees`` and ``class`` (plus the extended fields when
        requested).

        Pass the result to :meth:`format_deletion_survey` for the printed form.
        """
        if indices is None:
            indices = range(self.num_planes)

        records = []
        for i in indices:
            i = int(i)
            deletion = self.deletion([i])
            restriction = self.restriction(i)
            record = {
                'index': i,
                'deletion_degrees': deletion.degrees(),
                'deletion_class': deletion.freeness_class(),
                'deletion_is_free': bool(deletion.is_free),
                'restriction_degrees': restriction.degrees(),
                'restriction_is_free': bool(restriction.is_free),
                'restriction_class': restriction.freeness_class(),
                'pairs': [],
            }

            if pairs and not (skip_free and deletion.is_free):
                for j in range(i + 1, self.num_planes):
                    Bij = self.deletion([i, j])
                    entry = {
                        'indices': (i, j),
                        'degrees': Bij.degrees(),
                        'class': Bij.freeness_class(),
                    }
                    if extended:
                        # Note the index shift: after deleting H_i the remaining
                        # hyperplanes are renumbered, so H_j becomes H_{j-1}.
                        # ``deletion`` is A \ {H_i}, already computed above.
                        A_ij = deletion.restriction(j - 1)
                        A_ji = self.deletion([j]).restriction(i)
                        entry.update({
                            'localisation_degrees': self.localisation([i, j]).degrees(),
                            'restriction_ij_degrees': A_ij.degrees(),
                            'restriction_ji_degrees': A_ji.degrees(),
                            'multi_restriction_ij_degrees':
                                A_ij.compute_multi_minimal_generators().degrees(),
                            'multi_restriction_ji_degrees':
                                A_ji.compute_multi_minimal_generators().degrees(),
                        })
                    record['pairs'].append(entry)

            records.append(record)
        return records

    @staticmethod
    def format_deletion_survey(records, extended=False) -> str:
        r"""Render :meth:`deletion_survey` output as text."""
        out = []
        for record in records:
            i = record['index']
            out.append(f"\nLooking at {i}-th plane")
            out.append(
                f"  del {i}: {record['deletion_class']}, degrees = {record['deletion_degrees']}"
            )
            out.append(
                f"  Res to {i}: free? {record['restriction_is_free']}, "
                f"{record['restriction_degrees']}, {record['restriction_class']}"
            )
            if not record['pairs']:
                if record['deletion_is_free']:
                    out.append(f"  del {i} is free -- pairs not expanded")
                continue
            for entry in record['pairs']:
                out.append(
                    f"  {entry['class']}: del {entry['indices']} degrees {entry['degrees']}"
                )
                if extended and 'localisation_degrees' in entry:
                    out.append(
                        f"      localisation {entry['localisation_degrees']}"
                    )
                    out.append(
                        f"      restriction  A_i^j {entry['restriction_ij_degrees']}"
                        f"  A_j^i {entry['restriction_ji_degrees']}"
                    )
                    out.append(
                        f"      multi-restr. A_i^j {entry['multi_restriction_ij_degrees']}"
                        f"  A_j^i {entry['multi_restriction_ji_degrees']}"
                    )
        return "\n".join(out)

    def print_deletion_survey(self, indices=None, **kwargs):
        r"""Run :meth:`deletion_survey` and print it; returns the records."""
        records = self.deletion_survey(indices=indices, **kwargs)
        print(self.format_deletion_survey(records, extended=kwargs.get('extended', False)))
        return records

    def list_ntf2(self, i):
        r"""
        List near-to-free arrangements around the ``i``-th hyperplane.

        Thin wrapper over :meth:`deletion_survey` kept for backward
        compatibility; returns ``{(i, j): degrees}`` as it always did.
        """
        records = self.print_deletion_survey([i])
        return {entry['indices']: entry['degrees']
                for record in records for entry in record['pairs']}

    def compute_basis(self, k0):
        r"""
        Compute the basis of the vector field module.
        """
        mat = self.mat
        k = k0 - 1
        p = mat.nrows()
        n = mat.ncols()
        K = mat.base_ring()
        S = PolynomialRing(K, 'x', n)

        M, Sk1 = coef_map(k, S)
        m1 = binomial(n + k - 1, k)
        m2 = len(Sk1)

        C = zero_matrix(K, n*m2 + p*m1, p*m2)

        for i in range(p):
            D = zero_matrix(K, n*m2 + p*m1, m2)
            Y = sum(mat[i, j]*M[j] for j in range(n))
            D[(n*m2 + i*m1):(n*m2 + (i + 1)*m1), :] = Y
            for j in range(m2):
                D[j*n:(j + 1)*n, j] = mat[i, :].transpose()
            C[:, i*m2:(i + 1)*m2] = D

        B = C.sparse_matrix().left_kernel().matrix()
        B = B[:, :n*m2]

        basis = []
        for i in range(B.nrows()):
            if B[i] != 0:
                E = sum(Sk1[j]*B[i, j*n:(j + 1)*n] for j in range(m2))
                basis.append(VectorField(vector(E), S))

        return VectorFieldModule(basis)

    def compute_basis_linear(self, max_k=None, verbose=True):
        r"""
        Compute the linear basis of the vector field module.
        """
        mat = self.mat
        p = mat.nrows()
        n = mat.ncols()
        max_k = p - n + 1 if max_k is None else max_k

        K = mat.base_ring()
        S = PolynomialRing(K, 'x', n)
        v = S.gens()

        V_mod = self.compute_basis(1)
        if verbose:
            print(f'deg 1, num gens {len(V_mod)}')

        MG = list(V_mod.gens)
        for k in range(max_k - 1):
            M = V_mod.image_lambda(n)
            V_mod = self.compute_basis(k + 2)

            Sk1_list = sk_expo(k + 2, n)
            Sk1_dic = {e: i for i, e in enumerate(Sk1_list)}
            Sk1 = [exponent_to_polynomial(expo, v) for expo in Sk1_list]

            V1 = V_mod.flatten_coefficients(Sk1_dic)
            lDk1 = M.augment(V1)
            piv = np.array(lDk1.pivots())
            mask = piv >= M.ncols()

            new_gens = [VectorField(vector(sum(Sk1[j]*lDk1[j*n:(j + 1)*n, i]
                                 for j in range(len(Sk1)))), S)
                       for i in piv[mask]]
            MG.extend(new_gens)

            if verbose:
                print(f'deg {k + 2}, dim {len(V_mod)}, '
                      f'codim {n*binomial(n + k, k + 1) - len(V_mod)}, '
                      f'num new gen {sum(mask)}')

        return VectorFieldModule(MG)

    def compute_basis_syzygy(self, verbose=True):
        r"""
        Compute the syzygy basis of the vector field module.
        """
        mat = self.mat
        p = mat.nrows()
        n = mat.ncols()
        K = mat.base_ring()

        S = PolynomialRing(K, 'x', n)
        v = S.gens()
        PD = PolynomialRing(K, 'd', len(v))
        FM = PolynomialRing(K, list(v) + list(PD.gens()))
        d = FM.gens()[len(v):]

        if verbose:
            print(f'Number of planes: {p}')

        r = [d[i]*d[j] for i in range(len(v))
             for j in range(i, len(v))]

        GEN = []
        GEN_vec = []
        degs = []

        for k in range(p - n + 2):
            if sum(degs[:len(v) - 1]) + k < p < sum(degs):
                flag_skip = False
                for comb in itertools.combinations(degs, len(v) - 1):
                    if sum(comb) + k + 1 == p:
                        flag_skip = True
                        if verbose:
                            print(f"Skipping deg {k + 1} by Saito's criterion")
                        break
                if flag_skip:
                    continue

            G_mod = self.compute_basis(k + 1)
            if verbose:
                print(f'Number of vector generators at deg {k + 1}: {len(G_mod)}')

            I = Ideal(*r, *GEN)
            for g in G_mod:
                g_d = g.to_derivative()
                if g_d not in I:
                    GEN.append(g_d)
                    GEN_vec.append(g)
                    I = Ideal(*r, *GEN)
                    degs.append(k + 1)

                    if len(degs) == len(v) and sum(degs) == p:
                        if verbose:
                            print('Arrangement is free')
                            print('Degree sequence:', degs)
                        return VectorFieldModule(GEN_vec)

        if verbose:
            print('Degree sequence:', degs)
        return VectorFieldModule(GEN_vec)

    def fit_given_min_error(self, P, e0, verbose=True):
        r"""
        Fit the vector field given a minimum error threshold.
        """
        from .fit import given_min_error as _given_min_error
        return _given_min_error(self, P, e0, verbose=verbose)
