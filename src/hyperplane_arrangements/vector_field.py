r"""
Polynomial vector fields and their graded pieces

Write a derivation as `\theta = \sum_i f_i \partial_{x_i}`. A
:class:`VectorField` stores the vector of coefficients `(f_i)_i`.
The coefficient degree is the grading used for logarithmic derivations.

A :class:`VectorFieldModule` stores generators. Its :meth:`~VectorFieldModule.graded_component`
forms all monomial multiples of the requested degree before taking a basis.
Its differential operators act on the span over the coefficient **field**.
For instance, compute the divergence-free linear fields on the plane::

    sage: from hyperplane_arrangements import VectorFieldModule
    sage: S.<x,y> = PolynomialRing(QQ)
    sage: M = VectorFieldModule(matrix.identity(S, 2).rows())
    sage: linear = M.graded_component(1)
    sage: len(linear), len(linear.divergence_free())
    (4, 3)

The affine chart of a cone uses the last variable as the homogenizing
coordinate. Its projected fields have one fewer component and retain the
original polynomial ring. See :meth:`VectorField.dehomogenize`.
"""

from operator import index

import numpy as np
# Standalone Python programs may import the package before starting Sage.
# This named import finishes Sage's lazy initialization before we build modules.
from sage.all import diff
from sage.structure.sage_object import SageObject
from sage.modules.free_module_element import vector
from sage.matrix.constructor import matrix
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from .field_tools import coefficient_table, evaluate_affine_field, evaluate_terms
from .utils import homogeneous_exponents, exponent_to_polynomial


def _exponent_tuple(key):
    """Sage uses integer monomial keys for native univariate rings."""
    return tuple(key) if hasattr(key, '__iter__') else (key,)


class VectorField(SageObject):
    r"""
    A polynomial vector field in the coordinate order of its ring.

    INPUT:

    - ``components`` -- a Sage vector or a sequence of polynomial coefficients
    - ``S`` -- (optional) polynomial ring to use for coercion, for example
      when all entries are constants

    The attribute ``v`` is the underlying Sage vector and ``S`` its base ring.
    With a supplied ring, the coefficients use the common parent of that
    ring and the original entries.

    EXAMPLES::

        sage: from hyperplane_arrangements import VectorField
        sage: S.<x,y> = PolynomialRing(QQ)
        sage: rotation = VectorField([-y, x])
        sage: rotation.v.dot_product(vector([x, y]))
        0
        sage: drift = VectorField([1, 0], S)
        sage: 2*rotation + drift
        (-2*y + 1, 2*x)
    """

    def __init__(self, components, S=None):
        from sage.structure.element import Vector, get_coercion_model

        self.v = components if isinstance(components, Vector) else vector(components)
        if S is not None and S is not self.v.base_ring():
            ring = get_coercion_model().common_parent(S, self.v.base_ring())
            self.v = self.v.change_ring(ring)
        self.S = self.v.base_ring()

    def __len__(self):
        return len(self.v)

    def __getitem__(self, item):
        return self.v[item]

    def __iter__(self):
        return iter(self.v)

    def __add__(self, other):
        return VectorField(self.v + (other.v if isinstance(other, VectorField) else other))

    __radd__ = __add__

    def __sub__(self, other):
        return VectorField(self.v - (other.v if isinstance(other, VectorField) else other))

    def __mul__(self, scalar):
        return VectorField(self.v * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return VectorField(self.v / scalar)

    def _repr_(self):
        return repr(self.v)

    def _latex_(self):
        return self.v._latex_()

    def degree(self):
        r"""
        Return the maximum total degree of the coefficients.

        The empty vector has degree `-1`. Zero coefficients use the degree
        convention of their polynomial ring.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: VectorField([x^2*y, 1]).degree()
            3
        """
        return max((p.degree() for p in self.v), default=-1)

    def dehomogenize(self):
        r"""
        Project a homogeneous field to the chart `t=1`.

        OUTPUT:

        A field with one fewer component over the same polynomial ring.
        The input must have one component per variable, with `t` last.

        ALGORITHM:

        Differentiate the affine coordinates `x_i/t`. The resulting
        coefficients on the chart are `f_i(x,1)-x_i f_t(x,1)`. The
        correction removes the Euler direction.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y,t> = PolynomialRing(QQ)
            sage: VectorField([x, y, t]).dehomogenize()
            (0, 0)
            sage: VectorField([t, 0, t]).dehomogenize()
            (-x + 1, -y)
        """
        variables = self.S.gens()
        if len(self) != len(variables) or not variables:
            raise ValueError('expected one component per homogeneous coordinate')
        chart = {variables[-1]: self.S.one()}
        last = self[-1].subs(chart)
        return VectorField(vector(self.S, [f.subs(chart) - x*last
                                          for f, x in zip(self.v[:-1], variables)]))

    def divergence(self):
        r"""
        Return the divergence `\sum_i \partial f_i/\partial x_i`.

        A trailing homogenizing variable with no matching component is
        held fixed.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y,t> = PolynomialRing(QQ)
            sage: VectorField([x^2, x*y]).divergence()
            3*x
        """
        v = self.S.gens()
        n_spatial = min(len(self.v), len(v))
        return sum(diff(self.v[i], v[i]) for i in range(n_spatial))

    def curl(self):
        r"""
        Return the scalar curl `\partial_x v-\partial_y u`.

        This uses the first two components `(u,v)` and coordinates `(x,y)`,
        even if there are more. See :meth:`vorticity` for point samples.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: VectorField([-y, x]).curl()
            2
        """
        v = self.S.gens()
        if len(self.v) < 2 or len(v) < 2:
            raise NotImplementedError("Rotation requires at least two coordinates")
        return diff(self.v[1], v[0]) - diff(self.v[0], v[1])

    def laplacian(self):
        r"""
        Return the componentwise Laplacian in the spatial variables.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: VectorField([x^2+y^2, x*y]).laplacian()
            (4, 0)
        """
        v = self.S.gens()
        n_spatial = min(len(self.v), len(v))
        data = [sum(diff(diff(self.v[j], v[i]), v[i]) for i in range(n_spatial))
                for j in range(len(self.v))]
        return VectorField(data, self.S)

    def _evaluate_polynomial(self, polynomial, pts: np.ndarray) -> np.ndarray:
        n_spatial = pts.shape[1]
        if hasattr(polynomial, 'monomial_coefficients'):
            return evaluate_terms(coefficient_table(polynomial, n_spatial), pts)
        if hasattr(polynomial, 'subs'):
            gens = self.S.gens()
            chart = {gens[n_spatial]: 1} if len(gens) > n_spatial else {}
            return np.asarray([float(polynomial.subs({**chart, **{gens[q]: pt[q] for q in range(n_spatial)}}))
                               for pt in pts], dtype=float)
        return np.full(len(pts), float(polynomial), dtype=float)

    def evaluate(self, points) -> np.ndarray:
        r"""
        Evaluate the field numerically at a batch of real points.

        INPUT:

        - ``points`` -- one point with `d` coordinates or an array of shape
          `(N,d)`, where `d` is the number of field components

        OUTPUT:

        A floating-point NumPy array of shape `(N,d)`. A single point gives
        one row. For an affine field in a cone ring the last coordinate
        is set to one.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: F = VectorField([-y, x])
            sage: F.evaluate([(1, 2), (3, 4)]).tolist()
            [[-2.0, 1.0], [-4.0, 3.0]]
            sage: F.evaluate([1, 2]).shape
            (1, 2)

        TESTS::

            sage: F.evaluate([]).shape
            (0, 2)
            sage: F.evaluate([1, 2, 3])
            Traceback (most recent call last):
            ...
            ValueError: expected points with 2 coordinates
        """
        d = len(self)
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1 and not pts.size:
            return np.zeros((0, d), dtype=float)
        pts = np.atleast_2d(pts)
        if pts.ndim != 2 or pts.shape[1] != d:
            raise ValueError(f'expected points with {d} coordinates')
        if not len(pts):
            return np.zeros((0, d), dtype=float)
        components = list(self)
        if not all(hasattr(c, 'monomial_coefficients') for c in components):
            gens = self.S.gens()
            variables = gens[:d]
            chart = gens[d] if len(gens) > d else None
            return np.array([evaluate_affine_field(components, p, variables, chart) for p in pts], dtype=float)
        return np.column_stack([self._evaluate_polynomial(c, pts) for c in components])

    def vorticity(self, points) -> np.ndarray:
        r"""
        Evaluate the scalar curl of a planar field at real points.

        INPUT:

        - ``points`` -- a single point or an array of shape `(N,2)`

        OUTPUT:

        A floating-point NumPy array of length `N` with the sign convention
        of :meth:`curl`.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: VectorField([0, x^2]).vorticity([(1, 2), (-1, 2)]).tolist()
            [2.0, -2.0]
        """
        if len(self) != 2:
            raise NotImplementedError('scalar vorticity is planar only')
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1 and not pts.size:
            return np.zeros(0, dtype=float)
        pts = np.atleast_2d(pts)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError('expected points with 2 coordinates')
        if not len(pts):
            return np.zeros(0, dtype=float)
        return self._evaluate_polynomial(self.curl(), pts)

    def to_derivative(self):
        r"""
        Encode the coefficients as a polynomial `\sum_i f_i d_i`.

        OUTPUT:

        A polynomial with one commuting indeterminate appended per
        component. The new names avoid existing coordinate names.
        Multiplication in this ring is ordinary polynomial multiplication.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: VectorField([-y, x]).to_derivative()
            -y*d0 + x*d1
        """
        coords = self.S.variable_names()
        count = len(self)
        prefix = 'd'
        while True:
            names = (prefix,) if count == 1 else tuple(f'{prefix}{i}' for i in range(count))
            if set(coords).isdisjoint(names):
                break
            prefix += '_'
        ring = PolynomialRing(self.S.base_ring(), len(coords) + count, names=coords + names)
        derivatives = ring.gens()[len(coords):]
        return sum((ring(p) * d for p, d in zip(self, derivatives)), ring.zero())

    @classmethod
    def from_derivative(cls, expr, S=None):
        r"""
        Recover a vector field from a first-order expression.

        INPUT:

        - ``expr`` -- a polynomial homogeneous of degree one in the formal
          derivative variables, or zero
        - ``S`` -- (optional) coordinate ring whose variables occur first
          in the expression. Supply this for custom derivative names.

        OUTPUT:

        A :class:`VectorField` in the order of the trailing symbols.
        The names used by :meth:`to_derivative` determine the number of
        components even for an affine field with zero coefficients.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorField
            sage: S.<x,y,t> = PolynomialRing(QQ)
            sage: F = VectorField([0, 0], S)
            sage: VectorField.from_derivative(F.to_derivative())
            (0, 0)
            sage: R.<x,y,t,dx,dy> = PolynomialRing(QQ)
            sage: VectorField.from_derivative(x*dx - y*dy, S)
            (x, -y)

        TESTS::

            sage: VectorField.from_derivative(dx*dy, S)
            Traceback (most recent call last):
            ...
            ValueError: each term must be linear in the derivative symbols
        """
        import re
        ring = expr.parent()
        names = ring.variable_names()
        if S is None:
            # The last numbered symbol determines how many were appended.
            match = re.fullmatch(r'(d_*)([0-9]*)', names[-1]) if names else None
            split = len(names) // 2 if expr else len(names)
            if match:
                prefix, number = match.groups()
                count = int(number) + 1 if number else 1
                if count <= len(names):
                    expected = tuple(f'{prefix}{i}' for i in range(count)) if number else (prefix,)
                    if names[-count:] == expected:
                        split = len(names) - count
            S = PolynomialRing(ring.base_ring(), split, names=names[:split])
        else:
            split = S.ngens()
            if names[:split] != S.variable_names():
                raise ValueError("the coordinate variables must come first in the expression")
        components = [S.zero() for _ in names[split:]]
        for exponent, coefficient in expr.dict().items():
            operators = tuple(exponent[split:])
            if sum(operators) != 1:
                raise ValueError("each term must be linear in the derivative symbols")
            components[operators.index(1)] += coefficient * S.monomial(*exponent[:split])
        return cls(vector(S, components))


class VectorFieldModule(SageObject):
    r"""
    An ordered list of polynomial vector fields generating a module.

    INPUT:

    - ``generators`` -- iterable of :class:`VectorField` objects or
      coefficient vectors in the same coordinates

    The list ``gens`` retains the input order and may contain redundant
    generators. Use :meth:`minimal_generating_set` for a homogeneous
    module over the polynomial ring and :meth:`vector_basis` for the
    span of the given fields over the coefficient field.

    EXAMPLES::

        sage: from hyperplane_arrangements import VectorFieldModule
        sage: S.<x,y> = PolynomialRing(QQ)
        sage: M = VectorFieldModule([[x, 0], [x^2, 0], [0, y]])
        sage: M[1]
        (x^2, 0)
        sage: len(M.vector_basis()), len(M.minimal_generating_set())
        (3, 2)
        sage: M[1:].degrees()
        [1, 2]
    """

    def __init__(self, generators):
        self.gens = [g if isinstance(g, VectorField) else VectorField(g) for g in generators]

    def __iter__(self):
        return iter(self.gens)

    def __len__(self):
        return len(self.gens)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return VectorFieldModule(self.gens[item])
        return self.gens[item]

    def _repr_(self):
        return f"Module of Vector Fields with {len(self.gens)} generators"

    def degrees(self):
        r"""
        Return the sorted generator degrees.

        Read each generator's degree directly to preserve the order of
        ``gens``.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x^2, 0], [0, y]])
            sage: M.degrees(), [g.degree() for g in M]
            ([1, 2], [2, 1])
        """
        return sorted(g.degree() for g in self.gens)

    def coefficient_matrix(self):
        r"""
        Return the matrix whose rows are the coefficient vectors in order.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, y], [0, y]])
            sage: M.coefficient_matrix().det()
            x*y
        """
        return matrix([g.v for g in self.gens])

    def is_independent(self):
        r"""
        Test linear independence over the polynomial ring by row rank.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, 0], [y, 0]])
            sage: M.is_independent(), len(M.vector_basis())
            (False, 2)
        """
        return self.coefficient_matrix().rank() == len(self)

    def vector_basis(self):
        r"""
        Select a basis for the span over the coefficient field.

        OUTPUT:

        A :class:`VectorFieldModule` of the pivot columns of the flattened
        coefficient matrix. Generators may have different degrees.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule(matrix(S, [[1, 0], [0, 1], [1, 1]]).rows())
            sage: M.vector_basis().coefficient_matrix()
            [1 0]
            [0 1]
        """
        if not self.gens:
            return VectorFieldModule([])
        n_comp = len(self.gens[0])
        exponents = {_exponent_tuple(e) for field in self.gens for p in field for e in p.dict()}
        if not exponents:
            return VectorFieldModule([])
        Sk_dic = {e: i for i, e in enumerate(sorted(exponents))}
        V1 = self.flatten_coefficients(Sk_dic, n=n_comp)
        return VectorFieldModule([self.gens[i] for i in V1.pivots()])

    def flatten_coefficients(self, Sk_dic, n=0):
        r"""
        Express the given fields as columns over the coefficient field.

        INPUT:

        - ``Sk_dic`` -- a dictionary mapping exponent tuples of equal
          length to consecutive positions starting at zero
        - ``n`` -- number of components to read. The default ``0`` uses
          the length of an exponent tuple.

        OUTPUT:

        A matrix whose row `n j+i` holds component `i` of the coefficient
        at monomial position `j`. Monomials outside the dictionary are
        skipped. For an affine field in a cone ring, supply only spatial
        exponents when the homogenizing variable is absent from the field.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, y], [0, y]])
            sage: M.flatten_coefficients({(1, 0): 0, (0, 1): 1})
            [1 0]
            [0 0]
            [0 0]
            [1 1]
        """
        if not self.gens:
            raise ValueError("Input list cannot be empty")

        ngens = len(next(iter(Sk_dic)))
        nn = ngens if n == 0 else n

        L = {}
        for j, u in enumerate(self.gens):
            for i in range(nn):
                for e, c in u[i].dict().items():
                    row = Sk_dic.get(_exponent_tuple(e)[:ngens])
                    if row is not None:
                        L[row * nn + i, j] = c

        field = self.gens[0].S.base_ring()
        return matrix(field, len(Sk_dic) * nn, len(self.gens), L)

    def graded_component(self, degree):
        r"""
        Return a vector-space basis for one homogeneous component.

        INPUT:

        - ``degree`` -- integer target degree `k`

        ALGORITHM:

        For each homogeneous generator of degree `d \leq k`, take all its
        multiples by monomials of degree `k-d`. Apply :meth:`vector_basis`
        to the resulting list. This uses the degree of each generator in
        its original position.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x^2, 0], [0, y]])
            sage: M.graded_component(1).coefficient_matrix()
            [0 y]
            sage: M.graded_component(2).degrees()
            [2, 2, 2]
        """
        degree = index(degree)
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        v = S.gens()

        result = []
        for u in self.gens:
            d = u.degree()
            if 0 <= d <= degree:
                monoms = [exponent_to_polynomial(L, v) for L in homogeneous_exponents(degree - d, len(v))]
                result.extend(m * u for m in monoms)

        mod = VectorFieldModule(result)
        return mod.vector_basis()

    def generators_by_degree(self):
        r"""
        Return a dictionary mapping each degree to its list of generators.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, 0], [0, y^2], [0, y]])
            sage: M.generators_by_degree()[1]
            [(x, 0), (0, y)]
        """
        result = {}
        for gen in self.gens:
            result.setdefault(gen.degree(), []).append(gen)
        return result

    def minimal_generating_set(self):
        r"""
        Select a minimal subset of homogeneous generators over the ring.

        ALGORITHM:

        Process generators by increasing degree. In the enlarged ring
        from :meth:`VectorField.to_derivative`, each generator has degree
        one in the derivative symbols. The degree-one part of their ideal
        is precisely the span over the coordinate ring, so ideal membership
        detects redundant fields.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x^2, x*y], [x, y], [0, y]])
            sage: M.minimal_generating_set().degrees()
            [1, 1]
        """
        if not self.gens:
            return VectorFieldModule([])

        arity = len(self.gens[0])
        if any(len(g) != arity for g in self.gens):
            raise ValueError("all vector fields must have the same number of components")
        if not arity:
            return VectorFieldModule([])

        ordered = sorted(self.gens, key=lambda g: g.degree())
        chosen = []
        polynomials = []
        ring = ordered[0].to_derivative().parent()
        span = ring.ideal([])
        for field in ordered:
            # All images have derivative-degree one. The degree-one part of
            # their ideal is precisely their span over the coordinate ring.
            polynomial = ring(field.to_derivative())
            if polynomial not in span:
                chosen.append(field)
                polynomials.append(polynomial)
                span = ring.ideal(polynomials)
        return VectorFieldModule(chosen)

    def image_lambda(self, n):
        r"""
        Return the matrix of coordinate multiplication `u \mapsto x_j u`.

        INPUT:

        - ``n`` -- number of variables and components

        OUTPUT:

        For homogeneous generators of one degree `k`, the columns encode
        the multiples `x_j u` in generator order, then coordinate order.
        Row blocks correspond to monomials of degree exactly `k+1`.
        An empty input gives a `0 \times 0` matrix.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, 0], [y, 0]])
            sage: L = M.image_lambda(2)
            sage: L.dimensions(), L.rank()
            ((6, 4), 3)

        TESTS::

            sage: VectorFieldModule([[x, 0], [0, y^2]]).image_lambda(2)
            Traceback (most recent call last):
            ...
            ValueError: image_lambda requires generators of a single degree, got degrees [1, 2]; split the module with generators_by_degree() first
        """
        if not self.gens:
            return matrix(QQ, 0, 0)

        degs = {g.degree() for g in self.gens}
        if len(degs) > 1:
            raise ValueError(
                'image_lambda requires generators of a single degree, got '
                f'degrees {sorted(degs)}; split the module with '
                'generators_by_degree() first'
            )
        k = degs.pop()
        Sk1_list = homogeneous_exponents(k + 1, n)
        Sk1_dic = {e: i for i, e in enumerate(Sk1_list)}

        L = {}
        num = 0
        for u in self.gens:
            for j in range(n):
                for i in range(n):
                    for e, c in u[i].dict().items():
                        e = _exponent_tuple(e)
                        le = e[:j] + (e[j] + 1,) + e[j + 1:n]
                        L[Sk1_dic[le]*n + i, num] = c
                num += 1

        field = self.gens[0].S.base_ring()
        return matrix(field, len(Sk1_dic)*n, len(self.gens)*n, L)

    def differential_kernel(self, operator):
        r"""
        Restrict a linear operator to the span over the coefficient field.

        INPUT:

        - ``operator`` -- callable taking one field to a scalar polynomial
          or a :class:`VectorField` of fixed positive length over the
          input ring. It must be linear over the coefficient field.

        OUTPUT:

        A :class:`VectorFieldModule` spanning the kernel. If the input
        fields form a basis, so do the returned fields. For a redundant
        list, use :meth:`vector_basis` to discard dependencies.

        EXAMPLES:

        Select fields tangent to the level sets of `x^2+y^2`::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule(matrix.identity(S, 2).rows())
            sage: linear = M.graded_component(1)
            sage: K = linear.differential_kernel(lambda F: x*F[0] + y*F[1])
            sage: len(K), K[0].divergence()
            (1, 0)
        """
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        images = [operator(g) for g in self.gens]
        vectors = VectorFieldModule([
            image if isinstance(image, VectorField) else VectorField([S(image)], S)
            for image in images
        ])
        n_comp = len(vectors[0])
        if not n_comp or any(len(v) != n_comp for v in vectors):
            raise ValueError('operator outputs must have a fixed positive number of components')
        exponents = sorted({_exponent_tuple(e) for v in vectors for p in v for e in p.dict()})
        if not exponents:
            return VectorFieldModule(list(self.gens))
        rows = {e: i for i, e in enumerate(exponents)}
        coefficients = vectors.flatten_coefficients(rows, n=n_comp)
        return VectorFieldModule([
            sum(a * g for a, g in zip(row, self.gens))
            for row in coefficients.right_kernel().basis()
        ])

    def divergence_free(self):
        r"""
        Return the kernel of divergence on the span over the base field.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, 0], [0, y]])
            sage: M.divergence_free().coefficient_matrix()
            [ x -y]
        """
        return self.differential_kernel(VectorField.divergence)

    def curl_free(self):
        r"""
        Return the kernel of scalar curl on the span over the base field.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[y, 0], [0, x]])
            sage: M.curl_free().coefficient_matrix()
            [y x]
        """
        return self.differential_kernel(VectorField.curl)

    def harmonic(self):
        r"""
        Return the kernel of the componentwise Laplacian over the base field.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y> = PolynomialRing(QQ)
            sage: M = VectorFieldModule(matrix.identity(S, 2).rows())
            sage: len(M.graded_component(2).harmonic())
            4
        """
        if not self.gens:
            return VectorFieldModule([])
        return self.differential_kernel(VectorField.laplacian)

    def affine_basis(self):
        r"""
        Return a vector-space basis on the final coordinate chart.

        Project every homogeneous generator using
        :meth:`VectorField.dehomogenize` and extract a basis. For input
        fields already having one fewer component than variables, only
        the basis selection is needed.

        EXAMPLES::

            sage: from hyperplane_arrangements import VectorFieldModule
            sage: S.<x,y,t> = PolynomialRing(QQ)
            sage: M = VectorFieldModule([[x, y, t], [t, 0, 0], [0, t, 0]])
            sage: M.affine_basis().coefficient_matrix()
            [1 0]
            [0 1]
        """
        if not self.gens:
            return VectorFieldModule([])
        n = self.gens[0].S.ngens()
        if all(len(g) == n - 1 for g in self.gens):
            return self.vector_basis()
        return VectorFieldModule(g.dehomogenize() for g in self.gens).vector_basis()
