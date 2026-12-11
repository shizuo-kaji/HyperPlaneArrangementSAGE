from operator import index

import numpy as np
from sage.structure.sage_object import SageObject
from sage.modules.free_module_element import vector
from sage.matrix.constructor import matrix
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.all import diff
from .field_tools import coefficient_table, evaluate_affine_field, evaluate_terms
from .utils import homogeneous_exponents, exponent_to_polynomial

class VectorField(SageObject):
    """Polynomial components of a derivation. The Sage coefficient vector is `v`."""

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
        """Maximum degree of a component, or -1 for an empty field."""
        return max((p.degree() for p in self.v), default=-1)

    def dehomogenize(self):
        """Project to the chart t=1, with t the final homogeneous coordinate."""
        variables = self.S.gens()
        if len(self) != len(variables) or not variables:
            raise ValueError('expected one component per homogeneous coordinate')
        chart = {variables[-1]: self.S.one()}
        last = self[-1].subs(chart)
        return VectorField(vector(self.S, [f.subs(chart) - x*last
                                          for f, x in zip(self.v[:-1], variables)]))

    def divergence(self):
        """Compute divergence of vector field."""
        v = self.S.gens()
        n_spatial = min(len(self.v), len(v))
        return sum(diff(self.v[i], v[i]) for i in range(n_spatial))

    def curl(self):
        """Compute rotation of 2D vector field."""
        v = self.S.gens()
        if len(self.v) < 2 or len(v) < 2:
            raise NotImplementedError("Rotation requires at least two coordinates")
        return diff(self.v[1], v[0]) - diff(self.v[0], v[1])

    def laplacian(self):
        """Compute Laplacian of vector field (∇²u)."""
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
        """Evaluate this vector field numerically at one point or an array of points."""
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
        """Evaluate the planar scalar curl ``dv/dx - du/dy`` numerically at ``points``."""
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
        """Encode the components as coefficients of formal derivative symbols."""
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
        """Decode a first-order expression into a field over its coordinate ring.

        Symbols from :meth:`to_derivative` specify the component count, even
        for a deconed or zero field. Supply ``S`` to select an explicit
        coordinate ring or to decode custom derivative names.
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
    """
    A class representing a module of vector fields.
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
        """Return the sorted degree sequence of the derivations."""
        return sorted(g.degree() for g in self.gens)

    def coefficient_matrix(self):
        """Matrix over the polynomial ring, with one row per generator."""
        return matrix([g.v for g in self.gens])

    def is_independent(self):
        """Whether the generators are linearly independent over the polynomial ring."""
        return self.coefficient_matrix().rank() == len(self)

    def vector_basis(self):
        """Extract a vector-space basis from the generators."""
        if not self.gens:
            return VectorFieldModule([])
        n_comp = len(self.gens[0])
        exponents = {tuple(e) for field in self.gens for p in field for e in p.dict()}
        if not exponents:
            return VectorFieldModule([])
        Sk_dic = {e: i for i, e in enumerate(sorted(exponents))}
        V1 = self.flatten_coefficients(Sk_dic, n=n_comp)
        return VectorFieldModule([self.gens[i] for i in V1.pivots()])

    def flatten_coefficients(self, Sk_dic, n=0):
        """Convert elements to flattened vectors based on degrees."""
        if not self.gens:
            raise ValueError("Input list cannot be empty")

        ngens = len(next(iter(Sk_dic)))
        nn = ngens if n == 0 else n

        L = {}
        for j, u in enumerate(self.gens):
            for i in range(nn):
                for e, c in u[i].dict().items():
                    row = Sk_dic.get(tuple(e[:ngens]))
                    if row is not None:
                        L[row * nn + i, j] = c

        field = self.gens[0].S.base_ring()
        return matrix(field, len(Sk_dic) * nn, len(self.gens), L)

    def graded_component(self, degree):
        """Compute the graded component of target degree.

        Each generator ``u`` of degree ``d <= degree`` is multiplied by every
        monomial of degree ``degree - d``; the span of the results is then reduced
        to a basis.  Note that the degree must be read off each generator
        individually -- :meth:`degrees` returns the *sorted* degree sequence,
        which need not line up with the order of :attr:`gens`.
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
        """Arrange generators with respect to degrees."""
        result = {}
        for gen in self.gens:
            result.setdefault(gen.degree(), []).append(gen)
        return result

    def minimal_generating_set(self):
        """Select a minimal subset of homogeneous module generators."""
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
        r"""Matrix of the multiplication maps ``lambda_j: u \mapsto x_j u``.

        The generators must all be homogeneous of the same degree ``k``: the
        target is indexed by the monomials of degree exactly ``k + 1``, so that
        the result lines up with ``flatten_coefficients(homogeneous_exponents(k + 1, n))``.
        This is the contract ``HyperplaneArrangement._minimal_generators_linear``
        relies on when it augments the two matrices.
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
                        le = tuple(e[:j]) + (e[j] + 1,) + tuple(e[j + 1:n])
                        L[Sk1_dic[le]*n + i, num] = c
                num += 1

        field = self.gens[0].S.base_ring()
        return matrix(field, len(Sk1_dic)*n, len(self.gens)*n, L)

    def differential_kernel(self, operator):
        """Kernel of a linear operator on the vector-space span of these fields.

        The operator evaluates a field to a scalar polynomial or a VectorField
        of polynomial components, all in the input ring. Polynomial coefficients
        in the differential operator are allowed.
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
        exponents = sorted({tuple(e) for v in vectors for p in v for e in p.dict()})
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
        Return the submodule of divergence-free vector fields.
        """
        return self.differential_kernel(VectorField.divergence)

    def curl_free(self):
        """Kernel of the scalar planar curl on the span of the generators."""
        return self.differential_kernel(VectorField.curl)

    def harmonic(self):
        r"""
        Return the submodule of componentwise harmonic vector fields.

        The Laplacian is a vector, so the constraint has as many rows as the
        generators have components -- ``ell`` for an affine basis, ``ell + 1``
        for the homogeneous generators of ``D(A)``.  Reading that off the
        generators themselves keeps the method correct in both settings.
        """
        if not self.gens:
            return VectorFieldModule([])
        return self.differential_kernel(VectorField.laplacian)

    def affine_basis(self):
        """A vector-space basis on the chart with final coordinate equal to one."""
        if not self.gens:
            return VectorFieldModule([])
        n = self.gens[0].S.ngens()
        if all(len(g) == n - 1 for g in self.gens):
            return self.vector_basis()
        return VectorFieldModule(g.dehomogenize() for g in self.gens).vector_basis()
