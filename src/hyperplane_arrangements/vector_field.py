import numpy as np
from sage.structure.sage_object import SageObject
from sage.modules.free_module_element import vector
from sage.matrix.constructor import matrix
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.ideal import Ideal
from sage.matrix.args import MatrixArgs
from sage.rings.rational_field import QQ
from sage.all import diff
from .utils import sk_expo, exponent_to_polynomial

class VectorField(SageObject):
    """
    A class representing a polynomial vector field.
    """
    def __init__(self, u, S=None):
        r"""
        Initialize the object.
        """
        from sage.structure.element import Vector
        self._u = u if isinstance(u, Vector) else vector(u)
        self.S = S if S is not None else self._u.parent().base_ring()

    @property
    def v(self):
        r"""
        Return the v by delegating to Sage's native HyperplaneArrangements.

        OUTPUT:

        - Relies on the native Sage implementation output.
        """
        return self._u

    def __len__(self):
        r"""
        Standard Python `__len__` method.
        """
        return len(self._u)

    def __getitem__(self, item):
        r"""
        Standard Python `__getitem__` method.
        """
        return self._u[item]

    def __iter__(self):
        r"""
        Standard Python `__iter__` method.
        """
        return iter(self._u)

    def __getattr__(self, name):
        """Delegate missing attributes to underlying vector.

        Dunder and private names are *not* delegated: ``__getattr__`` is also
        consulted before ``self._u`` exists (during ``copy``/``deepcopy`` and
        unpickling), and delegating ``_u`` itself would recurse forever.
        """
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._u, name)

    def __add__(self, other):
        r"""
        Standard Python `__add__` method.
        """
        if isinstance(other, VectorField):
            return VectorField(self._u + other._u, self.S)
        return VectorField(self._u + other, self.S)

    def __radd__(self, other):
        r"""
        Standard Python `__radd__` method.
        """
        return self + other

    def __sub__(self, other):
        r"""
        Standard Python `__sub__` method.
        """
        if isinstance(other, VectorField):
            return VectorField(self._u - other._u, self.S)
        return VectorField(self._u - other, self.S)

    def __mul__(self, other):
        # Scalar multiplication
        r"""
        Standard Python `__mul__` method.
        """
        return VectorField(self._u * other, self.S)

    def __rmul__(self, other):
        r"""
        Standard Python `__rmul__` method.
        """
        return VectorField(other * self._u, self.S)

    def __truediv__(self, other):
        r"""
        Standard Python `__truediv__` method.
        """
        return VectorField(self._u / other, self.S)

    def _repr_(self):
        r"""
        Internal helper method `_repr_`.
        """
        return repr(self._u)

    def _latex_(self):
        r"""
        Internal helper method `_latex_`.
        """
        from sage.misc.latex import latex
        return latex(self._u)

    def degree(self):
        r"""
        Return the degree of the vector field.
        """
        return max(m.degree() for m in self._u)

    def divergence(self):
        """Compute divergence of vector field."""
        v = self.S.gens()
        n_spatial = min(len(self._u), len(v))
        return sum(diff(self._u[i], v[i]) for i in range(n_spatial))

    def curl(self):
        """Compute rotation of 2D vector field."""
        v = self.S.gens()
        if len(self._u) < 2 or len(v) < 2:
            raise NotImplementedError("Rotation requires at least two coordinates")
        return diff(self._u[1], v[0]) - diff(self._u[0], v[1])

    def laplacian(self):
        """Compute Laplacian of vector field (∇²u)."""
        v = self.S.gens()
        n_spatial = min(len(self._u), len(v))
        data = [sum(diff(diff(self._u[j], v[i]), v[i]) for i in range(n_spatial))
                for j in range(len(self._u))]
        return VectorField(data, self.S)

    def to_derivative(self):
        """Convert vector representation to partial derivatives."""
        K = self.S.base_ring()
        variables = self.S.gens()

        PD = PolynomialRing(K, 'd', len(variables))
        FM = PolynomialRing(K, list(variables) + list(PD.gens()))
        derivatives = FM.gens()[len(variables):]

        return sum(self._u[j] * derivatives[j] for j in range(len(variables)))

    @classmethod
    def from_derivative(cls, expr):
        """Convert partial derivatives to vector representation."""
        gens = expr.parent().gens()
        mid = len(gens) // 2
        derivatives = gens[mid:]

        result = []
        for i, _ in enumerate(derivatives):
            substitutions = {d: 0 for d in derivatives}
            substitutions[derivatives[i]] = 1
            result.append(expr.subs(substitutions))

        return cls(result)


class VectorFieldModule(SageObject):
    """
    A class representing a module of vector fields.
    """
    def __init__(self, generators):
        r"""
        Initialize the object.
        """
        self.gens = [g if isinstance(g, VectorField) else VectorField(g) for g in generators]

    def __iter__(self):
        r"""
        Standard Python `__iter__` method.
        """
        return iter(self.gens)

    def __len__(self):
        r"""
        Standard Python `__len__` method.
        """
        return len(self.gens)

    def __getitem__(self, item):
        r"""
        Standard Python `__getitem__` method.
        """
        if isinstance(item, slice):
            return VectorFieldModule(self.gens[item])
        return self.gens[item]

    def _repr_(self):
        r"""
        Internal helper method `_repr_`.
        """
        return f"Module of Vector Fields with {len(self.gens)} generators"

    def degrees(self):
        """Return the sorted degree sequence of the derivations."""
        return sorted([g.degree() for g in self.gens])

    def is_independent(self):
        """Check S-linear independence via Saito's criterion."""
        return self.check_saito_criterion().det() != 0

    def check_saito_criterion(self):
        """Return the matrix used in Saito's criterion for freeness."""
        assert len(self.gens) > 0 and len(self.gens[0]) == len(self.gens)
        M = matrix([g.v for g in self.gens])
        return M

    def vector_basis(self):
        """Extract a vector-space basis from the generators."""
        if not self.gens:
            return VectorFieldModule([])
        n_vars = len(self.gens[0].v.base_ring().gens())
        n_comp = len(self.gens[0])
        maxdeg = self.degrees()[-1]
        if maxdeg < 0:  # every generator is the zero field
            return VectorFieldModule([])
        Sk_list = []
        for k in range(maxdeg + 1):
            Sk_list.extend(sk_expo(k, n_vars))
        Sk_dic = {e: i for i, e in enumerate(Sk_list)}
        if len(Sk_dic) == 0:
            return VectorFieldModule([])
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
                uu = u[i] if nn > 1 else u
                try:
                    for e, c in uu.dict().items():
                        L[Sk_dic[tuple(e[:ngens])]*nn + i, j] = c
                except (KeyError, AttributeError):
                    pass

        return MatrixArgs(QQ, len(Sk_dic)*nn, len(self.gens), entries=L).matrix()

    def graded_component(self, deg):
        """Compute the graded component of target degree.

        Each generator ``u`` of degree ``d <= deg`` is multiplied by every
        monomial of degree ``deg - d``; the span of the results is then reduced
        to a basis.  Note that the degree must be read off each generator
        individually -- :meth:`degrees` returns the *sorted* degree sequence,
        which need not line up with the order of :attr:`gens`.
        """
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        v = S.gens()

        result = []
        for u in self.gens:
            d = u.degree()
            if d <= deg:
                monoms = [exponent_to_polynomial(L, v) for L in sk_expo(deg - d, len(v))]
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
        """Find minimal set of homogeneous generators."""
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        v = S.gens()
        K = S.base_ring()
        PD = PolynomialRing(K, 'd', len(v))
        FM = PolynomialRing(K, list(v) + list(PD.gens()))
        d = FM.gens()[len(v):]

        sorted_gens = sorted(self.gens, key=lambda x: x.degree())

        r = [d[i]*d[j] for i in range(len(v)) for j in range(i, len(v))]

        MG = []
        MG_index = []
        I = Ideal(*r, *MG)

        for i, g in enumerate(sorted_gens):
            g_d = g.to_derivative()
            if g_d not in I:
                MG.append(g_d)
                MG_index.append(i)
                I = Ideal(*r, *MG)

        return VectorFieldModule([sorted_gens[i] for i in MG_index])

    def image_lambda(self, n):
        r"""Matrix of the multiplication maps ``lambda_j: u \mapsto x_j u``.

        The generators must all be homogeneous of the same degree ``k``: the
        target is indexed by the monomials of degree exactly ``k + 1``, so that
        the result lines up with ``flatten_coefficients(sk_expo(k + 1, n))``.
        This is the contract :meth:`~arrangement.HyperplaneArrangement.compute_basis_linear`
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
        Sk1_list = sk_expo(k + 1, n)
        Sk1_dic = {e: i for i, e in enumerate(Sk1_list)}
        eye = np.eye(n, dtype=int)

        L = {}
        num = 0
        for u in self.gens:
            for j in range(n):
                for i in range(n):
                    for e, c in u[i].dict().items():
                        le = tuple(np.array(e[:n]) + eye[j])
                        L[Sk1_dic[le]*n + i, num] = c
                num += 1

        return MatrixArgs(QQ, len(Sk1_dic)*n, len(self.gens)*n, entries=L).matrix()

    def _differential_free(self, op, n_comp):
        r"""Return the submodule on which the differential operator ``op`` vanishes.

        ``op`` maps a generator to either a scalar (``n_comp == 1``, e.g.
        divergence or curl in the plane) or to an ``n_comp``-component vector
        field (e.g. the Laplacian).  Its images are flattened into a coefficient
        matrix whose right kernel gives the coefficient vectors of the
        annihilated combinations of the generators.
        """
        if not self.gens:
            return VectorFieldModule([])

        C = [op(u) for u in self.gens]

        S = self.gens[0].S
        n = len(S.gens())
        if n_comp == 1:
            maxdeg = max(c.degree() if hasattr(c, 'degree') else 0 for c in C)
        else:
            maxdeg = max(c.degree() for c in C)

        if maxdeg < 0:
            # ``op`` annihilates every generator, so the whole module qualifies.
            return VectorFieldModule(list(self.gens))

        Sk_list = []
        for k in range(maxdeg + 1):
            Sk_list.extend(sk_expo(k, n))
        Sk_dic = {e: i for i, e in enumerate(Sk_list)}

        MD = self._flatten_scalars(C, Sk_dic, n_comp) if n_comp == 1 else VectorFieldModule(C).flatten_coefficients(Sk_dic, n=n_comp)

        ker = MD.right_kernel().matrix()
        return VectorFieldModule([sum(a[i]*self.gens[i] for i in range(len(self.gens))) for a in ker])

    def _flatten_scalars(self, C, Sk_dic, n_comp):
        r"""
        Internal helper method `_flatten_scalars`.
        """
        ngens = len(next(iter(Sk_dic)))
        L = {}
        for j, u in enumerate(C):
            try:
                for e, c in u.dict().items():
                    L[Sk_dic[tuple(e[:ngens])], j] = c
            except (KeyError, AttributeError):
                pass
        return MatrixArgs(QQ, len(Sk_dic), len(C), entries=L).matrix()

    def divergence_free(self):
        r"""
        Return the submodule of divergence-free vector fields.
        """
        return self._differential_free(lambda u: u.divergence(), 1)

    def rotation_free(self):
        r"""
        Return the submodule of curl-free (irrotational) vector fields.

        Alias of the mathematical operator :meth:`VectorField.curl`; the name is
        kept for backward compatibility with the notebooks.
        """
        return self._differential_free(lambda u: u.curl(), 1)

    #: ``curl_free`` reads better next to :meth:`VectorField.curl`.
    curl_free = rotation_free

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
        return self._differential_free(lambda u: u.laplacian(), len(self.gens[0]))

    def dehomogenize(self):
        """
        Eliminate the last entry by subtracting Euler vector field.
        """
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        n = len(S.gens())
        v1 = S.gens()
        from sage.modules.free_module_element import vector
        euler_v = vector(v1)

        dehom_gens = []
        for g in self.gens:
            gv = g.v
            comp = gv - (gv[n - 1] // v1[n - 1]) * euler_v
            ans_sub = comp.subs({v1[n - 1]: 1})
            dehom_gens.append(VectorField(ans_sub, S))

        return VectorFieldModule(dehom_gens)

    def affine_basis(self):
        """
        Return an affine-chart basis suitable for planar reconstruction.
        """
        if not self.gens:
            return VectorFieldModule([])

        S = self.gens[0].S
        n = len(S.gens())

        from sage.modules.free_module_element import vector
        if len(self.gens[0]) == n - 1:
            affine_fields = self
        else:
            affine_fields = VectorFieldModule([vector(g.v[:n - 1]) for g in self.dehomogenize().gens])

        return affine_fields.vector_basis()

    def fit(self, A, Obs, verbose=True):
        """Fit vector fields to observations."""
        from .fit import fit_vf as _fit_vf
        return _fit_vf(A, Obs, self, verbose=verbose)

    def fit_vorticity(self, A, Obs, verbose=True):
        """Fit vector fields to vorticity observations."""
        from .fit import fit_vorticity as _fit_vorticity
        return _fit_vorticity(A, Obs, self, verbose=verbose)
