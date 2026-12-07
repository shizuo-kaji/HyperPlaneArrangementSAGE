"""Sage utilities for logarithmic vector fields on hyperplane arrangements."""
import itertools
import warnings
from operator import index
from copy import copy
from typing import List, Tuple, Union, Optional


from sage.structure.sage_object import SageObject
from sage.misc.cachefunc import cached_method
from sage.rings.integer_ring import ZZ
from sage.rings.integer import Integer
from sage.rings.rational_field import QQ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.matrix.constructor import matrix, zero_matrix
from sage.modules.free_module_element import vector
from sage.functions.other import binomial
from sage.libs.singular.function_factory import singular_function, lib as singular_lib
from sage.structure.element import Vector
from sage.structure.sequence import Sequence

from sage.misc.misc_c import prod

from .utils import (
    minbase,
    is_distinct_planes,
    remove_duplicate_planes,
    sk_expo,
    coef_map,
)
from .vector_field import VectorField, VectorFieldModule

singular_lib('presolve.lib')
syz = singular_function("syz")

class HyperplaneArrangement(SageObject):
    """A central arrangement specified by its normal rows over a field."""

    def __init__(self, mat, *, multiplicity=None, base_field=QQ, coordinate_ring=None):
        self.mat = copy(mat) if hasattr(mat, 'nrows') else matrix(base_field, mat)
        self.K = self.mat.base_ring()
        if not self.K.is_field():
            raise ValueError("The base ring must be a field.")
        if not is_distinct_planes(self.mat):
            raise ValueError('the given arrangement contains zero normals or duplicated planes')
        self.mat.set_immutable()
        self.num_planes, self.n = self.mat.dimensions()
        self.S = PolynomialRing(self.K, 'x', self.n) if coordinate_ring is None else coordinate_ring
        if self.S.ngens() != self.n or self.S.base_ring() != self.K:
            raise ValueError('coordinate ring must match the field and ambient dimension')
        self.v = self.S.gens()
        self.multiplicity = None if multiplicity is None else [index(m) for m in multiplicity]
        if self.multiplicity is not None and (
                len(self.multiplicity) != self.num_planes or any(m < 0 for m in self.multiplicity)):
            raise ValueError('provide one nonnegative multiplicity per hyperplane')
        self.Q = prod(self.linear_forms(), self.S.one())

    @classmethod
    def from_polynomial(cls, polynomial):
        """Construct from a nonzero product of homogeneous linear factors.

        Repeated factors supply the multiplicities. Q is the reduced defining
        polynomial, with the original scalar factor and coordinate names.
        """
        ring = polynomial.parent()
        if isinstance(ring, PolynomialRing_generic):
            ring = PolynomialRing(ring.base_ring(), 1, names=ring.variable_names())
            polynomial = ring(polynomial(ring.gen()))
        if not polynomial:
            raise ValueError('the defining polynomial must be nonzero')
        if not ring.base_ring().is_field():
            raise ValueError('the base ring must be a field')
        factors = []
        if not polynomial.is_constant():
            factors = [(polynomial, 1)] if polynomial.degree() == 1 else polynomial.factor()
        rows, powers = [], []
        reduced = polynomial
        for form, power in factors:
            if form.degree() != 1 or form.constant_coefficient() != 0:
                raise ValueError('a central arrangement requires homogeneous linear factors')
            rows.append([form.derivative(x) for x in ring.gens()])
            powers.append(int(power))
            if power > 1:
                reduced //= form**(power - 1)
        normals = matrix(ring.base_ring(), len(rows), ring.ngens(), rows)
        result = cls(normals, coordinate_ring=ring,
                     multiplicity=powers if any(m > 1 for m in powers) else None)
        result.Q = reduced
        return result

    @classmethod
    def cone(cls, normals, offsets_by_dir, *, base_field=QQ):
        """Cone the equations a·x=c by adjoining a final variable t.

        The first hyperplane is t=0. Subsequent rows are (a, -c), with
        coincident hyperplanes counted once. A zero-row Sage matrix retains
        the ambient dimension of an empty affine arrangement.
        """
        from .affine import _equations
        rows = _equations(normals, offsets_by_dir, base_field)
        infinity = matrix(base_field, [[0] * (rows.ncols() - 1) + [1]])
        return cls(infinity.stack(rows))

    def n_regions(self, base_field=None):
        """Number of real chambers given by Zaslavsky's formula."""
        K = self.K if base_field is None else base_field
        if K.characteristic() != 0:
            raise TypeError('base field must have characteristic zero')
        if K != self.K and self.num_planes:
            return int(self.to_sage(base_field=K).n_regions())
        return int((-1)**self.n * self.characteristic_polynomial()(-1))

    @cached_method
    def to_sage(self, base_field=None):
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
        normals = self.mat if K == self.K else self.mat.change_ring(K)
        planes = [sum(a * x for a, x in zip(row, gens) if a) for row in normals.rows()]
        if not planes:
            return Hs()
        return Hs(planes)

    
    @cached_method
    def poincare_polynomial(self):
        r"""Poincaré polynomial $(-x)^n \chi_A(-1/x)$ in Sage's QQ[x]."""
        chi = self.characteristic_polynomial()
        return PolynomialRing(QQ, 'x')([(-1)**k * chi[self.n - k] for k in range(self.n + 1)])

    def n_bounded_regions(self):
        """Count relatively bounded chambers of a central arrangement.

        Modulo the common lineality space, chambers of a nonempty central
        arrangement are positive-dimensional cones. For the empty arrangement
        the quotient consists of one point.
        """
        if self.K.characteristic() != 0:
            raise TypeError('base field must have characteristic zero')
        return int(self.num_planes == 0)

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
        return self.S.ideal([self.Q.derivative(x) for x in self.v])

    @cached_method
    def syz(self):
        r"""
        Return the syzygy module of the Jacobian ideal.
        """
        M = self.S ** self.n
        if not self.num_planes:
            return M.submodule(M.gens())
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
        if not self.num_planes:
            return VectorFieldModule(matrix.identity(self.S, self.n).rows())
        if self.K.characteristic() and self.num_planes % self.K.characteristic() == 0:
            # Euler(Q) = m Q vanishes in this field. Split along a defining
            # hyperplane and compute its horizontal complement directly.
            return self._facet_generators()
        gens = [self.euler()] + [self.euler_complement(u)
                                 for u in minbase(self.jacob_I().syzygy_module()) if u]
        return VectorFieldModule(gens)

    def _facet_generators(self):
        """Euler and generators horizontal along the first wall, in any characteristic."""
        constraints = [(i, form if i else self.S.zero()) for i, form in enumerate(self.linear_forms())]
        return VectorFieldModule([self.euler(), *self._facet_kernel(constraints)])

    def _facet_kernel(self, constraints):
        """Rows v with normal_i · v divisible by the indicated facet power (zero means equality)."""
        indices = [i for i, _ in constraints]
        target = self.S ** len(indices)
        columns = [target(col) for col in self.mat.matrix_from_rows(indices).columns()]
        columns.extend(power * target.gen(j) for j, (_, power) in enumerate(constraints) if power)
        projected = [vector(self.S, rel[:self.n]) for rel in syz(Sequence(columns))]
        return minbase([row for row in projected if row]) if any(projected) else []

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
        gens = self.minimal_generators()
        return gens[1:] if self.num_planes else gens

    @cached_method
    def vf_dimension(self, k):
        r"""
        Compute the vector field dimension at a given degree.

        INPUT:

        - ``k`` -- Integer degree.

        OUTPUT:

        - The dimension of the vector field module at degree ``k``.
        """
        if not self.num_planes:
            return 0 if self.n == 0 or k < 0 else self.n * binomial(k + self.n - 1, self.n - 1)
        if self.K.characteristic() and self.num_planes % self.K.characteristic() == 0:
            return len(self.tangential_generators().graded_component(k))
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

        - The sorted list of generator degrees.

        EXAMPLES::

        sage: from hyperplane_arrangements.arrangement import HyperplaneArrangement
        sage: A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        sage: A.degrees()
        [1, 1, 1]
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
        return [sum(self.mat[i, j]*self.v[j] for j in range(self.n)) for i in range(self.mat.nrows())]

    def is_in_DA(self, gv):
        r"""
        Check if a given vector field is in D(A).

        INPUT:

        - ``gv`` -- The vector field to check.

        OUTPUT:

        - ``True`` if it belongs to D(A), ``False`` otherwise.
        """
        if len(gv) != self.n:
            raise ValueError(f'expected {self.n} vector components')
        components = vector(self.S, list(gv))
        return all(form.divides(value) for form, value in
                   zip(self.linear_forms(), self.mat * components))

    def compute_multi_minimal_generators(self):
        r"""
        Compute minimal generators for a multi-arrangement.

        OUTPUT:

        - A :class:`VectorFieldModule` containing the minimal generators.
        """
        if self.multiplicity is None:
            return self.minimal_generators()
        if not any(self.multiplicity):
            return VectorFieldModule(matrix.identity(self.S, self.n).rows())
        constraints = [(i, alpha**m) for i, (alpha, m) in
                       enumerate(zip(self.linear_forms(), self.multiplicity)) if m]
        return VectorFieldModule(self._facet_kernel(constraints))

    @cached_method
    def free_resolution(self):
        r"""
        Compute the graded free resolution of D(A).

        In ambient dimension zero, the ring and the zero module are
        concentrated in degree zero, so the ordinary zero resolution suffices.
        """
        if not self.n:
            from sage.homology.free_resolution import FreeResolution
            return FreeResolution(matrix(self.S, 0, 0))
        M = self.S ** self.n
        return M.submodule([g.v for g in self.minimal_generators()]).graded_free_resolution()

    def euler_complement(self, g, alpha=None):
        r"""
        Return the complement of the Euler vector field.
        """
        if alpha is None:
            ag = self.v[-1]
        elif isinstance(alpha, Vector):  # alpha as a covector
            ag = self.euler().v.dot_product(alpha)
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
        H = self.mat.row(ind_or_H) if isinstance(ind_or_H, (int, Integer)) else vector(self.K, ind_or_H)
        if len(H) != self.n or not H:
            raise ValueError('the restricting hyperplane must have a nonzero ambient normal')
        pivot = next(j for j, value in enumerate(H) if value)
        keep = [j for j in range(self.n) if j != pivot]
        rows = [[H[pivot] * a[j] - a[pivot] * H[j] for j in keep] for a in self.mat.rows()]
        restricted, counts = remove_duplicate_planes(matrix(self.K, self.num_planes, len(keep), rows))
        if self.K is QQ:
            from .chambers import normalize_normal
            rows = [normalize_normal(row) for row in restricted.rows()]
            restricted = matrix(self.K, len(rows), len(keep), rows)
        return HyperplaneArrangement(restricted, multiplicity=counts)

    def search_restriction(self, hyperplane=0, *, max_seed_radius=6):
        """Search for an affine configuration with this multirestriction.

        The returned cone realizes the search result. In higher dimensions
        the greedy search gives an upper bound on the unrestricted minimum.
        """
        from .affine import RestrictionSearchResult
        from .minimal_region_nd import SolutionND, solve_minimal_nd

        restriction = self.restriction(hyperplane)
        if restriction.num_planes:
            solution = solve_minimal_nd(restriction.mat.rows(), restriction.multiplicity,
                                        max_seed_radius=max_seed_radius)
            normals = solution.normals
        else:
            solution = SolutionND(1, (), ())
            normals = restriction.mat
        cone = self.cone(normals, solution.offsets_by_dir, base_field=self.K)
        return RestrictionSearchResult(solution, cone, self.n_regions() == 2 * solution.regions)

    def localisation(self, L):
        """Subarrangement on the hyperplanes containing the intersection of L."""
        _, carriers = self.flat_closure(L)
        return self.subarrangement(carriers)

    def deletion(self, L):
        r"""
        Return the deletion of the arrangement by the given rows.

        INPUT:

        - ``L`` -- Indices of the hyperplanes to delete.
        """
        removed = set(self._coerce_hyperplane_indices(L))
        return self.subarrangement(i for i in range(self.num_planes) if i not in removed)

    def _coerce_hyperplane_indices(self, subset) -> Tuple[int, ...]:
        """Validate row labels and return the distinct labels in original row order."""
        try:
            indices = (index(subset),)
        except TypeError:
            indices = tuple(index(i) for i in subset)
        if any(i < 0 or i >= self.num_planes for i in indices):
            raise IndexError(f'hyperplane index out of range for {self.num_planes} planes')
        return tuple(sorted(set(indices)))

    def subarrangement(self, indices):
        """Select hyperplanes by row index, preserving order, coordinates and multiplicities."""
        rows = self._coerce_hyperplane_indices(indices)
        multiplicity = None if self.multiplicity is None else [self.multiplicity[i] for i in rows]
        return HyperplaneArrangement(self.mat.matrix_from_rows(rows), multiplicity=multiplicity,
                                     coordinate_ring=self.S)

    @cached_method
    def _row_matroid(self):
        """Linear matroid on the original row indices, including their order."""
        from sage.matroids.constructor import Matroid
        return Matroid(matrix=self.mat.transpose(), groundset=range(self.num_planes))

    def flat_closure(self, indices) -> Tuple[int, Tuple[int, ...]]:
        r"""Rank and carriers of the flat cut out by the hyperplanes ``indices``.

        Returns ``(r, J)``: ``r`` is the rank of the rows ``indices`` (the
        codimension of their intersection ``X``) and ``J`` lists, in order, every
        hyperplane of the arrangement containing ``X`` -- exactly those whose
        normal lies in the row space of ``indices``.  The empty set gives
        ``(0, ())``.
        """
        rows = self._coerce_hyperplane_indices(indices)
        M = self._row_matroid()
        return M.rank(rows), tuple(sorted(M.closure(rows)))

    def _resolve_closure_rank(self, k: Optional[int]) -> int:
        """Default the closure rank to n - 1 and validate it."""
        if k is None:
            k = max(0, self.n - 1)
        k = index(k)
        if k < 0:
            raise ValueError('k must be a non-negative integer')
        return k

    def constructive_closure(self, subset, *, k: Optional[int] = None) -> Tuple[int, ...]:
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
        rows = self._coerce_hyperplane_indices(subset)
        if k <= 1 or len(rows) < k:
            return rows
        M = self._row_matroid()
        if M.rank(rows) < k:
            return rows
        # Once the set spans at least k dimensions, every independent subset
        # of size < k extends inside it to size k. Hence Sage's k-closure
        # agrees with closure under our rank-exactly-k flats.
        if k == M.rank():
            return tuple(range(self.num_planes))
        return tuple(sorted(M.k_closure(rows, k)))

    def constructively_generates(self, subset, k: Optional[int] = None) -> bool:
        r"""Whether ``subset`` constructively generates the full arrangement (``L_k``)."""
        return len(self.constructive_closure(subset, k=k)) == self.num_planes

    def minimal_constructive_subset(self, *, max_size: Optional[int] = None,
                                    k: Optional[int] = None) -> Tuple[int, ...]:
        r"""Original row indices of a smallest seed whose rank-``k`` closure is the arrangement."""
        k = self._resolve_closure_rank(k)
        full_indices = tuple(range(self.num_planes))
        M = self._row_matroid()
        rank = M.rank()
        upper = self.num_planes if max_size is None else min(index(max_size), self.num_planes)
        mandatory = set(full_indices)
        if 1 < k <= rank and upper >= rank:
            if k == rank:
                # The first spanning basis in lexicographic order.
                basis = []
                for i in full_indices:
                    if M.is_independent(basis + [i]):
                        basis.append(i)
                return tuple(basis)
            # Only a rank-k flat with more than k carriers can add a plane.
            # Every carrier outside such flats must be in the initial subset.
            for flat in M.flats(k):
                if len(flat) > k:
                    mandatory.difference_update(flat)

        optional = tuple(i for i in full_indices if i not in mandatory)
        # Every constructive step stays in the linear span of the seed set.
        for size in range(max(rank, len(mandatory)), upper + 1):
            for extra in itertools.combinations(optional, size - len(mandatory)):
                subset = tuple(sorted(mandatory.union(extra)))
                if size == self.num_planes or self.constructively_generates(subset, k=k):
                    return subset

        raise ValueError(f'no constructively generating subset found up to size {upper}.')

    def s_invariant(self, k: Optional[int] = None, max_size: Optional[int] = None) -> int:
        r"""Return ``s_k(A)``: the minimum size of a subset generating ``A`` under the
        ``L_k`` constructive closure.

        ``s(A)`` of ``doc/minimumregion_conjecture.tex`` is ``s_2(A)`` -- call
        ``A.s_invariant(2)``.  ``k`` defaults to ``n - 1`` (historical behaviour,
        equal to ``L_2`` only when ``n = 3``), so existing no-argument calls are
        unchanged.
        """
        return len(self.minimal_constructive_subset(max_size=max_size, k=k))

    def addition(self, mat):
        r"""
        Return the addition of a hyperplane to the arrangement.
        """
        rows = matrix(self.K, mat)
        multiplicity = None if self.multiplicity is None else self.multiplicity + [1] * rows.nrows()
        return HyperplaneArrangement(self.mat.stack(rows), multiplicity=multiplicity, coordinate_ring=self.S)

    @cached_method
    def intersection_lattice(self):
        r"""
        Return the intersection lattice of the arrangement as a Sage poset.

        Each lattice element is represented by a tuple of hyperplane indices:
        the indices of hyperplanes containing the corresponding flat.
        The order is set inclusion on these index tuples, which corresponds to
        reverse inclusion on geometric intersections.
        """
        from sage.combinat.posets.posets import Poset

        M = self._row_matroid()
        ground = M.groundset()
        layer = {()}
        elements, covers = [], []
        while layer:
            next_layer = set()
            for flat in sorted(layer, key=lambda f: (len(f), f)):
                elements.append(flat)
                remaining = set(ground.difference(flat))
                while remaining:
                    i = remaining.pop()
                    extension = M.closure((*flat, i))
                    upper = tuple(sorted(extension))
                    covers.append((flat, upper))
                    next_layer.add(upper)
                    # Every new carrier in the extension generates the same
                    # cover when added to this flat (the matroid exchange axiom).
                    remaining.difference_update(extension)
            layer = next_layer
        return Poset((elements, covers), cover_relations=True)

    @cached_method
    def characteristic_polynomial(self):
        r"""Characteristic polynomial in ZZ[t], with exponents in ambient dimension."""
        M = self._row_matroid()
        rank = M.rank()
        t = PolynomialRing(ZZ, 't').gen()
        if rank == self.num_planes:
            return t**(self.n - rank) * (t - 1)**rank
        return t**(self.n - rank) * M.characteristic_polynomial(t)

    @cached_method
    def _spog_relation(self):
        """Select a nonzero linear coefficient of the unique minimal relation."""
        system = self.saito()
        if system.matrix.nrows() != self.n + 1:
            return None
        relation = system.cofactors()
        for i, coefficient in enumerate(relation):
            if coefficient and coefficient.degree() == 1:
                return i, relation
        return None

    def is_spog(self) -> Union[bool, List[int]]:
        """Return the plus-one exponents followed by the level, or False."""
        result = self._spog_relation()
        if result is None:
            return False
        i, _ = result
        degrees = [g.degree() for g in self.minimal_generators()]
        level = degrees.pop(i)
        return sorted(degrees) + [level]

    def level_coeff(self):
        """Return the two sides of the SPOG relation in minimal generator order."""
        result = self._spog_relation()
        if result is None:
            raise ValueError('the given arrangement is not SPOG.')
        i, relation = result
        return (relation[i], i), [(-c, j) for j, c in enumerate(relation) if j != i and c]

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

    # ------------------------------------------------------------------
    # Structural constructions used by the scaled-minor-ideal examples
    # ------------------------------------------------------------------

    def saito(self, generators=None, *, weighted=False):
        """Analyze candidates in D(A), or in D(A,m) with the recorded weights."""
        from .saito import SaitoCriterion
        return SaitoCriterion(self, generators, weighted=weighted)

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
        multiplicity = None
        if self.multiplicity is not None or other.multiplicity is not None:
            multiplicity = (self.multiplicity or [1] * self.num_planes) + (other.multiplicity or [1] * other.num_planes)
        return HyperplaneArrangement(matrix(self.K, len(rows), a + b, rows), multiplicity=multiplicity)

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
        return self.subarrangement(indices)

    def local_projective_dimension(self, prime) -> int:
        r"""Return ``pd_{S_p} D(A)_p`` for a prime ``p`` of ``S``.

        Computed as ``pd_S D(A_p)`` via :meth:`localisation_at_prime`; see the
        note there for why the two agree.
        """
        return self.localisation_at_prime(prime).projective_dimension()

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
            f = vector(self.S, list(g))
            restricted.append(
                VectorField(vector(AH.S, [AH.S(f[j](*image)) for j in keep]), AH.S)
            )
        return AH, restricted

    def projective_dimension(self) -> int:
        r"""Return ``pd_S D(A)``, read off the minimal free resolution.

        Zero means free. A minimal resolution of length one may have
        several relations. A strictly plus-one generated arrangement has
        one relation with a nonzero linear coefficient.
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

    def compute_basis(self, k0):
        r"""
        Compute the basis of the vector field module.
        """
        mat = self.mat
        k = k0 - 1
        p = mat.nrows()
        n = mat.ncols()
        K = mat.base_ring()
        S = self.S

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
        for row in B.rows():
            components = [S.zero() for _ in range(n)]
            for i, coefficient in row.dict().items():
                monomial, component = divmod(i, n)
                components[component] += coefficient * Sk1[monomial]
            if any(components):
                basis.append(vector(S, components))
        return VectorFieldModule(basis)

    def compute_basis_linear(self, max_k=None, verbose=True):
        """Minimal homogeneous generators through degree ``max_k`` by linear algebra.

        The constant derivations span the common kernel of the normals. In
        degree k the new generators form a complement to the coordinate
        multiples of the entire degree-(k-1) piece.
        """
        if max_k is None:
            max_k = self.num_planes - self.mat.rank() + 1
        elif index(max_k) < 0:
            raise ValueError("max_k must be nonnegative")

        constants = [vector(self.S, list(v)) for v in self.mat.right_kernel().basis()]
        previous = VectorFieldModule(constants)
        generators = list(previous)
        if verbose:
            print(f'deg 0, num gens {len(constants)}')
        if not self.num_planes:
            return previous

        for k in range(1, max_k + 1):
            current = self.compute_basis(k)
            if len(previous):
                multiples = previous.image_lambda(self.n)
                monomials = {e: i for i, e in enumerate(sk_expo(k, self.n))}
                fields = current.flatten_coefficients(monomials)
                pivots = multiples.augment(fields).pivots()
                new = [current[i - multiples.ncols()] for i in pivots if i >= multiples.ncols()]
            else:
                new = list(current)
            generators.extend(new)
            previous = current
            if verbose:
                print(f'deg {k}, dim {len(current)}, num new gen {len(new)}')
        return VectorFieldModule(generators)

    def compute_basis_syzygy(self, verbose=True):
        """Minimal homogeneous generators from syzygies of the facet equations."""
        if self.num_planes:
            # Split off Euler and solve the remaining tangency relations.
            generators = self._facet_generators()
            generators = VectorFieldModule(sorted(generators, key=lambda g: g.degree()))
        else:
            generators = VectorFieldModule(matrix.identity(self.S, self.n).rows())
        if verbose:
            print('Degree sequence:', generators.degrees())
        return generators
