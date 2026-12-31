"""Normalised minors and generation criteria for full-rank reflexive modules."""

from collections import Counter
from functools import cached_property
from itertools import combinations
from operator import index

from sage.arith.misc import gcd
from sage.libs.singular.function_factory import singular_function
from sage.matrix.constructor import matrix
from sage.structure.sage_object import SageObject

from ._saito_module import (_LogarithmicTarget, _ReflexiveModuleTarget, _ideal_height, _image_projective_dimension,
                            _singular_module, _standard_basis)


class SaitoCriterion(SageObject):
    r"""
    Saito criteria for one list of candidates in a fixed polynomial module.

    Construct with ``A.saito(G)``. With ``G`` omitted the rows are the minimal
    generators of `D(A)`. Use ``from_hypersurface`` or ``from_module`` for the
    other reflexive targets. Row indices in minors and relations refer to this
    fixed ordering. Reports return data suitable for display or further tests.

    INPUT:

    - ``arrangement`` -- a central arrangement

    - ``generators`` -- candidate rows (default: minimal generators of the target)

    - ``weighted`` -- use the prescribed multiplicities (default: ``False``)

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.four_generic_planes()
        sage: T = A.saito(G)
        sage: T.check_generalized_saito()['minimal']
        True
        sage: T.syzygy_matrix() * T.matrix == 0
        True
    """

    __hash__ = object.__hash__

    def __init__(self, arrangement, generators=None, *, weighted=False):
        if isinstance(arrangement, (_LogarithmicTarget, _ReflexiveModuleTarget)):
            self._target = arrangement
        else:
            self._target = _LogarithmicTarget.for_arrangement(arrangement, weighted)
        self.arrangement = self._target.arrangement
        self.divisor = self._target.divisor
        self.ring = self.divisor.parent()
        self._ordinary_arrangement = self.arrangement is not None and self._target.orders is None
        rows = [tuple(g) for g in (self._full_generators if generators is None else generators)]
        self.matrix = matrix(self.ring, len(rows), self._target.rank, rows)
        self.matrix.set_immutable()

    def _repr_(self):
        r"""
        Describe the candidate matrix without computing any minors.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: A.saito(G)
            Saito criterion for 4 candidates in a module of rank 3
        """
        p, rank = self.matrix.dimensions()
        return f"Saito criterion for {p} candidate{'s' if p != 1 else ''} in a module of rank {rank}"

    @classmethod
    def from_module(cls, full_generator_matrix, generators=None):
        r"""
        Test candidates in the row span of a full generator matrix over a polynomial ring.

        For a matrix with r columns over S=K[x_1,...,x_d], verify that its
        row span has rank r and is reflexive, then use the monic gcd of its
        r-minors as the determinantal divisor. The supplied matrix fixes the
        target even when a separate candidate list is given. If generators
        are omitted, use the original rows in their supplied order.

        INPUT:

        - ``full_generator_matrix`` -- full-rank matrix presenting the target by
          its rows

        - ``generators`` -- candidate rows (default: the given matrix rows)

        EXAMPLES::

            sage: from hyperplane_arrangements import SaitoCriterion
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: T = SaitoCriterion.from_module(diagonal_matrix(R, [x,y]))
            sage: T.generates()
            True
        """
        return cls(_ReflexiveModuleTarget(full_generator_matrix), generators)

    @classmethod
    def from_hypersurface(cls, polynomial, generators=None):
        r"""
        Analyze Der(-log f) for reduced f with nonzero differential on each factor.

        The gcd of f and all its partials checks both conditions over the
        coefficient field, including in positive characteristic.

        INPUT:

        - ``polynomial`` -- nonconstant reduced polynomial

        - ``generators`` -- candidate derivations (default: compute a generating
          set)

        EXAMPLES::

            sage: from hyperplane_arrangements import SaitoCriterion
            sage: R.<x,y> = PolynomialRing(QQ)
            sage: T = SaitoCriterion.from_hypersurface(x*y, [(x,0), (0,y)])
            sage: T.generates()
            True
        """
        return cls(_LogarithmicTarget.for_hypersurface(polynomial), generators)

    def _sublist(self, rows):
        """Reuse the parent's maximal minors in the sublist's local row order."""
        system = type(self)(self._target, self.matrix.matrix_from_rows(rows))
        system._minors = {subset: self._minors[tuple(rows[i] for i in subset)]
                          for subset in combinations(range(len(rows)), self.matrix.ncols())}
        return system

    @cached_property
    def _rows_in_target(self):
        return all(self._target.contains(row) for row in self.matrix.rows())

    def _require_membership(self):
        if not self._rows_in_target:
            if isinstance(self._target, _ReflexiveModuleTarget):
                raise ValueError('a candidate row lies outside the specified target module')
            raise ValueError('the candidate list contains a non-logarithmic derivation for this target')

    @property
    def _full_generators(self):
        return self._target.generators

    def _target_pd(self, prime=None):
        return self._target.projective_dimension(prime)

    @cached_property
    def _minors(self):
        p, ell = self.matrix.dimensions()
        if p < ell:
            raise ValueError(f'scaled minors require p >= ell, got p={p}, ell={ell}')
        return {rows: self._scaled_minor(rows) for rows in combinations(range(p), ell)}

    def _scaled_minor(self, rows):
        if not rows:
            # The empty determinant is one. Singular has no zero-variable ring.
            return self.ring(self.ring.base_ring().one() / self.divisor.constant_coefficient())
        determinant = self.matrix.matrix_from_rows(rows).det()
        quotient, remainder = determinant.quo_rem(self.divisor)
        if remainder:
            raise ValueError(f'maximal minor {rows} is not divisible by the target divisor')
        return quotient

    def scaled_minors(self, subsets=None, *, signed=False):
        r"""
        Return `\det(M_I)/Q` keyed by the retained rows `I`.

        Pass an iterable of index subsets to compute only those minors.
        With ``signed=True`` the sign is the parity of the permutation that
        moves the ordered rows of `I` to the front.

        INPUT:

        - ``subsets`` -- iterable of tuples of retained row indices (default: all)

        - ``signed`` -- include the shuffle sign (default: ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.scaled_minors([(0,1,2)])
            {(0, 1, 2): x1}
        """
        if subsets is None:
            values = self._minors
        else:
            p, ell = self.matrix.dimensions()
            values = {}
            for subset in subsets:
                rows = tuple(sorted(index(i) for i in subset))
                if len(rows) != ell or len(set(rows)) != ell or any(i < 0 or i >= p for i in rows):
                    raise ValueError(f'expected {ell} distinct row indices in range({p})')
                values[rows] = self._scaled_minor(rows)
        if signed:
            return {rows: _shuffle_sign(rows) * g for rows, g in values.items()}
        return dict(values)

    def cofactors(self):
        r"""
        For `p=\ell+1`, return `(-1)^i\det(M_{\hat i})/Q` in omitted-row order.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.cofactors()
            [0, x2, x0, -x1]
            sage: vector(T.cofactors()) * T.matrix == 0
            True
        """
        p, ell = self.matrix.dimensions()
        if p != ell + 1:
            raise ValueError('cofactors requires ell + 1 generators')
        return [(-1)**i * self._minors[tuple(j for j in range(p) if j != i)] for i in range(p)]

    @cached_property
    def _minor_gcd(self):
        """Monic gcd of the normalised maximal minors, or zero at deficient rank."""
        common = self.ring.zero()
        if self.matrix.nrows() < self.matrix.ncols():
            return common
        for minor in self._minors.values():
            if minor.is_unit():
                return self.ring.one()
            if minor:
                common = gcd(common, minor)
                if common.is_unit():
                    return self.ring.one()
        return self.ring(common / common.lc()) if common else common

    def determinantal_divisor(self):
        r"""
        Return the candidate span's divisor `q_{SG}=q_M\gcd I_M(G)`, up to a unit.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.determinantal_divisor() == T.divisor
            True
        """
        self._require_membership()
        return self.divisor * self._minor_gcd

    def same_reflexive_hull(self):
        r"""
        Whether the candidate span has reflexive hull equal to the target.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.same_reflexive_hull()
            True
        """
        self._require_membership()
        return self._minor_gcd.is_unit()

    def primitive_relation(self):
        r"""
        Generator of the relation module of a full-rank list of length `r+1`.

        Divide the signed cofactors by their monic gcd in the original
        polynomial ring. This applies even when the list fails to generate.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: vector(T.primitive_relation()) * T.matrix == 0
            True
        """
        coeffs = self.cofactors()
        self._require_membership()
        if not self._minor_gcd:
            raise ValueError('a primitive cofactor relation requires full rank')
        return tuple(g // self._minor_gcd for g in coeffs)

    @cached_property
    def _ideal(self):
        return self.ring.ideal([g for g in self._minors.values() if g])

    def scaled_minor_ideal(self):
        r"""
        The ideal generated by all scaled maximal minors.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.scaled_minor_ideal() == A.S.ideal(A.v)
            True
        """
        return self._ideal

    def scaled_minor_ideal_height(self):
        r"""
        Height of the scaled minor ideal, with infinity for the unit ideal.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.scaled_minor_ideal_height()
            3
        """
        return _ideal_height(self._ideal)

    def scaled_minor_tensor(self, *, signed=True):
        r"""
        Alternating tensor indexed by omitted rows, with the Hodge-star sign.

        INPUT:

        - ``signed`` -- include the sign for moving omitted rows to the front
          (default: ``True``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.scaled_minor_tensor()[(3,)]
            -x1
        """
        p = self.matrix.nrows()
        result = {}
        for rows, g in self._minors.items():
            omitted = tuple(i for i in range(p) if i not in rows)
            result[omitted] = _shuffle_sign(omitted) * g if signed else g
        return result

    def scaled_minor_matrix(self):
        r"""
        Antisymmetric matrix of the two-tensor when `p=\ell+2`; its rows annihilate M.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: U = A.saito(list(G) + [G[0]])
            sage: U.scaled_minor_matrix() * U.matrix == 0
            True
        """
        p, ell = self.matrix.dimensions()
        if p != ell + 2:
            raise ValueError('scaled_minor_matrix requires p = ell + 2')
        out = matrix(self.ring, p, p)
        for (i, j), g in self.scaled_minor_tensor().items():
            out[i, j], out[j, i] = g, -g
        return out

    def plucker_relations(self):
        r"""
        Evaluate the Grassmann–Plücker quadrics on the alternating tensor.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: U = A.saito(list(G) + [G[0]])
            sage: set(U.plucker_relations().values()) == {0}
            True
        """
        p, ell = self.matrix.dimensions()
        k = p - ell
        if k < 2:
            return {}
        tensor = self.scaled_minor_tensor()
        relations = {}
        for left in combinations(range(p), k + 1):
            for right in combinations(range(p), k - 1):
                value = self.ring.zero()
                for i, j in enumerate(left):
                    if j not in right:
                        sign = (-1)**(i + sum(t < j for t in right))
                        value += sign * tensor[left[:i] + left[i+1:]] * tensor[tuple(sorted((*right, j)))]
                relations[left, right] = value
        return relations

    def is_plucker_decomposable(self):
        r"""
        Whether all Plücker quadrics vanish.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: A.saito(list(G) + [G[1]]).is_plucker_decomposable()
            True
        """
        return not any(self.plucker_relations().values())

    def generator_degrees(self):
        r"""
        Homogeneous degrees of the candidate rows, in their original order.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.generator_degrees()
            [1, 2, 2, 2]
        """
        degrees = []
        for row in self.matrix.rows():
            polys = [f for f in row if f]
            orders = {f.degree() for f in polys}
            if len(orders) != 1 or not all(f.is_homogeneous() for f in polys):
                raise ValueError('expected a nonzero homogeneous derivation')
            degrees.append(orders.pop())
        return degrees

    @cached_property
    def _syzygies(self):
        p, ell = self.matrix.dimensions()
        if not ell or not self.matrix:
            relations = matrix.identity(self.ring, p)
        else:
            rows = singular_function('syz')(_singular_module(self.matrix))
            nonzero = [list(r) for r in rows if r]
            relations = matrix(self.ring, len(nonzero), p, nonzero)
        relations.set_immutable()
        return relations

    def syzygy_matrix(self):
        r"""
        Matrix of relations amongst the given rows, with one relation per row.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.syzygy_matrix().dimensions()
            (1, 4)
        """
        return self._syzygies

    def fitting_ideal(self, j):
        r"""
        Return `\operatorname{Fitt}_j(SG)=I_{p-j}(N)` for the syzygy matrix N.

        INPUT:

        - ``j`` -- integer indexing the Fitting ideal

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.fitting_ideal(3) == T.scaled_minor_ideal()
            True
        """
        N = self._syzygies
        size = self.matrix.nrows() - index(j)
        if size <= 0:
            return self.ring.ideal(1)
        if size > min(N.dimensions()):
            return self.ring.ideal(0)
        return self.ring.ideal(N.minors(size))

    def generates(self):
        r"""
        Whether the candidate rows generate exactly the target module.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.generates(), A.saito(G[:3]).generates()
            (True, False)
        """
        ell = self.matrix.ncols()
        if not self._rows_in_target or self.matrix.nrows() < ell:
            return False
        if not ell:
            return True
        full = _singular_module(self._full_generators, self.ring, ell)
        basis = _standard_basis(_singular_module(self.matrix))
        return not any(singular_function('reduce')(full, basis, attributes={basis: {'isSB': 1}}))

    def generation_defect(self):
        r"""
        Krull dimension and vector-space dimension of the quotient of the target by the candidate span.

        OUTPUT: A dictionary with keys ``generates``, ``dimension`` and ``vdim``.
        The zero quotient has dimension -1.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.generation_defect()['dimension']
            -1
        """
        self._require_membership()
        ell = self.matrix.ncols()
        if not ell:
            return dict(generates=True, dimension=-1, vdim=0)
        if self.matrix.nrows() < ell or self.matrix.rank() < ell:
            # The target has full rank, so the quotient has positive generic
            # rank and is supported everywhere. Singular's dim may omit free
            # components absent from every leading term of the relations.
            return dict(generates=False, dimension=self.ring.ngens(), vdim=-1)
        full = _singular_module(self._full_generators, self.ring, ell)
        relations = singular_function('modulo')(full, _singular_module(self.matrix))
        basis = _standard_basis(relations)
        attributes = {basis: {'isSB': 1}}
        dim = int(singular_function('dim')(basis, attributes=attributes))
        vdim = int(singular_function('vdim')(basis, attributes=attributes))
        return dict(generates=dim == -1, dimension=dim, vdim=vdim)

    def failure_locus_bounds(self, *, check_candidate_pd=False):
        r"""
        Components bounding the support of the quotient of the target by SG.

        The union of lower components is contained in the support, which is
        contained in the union of upper components. When exact is true the
        lower components give the support itself (in particular for r+1 rows).
        For longer lists, check_candidate_pd also tests whether pd(SG) <= 1.

        INPUT:

        - ``check_candidate_pd`` -- test the projective dimension of the candidate
          span (default: ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.failure_locus_bounds()['exact']
            True
        """
        self._require_membership()
        components = self.scaled_minor_components()
        lower = [(prime, ht) for prime, ht in components if ht <= 2]
        p, rank = self.matrix.dimensions()
        exact = p <= rank + 1 or len(lower) == len(components)
        if check_candidate_pd and not exact:
            from sage.homology.free_resolution import FreeResolution
            exact = _image_projective_dimension(FreeResolution(self.matrix)) <= 1
        return dict(lower=lower, upper=components, exact=exact)

    def check_generalized_saito(self, *, verify=False):
        r"""
        Decide generation by `r+1` logarithmic candidates, without a pd assumption.

        The unit ideal or a proper normalised minor ideal of height at least
        three is necessary and sufficient, including for inhomogeneous rows.
        A constant minor supplies a basis sublist. For homogeneous nonzero
        candidates, a proper generating ideal gives a minimal resolution with
        one relation of degree `\sum d_i-\deg q_M`. An inhomogeneous generating
        list need not contain a basis even when its ideal is the unit ideal.

        ``linear_index`` indexes a homogeneous linear cofactor. When the
        coprimality test applies, ``common_divisor_mod`` represents the monic
        gcd in its hyperplane coordinate ring. Set ``verify=True`` to check
        the theorem independently by module reduction.

        INPUT:

        - ``verify`` -- also compare against the full module in Singular (default:
          ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: report = T.check_generalized_saito(verify=True)
            sage: report['generates'], report['relation_degree']
            (True, 3)
        """
        if not self.matrix.ncols():
            raise ValueError('the generation criterion requires positive target rank')
        self._require_membership()
        coeffs = self.cofactors()
        height = self.scaled_minor_ideal_height()
        proper = height != float('inf')
        generates = not proper or height >= 3
        unit_basis = next((rows for rows, g in self._minors.items() if g.is_unit()), None)
        try:
            degrees = self.generator_degrees() if self.divisor.is_homogeneous() else None
        except ValueError:  # An inhomogeneous or zero candidate has no single degree.
            degrees = None
        minimal = None
        if not generates or unit_basis is not None:
            minimal = False
        elif degrees is not None:
            minimal = True
        relation_degree = sum(degrees) - self.divisor.degree() if generates and degrees is not None else None
        nonzero = [g for g in coeffs if g]
        linear_index = next((i for i, g in enumerate(coeffs) if g.degree() == 1 and g.is_homogeneous()), None)
        common = None
        if proper and self.ring.ngens() >= 3 and linear_index is not None:
            # The leading variable of a linear form is eliminated by reduction.
            # Remainders belong to the polynomial ring in the other variables.
            linear = coeffs[linear_index]
            basis = [self.ring(linear / linear.lc())]
            common = gcd([g.reduce(basis) for i, g in enumerate(coeffs) if i != linear_index])
            if common:
                common = self.ring(common / common.lc())
        result = dict(coefficients=coeffs, ideal=self._ideal, is_proper=proper, height=height,
                      generates=generates, basis_indices=unit_basis, minimal=minimal,
                      relation_degree=relation_degree,
                      primitive_relation=self.primitive_relation() if nonzero else None,
                      all_positive_degree=bool(nonzero) and all(g.degree() > 0 for g in nonzero),
                      has_linear=linear_index is not None, linear_index=linear_index,
                      common_divisor_mod=common,
                      predicts_minimal_spog=bool(self._ordinary_arrangement and minimal and linear_index is not None))
        if verify:
            actual = self.generates()
            result.update(actually_generates=actual, counterexample=generates != actual)
        return result

    def unified_saito_diagnostic(self, *, verify=False):
        r"""
        Report what normalised minors alone prove about this list in the target.

        The Plücker identities hold for maximal minors by construction.
        Use plucker_relations() to evaluate the quadrics explicitly. For a longer list a
        proper ideal of height at least three leaves generation undecided.
        ``generates_by_minors`` is then ``None``; ``verify`` independently
        compares the candidate span with the full target module.

        INPUT:

        - ``verify`` -- also compare against the full module in Singular (default:
          ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.unified_saito_diagnostic()['generates_by_minors']
            True
        """
        self._require_membership()
        p, ell = self.matrix.dimensions()
        height = self.scaled_minor_ideal_height()
        decision = None
        if height < 3:
            decision = False
        elif self._ideal.is_one() or p <= ell + 1:
            decision = True
        result = dict(p=p, ell=ell, k=p-ell, is_proper=not self._ideal.is_one(), height=height,
                      generates_by_minors=decision)
        if verify:
            result['actually_generates'] = self.generates()
        return result

    def subset_diagnostics(self, *, verify=False):
        r"""
        Summarize the height-three criterion for all sublists of length `\ell+1`.

        INPUT:

        - ``verify`` -- also compare against the full module in Singular (default:
          ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.subset_diagnostics()['num_generating']
            1
        """
        self._require_membership()
        p, ell = self.matrix.dimensions()
        subsets = []
        for rows in combinations(range(p), ell + 1):
            system = self._sublist(rows)
            subsets.append((rows, system.check_generalized_saito(verify=verify)))
        reports = [report for _, report in subsets]
        return dict(num_generators=p, dimension=ell, ideal=self._ideal, height=self.scaled_minor_ideal_height(),
                    proper=not self._ideal.is_one(), subset_results=subsets, num_subsets=len(subsets),
                    height_counts=dict(Counter(r['height'] for r in reports)),
                    num_generating=sum(r['generates'] for r in reports),
                    num_predicts_minimal_spog=sum(r['predicts_minimal_spog'] for r in reports),
                    num_actually_generates=sum(r['actually_generates'] for r in reports) if verify else None)

    def partial_relation_certificate(self, relations, *, complete=False):
        r"""
        Test the partial-relation theorem for `p=\ell+s` candidates.

        Supply the rows of an `(s-1)\times p` relation matrix `B`, including
        the empty list for `s=1`. If both maximal-minor ideals (normalised
        for the candidate matrix) are units or have height at least three,
        the candidates generate and the rows of `B` extend to a syzygy
        basis. A failed certificate only rules out this particular witness.

        For homogeneous input the report includes the degree of the missing
        relation. With ``complete=True`` a successful report also gives that
        relation as a polynomial vector, in the original candidate order.

        INPUT:

        - ``relations`` -- rows of a partial syzygy matrix

        - ``complete`` -- construct a completion on success (default: ``False``)

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.partial_relation_certificate([])['certified']
            True
        """
        self._require_membership()
        p, ell = self.matrix.dimensions()
        s = p - ell
        if s < 1:
            raise ValueError('partial relations require at least one extra candidate')
        if hasattr(relations, 'ncols') and relations.ncols() != p:
            raise ValueError(f'expected a relation matrix with {p} columns')
        rows = [tuple(row) for row in relations]
        if len(rows) != s - 1 or any(len(row) != p for row in rows):
            raise ValueError(f'expected {s-1} relation rows, each of length {p}')
        B = matrix(self.ring, s - 1, p, rows)
        if B * self.matrix:
            raise ValueError('the supplied rows are not relations on the candidate list')
        ideal = self.ring.ideal(B.minors(s - 1)) if s > 1 else self.ring.ideal(1)
        relation_height = _ideal_height(ideal)
        height = self.scaled_minor_ideal_height()
        certified = height >= 3 and relation_height >= 3
        degrees = relation_degrees = missing_degree = None
        try:
            degrees = self.generator_degrees()
        except ValueError:
            pass  # The ungraded theorem still applies.
        if degrees is not None:
            shifts = []
            for row in B.rows():
                entries = [(f, d) for f, d in zip(row, degrees) if f]
                weights = {f.degree() + d for f, d in entries}
                if len(weights) != 1 or not all(f.is_homogeneous() for f, _ in entries):
                    break
                shifts.append(weights.pop())
            else:
                relation_degrees = tuple(shifts)
                if certified:
                    missing_degree = sum(degrees) - self.divisor.degree() - sum(shifts)
        result = dict(certified=certified, minor_height=height, relation_ideal=ideal,
                      relation_height=relation_height, relation_degrees=relation_degrees,
                      missing_relation_degree=missing_degree)
        if complete and certified:
            if s == 1:
                result['completion'] = (self.ring ** p)(self.cofactors())
            else:
                result['completion'] = self._complete_relations(B, degrees, missing_degree)
        return result

    def _complete_relations(self, B, degrees, missing_degree):
        """Lift a generator of the free rank-one quotient Syz(G)/rows(B)."""
        # For a completed basis its maximal minors are the complementary
        # normalised minors up to a single unit (determinants in codimension
        # one). Choose one nonzero minor g. Laplace expansion along the last
        # row gives a map Syz(G) -> (g) with kernel rows(B). A lift of g
        # therefore completes the basis, independently of the chosen chart.
        retained, g = next((rows, g) for rows, g in self._minors.items() if g)
        cols = [j for j in range(self.matrix.nrows()) if j not in retained]
        signs = [(-1)**(len(cols)-1+i) * B.matrix_from_columns(cols[:i] + cols[i+1:]).det()
                 for i in range(len(cols))]
        N = self._syzygies
        determinants = [sum(row[j] * sign for j, sign in zip(cols, signs)) for row in N.rows()]
        coefficients = (self.ring ** N.nrows())(g.lift(self.ring.ideal(determinants)))
        relation = coefficients * N
        if missing_degree is not None:
            # A general polynomial lift may contain other graded components;
            # its degree-D component still maps to the homogeneous g.
            relation = relation.parent()([f.homogeneous_components().get(missing_degree - d, 0)
                                          for f, d in zip(relation, degrees)])
        return relation

    def scaled_minor_components(self):
        r"""
        Minimal primes of the scaled minor ideal paired with their heights.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: [(P == A.S.ideal(A.v), h) for P, h in T.scaled_minor_components()]
            [(True, 3)]
        """
        self._require_membership()
        if self._ideal.is_one():
            return []
        if self._ideal.is_zero():
            return [(self.ring.ideal(0), 0)]
        primes = [(P, self.ring.ngens() - P.dimension()) for P in self._ideal.minimal_associated_primes()]
        return sorted(primes, key=lambda pair: pair[1])

    def nonfree_locus(self):
        r"""
        Components of the target's nonfree locus, using a generating list.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.nonfree_locus()[0][1]
            3
        """
        if not self.generates():
            raise ValueError('nonfree_locus requires a generating list; scaled_minor_components describes this list')
        return self.scaled_minor_components()

    def height_bound_diagnostic(self):
        r"""
        Compare the height of the nonfree locus with the target's global pd + 2.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.height_bound_diagnostic()['height']
            3
        """
        if not self.generates():
            raise ValueError('the height–pd comparison requires a generating list')
        pd = self._target_pd()
        height = self.scaled_minor_ideal_height()
        try:
            degrees = sorted(self.generator_degrees())
        except ValueError:
            degrees = None
        return dict(projective_dimension=pd, height=height, bound=pd+2, is_proper=not self._ideal.is_one(),
                    ok=height >= pd+2, num_generators=self.matrix.nrows(), degrees=degrees)

    def local_height_pd_report(self):
        r"""
        Compare the global height bound with the bounds at each minimal prime.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.local_height_pd_report()['local_bound_holds']
            True
        """
        global_report = self.height_bound_diagnostic()
        components = []
        for prime, height in self.scaled_minor_components():
            pd = self._target_pd(prime)
            components.append(dict(prime=prime, height=height, local_pd=pd, ok=height >= pd+2))
        return dict(is_proper=global_report['is_proper'], height=global_report['height'],
                    global_pd=global_report['projective_dimension'], global_bound_holds=global_report['ok'],
                    components=components, local_bound_holds=all(r['ok'] for r in components))

    def check_normalized_hilbert_burch(self):
        r"""
        Compare complementary minors of the coefficient and syzygy matrices.

        EXAMPLES::

            sage: from hyperplane_arrangements import library
            sage: A, G = library.four_generic_planes()
            sage: T = A.saito(G)
            sage: T.check_normalized_hilbert_burch()['minors_match']
            True
        """
        p, ell = self.matrix.dimensions()
        s = p - ell
        if s < 1:
            raise ValueError('check_normalized_hilbert_burch requires p > ell')
        self._require_membership()
        if not any(self._minors.values()):
            raise ValueError('normalised Hilbert–Burch requires a full rank list')
        degrees = self.generator_degrees()
        e = sum(degrees) - self.divisor.degree()
        N = self._syzygies
        if N.nrows() > s:
            minimal = singular_function('minbase')(_singular_module(N))
            N = matrix(self.ring, [tuple(row) for row in minimal if row])
        free = N.nrows() == s
        ratios = set()
        degree_ok = minors_match = free
        constant = None
        if free:
            for rows, g in self._minors.items():
                cols = [j for j in range(p) if j not in rows]
                minor = N.matrix_from_columns(cols).det()
                if not minor:
                    if g:
                        minors_match = False
                    continue
                ratios.add(self.ring.fraction_field()(g) / (_shuffle_sign(rows) * minor))
                degree_ok &= minor.degree() == e - sum(degrees[j] for j in cols)
            if len(ratios) == 1:
                constant = ratios.pop()
                minors_match &= bool(constant) and constant.denominator().degree() == constant.numerator().degree() == 0
            else:
                minors_match = False
        return dict(p=p, s=s, syzygy_is_free=free, constant=constant, minors_match=minors_match,
                    ideals_match=self.fitting_ideal(ell) == self._ideal, e=e, degree_ok=degree_ok)


def _shuffle_sign(indices):
    return (-1)**sum(i-j for j, i in enumerate(indices))
