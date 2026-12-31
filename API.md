# Package API

The [API change log](CHANGELOG.md) lists additions and migration notes for existing callers.
The [SageMath reference](reference/index.rst) combines interactive help with executable
examples. See the [build instructions](README.md#sagemath-reference).

## Central arrangements

`HyperplaneArrangement(rows)` takes one nonzero normal per hyperplane. Projectively equal rows describe the same wall and must be supplied only once. Use `multiplicity` for a multi-arrangement. `from_polynomial` accepts a product of homogeneous linear factors over a field, retaining the variable names and the factor multiplicities.

```python
from sage.all import PolynomialRing, QQ
from hyperplane_arrangements import HyperplaneArrangement

R = PolynomialRing(QQ, 'x,y')
x, y = R.gens()
A = HyperplaneArrangement.from_polynomial(x*y*(x+y))
assert A.degrees() == [1, 2]
assert A.characteristic_polynomial()(-1) == A.n_regions() == 6
assert A.intersection_lattice().top() == (0, 1, 2)
```

| Operation | Result |
| --- | --- |
| `A.flat_closure(indices)` | Codimension and sorted original row indices of the hyperplanes containing the intersection. |
| `A.intersection_lattice()` | Sage poset ordered by inclusion of these tuples. The empty tuple represents the ambient space. |
| `A.characteristic_polynomial()`, `A.n_regions()` | Characteristic polynomial in ambient dimension and real chamber count by Zaslavsky's formula. |
| `A.constructive_closure(subset, k=None)`, `A.minimal_constructive_subset(k=None)` | Original row indices of the closure or of a smallest generating set. The default rank is `A.n - 1`. Pass `k=2` for rank-two flats in every dimension. |
| `A.s_invariant(k=None)`, `A.subarrangement(indices)` | Size of a smallest generating set at the same closure rank, or the arrangement on the selected rows with their original coordinates and multiplicities. |
| `A.minimal_generators(weighted=False, method='basis')`, `A.degrees(weighted=False)` | Generators and sorted degrees of the ordinary (`weighted=False`) or weighted (`weighted=True`) logarithmic derivation module. |
| `A.minimal_free_resolution()`, `A.free_resolution()` | [Minimal graded resolution](#minimal-resolutions) of the module and Sage resolution of its ambient quotient, respectively. Both accept `weighted=True`. |
| `A.logarithmic_forms(p=1, weighted=False)` | [Logarithmic forms](#logarithmic-forms) of exterior degree $p$, with generator rows, pairing, wedge and exterior derivative. |
| `A.is_tame()`, `A.solomon_terao_polynomial()`, `A.characteristic_polynomial(weighted=True)` | Tameness, the two-variable polynomial and the characteristic polynomial of a multiarrangement. |
| `A.graded_basis(degree, *, weighted=False)`, `A.graded_dimension(degree, *, weighted=False)` | Basis or dimension of one homogeneous piece of `D(A)` or `D(A,m)`. The dimension calculation skips basis construction. |
| `A.is_logarithmic(field, *, weighted=False)` | Test membership by polynomial divisibility. |
| `A.non_euler_basis(degree)`, `A.mdr(max_degree=None, return_witness=False, essentialize=False)` | Variable-elimination basis of a direct-sum complement `D_0(A)_degree` to `S_{degree-1} θ_E` (any dimension and characteristic), and minimal degree of a non-Euler logarithmic derivation (optionally returning a witness `VectorField`). |
| `A.rank2_invariants()`, `A.freeness_test(weighted=False, use_mod_filter=True)` | Rank-two flat counts, `b`, `c2`, Chern roots and a signature from two rounds of incidence graph color refinement. The freeness test uses Horrocks–Chern with an optional modular rank check in rank three and Terao factorization in higher ranks. |
| `A.join_candidates(min_multiplicity=3)`, `A.free_extensions(candidates=None, ...)` | Distinct new hyperplane normals joining rich rank-2 flats in dimension 3, and candidate additions yielding a free arrangement. |
| `A.realization_tangent_dimension()`, `A.realization_space(...)` | Zariski tangent dimension modulo `PGL_3`, and compact `QQ` pencil-chart realization-space decomposition (exact univariate GCD for 1-parameter charts, degree-bounded minimal associated primes for ≥ 2 parameters). |
| `A.lattice_realization_space(...)`, `RealizationSpace(L)` | [Marked projective realizations](#marked-realizations-and-lattice-isotopy) of an arrangement, a geometric lattice or a simple Sage matroid, in any rank. |
| `S.number_of_connected_components(...)`, `S.connected_components(...)`, `S.component_of(p, ...)` | [Count, sample and locate connected components](#connected-components) over the reals or the complex numbers, with or without labels. |
| `A.lattice_isotopy(B, ...)`, `LatticeFamily(rows)` | [Exact paths and obstructions](#certifying-an-isotopy) between arrangements or along a specified family. |
| `A.restriction(H)`, `A.deletion(i)`, `A.localization(indices)` | Restricted, deleted or localized arrangement. A restriction accepts a row index or a nonzero normal, including a hyperplane outside the arrangement. |
| `A.euler_restriction(H, generators=None)` | Pair consisting of the restriction and the induced derivations. Here `H` must be a wall of the arrangement, specified by index or by a proportional normal. Each supplied generator must lie in the ordinary logarithmic module. |
| `A.to_sage()` | Native Sage arrangement, including `regions()`, `matroid()`, `is_essential()` and [sign vectors](#oriented-matroids). |

Presets such as `library.type_B(4)`, `library.shi(3)`, `library.ziegler_pair()`, `library.monomial(r, p, n)`, `library.hessian(extended=False)`, `library.klein_g24()`, `library.wiman_g27()`, `library.tsujie_t27()`, `library.tsujie_terao_pair()` and `library.anghel_stan_gst_pair()` live in `hyperplane_arrangements.library`. For deletion surveys, import `deletion_survey` and `format_deletion_survey` from `hyperplane_arrangements.deletions`. For a planar drawing, use `plot_arrangement(A, ...)` in `hyperplane_arrangements.arrangement_plotting`.

### Oriented matroids

For real arrangements, `B = A.to_sage()` gives access to `B.sign_vector(p)` and
`B.closed_faces()`. Their coordinates follow `B.hyperplanes()`. Conversion can
reorder or normalize the normals. To retain the original labels and signs, use
the rows of `A.mat` directly.

```python
from sage.all import QQ, vector
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]])
p = vector(QQ, [1, -2])
assert tuple(t.sign() for t in A.mat * p) == (1, -1, -1)
covectors = {tuple(s) for s, face in A.to_sage().closed_faces()}
assert len(covectors) == 13
assert sum(all(s) for s in covectors) == 6
```

`B.matroid()` returns the underlying ordinary matroid. There is no dedicated
abstract oriented matroid type in this package. The [worked examples](reference/signs.rst)
also compute a chirotope and a signed circuit, and exhibit two realizations
with equal chirotopes in distinct real connected components.

### Minimal resolutions

The [worked notebook](notebooks/arrangements/logarithmic_forms.ipynb) compares three generator algorithms, prints the matrices, and checks exactness using Singular. All examples below use Sage's Python interpreter.

```python
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
R = A.minimal_free_resolution()
assert R.betti_table() == ({1: 1, 2: 3}, {3: 1})
assert R.matrix(0).transpose() == A.minimal_generators().coefficient_matrix()
assert R.matrix(0) * R.matrix(1) == 0
assert R.verify()
assert R.dimension(3) == A.graded_dimension(3, method="linear") == 14
```

| Operation | Result |
| --- | --- |
| `R.matrix(i)` | Immutable matrix acting on columns. At zero it maps the chosen generators to polynomial numerator vectors. At positive indices it maps $F_i$ to $F_{i-1}$. |
| `R.shifts(i)`, `R.betti(i, degree=None)` | Internal degrees in basis order and their multiplicities. A specified degree selects one integer. |
| `R.projective_dimension()`, `R.regularity()` | Length of the minimal resolution and Castelnuovo–Mumford regularity. |
| `R.hilbert_numerator()`, `R.hilbert_series()`, `R.dimension(k)` | Laurent numerator over $(1-t)^n$, rational series and exact degree-$k$ coefficient. |
| `R.graded_basis(k)` | Numerator rows obtained from standard monomials modulo the first syzygies. |
| `R.verify()` | Check grading, minimality and kernel equality at each step. May require much more time than computing the Betti numbers. |

The older `A.free_resolution()` returns a Sage resolution of the quotient $S^n/D$. Its matrix at index $i+1$ is `R.matrix(i)`. Constant derivations give unit entries in the map to the ambient free module. The minimal resolution of $D$ retains these free summands. Both `A.projective_dimension(weighted=True)` and `A.local_projective_dimension(P, weighted=True)` use the recorded multiplicities.

### Logarithmic forms

Let $Q_m=\prod_i\alpha_i^{m_i}$. The module $W=\Omega^p(\mathcal A,m)$ uses the convention $\deg dx_i=0$. Its elements have a common denominator $Q_m$ and satisfy $\alpha_i^{m_i}\mid d\alpha_i\wedge\eta$ for numerator $\eta$. Columns correspond to increasing index tuples in `W.indices`. A zero multiplicity removes the corresponding constraint.

```python
W = A.logarithmic_forms()
assert W.degrees() == [-1]*4
assert W.minimal_free_resolution().betti_table() == ({-1: 4}, {0: 1})
assert W.graded_dimension(-1) == 4
assert list(W.pairing(A.euler())) == [1]*4
u, v = W.numerators().rows()[:2]
assert A.logarithmic_forms(2).is_logarithmic(W.wedge(u, v))
assert not W.exterior_derivative(u)
```

`W.generators()` returns rational coefficient rows. `W.numerators()` and `W.graded_basis(k)` return polynomial rows. Supply numerator vectors to `W.is_logarithmic`, `W.wedge(u, v, q=1)` and `W.exterior_derivative(u)`. The latter two return numerator vectors with the same denominator. `W.pairing(*derivations)` evaluates every generator on $p$ ordered derivations. `A.minimal_free_resolution(module="omega", p=p, weighted=True)` is equivalent to resolving `A.logarithmic_forms(p, weighted=True)`.

`A.is_tame(weighted=True)` tests $\operatorname{pd}\Omega^p\le p$ in every degree. `A.solomon_terao_polynomial(weighted=True)` returns $\psi(t,q)$ in the [Abe–Terao–Wakefield convention](https://arxiv.org/abs/math/0611742). Specializing at $q=1$ and multiplying by $(-1)^n$ gives `A.characteristic_polynomial(weighted=True)`. Each method defaults to the reduced arrangement.

### One homogeneous degree and weighted generators

The default `method="basis"` chooses independent normals as coordinates, solves each remaining block of equations separately, and lifts the resulting fields to the input coordinates. General position, when certified, gives explicit product generators and sparse differentials. `method="jacobian"` and `method="syzygy"` retain the earlier Jacobian and full divisibility solvers. Over `AA` and `QQbar` the default solver descends the finite input to a common number field.

`A.graded_basis(k)` solves the restrictions directly. Set `method="resolution"` to use the first syzygies instead. For `A.graded_dimension(k)` the default `method="auto"` reuses a cached resolution and avoids large monomial matrices when possible. Both operations accept `method="linear"` to force the restriction solver.

For a wall with defining form $h$ and prescribed order $m$, a logarithmic field $v$ must satisfy $h^m\mid v(h)$. Use `weighted=True` to apply the arrangement's multiplicities. Order zero drops that wall. With the default `weighted=False`, every wall has order one. Negative degrees give the zero space. A basis is returned as a `VectorFieldModule` over the original coordinate ring.

```python
from sage.all import GF, QQ
from hyperplane_arrangements import HyperplaneArrangement

for K, expected in [(QQ, [3, 3]), (GF(2), [2, 4])]:
    A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]],
                              base_field=K, multiplicity=[2, 2, 2])
    V = A.graded_basis(2, weighted=True)
    assert A.graded_dimension(2, weighted=True) == len(V)
    assert all(A.is_logarithmic(v, weighted=True) for v in V)
    G = A.minimal_generators(weighted=True, method="linear", max_degree=4)
    assert G.degrees() == expected
    assert A.saito(G, weighted=True).generates()
```

For exact linear algebra, use an exact base field. The solver sets $t=h/a_i$ for a nonzero coefficient $a_i$ of $h$, substitutes for $x_i$, and sets the coefficients of $t^0,\ldots,t^{m-1}$ to zero. This also works in positive characteristic. See [how Frobenius changes the degrees of the same three lines](notebooks/arrangements/weighted_derivations.ipynb).

`A.minimal_generators(method="linear", max_degree=k)` returns the minimal homogeneous generators through degree $k$, inclusive. It projects multiples of the previous homogeneous piece onto the free coefficients of the next piece. This explicit cutoff applies with either choice of `weighted`. It may leave out higher-degree generators.

Omit `max_degree` for the full list. If the active normals are independent, the method constructs a basis directly from their common kernel and dual vectors multiplied by the prescribed powers of the defining forms. A cutoff skips higher powers before expanding them.

For dependent normals, a nonzero determinant at the correct total degree certifies a basis and ends the search. At this degree the determinant is a scalar times the prescribed product of wall powers. The solver evaluates it at a point off all active walls. If the tested field elements provide no such point, the symbolic curve $(1,t,\ldots,t^{n-1})$ over the polynomial ring in one variable suffices, even over finite fields.

The uncapped method switches to `method="basis"` when it has at least $n$ generators without a certified basis, or when the remaining degrees would force their sum above the total multiplicity. After degree $k$, every missing generator has degree at least $k+1$. The solver keeps the generators found so far and takes only the higher-degree ones from the complete list. This works because the minimal generators in each degree give a basis modulo multiples of lower-degree fields.

### Marked realizations and lattice isotopy

Use `RealizationSpace(source, *, base_field=None, order=None, basis=None, simplify=True, max_minors=100_000)` for a central arrangement, a finite geometric lattice with ambient space at the bottom, or a simple Sage matroid. No initial realization is needed for a lattice or matroid. `A.lattice_realization_space()` is shorthand for `RealizationSpace(A)`. The older [pencil charts](#realization-charts) remain available through `A.realization_space()` in rank three.

```python
from sage.all import GF, QQ, matroids
from hyperplane_arrangements import RealizationSpace

L = matroids.catalog.Fano().lattice_of_flats()
assert RealizationSpace(L).dimension() == -1
S = RealizationSpace(L, base_field=GF(2))
assert S.dimension() == 0 and S.points() == ((),)
A = S.specialize()
assert S.coordinates(A) == ()

U = RealizationSpace(matroids.Uniform(3, 5), base_field=GF(2))
assert U.dimension() == 2 and U.points() == ()
assert len(U.points(GF(4, "a"))) == 2
```

The prime field defaults to `QQ`. For a positive-characteristic **arrangement** it defaults to the prime subfield. A lattice alone does not specify a characteristic. Pass `base_field=GF(p)` to work in characteristic $p$. Markings preserve the order of the rows and ignore multiplicities. Singleton tuples or sets labeling the atoms are unwrapped, as in `A.intersection_lattice()`. The default order sorts the labels. Supply `order` for an explicit list of labels in row order and `basis` for a list of basis labels. With either option, read `S.labels` and `S.basis` to interpret the matrix.

The marked quotient identifies invertible changes of coordinates and nonzero row scalings. It keeps distinct labelings and Galois conjugates separate unless they are projectively equivalent. Fixing the basis rows to the identity determines the support of the other rows by single basis exchanges. Normalizing the entries on a spanning forest of that support to one leaves only scalings acting trivially. This also works for direct sums, near-pencils and nonessential arrangements.

| Member | Interpretation |
| --- | --- |
| `S.rank`, `S.ambient_dimension`, `S.normals` | Essential rank, remembered ambient dimension and polynomial normal matrix with one column per basis element. Lattice and matroid input use the rank as ambient dimension. |
| `S.ring`, `S.equations`, `S.open_conditions` | At a point of the space every equation vanishes and every open condition is nonzero. Each maximal row minor must vanish exactly when its rows form a nonbasis. The constructor checks the number of row subsets against `max_minors` before forming the minors. |
| `S.coordinates(A)`, `S.specialize(point, field=None)` | Recover a tuple from rows in label order, checking the full lattice, or construct the corresponding arrangement. One coordinate may be a scalar. No parameters means the tuple `()`. Supply exact values in a compatible field. Specialization pads nonessential normal rows with zero columns. |
| `S.closure_ideal` | Equality ideal saturated by the open conditions. Computed on demand. Points of its closure must still pass the open conditions. |
| `S.dimension()`, `S.components()` | Dimension over an algebraic closure ($-1$ for the empty locus), and a tuple of minimal prime ideals of the closure over the **ground field**. A single prime over `QQ` can split geometrically. |
| `S.tangent_dimension(point)` | Nullity of the incidence Jacobian in normalized coordinates. The scheme may be nonreduced, so this can exceed the local dimension. |
| `S.points(field=None, max_candidates=100_000)` | For dimension zero over `QQ`, return all distinct algebraic points by default, or filter with `AA` or `QQ`. Over a prime field enumerate points in that field or a specified finite extension. The finite search limits the number of tuples of nonzero coordinates. |
| `S.automorphisms()` | Iterate over permutations of row **positions** preserving the marked lattice. Each tuple lists the images of positions in order. |
| `S.projective_orbits(field=None, max_candidates=100_000, max_permutations=4096)` | Group the points of `S.points(field)` by projective equivalence allowing relabeling. Only row permutations and linear transformations act. The method raises `ValueError` if the enumeration would give an incomplete partition. |
| `S.real_intervals()` | Pairs of excluded endpoints for the components of a one-variable chart over `QQ` with no equations. These describe the normalized chart. A lift to real ambient coordinates also has to respect orientation. |
| `S.as_family()` | Turn an open parameter line over `QQ` into a `LatticeFamily` of normalized rows. Specialize the family or construct exact parameter paths. |

The default simplification solves linear equations whose leading coefficients are provably invertible on the open locus. It retains the denominator exclusions and may rescale a whole normal row. Pass `simplify=False` for the original forest coordinates. The number of parameters is an upper bound on dimension. Ideal saturation, prime decomposition and solving polynomial systems can be expensive even with few minors.

#### Connected components

These methods use the Euclidean topology on the real or complex points of the **open projective chart**. They require a chart over `QQ`. The separate method `S.components()` returns the minimal primes of the closure over the ground field. A prime over `QQ` can split over the complex numbers, several geometric components can meet, and removing excluded points can disconnect the locus.

```python
from sage.all import matroids
from hyperplane_arrangements import RealizationSpace

S = RealizationSpace(matroids.catalog.Pappus())
assert S.number_of_connected_components(field="real") == 18
assert S.number_of_connected_components(field="real", labeled=False) == 1
assert S.number_of_connected_components(field="complex") == 1

components = S.connected_components(field="real")
C = components[0]
A = C.arrangement()
assert C.contains(A) and S.component_of(C.representative, "real") == C
orbit = S.component_of(A, field="real", labeled=False)
assert len(orbit.representatives) == 18
```

All three methods accept `field="complex"` or `"real"`, and keyword options `labeled=True` and `max_cells=100_000`. By default the rows stay labeled. With `labeled=False`, the algorithm computes orbits on the labeled connected components using generators of the lattice automorphism group. It never identifies points by field conjugation alone.

| Method or attribute | Meaning |
| --- | --- |
| `S.number_of_connected_components(field, ...)` | Exact count. Use this for large linear charts where representatives would be too numerous to store. |
| `S.connected_components(field, ...)` | Tuple of `RealizationComponent` objects, empty for an empty locus. |
| `S.component_of(point, field, ...)` | Component of an exact coordinate tuple or an arrangement in the chart's row order. A scalar suffices in one variable. |
| `C.representative`, `C.arrangement()` | An exact parameter tuple and the corresponding arrangement. Even with `simplify=False` the tuple uses the requested chart's coordinates. |
| `C.index`, `C.field`, `C.labeled`, `C.space` | Zero-based position within this particular decomposition and its defining options. Indices can change with the choice of chart. |
| `C.labeled_indices`, `C.representatives` | Positions in the labeled partition and one sample per member, in corresponding order. Both tuples have length one for a labeled component. |
| `C.contains(point)` | Membership of a valid realization or coordinate tuple. Invalid points raise `ValueError` in both membership methods. |

Over the reals the projective quotient already identifies both orientations of the ambient frame. An arrangement and its mirror can give the very same point even when the frames obstruct a real lattice isotopy. Use [the isotopy solver](#certifying-an-isotopy) for paths in the original ambient coordinates.

**Algorithms and limits.** Independent coordinate blocks are treated as a Cartesian product. The complex algorithm splits rational primes into their geometric branches with Singular, tests intersections after removing the forbidden divisors and joins intersecting branches. It uses one rational elimination per pair of Galois orbits. An affine space with finitely many proper algebraic hypersurfaces removed has one complex component.

Real linear charts use exact chamber counts or deletion and restriction for representatives. Total orders with common cuts have a direct counting formula. Nonlinear charts use cylindrical decomposition with exact real algebraic roots. Plane curves use branch limits on critical fibers. For open subsets of higher-dimensional space it suffices to join full-dimensional sectors through admissible faces of codimension one. With incidence equations, the general algorithm keeps lower-dimensional contacts too. A rational change of coordinates makes the lifting polynomials monic up to constants, and derivative signs identify the limiting sections.

`max_cells` limits explicit enumeration. Depending on the algorithm this includes intermediate real cells, geometric components before joining, or a product of representative lists. The general real incidence algorithm also caps closure pairs at each level, including each cell's incidence with itself. Exceeding the budget raises `ValueError` without returning a partial count. Direct counts can exceed the limit. The limit does not bound projection time, Gröbner basis or automorphism work. These steps can dominate time and memory. The same space reuses its computed partition for later point queries.

The [executed notebook](notebooks/arrangements/connected_components.ipynb) derives a punctured curve with four real components, two after relabeling and one complex component. It also counts the labeled and unlabeled components for three larger examples.

#### Certifying an isotopy

```python
from fractions import Fraction
from hyperplane_arrangements import HyperplaneArrangement, RealizationSpace

A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1], [1, -1]])
S = RealizationSpace(A.intersection_lattice())
B = S.specialize(2)
assert A.lattice_isotopy(B, field="real").status == "opposite_signs"
result = A.lattice_isotopy(B)
assert result.isotopic is True and result.path.height == 1
middle = result.path.at(Fraction(1, 2))
assert set(middle.intersection_lattice()) == set(A.intersection_lattice())
```

`lattice_isotopy(A, B, *, field="complex", permutation=None, basis=None, max_minors=100_000, max_permutations=256, max_bends=16)` and `A.lattice_isotopy(B, ...)` return an `IsotopyResult`. Both arrangements must have the same ambient dimension and exact rational or algebraic coefficients with an embedding into the chosen field. For real paths use `field="real"` and a real embedding. Row $i$ ends at target row `permutation[i]`, up to nonzero scaling. Pass a sequence or a dictionary, e.g. the `isomorphism` from `compare_arrangements`. The default is the identity. Multiplicities are ignored throughout the path.

| `result.isotopic` | `result.status` and evidence |
| --- | --- |
| `True` | `certified`. Use `result.path.at(s)` at an exact real algebraic time $0\le s\le1$. The returned arrangement is in source order. |
| `False` | `different_lattice`, `opposite_orientation`, `opposite_signs`, `real_wall`, `discrete_coordinate`, `isolated_endpoint` or `all_obstructed`. Where applicable `result.obstruction` is the polynomial giving the obstruction. |
| `None` | `blocked_segment`, `nonlinear_incidence`, `permutation_limit` or `inconclusive`. This leaves open the existence of another path. |

With `permutation="auto"` the search matches the nonbases of the two matroids. It returns the first certified correspondence, or a negative answer only after excluding every correspondence. `result.tried` counts the complete bijections tested. The cap limits those bijections, while the work to find them can itself be exponential.

`library.disconnected_real_rows(t)` gives 15 normals in rank three. `library.disconnected_real_pair()` returns the arrangements at $t=4/3$ and $15/4$. Their chirotopes agree, yet two roots of $t^2-5t+5$ separate them on the normalized real line. The [full calculation](notebooks/arrangements/disconnected_realizations.ipynb) verifies all 455 signs and rules out alternative real paths and relabelings.

The solver interpolates the two normalized points, checking the equations as polynomial identities. For complex paths it also interpolates invertible frame completions. It avoids the zeros of all forbidden polynomials, including the frame determinant, using $t=s+ihs(1-s)$ for an integer height $h\ge0$. For real paths it checks the entire segment, then tries up to `max_bends` intermediate corners of the coordinate box. The chosen intermediate point is `path.via`, or `None` for a direct path. The real lift uses elementary row additions, positive scalings and half-turns. Opposite frame orientations obstruct a marked real path precisely when there is no unused ambient direction and every support component has even rank.

#### A prescribed one-parameter family

```python
from sage.all import QQ, PolynomialRing
from hyperplane_arrangements import LatticeFamily

t = PolynomialRing(QQ, "t").gen()
F = LatticeFamily([[1, 0], [0, 1], [1, 1], [1, t]])
assert F.real_walls() == (0, 1)
path = F.path(-1, 2)
assert path.height == 1
assert path.at(0).mat == F.specialize(-1).mat
```

`LatticeFamily(rows, *, parameter=None, max_minors=100_000)` accepts normal rows over `QQ[t]` or its fraction field. Both Sage's univariate ring and its multivariate ring with one generator work. For a realization space, prefer `S.as_family()` to `LatticeFamily(S.normals)`. It checks that the parameter varies freely on an open line, since the matrix alone does not impose the equations of the chart.

The generic rows must be nonzero and pairwise nonproportional. The cap counts the maximal square submatrices at the generic rank. `F.bad_factors` contains the monic irreducible factors for all poles and changes of the generic marked lattice. Taking the gcd over column choices for each row subset handles nonessential families, where individual minors can vanish harmlessly.

`F.path(a, b, field="complex")` finds a certified arc avoiding the exceptional values. `path.parameter_at(s)` evaluates the original parameter, and `path.at(s)` returns the arrangement. A forbidden endpoint raises `ValueError`. With `field="real"`, a wall between the endpoints also raises `ValueError`. That obstruction applies only within this family. See the [executed notebook](notebooks/arrangements/lattice_isotopy.ipynb) for examples with multiple forbidden values and changes of marking.

### Fast freeness, pair certification, and realization spaces

Use an exact base field for these computations. The comparison and realization functions below are available from the top-level package.

#### Freeness and comparisons

`A.freeness_test()` returns `is_free`, `exponents` (or `None` for a nonfree arrangement) and `method`. Use `weighted=True` for prescribed multiplicities. For ordinary rank-three arrangements, `chern_exponents` gives the candidate pair of roots when it exists. Read `is_free` for the decision.

`A.mdr()` is the least degree of a logarithmic derivation outside the polynomial multiples of the Euler field. In a nonessential arrangement, a constant vector along the common intersection gives degree zero. Use `essentialize=True` to remove these directions. With `return_witness=True` the result is a pair `(degree, field)` in the original coordinates, or `(None, None)` if the search finds no witness through `max_degree`.

| Operation | How to read the result |
| --- | --- |
| `compare_arrangements(A, B, check_poset=False)` | `same_matroid` and `isomorphism` describe the row matroids. Set `check_poset=True` for an additional lattice comparison. Both pair flags require equal characteristic and isomorphic matroids. `is_ziegler_pair` compares `essential_mdr_A` and `essential_mdr_B`. `is_terao_pair` compares freeness. |
| `certify_terao_pair(A_free, B_nonfree, verify_saito=False, check_poset=True)` | Checks the ordered pair without the modular filter. Inspect `certified` and `reason`. For a certified rank-three pair, `witness_B` is a verified non-Euler derivation of degree `mdr_B`. `is_char0_counterexample` additionally requires characteristic zero. |

#### Realization charts

`normalize_to_projective_frame(A, frame=None)` returns the transformed arrangement and four row indices. The four projective normals become the three coordinate points and `[1,1,1]`. Row order, multiplicities and coordinate names are preserved.

`A.realization_space()` constructs a chart over `QQ` from the rank-three incidence data. A point of the chart must make every entry of `equations` zero and every entry of `open_conditions` nonzero. The latter keep each independent triple independent and exclude coincident lines. For example, with four fixed lines the fifth normal has coordinates `[1,u,v]`.

```python
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                           [1, 1, 1], [1, 2, 3]])
chart = A.realization_space()
u, v = chart["ring"].gens()
assert chart["max_dim"] == 2
assert set(chart["open_conditions"]) == {u, v, u - v, u - 1, v - 1}
```

`components` describes the closures of the components meeting this open set. `n_params` counts the variables before the equations are imposed. `max_dim` gives the largest component dimension. If decomposition is skipped, for example with `decompose=False` or a degree limit, `num_components` and `max_dim` are `None`. Check `status` before interpreting an empty list.

#### Finding a degree drop

`univariate_jump_locus(family)` accepts rank-three families of normal rows or homogeneous linear forms over `QQ[u]` or its fraction field. Use a single parameter and exact coefficients. The rows of `library.ziegler_family_rows(u)` specialize to the arrangements in `library.ziegler_pair()` at `u = 5/3` and `u = 3`, up to row scaling.

```python
from sage.all import QQ
from hyperplane_arrangements import library, univariate_jump_locus

u = QQ["u"].gen()
result = univariate_jump_locus(library.ziegler_family_rows(u))
assert result["status"] == "exact_minor"
assert (result["generic_mdr"], result["target_degree"]) == (6, 5)
hit, = result["certified_roots"]
assert hit["root"] == 3 and hit["mdr"] == 5
assert result["generic_nullity"] == 0 and hit["nullity"] == 1
```

The default target is one degree below the generic `mdr`. Pass `degree=k` to test a particular degree, or `d1=k+1` for the same test. In a generically nonfree family these shortcuts skip the generic minimum-degree search, so `generic_mdr` can be `None`. The alias `univariate_nonfree_locus` performs the same computation. A dimension jump can occur even when both arrangements are nonfree, as in the example.

`bad_factors` excludes poles, zero rows and changes of the intersection lattice. Read `certified_roots` for verified jumps, one representative per irreducible factor over `QQ`. The status determines whether this list is exhaustive.

| Status | Scope |
| --- | --- |
| `exact_trivial` | No jump is possible in the target degree. |
| `exact_smith`, `exact_minor` | The list is complete outside the excluded factors. The default cutoffs for the generic matrix rank are `max_smith_cols=12` and `max_exact_cols=42`. |
| `candidates_only` | The search tested candidates reconstructed from modular computations. An empty list leaves open the possibility of a jump. |

### Saito criteria

`A.saito(G)` constructs a criterion for a list of rows in the ordinary logarithmic module $D(\mathcal A)$. Row indices in the output follow the supplied order. Omitting `G` uses the package's generating list. The criteria in Chu and Kaji's *A Saito-type generation criterion for logarithmic derivations* also apply to the following targets.

| Constructor | Target and normalising divisor |
| --- | --- |
| `A.saito(G, weighted=True)` | Prescribed orders $m_H$ from the arrangement. Each row must send $\alpha_H$ into $(\alpha_H^{m_H})$. The divisor is $\prod_H\alpha_H^{m_H}$. Order zero omits that condition. |
| `SaitoCriterion.from_hypersurface(f, G)` | Derivations sending $f$ into $(f)$, with divisor $f$. The polynomial must be reduced with a nonzero differential on every irreducible factor. The implementation checks this in the input characteristic. |
| `SaitoCriterion.from_module(H, G)` | The full-rank reflexive module spanned by the rows of the target matrix `H` over a polynomial ring over a field. The constructor checks the hypotheses and uses the gcd of the maximal minors of `H`. The rank can differ from the number of variables. |

With $r+1$ candidates in a target of rank $r$, generation is equivalent to the normalised minor ideal being the unit ideal or having height at least three. This test has no projective-dimension hypothesis. For a homogeneous list with proper ideal of height at least three, the list is minimal and the signed cofactors give its unique relation up to a nonzero scalar. Its degree is $\sum_i d_i-\deg q_M$. In the homogeneous unit-ideal case the report identifies a basis sublist.

```python
from hyperplane_arrangements import library

A, candidates = library.four_generic_planes()
criterion = A.saito(candidates)
report = criterion.check_generalized_saito()
assert report['generates'] and report['minimal']
assert report['height'] == 3 and report['relation_degree'] == 3
assert report['common_divisor_mod'] == 1
assert sum(c * row for c, row in zip(report['coefficients'], criterion.matrix.rows())) == 0
```

For $r+s$ candidates with $s\ge2$, a proper ideal of height at least three can occur even when the list fails to generate. Supply $s-1$ relations as rows of `B` to `partial_relation_certificate(B)`. It verifies the relations and tests both the normalised minor ideal and the ideal of maximal minors of `B`. A successful certificate proves generation and freeness of the syzygy module. A failed test on one particular `B` can leave generation open. Use `complete=True` to construct the missing relation. For two extra candidates, such a certificate exists for every generating list.

| Operation on `criterion` | Result |
| --- | --- |
| `scaled_minors()`, `cofactors()` | Normalised maximal minors keyed by retained row tuples, or signed minors in omitted-row order when there is one extra row. |
| `scaled_minor_ideal()`, `scaled_minor_ideal_height()` | The normalised ideal and its height. The package uses $+\infty$ for the unit ideal. |
| `same_reflexive_hull()`, `determinantal_divisor()` | Whether the span has the target's reflexive hull, and the span's determinantal divisor. The target's divisor is `criterion.divisor`. |
| `primitive_relation()` | For a full-rank list with one extra row, the signed cofactors divided by their common factor, including when the list fails to generate. |
| `unified_saito_diagnostic(verify=False)` | `generates_by_minors` reports `True`, `False`, or `None` when longer-list minors leave the question open. |
| `generates()`, `generation_defect()` | An independent module comparison, or the Krull dimension and vector-space dimension of the quotient by the candidate span. The zero quotient yields `dimension=-1`, `vdim=0`. |
| `syzygy_matrix()`, `fitting_ideal(j)` | Relations among the selected generators and the corresponding Fitting ideal. |
| `scaled_minor_components()`, `failure_locus_bounds()` | Minimal primes of the candidate ideal, or lower and upper bounds on the support of the quotient. The lower bound is exact for $r+1$ rows. For longer lists, `check_candidate_pd=True` also tests whether the candidate span has projective dimension at most one. |
| `nonfree_locus()`, `local_height_pd_report()` | For a generating list, the nonfree components of the target and their local height–projective dimension comparisons. |

[Worked examples from the paper](notebooks/arrangements/saito_criterion.ipynb#scaled-minors)

## Affine arrangements and chamber searches

Supply one row `a` per direction and its offsets `c` in the equation `a·x=c`. Fixed configurations use the **supplied** normal's scale and count each geometric hyperplane once. Use integers, `Fraction` or Sage rationals. A literal such as `0.1` is rejected because binary rounding can split a multiple intersection. Use `Fraction(1, 10)` for the exact decimal.

```python
from hyperplane_arrangements.chambers import build_flats, chamber_count, mobius_chamber_count
from hyperplane_arrangements.minimal_region_nd import search_offset_pool

normals = [(1, 0), (0, 1), (1, -2)]
offsets = [(2,), (0, 1), (0, 2)]
assert chamber_count(normals, offsets) == 12
assert mobius_chamber_count(build_flats(normals, offsets), ell=2) == 12
best, = search_offset_pool(normals, [1, 2, 2], pool=[0, 1, 2])
assert best.regions == chamber_count(best.normals, best.offsets_by_dir) == 12
```

### Counting a fixed configuration

The functions in `hyperplane_arrangements.chambers` work in standard Python. `chamber_count` returns just the total. `chamber_profile` computes the characteristic polynomial by deletion and restriction, using integer equations and distinct crossings along each line in the planar step.

```python
from hyperplane_arrangements.chambers import chamber_profile

cube = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
profile = chamber_profile(cube, [(0, 1)]*3 + [(1, 2)])
assert profile.coefficients == (1, -8, 24, -26)
assert profile.regions == 59 and profile.bounded_regions == 9
```

| Operation | Result |
| --- | --- |
| `chamber_profile(normals, offsets, ell=None)` | A `ChamberProfile` with `dimension`, `rank` and signed `coefficients` in descending powers of $t$, including trailing zeros. For an empty normal list, `ell` sets the dimension and defaults to zero. |
| `profile.bounded_regions`, `profile.relatively_bounded_regions` | The first counts bounded regions in ambient space. The second counts them after quotienting by the common lineality space. Three parallel planes in $\mathbb R^3$ give 0 and 2 respectively. |
| `build_flats(normals, offsets, ell=None)` | All nonempty flats, including ambient space. Each `Flat` has the same exact rational `key`, `witness` and direction basis `hull` as before. |
| `mobius_chamber_count(flats, ell=None)` | Independent count from the complete flat list in any order. Infers dimension when omitted. |
| `arrangement_plotting.plot_box_sections(normals, offsets, box=((0, 1),)*3, ax=None)` | Exact clipping of 3D planes to three rational coordinate intervals, including edge and point contacts. Returns a Matplotlib 3D axis. |

### Searching all real offsets

Searches merge parallel directions in first-occurrence order and add their multiplicities. Results and finite pools use **primitive integer normals** with positive first nonzero entry. Read offsets against `solution.normals`. Zero multiplicities give empty groups.

```python
from hyperplane_arrangements.chamber_bounds import restriction_chamber_bound
from hyperplane_arrangements.chambers import chamber_count
from hyperplane_arrangements.minimal_region_nd import search_offset_space

directions = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 2, 3)]
m = [2, 2, 1, 1, 1]
assert restriction_chamber_bound(directions, m) == 46
report = search_offset_space(directions, m, spectrum=True)
assert report.exact_minimum == 47
assert report.spectrum == (47, 48, 49, 50, 51, 52)
for s in report.witnesses:
    assert chamber_count(s.normals, s.offsets_by_dir) == s.regions
```

`search_offset_space(normals, multiplicities, *, spectrum=False, max_nodes=100_000, max_circuits=4096, initial=None)` works in any ambient dimension, including non-spanning inputs. Each member of `report.witnesses` realizes a distinct count with rational offsets. The first, `report.solution`, gives the best count found. An optional `initial` witness from another search must use the same primitive directions in the same order. Its count is recomputed.

| `report.status` | What is proved |
| --- | --- |
| `"optimal"` | The minimum over all real offsets is proved. The default search stops here. |
| `"complete"` | With `spectrum=True` the sorted tuple `report.spectrum` contains every attainable count. |
| `"node_limit"` | The search stopped after `report.nodes` strata. `lower_bound` and `upper_bound` bracket the minimum. `spectrum` is `None`, so a missing value may still be attainable. |

In every case `exact_minimum` is the common bound if the two bounds agree and `None` otherwise. The search visits intersections of rational linear equations in offset space. A direction circuit gives one equation for each choice of a plane in every participating family. Vanishing means those planes meet. Same-family equalities are forbidden. The remaining linear forms can simultaneously be kept nonzero at a rational point, so these witnesses cover real offsets as well. See the [worked example and proof of the missing count](notebooks/chambers/offset_spectrum.ipynb).

The number of strata can grow exponentially. `max_nodes` limits the total number visited across factors. Set it to zero for initial bounds and direct constructions. `max_circuits` limits the equations the algorithm needs in each enumerated factor, including the same-family collisions of explicit copies. Oversized independent-set tables or excessive equation counts raise `ValueError`. A failed precomputation supplies no certificate.

For a large parallel family the solver can project out its offsets. Moving one plane changes its contribution only at finitely many exceptional levels. On a stratum of the remaining offsets the solver combines the reductions at distinct levels by a subset-sum calculation, so **one node can yield several counts**. The budget then covers a single representative plane and any required pairwise comparisons of its exceptional levels. A witness still lists every offset explicitly.

```python
from hyperplane_arrangements.minimal_region_nd import search_offset_space

rows = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, -1, 0)]
report = search_offset_space(rows, [2, 2, 2, 50, 2], spectrum=True)
assert report.spectrum == tuple(r for a in range(16, 20)
                                for r in range(51*a + 714, 53*a + 701))
assert len(report.witnesses) == 88
```

The [58-plane example](notebooks/chambers/offset_spectrum.ipynb#ranges) gives a separate argument for the four intervals and explicit configurations realizing every integer in them.

`chamber_bounds.restriction_chamber_bound(normals, multiplicities, max_subproblems=1024)` gives an unconditional lower bound. Deleting a family adds back one restricted count per plane. If several families project to one direction, that class retains at least the **maximum** of their multiplicities. Independent factors multiply. After the subproblem budget, the bound uses independent subarrangements. Use `max_subproblems=None` to explore all deletion orders.

For one minimally dependent family of directions, `chamber_bounds.circuit_capacity(m)` is the middle coefficient of $\prod_i(1+t+\cdots+t^{m_i-1})$. The exact minimum is $\prod_i(1+m_i)-\prod_i m_i-\mathrm{circuit\_capacity}(m)$. The default search constructs an attaining configuration without visiting any strata.

With two planes in each of $n$ directions forming one circuit, `minimal_region_nd.two_plane_circuit_minima(normals)` returns two `SolutionND` objects realizing the **two smallest distinct chamber counts**. Their difference is the Catalan number $C_{\lfloor n/2\rfloor}$. Pass one rational normal per direction and read each offset in the scale of the returned primitive normal. The construction also works in a larger ambient space. See the [proof of the gap and uniqueness up to translation and scaling](notebooks/chambers/offset_spectrum.ipynb#catalan).

```python
from hyperplane_arrangements.minimal_region_nd import two_plane_circuit_minima

axes = [tuple(int(i == j) for i in range(5)) for j in range(5)]
best, second = two_plane_circuit_minima(axes + [(1, 2, 3, 4, 5)])
assert (best.regions, second.regions) == (645, 650)
```

For the full spectrum of one circuit with $d$ doubled directions and all others singletons, the solver groups equal gaps after scaling by the circuit coefficients. It checks $2^d+d$ labelled equations against `max_circuits` before grouping. The default budget admits $d\le11$. The [worked example](notebooks/chambers/offset_spectrum.ipynb#repetitions) derives the bound behind this search and realizes all 258 distinct counts for 11 doubled directions.

`chamber_bounds.subset_sum_capacity(repetitions)` gives the largest number of labelled subsets with the same sum for distinct positive weights repeated the specified numbers of times. For repetitions $p_1\ge\cdots\ge p_s$, this is the middle coefficient of $\prod_{j=1}^s(1+t^j)^{p_j}$. For instance, `subset_sum_capacity([4, 2]) == 14`. Here the arguments count copies of each gap size. The arguments of `circuit_capacity` count planes per direction.

For general multiplicities on one circuit, if at most three directions have multiplicity greater than one, every integer between the minimum and $\prod_i(1+m_i)-\prod_i m_i$ is attainable. The solver constructs a witness for each value directly. For example, 40 lines in each of three directions give all 1,201 counts from 3,721 through 4,921.

To keep explicit results manageable, a direct circuit interval with $N$ counts, $d$ families and largest multiplicity $k$ requires $N(d+k)\le 4{,}000{,}000$. When combining factors, the corresponding limit is $Nd\le 4{,}000{,}000$ for distinct product counts and all merged families. Larger outputs raise `ValueError`. Omit `spectrum=True` if only the minimum is needed.

### Other searches and Sage conversions

- `minimal_region.GreedyCutAllSolver(normals, max_counts).solve_all()` returns the best configuration found at each reached count vector. `minimal_region.solve_minimal(normals, max_counts)` selects the full vector. The search follows legal placements. Combine its realized count with a matching [lower bound](#certified-planar-chamber-lower-bounds) to prove an unrestricted minimum.
- Both entry points accept `backend="python"`, `"cpp"` or `"auto"` (default). Automatic selection uses Python for small or quasi-saturated cases and tries the multithreaded C++ solver for larger searches. It falls back to Python if compilation is unavailable. Both implementations visit seed points in the same order.
- Read the returned direction order from `solution.normals` and the corresponding offsets from `solution.offsets_by_dir`. With `return_all_minimal=True`, iterate over `(solution, *solution.alternatives)` to include all tied configurations found by the search. Parallel runs can choose different primary representatives.
- `minimal_region.saturated_directions(normals, offsets)` returns original nonempty row indices whose direction covers every crossing. Parallel rows contribute together. Labelled lines must be distinct. `minimal_region.is_quasi_saturated` counts distinct geometric lines after merging parallel families. `minimal_region.constructive_closure` closes a planar subset under multiple crossings.
- `minimal_region_nd.search_offset_pool` minimizes over the specified finite pool. Set `all_minimizers=True` for every minimizing witness. Requiring the first direction to include zero (`pin_origin=True`) can change the optimum. In the first [affine example](#affine-arrangements-and-chamber-searches) the restricted minimum is 13. The positive integer `max_configs` (default 200,000) limits the original Cartesian product, including any pinning. For a large family, the solver can pick the cheapest single-plane increments in place of enumerating its subsets. Asking for every tie can still produce a large result.
- `minimal_region_nd.solve_minimal_nd` searches legal placements using affine flats. The directions must span the ambient space. The realized configuration supplies an upper bound. The default `max_seed_radius=None` uses small lattice shells followed by the moment curve. An explicit nonnegative integer limits the lattice shells and can prevent reaching the target.
- `HyperplaneArrangement.cone(normals, offsets)` gives the central cone. The last variable is `t` and row zero is `t=0`, followed by the distinct rows `(a,-c)`. The cone has twice as many real chambers. Over `QQ`, `A.decone(hyperplane=0)` recovers a `SolutionND` in the chart $H\cdot x=1$, eliminating the first nonzero coordinate of the selected wall. Scaling $H$ divides the offsets by the same factor.
- `A.search_restriction(hyperplane=0, method="greedy")` returns the realized `solution`, its `cone`, and `matches_input` comparing the chamber counts. For a wall of a rational arrangement, `method="exact"` uses the deconed input as a starting witness and exposes the `OffsetSearch` as `certificate`. It accepts `spectrum`, `max_nodes` and `max_circuits`. `is_minimal` is `True` or `False` for a proved decision about the original cone and `None` when undecided. Matching one witness alone does not certify optimality.
- `affine.to_sage_affine(normals, offsets)` builds the native affine arrangement. `affine.yoshinaga_multi_bound(normals, offsets)` computes the planar bound from the Sage multirestriction exponents.

## Field reconstruction

`ConvexPolyhedralDomain` accepts facet inequalities `a·x+b ≤ 0` in row order `(a,b)`. Explicit inequalities retain their input order. When using `from_vertices`, facet indices follow the inequality order of Sage's exact convex hull. Use `ConvexPolyhedralDomain.whole_space(d)` for the unconstrained model. `PolyhedralComplex` accepts face-to-face convex cells. Tangency applies to exterior facets, including the boundaries of holes. Across shared faces, `smoothness=r` matches derivatives through order `r`.

```python
from fractions import Fraction as F
from hyperplane_arrangements import ConvexPolyhedralDomain, l_shape

P = ConvexPolyhedralDomain.from_vertices([(0, 0), (-1, 0), (0, -1)])
assert P.dimension(3) == 8 and P.cross_check(3)

X = l_shape()
data = [((1, F(1, 2)), (1, 0)), ((F(1, 2), 1), (0, -1))]
report = X.fit(data, degree=3, method='syzygy')
assert report.dimension == 18 and report.interpolates
velocities = report.field.evaluate([p for p, u in data])
```

| Operation | Result |
| --- | --- |
| `basis(degree, method='restriction', constraint=None)` | Trial fields of degree at most `degree`. Use `method='syzygy'` for the independent graded construction. Constraints include `'divergence-free'`, `'curl-free'` (planar), `'harmonic'`, and a linear differential operator. |
| `fit(data, degree, vorticity=...)` | `FitReport` with `field`, `residual`, `dimension`, `rank`, `augmented_rank` and `exact`. Vorticity observations use the planar curl. |
| `fit_to_tolerance(data, tolerance)` | First degree meeting the velocity sum-of-squares tolerance, returned in `report.degree`. Use `exact=True` to certify each degree over the geometry’s coefficient field. |
| `select_degree(data, degrees)` | Degree and block leave-one-observation-out scores for velocity data. |
| `tangent_space(point)`, `residual_floor(data)` | Admissible velocities at a point and least possible velocity SSE across degrees, including repeated observations. |
| `lagrange_interpolant(data)`, `interpolation_degree_bound(data)` | Constructive interpolation of compatible data, including the divergence-free construction. |
| `X.fit_legendre(data, degree, smoothness=0, constraint=None, vorticity=())` | Numerical `FitReport` from local Legendre polynomials on bounded planar cells. |
| `X.gluing_matrix(k, smoothness=r, sparse=True)` | Exact matching equations in sparse format, in the same order as the default dense matrix. |
| `field.evaluate_exact(point, cell=None)` | Velocity over the coefficient field. Without a specified side all incident traces must agree. |
| `field.interface_orders()`, `field.is_smooth(r)` | Exact matching orders for all shared faces and a test of agreement through order `r`. |

`InterpolationData.from_pairs(data)` preserves repeated sites. With `report.exact`, the ranks certify interpolability when `rank == augmented_rank` and uniqueness when `rank == dimension`. Floating-point inputs to `fit` yield numerical ranks. The `fit` method computes least-squares coefficients numerically in both cases. Use `lagrange_interpolant` for an exact constructive field from compatible rational data. `hyperplane_arrangements.fit.evaluation_matrix(geometry, data, basis)` exposes the design, observation vector and exactness flag.

`fit_to_tolerance(data, 0)` checks every degree from zero upward using exact arithmetic whenever the observations can be represented in the exact coefficient field. This preserves the binary values of floating-point measurements, including nearly coincident sites. For a positive tolerance and measured data, the default search uses numerical residuals. The tolerance applies to the sum of squared errors across all observations, including repeats.

`VectorField.v` is the Sage vector of components, and `u.evaluate(points)` / `u.vorticity(points)` evaluate it numerically in NumPy. `u.dehomogenize()` projects a homogeneous field to `t=1`. `VectorFieldModule.coefficient_matrix()` has one row per field. `degrees()` sorts the degrees, while iterating over generators preserves their order. The module provides `graded_component`, `affine_basis`, `divergence_free`, `curl_free` and `harmonic`.

For a convex domain, `P.boundary_matrix(degree)`, `P.stream_function_basis(degree)`, `P.is_tangential(field)`, `P.tangency_defect(field)`, `P.sample_boundary()` and `P.boundary_leakage(field)` expose the boundary conditions. For a complex, `X.gluing_matrix(degree)` assembles the trace conditions, and `evaluate`, `vorticity`, `divergence`, `sample_boundary` and `boundary_leakage` match `ConvexPolyhedralDomain`. The piecewise field provides `interface_mismatch`, `boundary_leakage` and `smoothness_profile`. Named decompositions include `l_shape`, `plus_shape`, `square_annulus` and `irregular_annulus`.

### Exact local interpolation on a complex

Each term in `X.lagrange_interpolant` is supported on the closed cells containing its site. With `local=True`, the cardinal polynomial needs zeros only at the other sites on those cells. A supplied `direction` must separate pairs of sites in a common cell. The default `local=False` requires a globally separating direction. Use identical options in `interpolation_degree_bound`. These bounds apply to the construction and can exceed the least interpolating degree.

```python
from fractions import Fraction
from hyperplane_arrangements import LegendreFitPlan, l_shape

X = l_shape()
h = Fraction(1, 2)
sites = [(h, h), (1+h, h), (h, 1+h)]
values = [(1, -1), (0, 1), (-1, 0)]
data = list(zip(sites, values))
options = dict(smoothness=1, divergence_free=True)
assert X.interpolation_degree_bound(data, **options) == 12
assert X.interpolation_degree_bound(data, local=True, **options) == 8
f = X.lagrange_interpolant(data, local=True, **options)
assert all(f.evaluate_exact(p) == list(u) for p, u in data)
assert f.is_smooth(1) and all(g.divergence() == 0 for g in f)
assert f.interface_orders() == {(0, 1): 1, (0, 2): 1, (1, 2): 2}
```

For each incident pair, `interface_orders()` gives the highest matching derivative order, `-1` for a discontinuity and `+Infinity` for identical pieces. It compares polynomials on the full affine hull, including shared vertices and unbounded faces. This requires exact coefficients in characteristic zero. For measured fields, `smoothness_profile` gives sampled jump norms.

### Repeated measurements on bounded planar cells

With the same sites, compute one numerical singular value decomposition for several sets of velocities and planar vorticities.

```python
plan = LegendreFitPlan(X, sites, 5, smoothness=1,
                       constraint="divergence-free", vorticity_points=[(1, h)])
reports = plan.fit_many([values] * 3, vorticity=[[-6], [0], [6]])
assert (plan.dimension, plan.rank) == (8, 7)
assert all(r.residual < 1e-20 for r in reports)
```

For `n` velocity sites and `m` curl sites, `plan.fit` takes arrays of shapes `(n, 2)` and `(m,)`. Add a leading batch axis for `fit_many`. Repeated sites are retained. At a shared point with only continuous matching, use `vorticity_cells` to specify the side of each curl measurement. The one-shot equivalent `X.fit_legendre` accepts `(point, curl, cell)` triples. Both paths support `'divergence-free'`, `'curl-free'` and `'harmonic'`. Observation ranks are numerical. The solver raises `LinAlgError` if its numerical constraint nullity disagrees with the exact dimension.

For repeated numerical fits, `PolynomialModel(fields, dimension)` converts an exact single-cell basis into a monomial coefficient tensor. Set `orthonormal=True` to use an orthonormal basis of its coefficient space. A one-dimensional model accepts a univariate Sage polynomial ring. The methods `velocity_matrix`, `normal_matrix` and `divergence_matrix` act on arrays of points. In two dimensions, `curl_matrix` gives the scalar curl. Use `velocity(coefficients)` to obtain the fitted field as a function.

On a bounded planar complex, `legendre_fit.exact_legendre_basis(X, degree, smoothness=r, constraint=None)` returns the exact space as an orthonormal coefficient matrix for `LocalLegendreField`, whose `velocity_matrix`, `curl_matrix`, `divergence_matrix`, `normal_matrix` and `constraint_matrix` give the observation and constraint rows. `coefficient_model.least_squares` solves for many right-hand sides with unit-norm columns, `block_loo_scores(design, targets, d)` scores them with one factorization, and `field_tools.rk4_trajectories` integrates particle paths.

`hyperplane_arrangements.baselines` contains the comparison fits, independent of Sage. `DivergenceFreeGaussian(sites, shape)` is the matrix-valued Gaussian kernel with `velocity_matrix`, `normal_matrix`, `curl_matrix`, `fit(targets, ridge)` and `fit_boundary_penalized(targets, ridge, weight, normal_rows)`. `P3StreamSpace(nodes, triangles, boundary_psi)` is the space of rotated gradients of cubic stream functions on a triangulation, fitted with a C⁰ interior-penalty regularizer.

[Vector-field reconstruction examples](notebooks/reconstruction/planar_interpolation.ipynb) · [Local interpolation and repeated fits](notebooks/reconstruction/patch_interpolation.ipynb) · [Experiments of the fitting paper](notebooks/reconstruction/paper_experiments.ipynb)

## Certified planar chamber lower bounds

`chamber_bounds.chamber_lower_bound(m, *, normals=None, exponents=None,
max_multiplicity=None, allowed_supports=None, method="integer", max_nodes=1000,
max_variables=512)` returns a `ChamberLowerBound` record. This is a lower bound
for **real affine line arrangements** with the specified distinct directions
and positive multiplicities, rather than another offset-search algorithm.

```python
from hyperplane_arrangements.chamber_bounds import chamber_lower_bound

r = chamber_lower_bound([2, 2, 2, 2],
                        normals=[(0, 1), (1, 0), (1, 2), (2, 1)])
assert r.lower_bound == r.exact_minimum == 26
assert r.gap_lower_bound == 1             # Yoshinaga = 25

capped = chamber_lower_bound([2] * 6, max_multiplicity=3)
assert capped.lower_bound == 55
assert not capped.is_unconditional        # only configurations with p_k=0, k>3
assert capped.gap_lower_bound is None     # no unrestricted gap is inferred
```

The capacity model records the number `x_S` of intersection points with exact
support `S`. For each pair `{i,j}`, `sum_{S containing i,j} x_S = m_i*m_j`.
Eliminating the double-point variables leaves a packing LP/IP on `|S| >= 3`.
It includes the sharp three-direction capacity, affine Melchior,
Kelly–Moser/Csima–Sawyer ordinary-point bounds (with infinity correction), and
the three-rich-points bound. Maximizing
`omega = sum(binomial(|S|-1,2)*x_S)` gives
`1 + sum(m) + sum(m_i*m_j, i<j) - floor(omega_upper_bound)`.

The implementation uses an exact rational simplex and exact integer
branch-and-bound, **without an optimization dependency**. `method="linear"`
solves the rational relaxation; `method="integer"` imposes integrality. The
final result also takes the maximum with the small-subarrangement and ordinary
bounds, known Yoshinaga exponents, and the four-direction all-two theorem.
Multiplicities all equal to two have exponents `(n,n)` for `n >= 2`; otherwise
`exponents=(d1,d2)` may supply known exponents (the caller must establish them;
only their shape and sum are validated). The empty list gives the empty
arrangement with one chamber. Zero multiplicities, floats, duplicate directions,
and noninteger normal coordinates are rejected, not rounded or merged.

| Field / helper | Meaning |
| :--- | :--- |
| `lower_bound`, `component_bounds` | Combined integer bound and its component bounds. |
| `is_unconditional` | False if a nontrivial multiplicity ceiling or an allowed-support list was supplied. |
| `omega_upper_bound` | Certified upper bound for all feasible solutions of the chosen relaxation. Use this to obtain a chamber lower bound. |
| `omega_feasible`, `support_counts` | A feasible relaxation objective and support counts. They need not be geometrically realizable. In integer mode they are the incumbent, not an upper bound. |
| `status`, `nodes` | `optimal` or `node_limit`, and the number of LP solves. `optimal` refers only to the relaxation. |
| `exact_minimum` | Known unrestricted minimum, only for at most three directions or four all-two directions supplied via `normals`. Otherwise `None`. |
| `gap_lower_bound` | Unrestricted gap over known Yoshinaga bound, or `None` if the class is restricted or exponents are unavailable. |
| `triple_capacity(a,b,c)` | Sharp three-direction capacity, invariant under permutation. |
| `ordinary_point_lower_bound(m)` | Universal affine ordinary-point floor `q(m)`. |
| `subarrangement_chamber_bound(m)` | Maximum obtained from all one-, two-, and three-direction subarrangements. |
| `ceiling_chamber_bound(m, max_multiplicity=None)` | Closed-form ordinary-point bound, with an optional class restriction. |
| `minchamber_four_double(normals)` | Exact 25/26 classification by B2 type. |

`allowed_supports` lists **exact supports of points of multiplicity at least
three**, with zero-based indices in input order. Ordinary double points remain
allowed; unlisted higher supports are forbidden. An empty list permits only
double points. Example: `allowed_supports=list(combinations(range(5), 3))`
with six multiplicities equal to two and `max_multiplicity=3` gives bound 60 in
LP mode and 61 in integer mode. Both are conditional bounds.

There are exponentially many support variables. `max_variables` rejects
oversized models instead of dropping constraints or variables.
`max_nodes` limits the integer search: on `status="node_limit"`, pending-node
LP bounds still provide a **valid** `omega_upper_bound`; the resulting chamber
bound may be weaker. This is a node budget, not a time limit. Exact arithmetic
and rebuilding tableaux favor modest direction sets; larger problems can be
slow even when the node budget is small.

The executed Python 3 walkthrough is
[Chamber lower bounds notebook](notebooks/chambers/planar_chambers.ipynb#certified-bounds).
