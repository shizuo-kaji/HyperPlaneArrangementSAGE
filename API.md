# Package API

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
| `A.constructive_closure(indices, k=2)`, `A.minimal_constructive_subset(k=2)` | Original row indices of the closure or of a smallest generating set. Here `k=2` selects rank-two flats. |
| `A.s_invariant(k=2)`, `A.subarrangement(indices)` | Size of a smallest generating set, or the arrangement on the selected rows with their original coordinates and multiplicities. |
| `A.minimal_generators(weighted=False, method='jacobian')`, `A.degrees(weighted=False)` | Generators and sorted degrees of the ordinary (`weighted=False`) or weighted (`weighted=True`) logarithmic derivation module. |
| `A.graded_basis(degree)`, `A.is_logarithmic(field, weighted=False)` | Homogeneous degree-`degree` basis of `D(A)`, or logarithmic membership test. |
| `A.restriction(i)`, `A.deletion(i)`, `A.localization(indices)` | Restricted, deleted or localized arrangement. |
| `A.to_sage()` | Native Sage arrangement, including `regions()`, `matroid()` and `is_essential()`. |

Presets such as `library.type_B(4)`, `library.shi(3)` and `library.ziegler_pair()` live in `hyperplane_arrangements.library`. For deletion surveys, import `deletion_survey` and `format_deletion_survey` from `hyperplane_arrangements.deletions`. For a planar drawing, use `plot_arrangement(A, ...)` in `hyperplane_arrangements.arrangement_plotting`.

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

Supply one row `a` per direction and its offsets `c` in the equation `a·x=c`. The counter accepts rational inputs and counts each geometric hyperplane once. `chamber_count` selects the planar intersection algorithm or the higher-dimensional Möbius algorithm from the input dimension.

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

- `minimal_region.GreedyCutAllSolver` and `solve_minimal` explore legal placements of planar lines. Pass `backend="auto"` (default), `"python"`, or `"cpp"`: `auto` uses the interned-bitmask Python engine on small/quasi-saturated problems and the multithreaded C++ binary (via `ensure_cpp_solver()`) on large searches, falling back cleanly to Python when no native compiler is available. `solve_all()` returns the best configuration found for each reached multiplicity tuple; `solve_minimal(normals, max_counts, backend="auto")` returns the witness for the full count vector. Read the direction order from `solution.normals`. Each entry stores the representative configuration in `offsets_by_dir` and any additional tied configurations (`return_all_minimal=True`) in `alternatives`. `minimal_region.constructive_closure` closes a planar subset under multiple crossings.
- `minimal_region_nd.search_offset_pool` checks all multiplicity-compatible assignments over the specified finite pool. Set `all_minimizers=True` for every minimizing witness. Restricting a direction to include zero (`pin_origin=True`) can change the optimum. In the example above the restricted minimum is 13.
- `minimal_region_nd.solve_minimal_nd` searches legal placements using affine flats. The directions must span the ambient space. In dimensions three and higher its realized configuration supplies an upper bound on the unrestricted minimum.
- `HyperplaneArrangement.cone(normals, offsets)` gives the central cone. The last variable is `t` and row zero is `t=0`, followed by the distinct rows `(a,-c)`. The cone has twice as many real chambers. `A.search_restriction(hyperplane=0)` returns the realized `solution`, its `cone`, and `matches_input` comparing the chamber counts.
- `affine.to_sage_affine(normals, offsets)` builds the native affine arrangement. `affine.yoshinaga_multi_bound(normals, offsets)` computes the planar bound from the Sage multirestriction exponents.

## Field reconstruction

`ConvexPolyhedralDomain` accepts facet inequalities `a·x+b ≤ 0` in row order `(a,b)`. Explicit inequalities retain their input order. When using `from_vertices`, facet indices follow the inequality order of Sage's exact convex hull. Use `whole_space(d)` for the unconstrained model. `PolyhedralComplex` accepts face-to-face convex cells. Tangency applies to exterior facets, including the boundaries of holes. Across shared faces, `smoothness=r` matches derivatives through order `r`.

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
| `fit_to_tolerance(data, tolerance)` | FitReport at the first degree meeting the velocity SSE tolerance. Read the degree from `report.degree`. |
| `select_degree(data, degrees)` | Degree and block leave-one-observation-out scores for velocity data. |
| `tangent_space(point)`, `residual_floor(data)` | Admissible velocities at a point and least possible velocity SSE across degrees, including repeated observations. |
| `lagrange_interpolant(data)`, `interpolation_degree_bound(data)` | Constructive interpolation of compatible data, including the divergence-free construction. |
| `X.fit_legendre(data, degree)` | Numerical `FitReport` from the local Legendre basis on bounded planar cells. |

`InterpolationData.from_pairs(data)` preserves repeated sites. With `report.exact`, the ranks certify interpolability when `rank == augmented_rank` and uniqueness when `rank == dimension`. Floating-point inputs yield numerical ranks. The `fit` method computes least-squares coefficients numerically in both cases. Use `lagrange_interpolant` for an exact constructive field from compatible rational data. `hyperplane_arrangements.fit.evaluation_matrix(geometry, data, basis)` exposes the design, observation vector and exactness flag.

`VectorField.v` is the Sage vector of components, and `u.evaluate(points)` / `u.vorticity(points)` evaluate it numerically in NumPy. `u.dehomogenize()` projects a homogeneous field to `t=1`. `VectorFieldModule.coefficient_matrix()` has one row per field. `degrees()` sorts the degrees, while iterating over generators preserves their order. The module provides `graded_component`, `affine_basis`, `divergence_free`, `curl_free` and `harmonic`.

For a convex domain, `P.boundary_matrix(degree)`, `P.stream_function_basis(degree)`, `P.is_tangential(field)`, `P.tangency_defect(field)`, `P.sample_boundary()` and `P.boundary_leakage(field)` expose the boundary conditions. For a complex, `X.gluing_matrix(degree)` assembles the trace conditions, and `evaluate`, `vorticity`, `divergence`, `sample_boundary` and `boundary_leakage` match `ConvexPolyhedralDomain`. The piecewise field provides `interface_mismatch`, `boundary_leakage` and `smoothness_profile`. Named decompositions include `l_shape`, `plus_shape`, `square_annulus` and `irregular_annulus`.

For repeated numerical fits, `PolynomialModel(fields, d, orthonormal=True)` stores an exact single-cell basis as a monomial coefficient tensor in an orthonormal basis of the same coefficient space. Its `velocity_matrix`, `normal_matrix`, `divergence_matrix` and `curl_matrix` act on arrays of points, and `velocity(coefficients)` returns the fitted field as a function. On a bounded planar complex, `legendre_fit.exact_legendre_basis(X, degree, smoothness=r, constraint=None)` returns the exact space as an orthonormal coefficient matrix for `LocalLegendreField`, whose `velocity_matrix`, `curl_matrix`, `divergence_matrix`, `normal_matrix` and `constraint_matrix` give the observation and constraint rows. `coefficient_model.least_squares` solves for many right-hand sides with unit-norm columns, `block_loo_scores(design, targets, d)` scores them with one factorization, and `field_tools.rk4_trajectories` integrates particle paths.

`hyperplane_arrangements.baselines` contains the comparison fits, independent of Sage. `DivergenceFreeGaussian(sites, shape)` is the matrix-valued Gaussian kernel with `velocity_matrix`, `normal_matrix`, `curl_matrix`, `fit(targets, ridge)` and `fit_boundary_penalized(targets, ridge, weight, normal_rows)`. `P3StreamSpace(nodes, triangles, boundary_psi)` is the space of rotated gradients of cubic stream functions on a triangulation, fitted with a C⁰ interior-penalty regularizer.

[Vector-field reconstruction examples](notebooks/reconstruction/planar_interpolation.ipynb) · [Experiments of the fitting paper](notebooks/reconstruction/paper_experiments.ipynb)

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
