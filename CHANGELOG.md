# API changes

## 2026-12-27 · Arrangement Lab

- [Arrangement Lab](README.md#interactive-web-app) unifies **Arrangements**, **Chambers**, and **Fields** around one shared planar line arrangement (`#arrangements`, `#chambers`, `#fields`, and `#fields3d`), opening by default on **Fields · Pentagon** (`#fields?preset=pentagon_domain`) and replacing the earlier standalone `#spectrum`, `#recon2d`, and `#recon3d` tabs.
- `docs/js/construction.js` adds dynamic GeoGebra-style constructions (points on lines, crossings, parallel/perpendicular lines, algebra input parser, and multiplicity editing syntax `^m`, `[m=...]`, `Weight(...)`, `Weights(...)`).
- `docs/js/rational.js` and `docs/js/planar.js` support weighted logarithmic derivations, weighted Saito diagnostics, Ziegler multirestriction, exact `BigInt` flat masks, and parallel-family multiplicity editing. `computeMinimalGenerators3D` searches through degree 6 by default, and `saitoDiagnostic3D` reports `classification: 'undetermined'` when a truncated basis cannot decide freeness.
- `docs/js/presets.js` provides 18 curated 2D presets across four categories with mode-curated catalogs, *What to observe* guides, and DOM-free SVG thumbnails; `docs/js/field_fit.js` and `docs/js/field_3d.js` implement 2D conforming piecewise shifted-Legendre fitting, 3D polyhedral benchmarks with observation guides, PIV comet tracers, wall-departure detection, and Lagrangian area/volume preservation.
- The web update leaves the Sage API unchanged.

## 2026-12-27 · Piecewise polynomial interpolation

- `X.lagrange_interpolant(data, local=True)` and `X.interpolation_degree_bound(data, local=True)` use only sites in shared closed cells for cardinal factors. The default still separates all sites. The local interpolant can differ between sites. `fit_to_tolerance` uses the smaller bound for complexes when it derives a search limit.
- `X.gluing_matrix(k, sparse=True)` returns a sparse Sage matrix in the same column and row order. `PiecewiseField.interface_orders()` and `is_smooth(order)` certify polynomial matching over exact fields of characteristic zero. The constructor checks the number and spatial dimension of the pieces.
- `field.evaluate_exact(point, cell=None)` and `X.evaluate_exact(field, point, cell=None)` return exact velocities. At an interface the default checks that the values agree. An explicit cell selects one trace.
- `X.fit_legendre` now accepts `vorticity` and built-in differential constraints. Import `LegendreFitPlan` from the package to fit several measurement sets at fixed sites. Both paths use numerical ranks and check the constraint nullity against the exact dimension.
- `exact_legendre_basis` can orthonormalize disjoint coefficient blocks independently. The spanned space is unchanged. Recompute coordinates if using a previously stored basis.
- Empty batches have shapes `(0, d)` for piecewise velocities and `(0,)` for scalar diagnostics. Sampled interface jumps include points along unbounded directions.

## 2026-12-27 · Logarithmic modules and minimal free resolutions

**Generator changes.** `A.minimal_generators()` now defaults to `method="basis"`.
The ordinary case puts Euler first, with the other fields annihilating the first
defining form. Different bases can change the order, signs and coefficients in
stored relations. Recompute relations from the same generator list. The
`"jacobian"` and `"syzygy"` options remain available. The Jacobian method
also uses the first defining form for the Euler projection. All-one weights
reuse the ordinary module. `A.Q` expands only on first use.

**Resolution indexing.** `A.minimal_free_resolution()` returns a
`MinimalFreeResolution`. Its `matrix(0)` consists of generator columns,
`matrix(1)` gives their relations and `betti(0)` gives the generator degrees.
`A.free_resolution()` retains Sage's ambient quotient convention. It now
uses those same matrices at indices one higher, without padding or changing
generator order. Both methods and the global and local projective dimension
methods accept `weighted=True`. `graded_dimension` now defaults to `"auto"`,
and `graded_basis` still defaults to `"linear"`. Both accept `method="resolution"`.

**New modules and invariants.** `A.logarithmic_forms(p=1, weighted=False)`
returns a `LogarithmicForms` object with rational generators, polynomial
numerators, graded bases, pairing, wedge, exterior derivative and a minimal
resolution. The grading assigns degree zero to $dx_i$. Added `A.is_tame()`,
`A.solomon_terao_polynomial()` and `A.characteristic_polynomial(weighted=True)`.
The default characteristic polynomial still uses the reduced arrangement.
See the [API](API.md#minimal-resolutions) and [executed examples](notebooks/arrangements/logarithmic_forms.ipynb).

## 2026-12-26 · SageMath conventions and distribution metadata

The [SageMath reference](reference/index.rst) draws its API entries from the
same docstrings as Sage's interactive help. The [oriented matroid examples](reference/signs.rst)
use existing methods and retain the input labels when computing signs from the normal matrix.

The arrangement, realization and reconstruction objects use Sage's display
conventions. Printed summaries have changed. Use the documented attributes
for programmatic access. Sage can now save and load a `RealizationComponent`.
Loading recomputes the decomposition from the stored chart, sample and
options, so it can cost as much as the original component lookup.

Source builds require setuptools 77.0.3 or newer. The license is still MIT.
Both source and wheel metadata use the SPDX expression and include the license
file. The optional `docs` extra provides Sphinx.

## 2026-12-26 · Connected components of realization spaces

Added [three methods](API.md#connected-components) on `RealizationSpace` over `QQ`. All default to complex points with fixed labels. Set `field="real"` for the real locus and `labeled=False` for the quotient by lattice automorphisms.

| Method | Result |
| --- | --- |
| `S.number_of_connected_components(...)` | Exact count, with direct counting algorithms for linear real charts and open complex charts. |
| `S.connected_components(...)` | Tuple of `RealizationComponent` objects with exact samples, labeled orbit members, `arrangement()` and `contains(point)`. |
| `S.component_of(point, ...)` | Component of a valid parameter tuple or realization in row order. |

The `max_cells` option defaults to 100,000. An exhausted enumeration raises `ValueError`. No migration is required. `S.components()` still returns the ground-field minimal primes of the closure. The new counts concern the normalized projective quotient, where real frames of either orientation are identified.

## 2026-12-26 · Realization spaces and lattice isotopy

These additions require SageMath. The rank-three `A.realization_space()` dictionary and `A.realization_tangent_dimension()` retain their existing behavior.

| New public entry point | Result |
| --- | --- |
| `RealizationSpace(L)`, `RealizationSpace(M)`, `A.lattice_realization_space()` | A marked projective realization space from a geometric lattice, simple Sage matroid or arrangement of any rank. Read its equations, nonvanishing conditions and normal rows. Convert between points and realizations with `coordinates` and `specialize`. |
| `S.closure_ideal`, `S.dimension()`, `S.components()`, `S.tangent_dimension(point)` | Saturated closure ideal, geometric dimension, ground-field minimal primes and tangent dimension at an admissible point. |
| `S.points(field)`, `S.real_intervals()` | Enumerate zero-dimensional or finite-field points, or split an open real parameter line into intervals. |
| `S.automorphisms()`, `S.projective_orbits(field)` | Enumerate lattice automorphisms and group marked realizations into projective equivalence classes allowing relabeling. |
| `A.lattice_isotopy(B, ...)`, `lattice_isotopy(A, B, ...)` | An `IsotopyResult` with `isotopic` equal to `True`, `False` or `None`. The default fixes row labels and works over the complex numbers. Set `permutation="auto"` to allow relabeling. A successful result carries a `LatticeIsotopy` with `path.at(s)`. |
| `LatticeFamily(rows)`, `S.as_family()` | Certified exceptional parameters and paths in a family of normal rows over a univariate rational function field over `QQ`. |
| `library.disconnected_real_rows(t)`, `library.disconnected_real_pair()` | A [15-plane family](notebooks/arrangements/disconnected_realizations.ipynb) and two rational realizations with identical chirotopes in distinct real components. |

See the [API and limits](API.md#marked-realizations-and-lattice-isotopy) and [executed examples](notebooks/arrangements/lattice_isotopy.ipynb).

## 2026-12-26 · Affine chambers and homogeneous logarithmic derivations

### Migration

| Existing call | Current behavior |
| --- | --- |
| Passing floats or booleans to the exact rational chamber functions | Raises `TypeError`, including inexact NumPy and Sage real scalars. Use `Fraction("0.1")` for the decimal 0.1 or explicitly pass `Fraction.from_float(x)` to preserve a Python float. |
| `mobius_chamber_count(flats, ell)` | The dimension is optional. Empty lists, missing ambient space, duplicate flats and dimension mismatches raise `ValueError`. Supply the complete list produced by `build_flats`. |
| `GreedyCutAllSolverND`, `solve_minimal_nd` and greedy `A.search_restriction` | The default `max_seed_radius` changed from `6` to `None`. Small lattice shells are followed by a deterministic point on the moment curve. Pass `max_seed_radius=6` for the old cutoff. An explicit radius must be a nonnegative integer. |
| `search_offset_pool(..., max_configs=...)` | The budget must be a positive integer. It limits the Cartesian product after pinning, even when the implementation optimizes a large parallel family without enumerating its subsets. The default is 200,000. |
| `A.graded_basis(d)` and `A.minimal_generators(method="linear")` | Basis order, normalization and representatives may change. Compare spans or generator degrees. The default Jacobian method and its Euler-first convention are unchanged. |
| `A.minimal_generators(method="linear")` without `max_degree` | Returns a complete list. The method certifies a basis or uses direct Singular syzygies to complete the list as soon as the number or degrees of the generators rule out a free basis. Use an explicit cutoff for a calculation by linear algebra through that degree alone. |

### Additions

| Module | Public API |
| --- | --- |
| `chambers` | `chamber_profile(normals, offsets_by_dir, *, ell=None)` returns a `ChamberProfile` with ambient characteristic coefficients, total regions and bounded counts before and after removing lineality. |
| `chamber_bounds` | `restriction_chamber_bound(normals, multiplicities, *, max_subproblems=1024)` applies in every dimension. `circuit_capacity(multiplicities)` gives the sharp concurrency bound for a single circuit. |
| `chamber_bounds` | `subset_sum_capacity(repetitions)` gives the sharp frequency bound for a subset sum with prescribed repetitions of distinct positive weights. |
| `minimal_region_nd` | `search_offset_space(normals, multiplicities, *, spectrum=False, max_nodes=100_000, max_circuits=4096, initial=None)` returns an `OffsetSearch` over real offsets. Check `exact_minimum` for a proof and `spectrum` for a complete list of attainable counts. |
| `minimal_region_nd` | `two_plane_circuit_minima(normals)` constructs the two smallest distinct chamber counts and their realizations for a circuit with two planes per direction. |
| `HyperplaneArrangement` | `A.decone(hyperplane=0)` returns a rational `SolutionND`. `A.search_restriction(method="exact")` starts from this witness. `RestrictionSearchResult` adds `certificate` and `is_minimal`. The existing `matches_input` still compares counts. |
| `arrangement_plotting` | `plot_box_sections(normals, offsets_by_dir, *, box=..., ax=None)` clips 3D affine planes to a rational box. |
| `HyperplaneArrangement` | `A.graded_dimension(d, *, weighted=False)` computes the dimension without materializing a basis. `A.graded_basis(d, *, weighted=False)` now accepts prescribed multiplicities, including zero, in arbitrary characteristic. |
| `HyperplaneArrangement` | `A.minimal_generators(method="linear", weighted=True, max_degree=k)` computes minimal generators through degree `k` inclusive. Omit the cutoff for a complete list. |

`chamber_count`, `build_flats`, `search_offset_pool`, `A.characteristic_polynomial()` and `A.n_regions()` retain their result types. A finite-pool optimum only certifies the supplied pool. See the [API guide](API.md#affine-arrangements-and-chamber-searches) and the executed notebooks on [attainable chamber counts](notebooks/chambers/offset_spectrum.ipynb) and [weighted derivations](notebooks/arrangements/weighted_derivations.ipynb).

Native univariate Sage rings such as `QQ['u']` are supported by `VectorFieldModule.vector_basis()`, `graded_component()`, `flatten_coefficients()`, `image_lambda()` and `divergence_free()`. Use one-element tuples for exponents in coefficient index maps.

### Timings on representative inputs

Median wall-clock time per call in milliseconds, comparing a copy of the working tree before these changes with the revised code. Each pair ran in alternating order in one process, with one warm-up and five measured calls per version. Inputs were created outside the timer, using a fresh arrangement for each cached Sage method. The machine used an Intel Core Ultra 9 285K, Ubuntu on WSL2, Python 3.14.10 and SageMath 10.10, with one OpenBLAS thread.

| Operation | Result | Before (ms) | After (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `chamber_count`, 27 planes $x+iy+i^2z=i^3$, $0\le i<27$ | 3,304 regions | 129.86 | 0.805 | 161× |
| `chamber_count`, $B_3$ directions with offsets $-1,0,1$ | 960 regions | 19.59 | 0.386 | 51× |
| `build_flats`, same $B_3$ arrangement | 412 flats | 19.82 | 3.96 | 5.0× |
| `chamber_count`, $B_4$ directions with offsets $0,1$ | 6,561 regions | 132.95 | 1.887 | 70× |
| `solve_minimal_nd`, two planes per direction $x,y,z,x+y+z$ | 59 regions | 43.06 | 9.65 | 4.5× |
| `search_offset_pool`, same four directions and counts, `pool=range(4)` | 59 regions in 1,296 candidates | 469.31 | 0.410 | 1,144× |
| Same pool, `all_minimizers=True` | 4 tied configurations | 467.10 | 0.413 | 1,130× |
| `A.characteristic_polynomial()`, cone of the 27 planes above | Degree 4 | 503.67 | 1.114 | 452× |
| `library.type_B(4).graded_basis(5)` | 46 fields | 500.81 | 4.91 | 102× |
| `library.braid(5).graded_basis(5)` | 251 fields | 2,416.22 | 18.97 | 127× |
| `library.type_D(4).minimal_generators(method="linear", max_degree=5)` | Degrees 1, 3, 3, 5 | 516.48 | 14.08 | 37× |

The $B_d$ directions here are $e_i$ and $e_i\pm e_j$ with $i<j$. The finite-pool measurement includes building the incidence masks. Ratios use unrounded medians. The unrestricted real-offset search is a separate operation, with potentially exponential cost.
