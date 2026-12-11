# Repository Guidelines

This document provides conventions and guidelines for contributors and AI agents working on this repository.

## Testing

To test the package inside a Sage environment, activate the conda environment:
(check conda env list)

```bash
conda activate sage
```

Run the suite through the `sage` wrapper, which puts Sage's own dependencies
(notably Singular) on `PATH`:

```bash
PYTHONPATH=src sage --python -m pytest tests/
```

`tests/conftest.py` exposes `require_sage()`, which the pure-Python test files
call in place of `pytest.importorskip('sage.all')`. The plain `importorskip` is
not enough: inside a Sage conda environment `import sage.all` raises
`FeatureNotPresentError` (not `ImportError`) when Singular is off `PATH`, so the
Sage tests would *fail* instead of skipping. `require_sage()` checks for the
executable first, so a Sage-free (or badly-pathed) run skips honestly and the
pure-Python tests still execute.

## Package organization

The public entry points and runnable examples are maintained in `API.md`,
`README.md` and `notebooks/README.md`. Maintain worked examples in the
corresponding subject directory under `notebooks/`. Keep one-off local
experiments in the ignored `scratch/` directory.

- Central geometry, the indexed intersection lattice and logarithmic derivations live in
  `arrangement.py` and `vector_field.py`. Convert to Sage using `A.to_sage()`.
- `saito.py` applies the generation criteria to a candidate list. The target
  module, its divisor and the independent Singular comparison live in
  `_saito_module.py`. Use `A.saito(G)` for the ordinary module and
  `A.saito(G, weighted=True)` for prescribed multiplicities.
  `deletions.py` owns survey computation and formatting. Reusable named examples live in `library.py`.
- `affine.py` handles the Sage representation of affine equations. Across domains and
  chamber searches, `A.cone(normals, offsets)` uses the last coordinate for homogenization
  and the first row for infinity. Its restriction at row zero recovers the directions and counts.
- `chambers.py` owns exact affine incidence, flats and chamber counts. The planar and
  higher-dimensional search algorithms live in `minimal_region.py` and `minimal_region_nd.py`.
  `chamber_bounds.py` certifies lower bounds and `chamber_io.py` reads and writes the search data.
  Keep all these modules importable with standard Python.
- `fit.py` owns observations, matrix assembly and fit reports. `polyhedral_domain.py` and
  `piecewise.py` construct convex and piecewise models. `field_tools.py` owns numerical
  evaluation and `field_plotting.py` draws reconstruction figures. Arrangement drawings
  belong in `arrangement_plotting.py`.
- `coefficient_model.py` turns an exact basis into a floating-point coefficient tensor for
  repeated fits, `degree_selection.py` owns the block leave-one-out scores and
  `baselines.py` holds the kernel and stream-function finite element comparison fits.
  Keep `baselines.py` importable with standard Python.

`old_backup/` contains archived notebooks and experiment files. Do not edit it.

### Scaled minor identities

`scaled_minors(signed=True)` uses the parity of moving the retained rows to the
front. `cofactors()` uses the omitted row and sign `(-1)**i` at `p=ell+1`.
Preserve the cofactor relation and `scaled_minor_matrix() * M == 0`.
The local height bound holds on the nonfree locus. Its global analogue can
fail, as shown by `library.global_height_pd_failure()`. The Hilbert–Burch
diagnostic must test whether the syzygy module is free for general lists.

### API pitfalls (all pinned by tests)

- `VectorFieldModule.degrees()` is **sorted**; it does not line up with the order
  of `.gens`. Never `zip(mod.degrees(), mod.gens)` — read each generator's degree
  from the generator. (`minbase` happens to return `D(A)`'s generators in degree
  order, which is why this bug hid for so long.)
- `VectorFieldModule.image_lambda(n)` needs a single-degree module and now raises
  `ValueError` on mixed degrees. `_minimal_generators_linear` depends on the target
  being exactly the degree-`k+1` monomials, so do not widen it.
- Access native Sage vector methods through `field.v`.
- The planar curl is `dv/dx - du/dy` everywhere: `VectorField.curl`,
  `VectorField.vorticity`, `ConvexPolyhedralDomain.vorticity`, and
  `PiecewiseField.vorticity` must agree, or the vorticity fitting round-trip
  silently drifts.
- `HyperplaneArrangement.minimal_generators()` puts the Euler field **first**;
  everything downstream wants the rest. Use `A.tangential_generators()` rather
  than re-typing `minimal_generators()[1:]`.
- `ConvexPolyhedralDomain.from_vertices` uses Sage's exact convex hull for
  supporting inequalities and extreme points. Facet indices follow Sage's
  inequality order. Pass the inequalities directly to specify a facet order.
  Small primitive rational rows reduce the cost of `method='syzygy'`.
  `vertices(exact=True)` preserves exact coordinates for incidence tests.
- Keep the oriented facet inequalities `h_i <= 0` for domain membership and exact incidence.

### Shared notebook code

Use normal package imports. Install the package in the notebook kernel's environment or
set `PYTHONPATH` before starting the kernel. Use `notebook.repo_root()` when reading
repository data. Use named examples from `library`, `deletions.deletion_survey` for
deletion sweeps and `geometry.fit(...)` for reconstruction and rank diagnostics.

### Notebook pitfalls under the Sage kernel

These all break execution silently or fatally; each has been fixed once already,
so re-check after any bulk edit of the notebooks.

- **Never wrap a `None`-returning call in `display(...)`.** `plt.show()`,
  `plotter.show()`, `show(...)` and `plt.tight_layout()` all return `None`, and
  Sage's display formatter raises `TypeError: cannot unpack non-iterable
  NoneType` on it. Call them bare.
- **Sage integers are not NumPy seeds.** The preparser makes every integer
  literal a Sage `Integer`, which `np.random.default_rng` rejects. The
  `field_tools` samplers coerce for you (`_rng`); a direct
  `np.random.default_rng(...)` in a notebook still needs `int(...)`.
- **`%%time` must be the very first line of its cell**, before any import.
- **Guard optional imports.** `tqdm` is not necessarily installed; use the
  try/except fallback that `close_to_free.ipynb` uses.
- **`from hyperplane_arrangements import *` only re-exports `__init__.__all__`.**
  Helpers such as `coordinate_vectors` live in `.utils` and `library.generic`
  lives in `.library`.
- **Method references need parentheses**: `A.degrees` prints a bound method,
  `A.degrees()` prints the exponents.
- Batch-execute with `jupyter nbconvert --to notebook --execute` and **no**
  `--ExecutePreprocessor.kernel_name`; each notebook already declares the right
  kernel, and forcing `python3` bypasses the preparser.
- **Do not set `MPLBACKEND=Agg`** when executing. The figures then never reach
  the notebook: every cell "succeeds", `plt.show()` warns that the canvas is
  non-interactive, and the result is a notebook with text output and no images.
  Put `%matplotlib inline` at the top of the prelude cell instead.
- Edit the notebook directly, then execute it to refresh its saved outputs.
  `notebooks/reconstruction/paper_experiments.ipynb` reproduces the numerical
  section of the fitting paper. It writes its figures and cached bases to
  `scratch/paper_experiments/` and runs the published protocol with `RUN_SLOW=1`
  in the environment.
- **A caret inside a nested-quote f-string is preparsed.** Sage rewrites `^` to
  `**`, and its string-awareness misses cases like
  `print(f"{'C^0':>6}")`, which prints `C**Integer(0)`. Spell such column
  headers without the caret; a caret in a simple f-string (`f'C^{order}'`) is
  fine.
- **PyVista's `static` backend stores nothing under `nbconvert`.** `plotter.show()`
  returns without error and the saved notebook has no image. Build the plotter
  with `off_screen=True`, take `plotter.screenshot(return_img=True)` and draw it
  with `plt.imshow` (the `render` helper in `spatial_reconstruction.ipynb`).
- **Keep every notebook batch-executable.** Anything that takes more than a
  minute or two goes behind a flag that defaults to `False` (`RUN_SLOW` for the
  Edelman–Reiner deletion surveys, which run for well over ten minutes).

## Vector-field reconstruction subsystem

`polyhedral_domain.py` + `piecewise.py` + `fit.py` + `field_tools.py` +
the notebooks in `notebooks/reconstruction/` implement the paper *Piecewise
Polynomial Fitting of Boundary-Tangent Vector Fields on Polyhedral Domains*
(earlier title: *Polynomial Interpolation of a Vector Field on a Convex Polyhedral
Domain*). `notebooks/reconstruction/paper_experiments.ipynb` reproduces its tables
and figures and compares them with the published values.

The bounded planar ring solver is packaged in `legendre_fit.py` and exposed
by `PolyhedralComplex.fit_legendre`. The numerical constraint nullity is
checked against the exact space dimension. Use this method in paper example drivers and
`tests/test_piecewise_fit.py` for its regression checks. `exact_legendre_basis` converts
the exact assembled basis, optionally its cellwise divergence-free subspace, to the same
local Legendre coordinates. The paper notebook fits in that basis.

### The translation this subsystem owns

`HyperplaneArrangement` speaks about a central arrangement in `S = K[x_0..x_d]`.
The application is about an affine polyhedron `P = {x : h_i(x) <= 0}` in `R^d`.
The bridge is: homogenise the facet equations, adjoin `t = 0`, take the
central arrangement's `D(Q)`, and project back along the Euler field. That whole
round trip is `ConvexPolyhedralDomain`; nothing outside it should be
re-deriving it.

Affine fields are `VectorField`s with `d` components, whose polynomials live in
the **cone's** ring `S` but do not involve `S.gens()[-1]`. That is the same
convention `VectorFieldModule.affine_basis()` and `VectorField.evaluate`
already use, so a basis from either construction can be supplied to `P.fit(..., basis=basis)`,
`divergence_free()`, `field.evaluate(points)`, and so on.

### Two constructions, and why both are kept

| `method` | cost | keeps |
| :--- | :--- | :--- |
| `'restriction'` | one kernel over `QQ` per degree, no Gröbner basis | the default; fast and robust, and the only route that works when the syzygy computation is too slow |
| `'syzygy'` | one Gröbner computation, then reused at every degree | the graded module, so `tangential_dimension` and free resolutions stay available |

They are different enough that `cross_check(k)` is a genuine test rather than a
tautology: one is linear algebra over `QQ`, the other a graded module
computation, and the check also runs the exact divisibility test on every basis
field. Run it after touching either path.

### Degenerate cases that must keep working

These are the cases the paper's algorithm covers and an implementation is
tempted to drop; each is pinned by a test.

- **`m = 0`** (`whole_space(d)`): no facets, so the model is all of `R_{<=k}^d`.
  It is the unconstrained comparison model in the notebook *and* the local model
  of a cell with no exterior facet, so it is not a curiosity.
- **`k = 0`**: constants. `vector_basis()` must keep `d` independent constant
  directions rather than collapsing to one.
- **Zero or redundant Jacobian entries**, and non-essential cones (a half-plane
  gives `Q = x_0 x_1` in three variables, so two partials vanish). Sage's
  `syzygy_module()` returns relations in the *original* Jacobian coordinates,
  which is what the Euler projection needs; a syzygy routine that returns
  relations among a Gröbner basis instead would need the change-of-generator
  correction and does **not** drop in.
- **Unbounded polyhedra** (half-plane, slab): fine for the algebra; only
  `vertices()` and the boundary samplers assume boundedness.

### Exact versus numerical

The rank statements are the point, so they are exact when they can be: `fit`
builds the evaluation matrix over `QQ` for rational data and sets
`FitReport.exact`. `rank == augmented_rank` is exact interpolability and
`rank == dimension` is uniqueness; a small residual establishes neither, and a
float right-hand side makes `rank [A|b]` meaningless (round-off puts `b` just
off the column space). Use rational sample points whenever a published rank is
being reproduced.

### Piecewise

`PolyhedralComplex` derives which facets are exterior from the decomposition —
a facet is interior exactly when another cell meets it in a face of dimension
`d-1`. **All** common faces enter `Gamma_k`, including shared vertices, which is
why no connectivity assumption on the decomposition is needed. Three decompositions are named — `l_shape()` (the paper's example),
`square_annulus()` (non-convex *and* not simply connected, so tangency binds two
boundary components) and `plus_shape()` (whose centre cell has no exterior facet
at all) — and their invariants are pinned by tests rather than retyped in a
notebook. `field.interface_mismatch(order=r)`, `field.smoothness_profile()` and
`field.boundary_leakage()` are the diagnostics worth asserting on any new cell
complex: the profile is round-off up to the order actually glued and leaps one
order above, which is the only check that the derivative traces went into the
right rows.
`smoothness=r` raises continuity to `C^r` matching — across a shared facet that
is divisibility of the jump by `h^(r+1)`, and `basis()` caches on
`(degree, smoothness)` rather than on the degree alone.

### Evaluating on a grid

`ConvexPolyhedralDomain.evaluate`, `PiecewiseField.evaluate`/`.vorticity` and
`PolyhedralComplex.cells_containing` all go through NumPy: the coefficients are
read out of the polynomial once (`coefficient_table`) and evaluated as arrays
(`evaluate_terms`), and the facet rows are cached as floats. Substituting
through Sage once per point, and re-converting Sage rationals inside the
point-location loop, made a plotting grid take minutes. Keep new batch paths off
the symbolic layer; `_evaluate_float` remains for single points.

### Reporting tangency of a *fitted* field

Numerical least-squares fits return coefficients over ``RDF``, so exact divisibility answers
``False`` for a field that is tangential to machine precision. Two traps follow.
First, the remainder must be measured **relative** to the size of `xi[h_i]`: a
basis built from a product of facet equations carries coefficients of order
`10^12` on a domain of diameter 2. Second, the division must be done after
lifting the float coefficients back to `QQ` — polynomial remainder over ``RDF``
cancels leading terms in floating point and returns nonsense.
`tangency_defect()` does both; prefer reporting its number over the boolean.

## Chamber counting and search conventions

- For a fixed arrangement the offset specifies `a·x=c` in the supplied normal's scale.
  Work in exact rational arithmetic. Merge coincident equations before counting.
- Search results use primitive normals and offsets in that scale. Read multiplicities
  in the returned order. The planar legal-move search reports reached states for
  the specified caps and records additional minimizing configurations as alternatives.
- Extend the parent's Möbius weights during higher-dimensional DFS. Test small fixed
  arrangements against the independent Sage affine arrangement and flat-poset sum.
- `search_offset_pool` certifies only over its specified pool. Restricting the first
  family to contain zero can change the answer. The greedy search in dimensions
  three and higher supplies a realized upper bound.
- In the exact planar capacity LP/IP, optimizer support counts need not be
  geometrically realizable. A node-limited solve must use the pending-node upper
  bound on the packing objective to certify the chamber lower bound. Multiplicity
  ceilings and allowed supports can make a bound conditional.
- `GreedyCutAllSolver(..., backend='auto')` selects between the fast bitmask Python
  solver and the multithreaded native C++ solver (compiled on demand via
  `ensure_cpp_solver()` or built with `make -C src/hyperplane_arrangements/cpp/minimal_region`).
  Use the standard Python entry points for geometry, lower bounds and serialized data
  in the planar chamber notebook. Keep extended searches behind `RUN_SLOW`.

## Coding Style & Naming Conventions

### Python Style

- **Indentation**: 4 spaces
- **Functions**: `snake_case` naming
- **Global parameters**: Uppercase (e.g., `NX`, `DT`, `CFL_SAFETY_FACTOR`)
- **Classes**: Leverage standard compositional abstractions (e.g., wrap primitive inputs like vectors within `VectorField` and act upon them idiomatically).

### Sage Scripts

- Mirror worksheet cells with clear structure
- Group related algebra with comment headers
- Reuse helper procedures
- Seed randomness at the top so exported plots stay deterministic

### Style References

- [Sage coding basics](https://doc.sagemath.org/html/en/developer/coding_basics.html)
- [Sage packaging guide](https://doc.sagemath.org/html/en/developer/index.html#packaging)
