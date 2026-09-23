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

## Important

When creating temporary experiments, use the `experiments/` directory. Do not place temporary code in `src/` or `notebooks/` — these are for stable, reusable components and reference experiments only. The `experiments/` directory is a sandbox for throwaway code; it is not expected to be clean or well-documented. When an experiment matures into a reusable component or reference notebook, move it to the appropriate location (`src/hyperplane_arrangements/` or `notebooks/`) and update this document accordingly.

## Project Structure & Module Organization

### Core Components

- **`src/hyperplane_arrangements/`** hosts the package (installable via `sage -pip install -e .`) and utilizes an OOP structure. It has **two layers**:
  - *Sage layer* (imports `sage.all` at module load — needs the Sage env):
    - **`arrangement.py`**: The `HyperplaneArrangement` core logic for **central** arrangements (logarithmic derivation modules, freeness, exponents via `.degrees()`, Saito criterion, `s_invariant`/`constructive_closure`/`intersection_lattice`).
    - **`vector_field.py`**: Vector field math via `VectorField` and `VectorFieldModule` classes. Derivatives, gradients, dehomogenize mappings belong natively here.
    - **`polyhedral_domain.py`**: `ConvexPolyhedralDomain` — the **affine** layer used by the vector-field reconstruction paper. A convex polyhedron `{x : h_i(x) <= 0}` and its space of degree-bounded tangential polynomial fields, built two independent ways (`method='restriction'` takes `ker B_k`; `method='syzygy'` goes through the cone's Jacobian syzygies and the Euler projection), plus exact rank diagnostics, tangent spaces, the constructive Lagrange interpolant, the differential subspaces and the planar stream-function basis. See the dedicated subsystem section below.
    - **`piecewise.py`**: `PolyhedralComplex` — the same construction on a **non-convex** domain decomposed into convex cells: exterior-facet tangency per cell plus polynomial trace matching (`gluing_matrix`), and the `l_shape()` example.
    - **`fit.py`**: Dedicated parameter fitting pipelines (from arrays and velocity data), plus `evaluation_matrix()`, which builds `A` and `b` over `QQ` so that `rank A` and `rank [A|b]` are exact rather than thresholded.
    - **`utils.py`**: Helper functions devoid of class-level dependencies.
    - **`tangential_field.py`**: Synthetic `ConvexPolygonFlow` tangential-field generation.
    - **`field_tools.py`**: Numerical/plotting helpers shared by the reconstruction notebooks (2-D and 3-D).
    - **`arrangement_plotting.py`**: Constructive-closure plotting; **rank-3 only** (it draws the affine chart `z = 1` and raises otherwise).
    - **`library.py`**: Presets — `braid`, `type_B`, `type_D`, `exceptional_coxeter` (E/F/G over `base_field`; H3/H4 always over `QQ(tau)`), the cones of `shi`, `catalan`, `linial`, `ish`, **and the named examples** the notebooks share (`boolean`, `boolean_plus_diagonal`, `spog_rank3`, `pog_not_spog`, `pd1_rank2_syzygies`, `ntf_dim4`, `ntf_dim4_variant`, `braid_extended_dim4`, `ziegler_pair`, `edelman_reiner`). **Never re-type an example matrix in a notebook** — add it here instead; `tests/test_library.py` pins each one's invariants.
    - **`saito_diagnostics.py`**: Structured reports over the Saito-type criteria (subset sweeps, the height bound).
    - **`notebook.py`**: The shared notebook prelude — `setup()` (kernel check + VS Code-friendly `show`), `repo_root()`, `require_sage_kernel()`, `latex_show()`.
  - *Pure-Python layer* (**no Sage**, stdlib + matplotlib only):
    - **`minimal_region.py`**: `GreedyCutAllSolver` / `CppGreedyCutAllSolver` for minimal chamber (region) counts of **2D affine line arrangements**, plus combinatorial measurements and closed forms (see the dedicated subsystem section below).
    - **`minimal_region_nd.py`**: the same experiment in **general dimension** (see its own subsystem section).
    - **`cpp/minimal_region/`**: C++ source for the faster/multithreaded solver; build with `make -C src/hyperplane_arrangements/cpp/minimal_region` to produce `solver`, then drive it via `CppGreedyCutAllSolver`. The wrapper looks for `solver` next to the module, which covers both an installed package and a source checkout.

  **Why the two minimal-region modules are not merged.** `minimal_region_nd`
  does subsume the 2D case numerically — the two solvers agree on every case
  tested — but it is 5–40x slower even on small instances (37x at
  `[(1,0),(0,1),(1,1),(1,-1)]` with `m = (3,2,2,1)`), because it rebuilds the
  intersection semilattice and runs Möbius at every node where the 2D solver
  counts incrementally. `MinimalRegionPlaneCut.ipynb` collects several hundred
  solutions, so that factor is the difference between a usable notebook and an
  unusable one. The 2D module also carries theory with no general-dimension
  analogue (`is_B2_type`, `is_quasi_saturated`, `minchamber_n2`/`n3`,
  `yoshinaga_bound`, the saturation formulas, and the bitmask
  `find_generators`), and only the 2D legal-move search is *proven* optimal.
  Keep them separate; keep `region_count_nd` cross-checked against
  `chamber_count` in the tests.

  To extend the module, place components logically within these boundaries and export them sequentially. **Import gotcha:** `__init__.py` imports `arrangement` (hence `sage.all`), so `import hyperplane_arrangements` fails outside the Sage env. To use the pure-Python `minimal_region.py` without Sage, import the module file directly (see the importlib pattern in `tests/test_minimal_region.py`) or just run inside the Sage env.

- **`notebooks/`** holds the experimentation notebooks: the arrangement notebooks at the top level, the minimal-region ones in `region/`, the vector-field reconstruction in `vectorfield/`. `notebooks/README.md` is the authoritative inventory. Sage kernel name is `sagemath`.
- **`data/minimal_region/`** stores JSON/CSV solver outputs (`write_json`/`read_json`/`write_csv` in `minimal_region.py`).

- old_backup/ contains archived notebooks and experiment files. Do not touch.

### Sign conventions worth knowing (`arrangement.py`)

`delta_I` and the default `saito_coefficients()` list (`p = ell + 1`) share the
convention `sigma(I) = sum_k (i_k - k) + ell`, so they agree term by term.
`saito_coefficients(as_dict=True, signed=True)` and `scaled_minor_tensor` use
`sigma(I) = sum_k (i_k - k)` instead — differing by the global factor
`(-1)^ell`, which is immaterial for `scaled_minor_ideal` but load-bearing for
the cofactor identity `scaled_minor_matrix(G) * M_G == 0`. Do not "unify" these
without re-checking that identity (`tests/test_arrangement.py` pins it).

### Scaled minor ideals (`arrangement.py`)

The `p = ell + 1` criterion (`check_generalized_saito`) and the general-`p`
report (`unified_saito_diagnostic`) were already there; the following support the
rest of the scaled-minor-ideal paper and back
`notebooks/Scaled_minor_ideal_paper_examples.ipynb`.

| Method | Purpose |
| :--- | :--- |
| `product`, `localisation_at_prime`, `local_projective_dimension` | build `A x B` and read `pd_{S_p} D(A)_p = pd_S D(A_p)` off the localised arrangement |
| `nonfree_locus`, `local_height_pd_report` | minimal primes of `I_A(G)` with heights, and the **local** bound `ht p >= pd D(A)_p + 2` per component |
| `syzygy_matrix`, `syzygy_minor_ideal`, `check_normalised_hilbert_burch` | `Syz(G)` for an arbitrary candidate list, `I_s(N)`, and `det M_K = c Q eps(K) n_{[p]\K}` |
| `fitting_ideal` | `Fitt_j(SG)`; equals `I_A(G)` at `j = ell` exactly when `pd_S D(A) <= 1` |
| `generation_defect` | Krull and `K`-dimension of `D(A)/SG`, via Singular `modulo` |
| `euler_restriction` | `(A^H, [rho_H(theta)])`, so the criterion can be run over `S/(alpha_H)` |

Three traps, each pinned by a test:

- **The global height bound is false.** `ht I_A(G) >= pd_S D(A) + 2` holds only
  locally; `library.global_height_pd_failure()` is the product `A_3 x A_4` in
  `K^7` with `ht = 3 < 4 = pd + 2`. `local_height_pd_report` reports both, and
  only `local_bound_holds` is a theorem. (`saito_diagnostics.height_bound_diagnostic`
  still computes the global version — it is a *report*, not an assertion.)
- **`check_normalised_hilbert_burch` reports rather than assumes** that `Syz(G)`
  is free. It is automatic for `p = ell + 1` and false in general; see
  `library.boolean_non_reflexive_list`, where the rank-two syzygy module needs
  three Koszul generators.
- **`relations()` only handles `minimal_generators()`.** For an arbitrary
  candidate list use `syzygy_matrix(G)`.

`euler_restriction` reconstructs the coordinates that `restriction` uses: `piv`
is the first non-zero coordinate of `alpha_H`, the chart on `H` is `(x_j)_{j != piv}`,
and `rho_H(theta)` drops component `piv` after substituting
`x_piv = -(1/h_piv) sum_{j != piv} h_j x_j`. Changing `restriction`'s pivot
convention silently breaks it.

### API pitfalls (all pinned by tests)

- `VectorFieldModule.degrees()` is **sorted**; it does not line up with the order
  of `.gens`. Never `zip(mod.degrees(), mod.gens)` — read each generator's degree
  from the generator. (`minbase` happens to return `D(A)`'s generators in degree
  order, which is why this bug hid for so long.)
- `VectorFieldModule.image_lambda(n)` needs a single-degree module and now raises
  `ValueError` on mixed degrees. `compute_basis_linear` depends on the target
  being exactly the degree-`k+1` monomials, so do not widen it.
- `VectorField.__getattr__` delegates only **public** names to the underlying
  Sage vector; delegating `_u` would recurse during `copy`/`deepcopy`/unpickling.
- The planar curl is `dv/dx - du/dy` everywhere: `VectorField.curl`,
  `field_tools.evaluate_planar_vorticity` and `ConvexPolygonFlow.vorticity` must
  agree, or the vorticity fitting round-trip silently drifts.
- `HyperplaneArrangement.minimal_generators()` puts the Euler field **first**;
  everything downstream wants the rest. Use `A.tangential_generators()` rather
  than re-typing `minimal_generators()[1:]`.
- `ConvexPolyhedralDomain.from_vertices` solves each facet equation exactly from
  the vertices on it instead of rationalising scipy's unit hull normals. This is
  not cosmetic: a rationalised float normal has a six-digit denominator, and the
  Gröbner computation behind `method='syzygy'` then fails to terminate in any
  usable time. Keep any new vertex-to-facet path exact.
- `ConvexPolyhedralDomain` keeps the sign convention `h_i <= 0` inside the
  domain, unlike `HyperplaneArrangement._matrix_from_vertices`, which normalises
  each row to a positive leading coefficient. Tangency only sees the zero set,
  but `contains()` and `residual_floor()` need the sign.

### Where shared notebook code belongs

Three kinds of duplication kept creeping back into the notebooks. Each now has
one home; put new code there rather than pasting it into a cell.

| Was duplicated | Now lives in |
| :--- | :--- |
| `_find_repo_root`, the kernel check, the `vscode_show` shim (8 copies) | `notebook.setup()` — the prelude is a ~12-line bootstrap plus `show = setup()` |
| Example matrices re-typed per notebook (`ntf_dim4` alone had 4 copies) | `library.py` named examples |
| Hand-written candidate lists from the paper | `library.py` `(A, G)` pairs: `four_generic_planes`, `boolean_redundant_list`, `boolean_non_reflexive_list`, `free_with_artificial_power` |
| "list all minus-two" deletion/restriction sweeps (5 near-identical copies) | `HyperplaneArrangement.deletion_survey()` / `.print_deletion_survey()` / `.format_deletion_survey()` |
| Homogenising a polygon by hand and slicing `minimal_generators()[1:]` | `ConvexPolyhedralDomain` — it owns the affine/central translation end to end |
| Hand-rolled rank, leakage and interpolability checks after a fit | the `FitReport` from `P.fit(...)`, plus `P.boundary_leakage`, `P.tangency_defect`, `P.residual_floor` |

`deletion_survey` returns records rather than printing, so notebooks can
tabulate as well as display; `extended=True` adds the localisation and iterated
(multi-)restriction data, and is slow enough to be opt-in. `freeness_class()`
and `projective_dimension()` give the `'free'` / `'SPOG'` / `'pd=k'` labels that
each sweep used to re-derive inline. `list_ntf2` is kept as a thin wrapper for
backward compatibility.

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
  try/except fallback that `Examples_NTF-2.ipynb` uses.
- **`from hyperplane_arrangements import *` only re-exports `__init__.__all__`.**
  Helpers such as `coordinate_vectors` and `create_generic_arrangement` live in
  `.utils` and must be imported by name.
- **Method references need parentheses**: `A.degrees` prints a bound method,
  `A.degrees()` prints the exponents.
- Batch-execute with `jupyter nbconvert --to notebook --execute` and **no**
  `--ExecutePreprocessor.kernel_name`; each notebook already declares the right
  kernel, and forcing `python3` bypasses the preparser.
- **Do not set `MPLBACKEND=Agg`** when executing. The figures then never reach
  the notebook: every cell "succeeds", `plt.show()` warns that the canvas is
  non-interactive, and the result is a notebook with text output and no images.
  Put `%matplotlib inline` at the top of the prelude cell instead.
- **The paper's Section 8 figures are generated, not hand-drawn**:
  `experiments/paper_examples/build_piecewise_lshape_fig.py` and
  `build_piecewise_annulus_fig.py` write straight into the manuscript's `fig/`
  directory and print every number they draw, so a figure can be checked against
  the text without rerunning a notebook. They set larger type sizes than the
  notebook does, because the figures are reduced on the page.
- **Five notebooks are generated, not hand-edited** (builders under
  `experiments/paper_examples/`): `Scaled_minor_ideal_paper_examples.ipynb`
  (`build_scaled_minor_nb.py`) and, in `notebooks/vectorfield/`,
  `vector_field_reconstruction.ipynb` (`build_reconstruction_nb.py`),
  `taylor_green_3d_reconstruction.ipynb` (`build_taylor_green_3d_nb.py`),
  `free_slip_flow_reconstruction.ipynb` (`build_free_slip_nb.py`) and
  `lid_driven_cavity_reconstruction.ipynb` (`build_cavity_reconstruction_nb.py`).
  Edit the builder and rerun it; an edit made directly in the `.ipynb` is lost
  on the next build, and an edited builder that is never rerun leaves the
  notebook silently stale.
  Note that the builders are plain Python source, so a `"""docstring"""`
  inside a cell written as `code(r"""...""")` closes the string early -- use a
  `#` comment in generated cells.
- **A caret inside a nested-quote f-string is preparsed.** Sage rewrites `^` to
  `**`, and its string-awareness misses cases like
  `print(f"{'C^0':>6}")`, which prints `C**Integer(0)`. Spell such column
  headers without the caret; a caret in a simple f-string (`f'C^{order}'`) is
  fine.
- **PyVista's `static` backend stores nothing under `nbconvert`.** `plotter.show()`
  returns without error and the saved notebook has no image. Build the plotter
  with `off_screen=True`, take `plotter.screenshot(return_img=True)` and draw it
  with `plt.imshow` (the `render` helper in `vector_field_reconstruction_3d.ipynb`).
- **Keep every notebook batch-executable.** Anything that takes more than a
  minute or two goes behind a flag that defaults to `False` (`RUN_SLOW` for the
  Edelman–Reiner deletion surveys, which run for well over ten minutes).

## Vector-field reconstruction subsystem

`polyhedral_domain.py` + `piecewise.py` + `fit.py` + `field_tools.py` +
the notebooks in `notebooks/vectorfield/` implement the paper *Polynomial
Interpolation of a Vector Field on a Convex Polyhedral Domain* (Chu–Kaji). All
of them except `vector_field_reconstruction_3d.ipynb` are **generated**, not
hand-edited: edit the builder in `experiments/paper_examples/` and rerun it,
then execute with `nbconvert`.

### The translation this subsystem owns

`HyperplaneArrangement` speaks about a central arrangement in `S = K[x_0..x_d]`.
The application is about an affine polyhedron `P = {x : h_i(x) <= 0}` in `R^d`.
The bridge is: homogenise the facet equations, adjoin `x_0 = 0`, take the
central arrangement's `D(Q)`, and project back along the Euler field. That whole
round trip is `ConvexPolyhedralDomain`; nothing outside it should be
re-deriving it.

Affine fields are `VectorField`s with `d` components, whose polynomials live in
the **cone's** ring `S` but do not involve `S.gens()[-1]`. That is the same
convention `VectorFieldModule.affine_basis()` and the `field_tools` evaluators
already use, so a basis from either construction drops straight into `fit_vf`,
`divergence_free()`, `evaluate_planar_field_batch`, and so on.

### Two constructions, and why both are kept

| `method` | cost | keeps |
| :--- | :--- | :--- |
| `'restriction'` | one kernel over `QQ` per degree, no Gröbner basis | the default; fast and robust, and the only route that works when the syzygy computation is too slow |
| `'syzygy'` | one Gröbner computation, then reused at every degree | the graded module, so `vf_dimension` and free resolutions stay available |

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

`fit_vf` returns coefficients over ``RDF``, so exact divisibility answers
``False`` for a field that is tangential to machine precision. Two traps follow.
First, the remainder must be measured **relative** to the size of `xi[h_i]`: a
basis built from a product of facet equations carries coefficients of order
`10^12` on a domain of diameter 2. Second, the division must be done after
lifting the float coefficients back to `QQ` — polynomial remainder over ``RDF``
cancels leading terms in floating point and returns nonsense.
`tangency_defect()` does both; prefer reporting its number over the boolean.

## Minimal-region subsystem (2D affine line arrangements)

This subsystem (`minimal_region.py` + `doc/conjectures.tex` + `notebooks/region/MinimalRegionPlaneCut.ipynb`) studies the **minimal chamber number** `minchamber(P,m)` of an affine line arrangement whose lines come in a fixed multiset of directions `(P, m)`.

### Data representation
- `normals`: list of integer direction vectors `(a, b)`. A line of direction `(a, b)` is `{ (x, y) : a*x + b*y = c }`.
- `lines_by_dir[i]`: tuple of `fractions.Fraction` offsets `c` for direction `normals[i]`. **All arithmetic is exact `Fraction`/`int` — never float** (floats break point-merging, multiplicities, and `B2` detection).
- `Solution(regions, normals, lines_by_dir, seed_points, generators_by_dir)` is the solver's output record; `regions` is the chamber count `χ(A)`.

### Solver behavior & gotchas (`GreedyCutAllSolver(normals, max_counts)`)
- `.solve_all() -> Dict[counts_tuple, Solution]` keeps the **min-region** config per count vector (legal-move DFS = Algorithm `algo:main` in the doc).
- It **merges/normalizes/reorders** normals, so a count tuple's order follows `sol.normals`, **not** the input order. Always match by multiset (`sorted(counts)==sorted(m)`) and read directions from `sol.normals`.
- It **requires `(0,1)`** among the normals (raises otherwise).
- The DFS **blows up** when several directions simultaneously carry ≥3 lines (e.g. `n=3 [5,5,5]`, `n=4 [3,3,3,3]`, `B2 [4,4,2,2]` ≈ 20s). Configs with `count==1` directions (quasi-saturated, dominant-direction) or small counts stay fast. Use `CppGreedyCutAllSolver` for larger problems. Keep notebook sweep bounds modest accordingly.

### Concept ↔ function map (labels reference `doc/conjectures.tex`)
- `χ(A)` chamber count = `Solution.regions` = `chamber_count(normals, lines_by_dir)` (Zaslavsky; independent cross-check of the solver).
- `s(A)` illegal-move number = `generator_size(sol)` = `s_invariant(normals, lines_by_dir)`. Constructive closure `⟨B⟩` = `generate_subarrangement(...)`; minimal generating set = `find_generators(...)`.
- saturation = `saturated_directions(...)`; quasi-saturation = `is_quasi_saturated(...)`; `B2`-type = `is_B2_type(normals)` (integer `lem:det-B2` criterion over the 3 pair-partitions); crossing multiplicities `p_k` = `intersection_multiplicities(...)`.
- closed forms / bounds: `minchamber_n2`, `minchamber_n3`, `yoshinaga_bound`, `saturation_chamber`, `saturation_lower_bound`.
- certified lower bounds: `chamber_lower_bound` returns a `ChamberLowerBound` with exact rational capacity LP/IP, ordinary-point and small-subarrangement bounds; `minchamber_four_double` gives 25/26 by B2 type. `triple_capacity`, `ordinary_point_lower_bound`, `ceiling_chamber_bound`, and `subarrangement_chamber_bound` are also public helpers. See `API.md` and `notebooks/region/ChamberLowerBounds.ipynb` (Python 3, direct-file import, maintained directly with nbformat).
- Lower-bound gotchas: `max_multiplicity < n` and `allowed_supports` are **class restrictions**; do not interpret their results as unconditional minima/gaps. LP/IP optimizers are abstract support counts, not configurations. On `status="node_limit"`, only `omega_upper_bound` is an upper bound; the feasible incumbent cannot certify a chamber lower bound. Preserve exact arithmetic and pending-node bounds when changing the optimizer. `max_nodes` is not a timeout; support enumeration is exponential and guarded by `max_variables`.
- Sage bridge: `HyperplaneArrangement.cone_of_lines(normals, lines_by_dir)` builds the central cone `Â = cA` (rows `[a, b, -c]` plus `[0,0,1]` for `H_∞`; note the `-c` sign). Then `.is_free` / `.degrees()` give freeness / exponents `(1, d1, d2)` for the Yoshinaga-bound and freeness experiments.

### Conventions for new helpers / experiments
- New **combinatorial** helpers go in `minimal_region.py` (keep them Sage-free; take `(normals, lines_by_dir)` like `find_generators`; reuse `_points_with_masks` / `_line_entries_from_arrangement` for intersection data — do not re-derive). The Sage **cone/exponent/freeness** bridge belongs in `arrangement.py`.
- The combinatorial helpers are intentionally **not** added to `__init__.py` so the notebook can import them Sage-free from the submodule.
- In experiment notebooks: **assert** proven theorems/identities (treat a failure as a bug); **collect and report** counterexample candidates for conjectures (do not hard-fail). Note that the all-concurrent (pencil) minimal config is the standard exception (`s=2`) that `rem:s-ge-3`/`lem:saturated` set aside.
- `notebooks/region/MinimalRegionPlaneCut.ipynb` is maintained directly (its old generator `build_nb.py` is gone). Like `ChamberLowerBounds.ipynb` it loads `minimal_region.py` straight from its file, so it runs without Sage; the cone/freeness cells are guarded by `HAVE_SAGE`. Tune sweep sizes via the `QUASI_PS`/`GUARANTEE_BOUND`/`CONE_CHECK_CAP` prelude constants.

## Minimal-region subsystem (general dimension ℓ)

Generalises the 2D subsystem to the experiment of `doc/minimumregion_conjecture.tex`:
given a **central** arrangement `A ⊂ ℝ^{ℓ+1}` and a **restriction plane `H`** (the
doc fixes `H = {x_0=0}`; here `H` is an argument — index or normal vector), the
restriction `A^H` is an `ℓ`-dim central multi-arrangement `(P,m)`, and we seek a
`B ∈ Arr(P,m)` whose cone `c(B)` has the fewest chambers. Key identity:
`chamber(c(B)) = 2·r(B)` (regions of the affine arrangement `B ⊂ ℝ^ℓ`), so
minimising chambers = minimising `r(B)`.

### Module `minimal_region_nd.py` (pure-Python, Sage-free)
- **Not** added to `__init__.py` (like `minimal_region.py`); importlib-load it
  directly to run Sage-free (see `tests/test_minimal_region_nd.py`).
- Data rep: `NormalND = Tuple[int,...]` (canonicalised by `normalize_normal_nd`),
  `PointND = Tuple[Fraction,...]`, offsets `Fraction`. **All arithmetic exact** —
  `_to_fraction` coerces `int`/`Fraction`/Sage `Integer`/`Rational` *and repairs a
  broken `Fraction(sage_value)`* (Sage exposes `numerator`/`denominator` as
  methods, so a bare `Fraction(sage_int)` stores a bound method — a real footgun).
- A flat (`Flat`) = solution set of `Nx=b`, keyed by its **RREF** of `[N|b]`
  (`_rref_augmented`): the exact dedup key (different generators → identical key).
  Stores `rank` (codim), `witness` point, `hull` direction basis.
- **`region_count_nd(normals, offsets_by_dir)`** — authoritative region count via
  the intersection semilattice (`build_flats`) + Möbius (`mobius_region_count`),
  `r = Σ_F |μ(0̂,F)|` (Zaslavsky). Includes `ℝ^ℓ` (bottom), excludes empty
  intersections; order = reverse inclusion of solution sets. Validated against the
  2D `chamber_count` and Sage `n_regions` (118/118 random ℓ=3 cases, 0 mismatch).
- **`GreedyCutAllSolverND(normals, max_counts)`** — legal-move DFS generalising
  `GreedyCutAllSolver`. Candidate offsets for direction `α_i` = `α_i·witness(F)`
  for every flat `F` on which `α_i` is constant (`α_i ⟂ hull(F)`) **plus** seed
  vertices — i.e. legal moves through vertices **and** higher flats (the ℓ≥3 fix;
  2D used vertices only). Computes `region_count_nd` per node; explores all moves;
  `best_for_counts` keeps the min; `_next_seed_vertex` spirals over `ℤ^ℓ`. Requires
  the directions to **span ℝ^ℓ** (replaces the 2D hard `(0,1)` requirement).
  `minchamber_nd` / `solve_minimal_nd` return the value / full `SolutionND`.
  **Heuristic for ℓ≥3** (the 2D optimality proof in `conjectures.tex` does NOT
  generalise) — an upper bound on `minchamber(P,m)`.
- **`min_region_exhaustive`** / **`assert_greedy_optimal`** — brute-force oracle
  over a bounded integer offset pool (translation gauge: WLOG `0 ∈ offsets[0]`).
  Confirms the greedy on small instances (greedy == exhaustive on all tested ℓ=3
  cases). Exponential — feasible only for `N = Σaᵢ ≲ 6` (guard `max_configs`).

### Sage bridge (`arrangement.py`)
- `HyperplaneArrangement.restriction(ind_or_H)` (pre-existing, any dim) gives
  `(P,m)`: rows of `.mat` = directions, `.multiplicity` = `m`.
- `HyperplaneArrangement.cone_of_arrangement(normals, offsets_by_dir)` — general-ℓ
  analogue of `cone_of_lines`. `{α·x=c}` cones to `−c·x_0 + α·x' = 0` with `x_0`
  **prepended** (the cone variable *is* the restriction coordinate), plus the
  infinity row `H_0={x_0=0}`. Round-trips: `cone_of_arrangement(P,B).restriction([1,0,…,0])`
  recovers `(P,m)`.
- `HyperplaneArrangement.n_regions_of_arrangement(normals, offsets_by_dir)` and
  `HyperplaneArrangement.n_regions()` — Sage `n_regions` cross-checks (affine `B`
  and the central `A` respectively). **Cross-check only, not inside the DFS.**
- **`A.minimal_arrangement(H=0)`** — the high-level pipeline. Returns a
  `MinimalArrangementResult(normals, offsets_by_dir, A_min, regions, chamber,
  is_A_minimal, solution)`: `A_min = c(B_min)`, `chamber = 2·regions`,
  `is_A_minimal = (A.n_regions() == chamber)`.

### Testing this subsystem
- Run with **`PYTHONPATH=src sage --python -m pytest tests/test_minimal_region_nd.py`**.
- Pure-Python tests (region counts, ℓ=2 regression, full-rank guard,
  greedy-vs-exhaustive ℓ=3) run without Sage via the importlib loader; the Sage
  cross-checks call `require_sage()` from `tests/conftest.py` and skip cleanly
  when Singular is not on `PATH` (see the Testing section at the top).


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

### LaTeX Conventions

- Centralize macro changes in `paper/macros.tex`
- Cite exclusively through `paper/reference.bib`

### Style References

- [Sage coding basics](https://doc.sagemath.org/html/en/developer/coding_basics.html)
- [Sage packaging guide](https://doc.sagemath.org/html/en/developer/index.html#packaging)
