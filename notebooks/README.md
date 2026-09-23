# Notebook Inventory

## Table of Contents

- [Canonical Notebooks](#canonical-notebooks)
- [Generated Notebooks](#generated-notebooks)
- [Conventions](#conventions)
- [No duplication across notebooks](#no-duplication-across-notebooks)
- [File Consolidation](#file-consolidation)
- [Archived Experiments](#archived-experiments)
- [Paper Figures](#paper-figures)
- [Maintenance Notes](#maintenance-notes)

Use the SageMath kernel unless a notebook says otherwise. Notebooks should stay
as demonstrations or bounded experiments; reusable helpers belong in
`src/hyperplane_arrangements/`.

## Canonical Notebooks

The notebooks are grouped by subject: the arrangement notebooks sit at the top
level, the minimal-region experiments in `region/`, and the vector-field
reconstruction in `vectorfield/`. "Generated" means the `.ipynb` is written by a
builder script; see [Generated Notebooks](#generated-notebooks).

**Logarithmic derivations and freeness** (top level)

| Notebook | Kernel | Purpose |
| :--- | :--- | :--- |
| `LogarithmicVectorFieldsOfArrangements.ipynb` | SageMath | Broad reference tour: minimal generators, free resolutions, deletions, restrictions, finite fields, visualisation, the Ziegler pair, Edelman–Reiner. The Edelman–Reiner deletion surveys only run with `RUN_SLOW = True`. |
| `Library_Demo.ipynb` | SageMath | Tour of the presets in `hyperplane_arrangements.library`: Coxeter and deformation arrangements, with factored characteristic polynomials. |
| `B2_multi_arrangement.ipynb` | SageMath | Exponents of the $B_2$ multi-arrangement as the multiplicities vary. |
| `Examples_NTF-2.ipynb` | SageMath | Examples of Chu, *Free resolution of the logarithmic derivation modules of close to free arrangements* (J. Algebr. Comb. 2025): deletion sweeps in dimensions 3 and 4. |
| `Saito_criterion_examples.ipynb` | SageMath | Open-ended Saito / generalized-Saito sweeps and stress tests for $p = \ell$ and $p = \ell + 1$. |
| `Scaled_minor_ideal_paper_examples.ipynb` | SageMath | The worked examples of the scaled-minor-ideal paper, each verified by an assertion. **Generated.** |

**Minimal regions** (`region/`)

| Notebook | Kernel | Purpose |
| :--- | :--- | :--- |
| `region/MinimalRegionPlaneCut.ipynb` | Python 3 | Minimal-chamber experiments for planar line arrangements. Sage-free; the cone/freeness cells run only when Sage is importable. |
| `region/ChamberLowerBounds.ipynb` | Python 3 | Exact LP/IP lower bounds, conditional 55/61 examples, four-direction 25/26 classification, and safe bounds on a stopped integer search. No Sage or external optimizer required. |
| `region/constructive_closure.ipynb` | SageMath | Short constructive-closure visualisation demo (rank 3, affine chart `z = 1`). |

**Vector-field reconstruction** (`vectorfield/`)

| Notebook | Kernel | Purpose |
| :--- | :--- | :--- |
| `vectorfield/vector_field_reconstruction.ipynb` | SageMath | The planar examples of the reconstruction paper: both constructions of the tangential model, exact rank tables, noisy reconstruction, velocity vs vorticity fitting, differential constraints, and piecewise fits on non-convex domains. **Generated.** |
| `vectorfield/taylor_green_3d_reconstruction.ipynb` | SageMath | The paper's three-dimensional example: the Taylor–Green vortex in the unit cube, model-dimension hierarchy, matched-dimension comparison of the ambient, tangential and divergence-free fits, escaping streamlines, and noise-free convergence. **Generated.** |
| `vectorfield/vector_field_reconstruction_3d.ipynb` | SageMath | Interpolation on a tetrahedron with singular points, exact rank table, and PyVista rendering of the fitted fields. |
| `vectorfield/free_slip_flow_reconstruction.ipynb` | SageMath | Free-slip benchmarks ($u \cdot n = 0$, $u \cdot \tau \ne 0$): the bounded Taylor–Green vortex and Stommel's wind-driven gyre. **Generated.** |
| `vectorfield/lid_driven_cavity_reconstruction.ipynb` | SageMath | Lid-driven cavity flow reconstructed from sparse noisy probes, with the Ghia et al. (1982) benchmark. **Generated.** |

## Generated Notebooks

Five notebooks are written by builder scripts under `experiments/paper_examples/`.
Edit the builder, rerun it, then execute the notebook; an edit made directly in the
`.ipynb` is lost on the next build.

| Notebook | Builder |
| :--- | :--- |
| `Scaled_minor_ideal_paper_examples.ipynb` | `build_scaled_minor_nb.py` |
| `vectorfield/vector_field_reconstruction.ipynb` | `build_reconstruction_nb.py` |
| `vectorfield/taylor_green_3d_reconstruction.ipynb` | `build_taylor_green_3d_nb.py` |
| `vectorfield/free_slip_flow_reconstruction.ipynb` | `build_free_slip_nb.py` |
| `vectorfield/lid_driven_cavity_reconstruction.ipynb` | `build_cavity_reconstruction_nb.py` |

```bash
sage --python experiments/paper_examples/build_reconstruction_nb.py
jupyter nbconvert --to notebook --execute --inplace notebooks/vectorfield/vector_field_reconstruction.ipynb
```

The other notebooks are maintained directly.

## Conventions

- Each notebook opens with a title cell, a table of contents, and a prelude cell
  holding a short bootstrap that puts the repository's `src/` on `sys.path`.
  Everything after the bootstrap comes from the package:

  ```python
  from hyperplane_arrangements import *
  from hyperplane_arrangements.notebook import setup
  show = setup()          # kernel check + a show() that renders in VS Code
  ```

  The two Python 3 notebooks in `region/` load `minimal_region.py` straight from
  its file instead, because the package `__init__` imports Sage.
- Every section carries a short markdown note stating what it demonstrates, so
  the notebook reads without having to run it.
- Headings avoid section numbers, so reordering never forces renumbering.
- Computations that take more than a minute or two sit behind a flag such as
  `RUN_SLOW` that defaults to `False`, so every notebook can be batch-executed.

## No duplication across notebooks

Several things used to be copied from notebook to notebook. Each now has a single
home, and new code should go there rather than into a cell:

| Instead of | Use |
| :--- | :--- |
| Re-typing an example matrix | a named example in `hyperplane_arrangements.library` (`ntf_dim4`, `spog_rank3`, `ziegler_pair`, `edelman_reiner`, …) |
| Homogenising a polygon by hand, then `minimal_generators()[1:].graded_component(k).affine_basis()` | `ConvexPolyhedralDomain.from_vertices(...).tangential_basis(k)` |
| Ad-hoc boundary-leakage and rank loops | `P.boundary_leakage(field)`, `P.tangency_defect(field)`, and the `FitReport` returned by `P.fit(...)` |
| Writing a minus-one/minus-two sweep by hand | `A.print_deletion_survey()`, or `A.deletion_survey()` for the records |
| Calling Singular's `syz` directly | `A.syzygy_matrix(G)` (any candidate list) or `A.relations()` (minimal generators) |
| Copying the prelude boilerplate | `hyperplane_arrangements.notebook.setup()` |

Adding an example to `library.py` also gets it covered by
`tests/test_library.py`, so its invariants stop silently drifting.

## File Consolidation

- `Saito_criterion_examples.ipynb` no longer carries the generic
  determinant-ideal experiment or the height-bound sweep
  $\operatorname{ht} I_\mathcal{A}(G) \ge \operatorname{pd}_S D(\mathcal{A}) + 2$:
  both are settled and asserted in `Scaled_minor_ideal_paper_examples.ipynb`
  (sections *Generic Arrangements* and *Local Versus Global Height Bound*). The
  Saito notebook ends with a pointer to them. Keep new exploratory sweeps in the
  Saito notebook; the paper notebook walks the paper's examples in order.
- `vectorfield/vector_field_reconstruction_3d.ipynb` no longer has its own cube
  experiment, which duplicated `taylor_green_3d_reconstruction.ipynb` with a
  random synthetic field. It keeps the tetrahedron, now on the
  `ConvexPolyhedralDomain` API with exact ranks.
- `free_slip_flow_reconstruction.ipynb` and `lid_driven_cavity_reconstruction.ipynb`
  share the square cavity but not the benchmark (free slip versus no slip), and
  each is generated by its own builder, so they stay separate.
- `constructive_closure.ipynb` remains separate as a short visualisation demo.
  Its reusable plotting helpers live in
  `hyperplane_arrangements.arrangement_plotting`.
- `Examples_NTF-2.ipynb` overlaps thematically with
  `Saito_criterion_examples.ipynb`, but it is paper-example oriented. Keep it a
  compact gallery; move diagnostic code into the Saito notebook or package tests.
- `MinimalRegionPlaneCut.ipynb` stays separate because it is tied to bounded
  minimal-region sweeps.

## Archived Experiments

- `experiments/experiment_saito.ipynb` — scratch investigation of the $\ell + 2$
  case and the Plücker-tensor criterion, superseded by
  `Saito_criterion_examples.ipynb` and the scaled-minor-ideal paper notebook.
- `old_backup/` holds archived notebooks and CoCoA/Maple worksheets. Do not
  touch.

## Paper Figures

The figures of the reconstruction paper are produced by scripts under
`experiments/paper_examples/`, which write both into that directory's `fig/`
and into the paper's Overleaf folder:

| Script | Figure |
| :--- | :--- |
| `build_taylor_green_3d_fig.py` | `taylor_green_3d.pdf` — the 3-D Taylor–Green benchmark |
| `build_vorticity_fig.py` | `vorticity_fitting.pdf` — velocity from vorticity samples, with and without the divergence-free constraint |
| `build_free_slip_fig.py` | `free_slip_flows.pdf` — the planar Taylor–Green vortex and Stommel's gyre |
| `build_cavity_flow_fig.py` | `cavity_flow_reconstruction.pdf` — the lid-driven cavity |
| `build_piecewise_lshape_fig.py` | `piecewise_lshape.png` — the L-shaped domain |
| `build_piecewise_irregular_fig.py` | `piecewise_irregular.pdf` — the irregular hexagonal ring, matching order `r = 0, 1, 2` |
| `build_piecewise_annulus_fig.py` | `piecewise_annulus.png` — the square ring; superseded in the paper by the irregular one, kept for comparison |
| `verify_example_numbers.py` | prints every number quoted in the Examples section, subsection by subsection |

Each figure script writes the vector PDF into both directories and the PNG only
beside the script, so the paper's `fig/` carries one file per figure.

Run them under Sage, e.g. `sage --python experiments/paper_examples/verify_example_numbers.py`.

## Maintenance Notes

- Batch-execute with `jupyter nbconvert --to notebook --execute --inplace` and
  **no** `--ExecutePreprocessor.kernel_name`: each notebook declares its kernel.
  Every notebook runs to completion this way with the slow flags left off. Most
  take seconds to a minute and a half; `LogarithmicVectorFieldsOfArrangements.ipynb`
  takes a few minutes, and `MinimalRegionPlaneCut.ipynb` about fifteen (nearly
  all of it in the trichotomy-conjecture sweep).
- Avoid section numbers in notebook headings; future reordering should not force
  renumbering.
- Keep broad reusable functions in `src/hyperplane_arrangements/`.
- Keep throwaway sweeps and exploratory copies in `experiments/`.
- Keep sweep bounds modest: the minimal-region DFS blows up when several
  directions simultaneously carry three or more lines (see `AGENTS.md`).
