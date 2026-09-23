# Logarithmic Derivation Module of Hyperplane Arrangement

A Sage package for logarithmic vector fields and hyperplane arrangements, with applications to vector field reconstruction.

## Authors
Developed by **Junyan Chu** and **Shizuo Kaji**

JC was supported by the China Scholarship Council.

## Overview

This repository provides tools for:

- Analyzing hyperplane arrangements with a particular focus on logarithmic derivation modules
- Working with homogeneous bounded-degree modules of polynomial vector fields
- Fitting polynomial vector fields to velocity and vorticity data on polyhedral domains using least-squares methods

## Differences from Sage's built-in `HyperplaneArrangements`

SageMath comes with a built-in `sage.geometry.hyperplane_arrangement` module. While that module provides excellent tools for the combinatorial geometry of arrangements (e.g., intersection posets, chamber counting, and characteristic polynomials), this custom `hyperplane_arrangements` package extends Sage's capabilities with a heavy focus on the **algebraic and computational aspects of vector fields**:

1. **Logarithmic Derivation Modules**: Explicit OOP modeling of $D(A)$ via `VectorField` and `VectorFieldModule`. It directly computes minimal generators, syzygies, and algebraic derivations (divergence, rotation, dehomogenization), which are absent in native Sage.
2. **Data-Driven Reconstruction**: Dedicated pipelines (`polyhedral_domain.py`, `piecewise.py`, `fit.py`, `tangential_field.py`) to fit polynomial vector fields to velocity or vorticity data under an *exact* no-penetration boundary condition — tangency is a property of the model space, not a penalty — on a convex polyhedron or on a non-convex domain decomposed into convex cells.
3. **Advanced Freeness & Invariants**: Implementations of Saito's criterion, the generalized Saito criterion (scaled minor ideals, Plücker decomposability), the constructive closure ($\langle B \rangle_k$), and the $s$-invariant ($s_k(A)$). Native support for multi-arrangements and the Yoshinaga bound.
4. **Minimal Region Solver**: A pure-Python and C++ hybrid combinatorial solver (`minimal_region.py` for planar line arrangements, `minimal_region_nd.py` for general dimension) that searches for the plane offsets minimizing the number of chambers for a given multiset of directions, well beyond just counting regions of a fixed arrangement.
5. **Arrangement Library**: Ready-made presets (`library.py`) for the classical and exceptional Coxeter arrangements and for the Shi, Catalan, Linial and Ish deformations.
6. **Seamless Integration**: While this package is built independently, the `HyperplaneArrangement` class natively wraps and delegates to Sage's built-in arrangement object. This allows you to transparently call standard Sage combinatorial methods (such as `poincare_polynomial()`, `matroid()`, `regions()`, and `is_essential()`) directly on instances of our custom class, combining the best of both worlds.

## Prerequisites

To use this module, you need SageMath with Jupyter support.

### macOS (recommended: Sage binary app)

1. Download SageMath for macOS from the [official download page](https://www.sagemath.org/download.html).
2. Open the downloaded `.dmg` and drag the Sage app to `Applications`.
3. Start Sage once from `Applications` (this completes first-run setup).
4. Open Terminal and check Sage is available:

```bash
/Applications/SageMath.app/Contents/Resources/sage/sage --version
```

5. Install/enable Jupyter inside Sage's Python environment:

```bash
sage -pip install --upgrade jupyterlab notebook ipykernel
sage --python -m ipykernel install --user --name sagemath --display-name "SageMath"
```

6. Launch Jupyter with Sage from the repository root:

```bash
cd /path/to/HyperplaneArrangement
sage -n jupyter
```

### Windows (recommended: WSL2 + Linux Sage)

SageMath is most reliable on Windows via WSL2.

1. Install WSL2 (PowerShell as Administrator):

```powershell
wsl --install
```

2. Reboot if prompted, then open Ubuntu from the Start menu and create your Linux user.
3. In Ubuntu, install Sage and Jupyter:

```bash
sudo apt update
sudo apt install -y sagemath python3-pip
sage -pip install --upgrade jupyterlab notebook ipykernel
sage --python -m ipykernel install --user --name sagemath --display-name "SageMath"
```

4. Verify installation:

```bash
sage --version
```

5. Start Jupyter from the repository root:

```bash
cd /path/to/HyperplaneArrangement
sage -n jupyter --no-browser --ip=0.0.0.0 --port=8888
```

Then open the shown URL in your Windows browser.

### Verify notebook kernel

In JupyterLab or VS Code, select the kernel named **SageMath** for this project notebooks.
If you get `ModuleNotFoundError: No module named 'sage'`, the notebook is running on the wrong kernel.

## Development Installation

Install the package into the active Sage environment:

```bash
sage -pip install -e .
```

The notebooks in `notebooks/` also add the repository `src/` directory to `sys.path` automatically when run from inside the repository. The editable install is still recommended for normal development and for opening notebooks from external tools.

## Repository Layout

- `src/hyperplane_arrangements/`: package source. It has two layers — a *Sage layer* that imports `sage.all` at module load, and a *pure-Python layer* that does not.
  - Sage layer:
    - `arrangement.py`: `HyperplaneArrangement` core logic (logarithmic derivation modules, freeness, exponents, Saito criteria, constructive closure, intersection lattice, the cone/restriction bridges).
    - `vector_field.py`: `VectorField` and `VectorFieldModule` abstractions for derivatives, divergence, curl, Laplacian, graded components, dehomogenization, and module operations.
    - `polyhedral_domain.py`: `ConvexPolyhedralDomain` — an affine convex polyhedron and its degree-bounded space of tangential polynomial vector fields, built either from the facet-restriction matrix `B_k` or from the cone's Jacobian syzygies, with exact rank diagnostics, the constructive Lagrange interpolant, the differential subspaces and the planar stream-function basis.
    - `piecewise.py`: `PolyhedralComplex` — the same construction on a non-convex domain decomposed into convex cells, glued by matching polynomial traces across the shared faces.
    - `fit.py`: velocity and vorticity fitting routines, and the exact evaluation matrix behind the rank tests.
    - `tangential_field.py`: synthetic `ConvexPolygonFlow` and tangential field generation.
    - `field_tools.py`: numerical and plotting helpers shared by the reconstruction notebooks.
    - `arrangement_plotting.py`: constructive-closure plotting helpers (rank-3 affine chart).
    - `library.py`: presets for well-known arrangements (Coxeter types, Shi, Catalan, Linial, Ish) and the named examples shared by the notebooks and papers.
    - `saito_diagnostics.py`: structured reports for the Saito-type criteria.
    - `notebook.py`: the shared notebook prelude (`setup()`: kernel check plus a VS Code-friendly `show`).
    - `utils.py`: helper functions without class-level dependencies.
  - Pure-Python layer (stdlib + matplotlib only, importable without Sage):
    - `minimal_region.py`: minimal region plane cut search and generator logic for **2-D affine line arrangements**.
    - `minimal_region_nd.py`: the same experiment in **general dimension**, via the intersection semilattice and its Möbius function.
    - An optional C++ solver lives in `src/hyperplane_arrangements/cpp/minimal_region/`. It is compiled automatically during package installation if `make` and a C++ compiler are present; the `CppGreedyCutAllSolver` wrapper detects and uses it, and reports a clear error if it is missing.
- `notebooks/`: active Jupyter notebooks (see `notebooks/README.md` for the inventory).
- `experiments/`: sandbox for throwaway experiments; not expected to be clean.
- `tests/`: pytest suite for the package.
- `data/minimal_region/`: JSON/CSV solver outputs.

### Chamber lower bounds

`minimal_region.chamber_lower_bound` computes certified lower bounds using
exact rational LP / integer branch-and-bound, triple capacities, ordinary-point
inequalities, and small subarrangements. It distinguishes unrestricted bounds
from multiplicity/support restrictions and combines known Yoshinaga bounds.
The four-direction all-two case is exact: 25 for B2 type, 26 otherwise.

See the executed Python 3 notebook
[`notebooks/region/ChamberLowerBounds.ipynb`](notebooks/region/ChamberLowerBounds.ipynb)
and the [API reference](API.md#certified-planar-chamber-lower-bounds).
No external optimizer is needed; the notebook also runs without Sage.

## Testing

Run the suite through the `sage` wrapper, which puts Sage's own dependencies
(notably Singular) on `PATH`:

```bash
PYTHONPATH=src sage --python -m pytest tests/
```

Plain `pytest` inside a Sage conda environment also works provided `PATH` is set
up; if it is not, the Sage-dependent tests skip with an explanatory message
while the pure-Python `minimal_region` / `minimal_region_nd` tests still run.

## Important: Jupyter Kernel

> **Every notebook here must be run with the SageMath kernel, not a plain Python
> kernel — with the single exception of `MinimalRegionPlaneCut.ipynb`, which is
> pure Python and skips its Sage-only cells when Sage is unavailable.**

When opening a notebook in JupyterLab / VS Code, make sure the kernel is set to **SageMath** (e.g. `SageMath 10.x`).
If you see `ModuleNotFoundError: No module named 'sage'`, switch the kernel to SageMath.

- **JupyterLab**: *Kernel → Change Kernel → SageMath*
- **VS Code**: click the kernel name in the top-right corner of the notebook and select *SageMath*

Each notebook declares the right kernel in its own metadata, so batch-executing
them with `jupyter nbconvert --to notebook --execute` works without passing
`--ExecutePreprocessor.kernel_name`. Forcing a plain `python3` kernel bypasses
the Sage preparser and silently changes results.

## Quick Start Example

Here is a minimal taste of the API:

```python
from sage.all import QQ, matrix
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]))
A.degrees()            # exponents of the minimal generators of D(A)
A.is_free              # False: this one is SPOG rather than free
A.saito_coefficients() # the cofactors g_i with sum_i g_i theta_i = 0
A.characteristic_polynomial()
```

For fuller worked examples see the notebooks under `notebooks/`;
`notebooks/README.md` is the full inventory, including which notebooks are
generated by builder scripts.

*Logarithmic derivations and freeness* (`notebooks/`)

- **`Library_Demo.ipynb`**
  - Tour of the built-in arrangement presets in `hyperplane_arrangements.library`.

- **`LogarithmicVectorFieldsOfArrangements.ipynb`**
  - Reference tour of the logarithmic derivation module functions.

- **`B2_multi_arrangement.ipynb`**
  - Multi-arrangement examples.

- **`Examples_NTF-2.ipynb`**
  - Examples in Chu, Junyan. Free resolution of the logarithmic derivation modules of close to free arrangements. J Algebr Comb 61, 26 (2025).
  https://doi.org/10.1007/s10801-025-01394-7.

- **`Saito_criterion_examples.ipynb`**
  - Generalized Saito criterion examples and stress tests.

- **`Scaled_minor_ideal_paper_examples.ipynb`**
  - The worked examples of *A Saito-Type Generator Criterion for Non-Free Arrangements*, each checked numerically: the four-generic-planes certificate, the improper Boolean contrast, the normalised Hilbert--Burch theorem, a height-three list that fails to generate, generic arrangements with `I_A(G) = m^{(l-2)k}`, and the local-versus-global height bound.

*Minimal regions* (`notebooks/region/`)

- **`MinimalRegionPlaneCut.ipynb`**
  - Minimal region plane cut solver.
  - Generates exact reachable count tuples for minimal regions.
  - Shizuo Kaji, Shota Maehara, and Hiroki Sasaki: Cut the Plane, preprint

- **`ChamberLowerBounds.ipynb`**
  - Certified lower bounds on the minimal chamber number (exact LP/IP, no Sage).

- **`constructive_closure.ipynb`**
  - Constructive closure examples and visualizations.

*Vector-field reconstruction* (`notebooks/vectorfield/`)

- Junyan Chu, Shizuo Kaji: Polynomial Interpolation of a Vector Field on a Convex Polyhedral Domain, [arXiv:2602.01803](https://arxiv.org/abs/2602.01803)

- **`vector_field_reconstruction.ipynb`**
  - The planar examples of the reconstruction paper, each recomputed rather than quoted: model dimensions from both constructions, the exact evaluation-matrix ranks, interpolation on a triangle, noisy reconstruction on a hexagon, velocity versus vorticity data, differentially constrained interpolation, and piecewise fits on non-convex domains. Regenerate with `experiments/paper_examples/build_reconstruction_nb.py`.

- **`taylor_green_3d_reconstruction.ipynb`**
  - The paper's three-dimensional example: the Taylor–Green vortex in the unit cube.

- **`vector_field_reconstruction_3d.ipynb`**
  - Interpolation on a tetrahedron, with PyVista rendering.

- **`free_slip_flow_reconstruction.ipynb`**, **`lid_driven_cavity_reconstruction.ipynb`**
  - Fluid-flow benchmarks: free-slip flows (Taylor–Green, Stommel's gyre) and the lid-driven cavity.
