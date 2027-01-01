# Hyperplane arrangements and logarithmic vector fields

Compute intersection lattices, compare freeness, and test Saito’s criterion for logarithmic derivations. Count and bound real affine chambers or reconstruct boundary-tangent polynomial vector fields on convex and piecewise polyhedral domains.

**[Open Arrangement Lab](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/)** · [Worked notebooks](notebooks/README.md) · [Sage API](API.md)

![Overview of central logarithmic derivations, planar chamber bounds, and 2D/3D boundary-tangent vector-field reconstruction](docs/assets/banner.png)

Developed by **Junyan Chu** and **Shizuo Kaji**. JC was supported by the China Scholarship Council.

## Installation

Run the install command from the repository root in the environment that will run the examples.

| Task | Environment |
| --- | --- |
| [Count and bound chambers](#count-and-bound-planar-chambers) | Python 3.11+ with `python -m pip install -e .`. The optional parallel solver builds on demand with a C++17 compiler. |
| [Central arrangements](#work-with-a-central-arrangement), [freeness](#compare-two-arrangements) and [field reconstruction](#reconstruct-a-tangential-field) | SageMath with Singular. Use the SageMath kernel for the algebra and reconstruction notebooks. |
| [Planar chamber notebook](notebooks/chambers/planar_chambers.ipynb) | Python 3 kernel with Matplotlib. The final Sage comparisons are optional. |
| [Chamber counts in three dimensions](notebooks/chambers/offset_spectrum.ipynb) | Python 3 kernel with Matplotlib. SageMath is optional for the comparison of cones. |

For an existing conda environment named `sage`, activate it before installation so its Python and Singular are on `PATH`.

```bash
conda activate sage
python -m pip install -e .
```

For a Sage distribution with a bundled Python, use `sage -pip install -e .`.

## SageMath reference

Start with the [Sage examples](reference/start.rst) or browse the
[reference chapters](reference/index.rst). Use `A?` and `A.saito?` in a
Sage session to read the same docstrings. The [oriented matroid examples](reference/signs.rst)
compute covectors, topes, a chirotope and a signed circuit from real normal rows.

To build the reference and run its examples from the repository root, use
the Python interpreter of the activated Sage environment.

```bash
python -m pip install -e '.[docs]'
python -m sage.doctest --force-lib --optional=sage src/hyperplane_arrangements reference
python -m sphinx -n -W -b html reference ~/.cache/hyperplane-arrangements/html
```

For a PDF, install LuaLaTeX, MakeIndex and latexmk, then run
`python -m sphinx -M latexpdf reference ~/.cache/hyperplane-arrangements -n -W`.
The output is `latex/arrangements.pdf` under the build directory.

## Count and bound planar chambers

Each pair of a normal `a` and an offset `c` specifies the hyperplane `a·x = c`. The same function handles affine arrangements in every dimension, and `chamber_lower_bound` certifies exact or relaxation-based lower bounds in pure Python.

```python
from hyperplane_arrangements.chambers import chamber_count
from hyperplane_arrangements.chamber_bounds import chamber_lower_bound

normals = [(1, 0), (0, 1), (1, -2)]
offsets = [(2,), (0, 1), (0, 2)]
assert chamber_count(normals, offsets) == 12

bound = chamber_lower_bound([2, 2, 2, 2], normals=[(0, 1), (1, 0), (1, 2), (2, 1)])
assert bound.lower_bound == bound.exact_minimum == 26
```

## Which chamber counts are possible?

Take two planes in each of the directions $x,y,z,x+y+z$. As the eight offsets vary over the reals, the count ranges from 59 to 65 with **60 missing**. The [worked example](notebooks/chambers/offset_spectrum.ipynb) explains the gap using the vertices of a box.

```python
from hyperplane_arrangements.minimal_region_nd import search_offset_space

directions = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
result = search_offset_space(directions, [2]*4, spectrum=True)
assert result.spectrum == (59, 61, 62, 63, 64, 65)
assert result.exact_minimum == 59
```

The search returns rational witnesses. Omit `spectrum=True` to stop once the minimum is proved. For larger examples check the [search limits and certificates](API.md#searching-all-real-offsets). The [API change log](CHANGELOG.md) lists input and return-value changes.

## Work with a central arrangement

```python
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]])
assert A.n_regions() == 6
assert A.flat_closure([0, 1]) == (2, (0, 1, 2))
assert A.saito().generates()
native = A.to_sage()                 # Sage's geometric arrangement
```

Constructors also accept a defining polynomial through `HyperplaneArrangement.from_polynomial(Q)` and affine equations through `HyperplaneArrangement.cone(normals, offsets)`. In the cone, the final coordinate is the homogenizing variable and row zero is the hyperplane at infinity.

## Move an arrangement while preserving its intersection lattice

Four distinct lines through the origin have the same intersection lattice. With the first three fixed, the fourth has a cross-ratio different from 0 and 1. The values below belong to different real intervals. A path in the complex plane can go around both excluded values.

```python
from fractions import Fraction
from hyperplane_arrangements import HyperplaneArrangement, RealizationSpace

A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1], [1, -1]])
S = RealizationSpace(A.intersection_lattice())
B = S.specialize(2)
assert S.coordinates(A) == (-1,) and len(S.real_intervals()) == 3
assert A.lattice_isotopy(B, field="real").isotopic is False
result = A.lattice_isotopy(B)               # complex, with fixed row labels
assert result.isotopic is True
middle = result.path.at(Fraction(1, 2))
assert set(middle.intersection_lattice()) == set(A.intersection_lattice())
```

The [lattice isotopy notebook](notebooks/arrangements/lattice_isotopy.ipynb) constructs a real path with a bend and shows how relabeling can interchange two conjugate complex realizations. The [API guide](API.md#marked-realizations-and-lattice-isotopy) covers abstract lattices, finite-field realizations, one-parameter families and the distinction between a proved obstruction and an undecided search.

Even the signs of **all 455 maximal minors** can agree for two arrangements in different real components. The [15-plane example](notebooks/arrangements/disconnected_realizations.ipynb) derives the entire parameter line from the incidences. Its 27 forbidden real values separate 28 real lattice isotopy classes. Over the complex numbers there is just one class.

```python
from hyperplane_arrangements import library

A, B = library.disconnected_real_pair()
S = A.lattice_realization_space()
assert S.number_of_connected_components(field="real") == 28
assert S.number_of_connected_components(field="complex") == 1
assert not S.component_of(A, "real").contains(B)
assert A.lattice_isotopy(B, field="real").status == "real_wall"
assert A.lattice_isotopy(B).isotopic is True
```

The [connected components notebook](notebooks/arrangements/connected_components.ipynb) follows a nonlinear curve with four real components. Relabeling pairs them into two orbits. For the uniform matroid $U_{3,6}$ it computes **372 labeled real components** and **4 unlabeled ones**. Use [`S.connected_components(field="real", labeled=False)`](API.md#connected-components) to inspect the orbits and recover representative arrangements.

## Resolve derivations and logarithmic forms

The default generator algorithm uses independent normal rows as coordinates.
For a certified uniform configuration, product generators and sparse linear
relations give the graded Betti numbers directly. Compare two modules of
the same arrangement with four planes in dimension three.

```python
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
R = A.minimal_free_resolution()
W = A.logarithmic_forms()
assert R.betti_table() == ({1: 1, 2: 3}, {3: 1})
assert W.minimal_free_resolution().betti_table() == ({-1: 4}, {0: 1})
assert R.verify()
assert list(W.pairing(A.euler())) == [1]*4
```

The [forms and resolutions notebook](notebooks/arrangements/logarithmic_forms.ipynb)
checks exactness, computes exterior derivatives, recovers the characteristic
polynomial from the Hilbert series and benchmarks the generator algorithms.
See [minimal resolutions](API.md#minimal-resolutions) for the indexing convention.

## Compute one homogeneous piece

Use `graded_dimension` for the size of a homogeneous space and `graded_basis` for its fields. Both accept prescribed multiplicities. Select `method="linear"` for the divisibility equations or `method="resolution"` for repeated queries on the same module.

```python
from sage.all import GF
from hyperplane_arrangements import HyperplaneArrangement

A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]], base_field=GF(2),
                          multiplicity=[2, 2, 2])
assert A.graded_dimension(2, weighted=True) == 1
v, = A.graded_basis(2, weighted=True)
assert A.is_logarithmic(v, weighted=True)
```

Over the rationals the same degree-two space is zero. The [Frobenius notebook](notebooks/arrangements/weighted_derivations.ipynb) explains why and plots the generator degrees for 64 multiplicities in five fields. See the [API guide](API.md#one-homogeneous-degree-and-weighted-generators) for the linear generator search and its degree cutoff.

## Compare two arrangements

Ziegler’s pair has the same intersection lattice but different least degrees of non-Euler logarithmic derivations. The following example verifies the difference and retrieves a degree-five derivation.

```python
from hyperplane_arrangements import compare_arrangements, library

A, B = library.ziegler_pair()
pair = compare_arrangements(A, B, check_poset=True)
assert pair["poset_isomorphic"] and pair["is_ziegler_pair"]
assert (pair["mdr_A"], pair["mdr_B"]) == (6, 5)
degree, witness = B.mdr(return_witness=True)
assert degree == 5 and B.is_logarithmic(witness)
```

The [freeness and realization guide](API.md#fast-freeness-pair-certification-and-realization-spaces) shows how to locate the degree drop in a one-parameter family and interpret the certification status.

## Reconstruct a tangential field

Convex domains and polyhedral complexes share the operations `basis`, `dimension` and `fit`. A fit returns a report containing the reconstructed field, the sum of squared observation errors, and the rank diagnostics.

```python
from fractions import Fraction
from hyperplane_arrangements import l_shape

X = l_shape()
half = Fraction(1, 2)
data = [((1, half), (1, 0)), ((half, 1), (0, -1))]
report = X.fit(data, degree=3, method='syzygy')
assert report.dimension == 18 and report.rank == 4 and report.interpolates
velocities = report.field.evaluate([point for point, velocity in data])
```

## Interactive web app

[Arrangement Lab](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/) opens on **Fields · Pentagon** (`#fields?preset=pentagon_domain`) and runs in the browser around one shared planar line arrangement with three linked views and guided *What to observe* notes for every example:

| Mode | What to try | Direct link |
| --- | --- | --- |
| **Arrangements** | Build and edit lines and dynamic constructions (Move, Point, Line, Parallel, Perp, Algebra Input, undo/redo), vary hyperplane multiplicities $m(H)$ including $H_\infty : z = 0$, inspect weighted Addition–Deletion–Restriction and Ziegler multirestriction, view the 3D cone / $\mathbb{RP}^2$ disk (plus side-by-side $\mathrm{Shi}(3) \leftrightarrow \mathrm{Ish}(3)$), and visualize minimal logarithmic derivations $\theta_j$. | [Open Arrangements](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#arrangements) · [Ziegler Pair](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#arrangements?preset=ziegler_pair) · [Close-to-Free](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#arrangements?preset=close_to_free) |
| **Chambers** | Drag parallel lines or step family multiplicities (`−`/`+`) to merge intersections, compare certified minima for $B_2$ (25) vs non-$B_2$ (26), and track reachable chamber counts. | [Open Chambers](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#chambers?preset=b2_2222) · [Non-$B_2$](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#chambers?preset=nonb2_2222) |
| **Fields** | Browse 18 planar presets or 4 3D polyhedral benchmarks (`#fields3d`). In 2D, form conforming domains $\Sigma$, place velocity/vortex pins ($\omega = \partial_x v - \partial_y u$), toggle divergence-free and $C^{-1}/C^0/C^1/C^2$ gluing, explore smooth unpinned flow modes, and compare Proposed (left) against an unconstrained baseline (right) on shared color scales with PIV comet tracers and live parcel area/volume plots ($A/A_0$, $V/V_0$). | [Pentagon](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#fields?preset=pentagon_domain) · [L-Shape](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#fields?preset=l_shape_domain) · [Square Ring](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#fields?preset=annulus_domain) · [3D Polyhedra](https://shizuo-kaji.github.io/HyperPlaneArrangementSAGE/#fields3d) |

To preview the [static site](docs/index.html) from the repository root run

```bash
python -X utf8 -m http.server --bind 127.0.0.1 --directory docs 8000
```

Open [the local app](http://127.0.0.1:8000/). No build step is required. The [Pages workflow](.github/workflows/pages.yml) publishes `docs/` on pushes to `main`.

The browser math checks use the built-in Node.js test runner and require no package installation.

```bash
node --test tests/web_examples.mjs tests/web_ui_smoke.mjs
```

## Tests

Run the full suite with pytest installed in Sage. If the Sage launcher supports `--python`, use

```bash
PYTHONPATH=src sage --python -m pytest tests/
```

For conda installations whose launcher does not support `--python`, use the activated environment directly.

```bash
conda activate sage
command -v Singular
PYTHONPATH=src python -m pytest tests/
```

Standard Python can collect the same suite with pytest, NumPy, SciPy and
Matplotlib installed. Chamber searches, numerical baselines and field helpers
run without Sage. Tests requiring Sage skip when Sage or Singular is unavailable.
Native solver comparisons also need a prebuilt solver or a C++17 compiler.
Use `-rs` to show the reasons for skips.

```bash
PYTHONPATH=src python -m pytest -rs tests/
```
