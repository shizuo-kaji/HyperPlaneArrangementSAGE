# Hyperplane arrangements and logarithmic vector fields

Compute intersection lattices, count real chambers, and reconstruct polynomial vector fields tangent to the boundary of a polyhedral domain.

Developed by **Junyan Chu** and **Shizuo Kaji**. JC was supported by the China Scholarship Council.

## Installation

From the repository root, install the package into the environment that will run the examples.

```bash
sage -pip install -e .
```

The algebra and reconstruction examples use the SageMath kernel. The planar chamber notebook uses a Python 3 kernel and Matplotlib. For chamber counting and search, install the package on Python 3.11 or later with `python -m pip install -e .`. The optional parallel planar solver builds when `make` and a C++17 compiler are available.

## Count chambers

Each pair of a normal `a` and an offset `c` specifies the hyperplane `a·x = c`. The same function handles affine arrangements in every dimension.

```python
from hyperplane_arrangements.chambers import chamber_count

normals = [(1, 0), (0, 1), (1, -2)]
offsets = [(2,), (0, 1), (0, 2)]
assert chamber_count(normals, offsets) == 12
```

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

## Reconstruct a tangential field

Convex domains and polyhedral complexes share the operations `basis`, `dimension` and `fit`. A fit returns a report containing the reconstructed field, the sum of squared observation errors, and the rank diagnostics.

```python
from fractions import Fraction
from hyperplane_arrangements import l_shape

X = l_shape()
half = Fraction(1, 2)
data = [((1, half), (1, 0)), ((half, 1), (0, -1))]
report = X.fit(data, k=3, method='syzygy')
assert report.dimension == 18 and report.rank == 4 and report.interpolates
velocities = report.field.evaluate([point for point, velocity in data])
```

## Examples

Start with [arrangement families and intersections](notebooks/arrangements/arrangement_families.ipynb) or [planar field reconstruction](notebooks/reconstruction/planar_interpolation.ipynb). The [notebook index](notebooks/README.md) gives the reading order for chamber counts, Saito’s criterion and flow benchmarks.

The [API reference](API.md) describes the computations and conventions. The [experiments notebook](notebooks/reconstruction/paper_experiments.ipynb) reproduces the tables and figures of the paper *Piecewise Polynomial Fitting of Boundary-Tangent Vector Fields on Polyhedral Domains*.

## Tests

Run the full suite in the Sage environment.

```bash
sage --python -m pytest tests
```

Run the chamber suite in standard Python with the package and pytest installed.

```bash
python -m pytest tests/test_minimal_region.py tests/test_minimal_region_nd.py tests/test_chamber_bounds.py
```
