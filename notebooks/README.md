# Worked notebooks

Start with **1** for hyperplane arrangements or **6** for field reconstruction. Each notebook runs from its first cell in a fresh kernel. [Installation](../README.md#installation)

## Hyperplane arrangements

| Order | Notebook | What to compute |
| --- | --- | --- |
| 1 | [Arrangement families and intersections](arrangements/arrangement_families.ipynb) | Construct named arrangements, examine their flats and characteristic polynomials, and vary the multiplicities of the four lines of $B_2$. |
| 2 | [Chambers of planar arrangements](chambers/planar_chambers.ipynb) | Count chambers from crossings, find a configuration with that count, then certify the minimum by a lower bound. Explore larger searches and conditional bounds. |
| 3 | [Logarithmic vector fields](arrangements/logarithmic_vector_fields.ipynb) | Compute generators and relations of $D(\mathcal A)$, and follow how deletion, restriction and the coefficient field affect them. |
| 4 | [Saito’s generation criterion](arrangements/saito_criterion.ipynb) | Start with the determinant test for a basis. Use normalised minors and partial relations to test longer lists of candidates. |
| 5 | [Close-to-free arrangements](arrangements/close_to_free.ipynb) | Apply deletion and restriction to examples in dimensions three and four and compare the resulting modules. |

For the algebra route, read **1 → 3 → 4 → 5**. For real chamber counts, **2** can also be run on its own with a Python 3 kernel and Matplotlib. Its last section uses SageMath when available. Run the notebook from within the checkout to read the [reference counts](chambers/data/b2_reference_counts.csv), [search parameters](chambers/data/b2_7272_search.json) and [saved configurations](chambers/data/b2_7272_witnesses.json).

## Vector-field reconstruction

| Order | Notebook | What to compute |
| --- | --- | --- |
| 6 | [Planar interpolation](reconstruction/planar_interpolation.ipynb) | Build a tangential basis, check interpolation rank, and fit velocity or vorticity on convex and piecewise domains. |
| 7 | [Planar flow benchmarks](reconstruction/planar_flow_benchmarks.ipynb) | Use the planar models on a Taylor–Green vortex, a Stommel-type gyre and a lid-driven cavity with different wall conditions. |
| 8 | [Spatial reconstruction](reconstruction/spatial_reconstruction.ipynb) | Construct and evaluate a field on a tetrahedron, then compare reconstructions of the three-dimensional Taylor–Green vortex on a cube. |
| 9 | [Experiments of the fitting paper](reconstruction/paper_experiments.ipynb) | Reproduce the tables and figures of *Piecewise Polynomial Fitting of Boundary-Tangent Vector Fields on Polyhedral Domains*: a step channel, a hexagonal ring, a vortex ring in an octahedron, a Stommel current in a pentagon and the basis construction times, with kernel, penalty and finite element baselines. |

After **6**, choose **7** for planar benchmarks or **8** for the extension to three dimensions. Notebook **9** stands on its own and compares its output with the published values.

## Execution

Use a SageMath kernel for notebooks **1** and **3–9**. To refresh a notebook and its plots from the repository root, run

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/arrangements/arrangement_families.ipynb
```

The default settings run the worked examples. In notebooks with `RUN_SLOW`, set it to `True` to include the extended searches or surveys. Notebook **9** also reads `RUN_SLOW=1` from the environment. Its default is a reduced protocol of two to three minutes, and the protocol of the paper takes about 45 minutes.
