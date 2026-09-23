# API Reference and Migration Notes

This document records the object-oriented API of `hyperplane_arrangements`, and
the mapping from the legacy top-level shim functions that preceded it. The
migration was made to improve clarity, maintainability and consistency.

## 1. Imports

The wildcard imports and `__all__` hacks were removed from
`hyperplane_arrangements/__init__.py`.

**Old way**:
```python
from hyperplane_arrangements.arrangement import *
```

**New way**:
```python
from hyperplane_arrangements import (
    HyperplaneArrangement,
    VectorField,
    VectorFieldModule,
    ConvexPolyhedralDomain,
    InterpolationData,
    FitReport,
    PolyhedralComplex,
    PiecewiseField,
    l_shape,
    ConvexPolygonFlow,
    Vortex,
    GreedyCutAllSolver,
    CppGreedyCutAllSolver,
    Solution,
    library,
)
```

**Note**: the alias `HyperPlaneArr` was removed. Always use
`HyperplaneArrangement`.

Importing the package pulls in `sage.all`, so it requires a Sage environment.
The two pure-Python subsystems (`minimal_region`, `minimal_region_nd`) are
deliberately *not* re-exported from `__init__`, so they can be loaded directly
from their module files without Sage — see `tests/test_minimal_region.py` for
the `importlib` pattern.

## 2. Arrangement Methods

Top-level functions that operated on `HyperplaneArrangement` objects became
methods of the class.

| Old Shim Function | New OOP Method |
| :--- | :--- |
| `list_ntf2(i, A)` | `A.list_ntf2(i)` |
| `compute_basis(mat, k0)` | `A.compute_basis(k0)` |
| `compute_basis_linear(mat, ...)` | `A.compute_basis_linear(...)` |
| `compute_basis_syzygy(mat, ...)` | `A.compute_basis_syzygy(...)` |
| `constructive_closure(A, subset)` | `A.constructive_closure(subset)` |
| `minimal_constructive_subset(A)` | `A.minimal_constructive_subset()` |
| `s_invariant(A)` or `s(A)` | `A.s_invariant()` |
| `intersection_lattice(A)` | `A.intersection_lattice()` |
| — | `A.flat_closure(indices)` — `(rank, carriers)`: the codimension of the flat cut out by `indices` and every hyperplane containing it; the one routine behind `intersection_lattice`, the constructive closure and `arrangement_plotting.hyperplanes_through_flat` |
| `given_min_error(A, P, e0)` | `A.fit_given_min_error(P, e0)` |
| `A.minimal_generators()[1:]` | `A.tangential_generators()` — the Euler field is always first, and this keeps that assumption in one place |

### Deletion surveys

The minus-one / minus-two sweeps that the notebooks used to write out by hand
are now one API:

| Method | Returns |
| :--- | :--- |
| `A.projective_dimension()` | `pd_S D(A)` (`0` = free, `1` = plus-one generated) |
| `A.freeness_class()` | `'free'`, `'SPOG'`, or `'pd=k'` |
| `A.deletion_survey(indices=None, pairs=True, skip_free=True, extended=False)` | a list of records, one per hyperplane, each with its deletion, its restriction, and the pair deletions |
| `A.format_deletion_survey(records, extended=False)` | those records as text |
| `A.print_deletion_survey(...)` | prints and returns the records |
| `A.list_ntf2(i)` | unchanged; now a thin wrapper over `deletion_survey` |

`extended=True` additionally records, per pair, the localisation `A_{ij}` and
the iterated restrictions `A_i^j`, `A_j^i` with their multi-arrangement degrees.
It is markedly slower, hence opt-in.

## 2b. Shared example arrangements and notebook setup

Two modules exist so that notebooks stop re-typing the same code.

`hyperplane_arrangements.library` — besides the classical families (`braid`,
`type_B`, `type_D`, `exceptional_coxeter`, `shi`, `catalan`, `linial`, `ish`) it
carries the named examples that recur in the notebooks and papers:

| Constructor | `p` | rank | degrees | note |
| :--- | ---: | ---: | :--- | :--- |
| `boolean(n)` | `n` | `n` | `[1, …, 1]` | free |
| `boolean_plus_diagonal(n=3)` | 4 | 3 | `[1, 2, 2, 2]` | smallest SPOG example |
| `spog_rank3()` | 5 | 3 | `[1, 2, 3, 3]` | SPOG, `pd = 1` |
| `pog_not_spog()` | 7 | 3 | `[1, 4, 4, 4]` | plus-one generated, **not** SPOG |
| `pd1_rank2_syzygies()` | 7 | 3 | `[1, 4, 4, 5, 5]` | `pd = 1`, rank-2 syzygies |
| `ntf_dim4()` | 10 | 4 | `[1, 3, 3, 3]` | free; its 2-deletions are the NTF examples |
| `ntf_dim4_variant()` | 10 | 4 | `[1, 3, 3, 3]` | second instance |
| `braid_extended_dim4()` | 12 | 4 | `[1, 3, 4, 4]` | free |
| `ziegler_pair()` | 9, 9 | 3 | `[1, 6, 6, 6, 6, 6, 6]`, `[1, 5, 6, 6, 6]` | returns `(A, B)`: same lattice; the triple points of `B` lie on a conic |
| `edelman_reiner()` | 21 | 5 | — | counter-example to Orlik's conjecture (slow) |

`hyperplane_arrangements.notebook` — the shared prelude:

```python
from hyperplane_arrangements.notebook import setup, repo_root
show = setup()          # checks the kernel, returns a VS Code-friendly show()
```

## 3. `VectorFieldModule` Methods

Functions that operated on modules of vector fields (lists of generators) are
now methods of `VectorFieldModule`.

| Old Shim Function | New OOP Method |
| :--- | :--- |
| `degreeseq(MG)` | `MG.degrees()` |
| `is_independent(MG)` | `MG.is_independent()` |
| `check_saito_criterion(MG)` | `MG.check_saito_criterion()` |
| `vector_basis(MG)` | `MG.vector_basis()` |
| `vector_flatten_coefficients(MG, Sk_dic, n)` | `MG.flatten_coefficients(Sk_dic, n)` |
| `graded_component(MG, deg)` | `MG.graded_component(deg)` |
| `generators_by_degree(MG)` | `MG.generators_by_degree()` |
| `minimal_generating_set(MG)` | `MG.minimal_generating_set()` |
| `image_lambda(MG, n)` | `MG.image_lambda(n)` |
| `div_free(MG)` | `MG.divergence_free()` |
| `rot_free(MG)` | `MG.rotation_free()` (alias: `MG.curl_free()`) |
| `harmonic(MG)` | `MG.harmonic()` |
| `dehomogenise(A, MG)` | `MG.dehomogenize()` **(note the spelling change to 'z')** |
| `affine_basis(A, MG)` | `MG.affine_basis()` |
| `fit_vf(A, Obs, MG)` | `MG.fit(A, Obs)` |
| `fit_vorticity(A, Obs, MG)` | `MG.fit_vorticity(A, Obs)` |

Notes:

- `degrees()` returns the **sorted** degree sequence, which need not line up
  with the order of `MG.gens`. Read a single generator's degree from the
  generator itself.
- `image_lambda(n)` requires all generators to be homogeneous of the same
  degree, and raises `ValueError` otherwise. Split a mixed module with
  `generators_by_degree()` first.
- `harmonic()` reads the number of components off the generators, so it works
  both on the homogeneous generators of `D(A)` (`ell + 1` components) and on an
  `affine_basis()` (`ell` components).

## 3b. `ConvexPolyhedralDomain` — the affine reconstruction API

`HyperplaneArrangement` is about a *central* arrangement; the vector-field
reconstruction work is about an affine convex polyhedron
`P = {x : h_i(x) <= 0}` and the tangential fields on it. That translation —
homogenise, adjoin `x_0 = 0`, work in `D(Q)`, project back along the Euler field
— used to be spelled out cell by cell in the notebooks. It now lives in
`ConvexPolyhedralDomain`, which owns the cone internally (`.arrangement`).

```python
P = ConvexPolyhedralDomain.from_vertices([(0, 0), (-1, 0), (0, -1)])
P.dimension_of_model(3)                 # 8
report = P.fit(data, k=3)               # exact rank A, rank [A|b], residual
```

| Was written in a notebook as | Now |
| :--- | :--- |
| `A = HyperplaneArrangement(vertices=...)`, then `A.minimal_generators()[1:].graded_component(k).affine_basis()` | `P.tangential_basis(k)` |
| `A.vf_dimension(k)` | `P.dimension_of_model(k)`, or `method='resolution'` for the alternating sum |
| — (no equivalent) | `P.boundary_matrix(k)`, the facet-restriction matrix `B_k`; `tangential_basis(k, method='restriction')` takes its kernel |
| — | `P.cross_check(k)` — asserts the restriction and syzygy routes agree, and that every basis field passes the exact divisibility test |
| `MG.fit(A, Obs)` (residual only) | `P.fit(Obs, k)` → a `FitReport` carrying `dimension`, `rank`, `augmented_rank`, `interpolates`, `unique`, `residual` |
| — | `P.fit_table(data, [(k, n), ...])` — one row per scenario |
| — | `P.tangent_space(x)`, `P.is_compatible(data)`, `P.residual_floor(data)` |
| — | `P.lagrange_interpolant(data)` and `P.interpolation_degree_bound(data)` |
| `MG.divergence_free().vector_basis()` etc. | `P.constrained_basis(k, name)` with `name` one of `'tangential'`, `'divergence-free'`, `'curl-free'`, `'harmonic'` |
| — | `P.stream_function_basis(k)` — the planar divergence-free space built directly as `grad^perp(B p)`, dimension `binom(k+3-m, 2)` |
| — | `P.curl_free_kernel_field()` — `grad(B^2)`, nonzero, curl-free, tangential and zero on the boundary, so invisible to any vorticity objective from degree `2m-1` on |
| ad-hoc `sum(field(p) * normal)` loops | `P.boundary_leakage(field)`, `P.is_tangential(field)`, `P.tangency_defect(field)` |

Notes:

- Ranks are **exact** whenever the data are rational; `FitReport.exact` says so.
  `rank == augmented_rank` means exact interpolation is possible, and
  `rank == dimension` means the minimiser is unique. A small residual alone
  establishes neither.
- `residual_floor` is the minimum over the *whole* module, every degree
  included. A fit above the floor is degree-limited; a positive floor means no
  degree will ever fit, because some prescribed velocity points through a facet.
- `whole_space(d)` is the degenerate domain with no facets, whose model is all of
  `R_{<=k}^d`. It is the honest way to fit an unconstrained comparison field on
  the same code path, and it is also the local model of a cell with no exterior
  facet.
- `from_vertices` keeps the sign convention `h_i <= 0` inside `P`, and solves
  each facet equation exactly from the vertices lying on it rather than
  rationalising scipy's unit normals.

## 3c. `PolyhedralComplex` — non-convex domains

Tangency needs convexity, so a non-convex domain is decomposed into convex cells
meeting face to face: tangency is imposed only at each cell's **exterior**
facets, and the cells are glued by matching polynomial traces on their shared
faces. Interior facets are matching interfaces, not walls.

```python
X = l_shape()                    # three unit squares
X.local_dimensions(3)            # [12, 9, 9]
X.gluing_matrix(3).rank()        # 12
X.dimension(3)                   # 18 = ker Gamma_3
field, report = X.fit(data, 3)
```

| Method | What it gives |
| :--- | :--- |
| `X.local_basis(k)` / `X.local_dimensions(k)` | a basis of `V_{c,k}` per cell |
| `X.gluing_matrix(k)` | the trace-matching map `Gamma_k`; `smoothness=r` matches derivatives through order `r` as well (across a shared facet, divisibility of the jump by `h^(r+1)`) |
| `X.basis(k)` / `X.dimension(k)` | `W_k(Delta) = ker Gamma_k`, as `PiecewiseField`s; both take `smoothness` too |
| `X.fit(data, k)` | least squares over `W_k(Delta)`, with the same rank diagnostics |
| `field.interface_mismatch(order=r)` | the largest sampled jump of the order-`r` derivatives across an interior face |
| `field.smoothness_profile(max_order)` | that jump for `r = 0, 1, 2, ...` — round-off up to the order actually glued, a leap one order above |
| `field.vorticity(points)` / `field.divergence(points)` | planar derivatives, batched; **discontinuous** across the interfaces of a merely continuous field, which is what makes them the quantities to plot when comparing gluing orders |
| `X.cells_containing(points)` | vectorised cell lookup, `-1` outside the domain |
| `field.boundary_leakage()` | the sampled normal component over the exterior facets |
| `X.exterior_outline()` / `X.interior_outline()` | planar segments for drawing |

Which facets are exterior is worked out from the decomposition: a facet is
interior exactly when another cell meets it in a face of dimension `d-1`. In the
L-shape that correctly keeps `x = 1` exterior for the third cell, since the
second cell touches it only at the vertex `(1, 1)`.

Three decompositions are named, so their invariants are pinned by
`tests/test_piecewise.py` rather than retyped in a notebook:

| builder | what it is for |
| :--- | :--- |
| `l_shape()` | the paper's Example 8.2; three unit squares, `12, 9, 9` local dimensions, `rank Gamma_3 = 12`, `dim W_3 = 18` |
| `square_annulus()` | `[0,3]^2` minus the middle square: non-convex **and** not simply connected, so tangency applies to two boundary components and the flow circulates. Four of its twelve shared faces are single vertices |
| `plus_shape()` | a centre square with four arms; the centre cell has **no exterior facet**, so its local model is the unconstrained `R_{<=k}^2` — the degenerate case the construction covers and an implementation is tempted to drop |

## 4. `VectorField` Methods

Functions operating on individual vectors / derivations are encapsulated in
`VectorField`.

| Old Shim Function | New OOP Method |
| :--- | :--- |
| `vector_to_derivative(u)` | `u.to_derivative()` |
| `derivative_to_vector(u)` | `VectorField.from_derivative(u)` |
| `divergence(u, S)` | `u.divergence()` |
| `rot(u, S)` | `u.curl()` |
| `laplacian(u, S)` | `u.laplacian()` |

`VectorField` delegates unknown *public* attributes to the underlying Sage
vector (so `u.dot_product(...)`, `u.subs(...)` and friends work), but not
private or dunder names — that keeps `copy`/`deepcopy`/unpickling from
recursing.

The planar curl is `dv/dx - du/dy`, matching
`field_tools.evaluate_planar_vorticity` and `ConvexPolygonFlow.vorticity`.

## 5. Saito-type criteria: sign conventions

Three related methods compute scaled maximal minors `g_I = det(M_I) / Q`. The
scaled minor *ideal* is sign-independent, but the individual coefficients are
not, so the conventions are worth stating:

| Method | Sign applied to `det(M_I)` |
| :--- | :--- |
| `delta_I(I)` | `(-1)^{sigma(I)}` with `sigma(I) = sum_k (i_k - k) + ell` |
| `saito_coefficients()` (the `p = ell + 1` list) | `(-1)^i` for `I = [p] \ {i}` — **the same convention** |
| `saito_coefficients(as_dict=True, signed=True)` | `(-1)^{sum_k (i_k - k)}` — differs by the global factor `(-1)^ell` |
| `scaled_minor_tensor(signed=True)` | Hodge sign `(-1)^{sigma(T)}` on the *unsigned* minors |

`delta_I` and the default `saito_coefficients()` list now agree term by term;
`scaled_minor_tensor` / `scaled_minor_matrix` keep their own convention because
the cofactor identity `scaled_minor_matrix(G) * M_G == 0` depends on it.

## 5b. Scaled minor ideals beyond the `p = ell + 1` case

These methods support the worked examples of the scaled-minor-ideal paper
(`notebooks/Scaled_minor_ideal_paper_examples.ipynb`):

| Method | What it gives |
| :--- | :--- |
| `A.product(B)` | the product arrangement; `D(A x B) = D(A) (+) D(B)`, so `pd` is the max while the non-free locus is the *union* |
| `A.localisation_at_prime(p)` / `A.local_projective_dimension(p)` | `A_p = {H : alpha_H in p}` and `pd_{S_p} D(A)_p = pd_S D(A_p)` |
| `A.nonfree_locus(G)` | minimal primes of `I_A(G)` with their heights |
| `A.local_height_pd_report(G)` | the local bound `ht p >= pd D(A)_p + 2` per component, next to the global `ht I_A(G) >= pd_S D(A) + 2`, **which can fail** |
| `A.syzygy_matrix(G)` / `A.syzygy_minor_ideal(G)` | `Syz(G)` for an arbitrary candidate list (`relations()` only handles the minimal generators), and `I_s(N)` |
| `A.check_normalised_hilbert_burch(G)` | `det M_K = c Q eps(K) n_{[p]\K}`, `I_A(G) = I_s(N)`, and the degree bookkeeping `deg n_T = e - sum_{i in T} d_i` |
| `A.fitting_ideal(j, G)` | `Fitt_j(SG)`; `Fitt_ell(D(A))` and `I_A(G)` share a radical always and coincide exactly when `pd_S D(A) <= 1` |
| `A.generation_defect(G)` | Krull and `K`-dimension of `D(A)/SG` — the obstruction to reflexivity of `E = SG` |
| `A.euler_restriction(H, G)` | `(A^H, [rho_H(theta)])`, so the generator criterion can be run over `S/(alpha_H)` |

Caveats worth remembering:

- `check_normalised_hilbert_burch` **reports** whether `Syz(G)` is free rather
  than assuming it; the theorem only applies when it is, which for `p = ell + 1`
  is automatic and for longer lists is not (see
  `library.boolean_non_reflexive_list`).
- `local_height_pd_report` computes the *local* projective dimension by
  localising the arrangement, not by localising the resolution.
- `generation_defect` reports `dimension = -1`, `vdim = 0` for the zero module,
  i.e. when `G` does generate — Singular's convention.

## 6. Summary for Notebook Upgrades

1. Import explicitly from `hyperplane_arrangements`.
2. Replace top-level function calls with method calls on `HyperplaneArrangement`,
   `VectorFieldModule` or `VectorField`.
3. Note `dehomogenize` uses the American spelling with a 'z'.
4. `search_free_addition` returns `None` when no free addition is found (it used
   to return the last candidate it tried).


## Certified planar chamber lower bounds

`minimal_region.chamber_lower_bound(m, *, normals=None, exponents=None,
max_multiplicity=None, allowed_supports=None, method="integer", max_nodes=1000,
max_variables=512)` returns a `ChamberLowerBound` record. This is a lower bound
for **real affine line arrangements** with the specified distinct directions
and positive multiplicities, rather than another offset-search algorithm.

```python
from hyperplane_arrangements.minimal_region import chamber_lower_bound

# The normal import requires Sage because the package __init__ imports Sage.
# The Python-only notebook below uses the direct-file importlib loader instead.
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
[`notebooks/region/ChamberLowerBounds.ipynb`](notebooks/region/ChamberLowerBounds.ipynb).
