"""Realization-space and univariate jump-locus tools for rank-3 arrangements."""

from fractions import Fraction
from itertools import combinations
from operator import index
import random

from sage.arith.misc import crt, gcd, is_prime, rational_reconstruction
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import NumberField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.polynomial.multi_polynomial_ring_base import MPolynomialRing_base
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic

from .arrangement import HyperplaneArrangement
from .freeness import (
    _require_exact_field,
    freeness_test,
    mdr,
    non_euler_basis,
    rank2_invariants,
    tangency_matrix,
)
from .utils import is_distinct_planes


def _prim_vec(vec, R_poly):
    nz = [c for c in vec if c != 0]
    if not nz:
        return vec
    g = gcd(nz)
    if g != 0 and g != 1:
        return vector(R_poly, [c // g for c in vec])
    return vec


def _true_geom_closure(seed_set, flats3, d):
    """Rank-2 geometric line closure: a line is fixed if on >=2 determined >=3-flats."""
    kn = set(seed_set)
    changed = True
    while changed:
        changed = False
        known_flats = [f for f in flats3 if len(set(f) & kn) >= 2]
        for idx in range(d):
            if idx in kn:
                continue
            hits = 0
            for f in known_flats:
                if idx in f:
                    hits += 1
                    if hits >= 2:
                        kn.add(idx)
                        changed = True
                        break
    return kn


def _find_projective_frames(flats3, d, max_frames=80):
    fsets = [set(f) for f in flats3]
    deg = [sum(1 for f in flats3 if i in f) for i in range(d)]
    ordered = sorted(range(d), key=lambda i: (-deg[i], i))

    def indep3(a, b, c):
        return not any(a in fs and b in fs and c in fs for fs in fsets)

    frames = []
    pool = ordered[:min(len(ordered), 18)]
    pool_set = set(pool)
    for i0, i1, i2 in combinations(pool, 3):
        if not indep3(i0, i1, i2):
            continue
        for i3 in ordered:
            if i3 in (i0, i1, i2):
                continue
            if indep3(i0, i1, i3) and indep3(i0, i2, i3) and indep3(i1, i2, i3):
                frames.append((i0, i1, i2, i3))
                if len(frames) >= max_frames:
                    return frames, ordered
    # Exhaustive fallback when the high-incidence pool contains no independent triple.
    if not frames and len(ordered) > len(pool):
        for i0, i1, i2 in combinations(ordered, 3):
            if i0 in pool_set and i1 in pool_set and i2 in pool_set:
                continue
            if not indep3(i0, i1, i2):
                continue
            for i3 in ordered:
                if i3 in (i0, i1, i2):
                    continue
                if indep3(i0, i1, i3) and indep3(i0, i2, i3) and indep3(i1, i2, i3):
                    frames.append((i0, i1, i2, i3))
                    if len(frames) >= max_frames:
                        return frames, ordered
    return frames, ordered


def _find_min_param_chart(flats3, d, max_frames=80):
    frames, ordered = _find_projective_frames(flats3, d, max_frames=max_frames)
    if not frames:
        return None
    best = None
    for frame in frames:
        cl = _true_geom_closure(frame, flats3, d)
        if len(cl) == d:
            return 0, frame, []
        extra = []
        total = 0
        aborted = False
        while len(cl) < d:
            known_flats = [f for f in flats3 if len(set(f) & cl) >= 2]
            best_step = None
            for cand in ordered:
                if cand in cl:
                    continue
                hits = [f for f in known_flats if cand in f]
                n_par = 1 if hits else 2
                ncl = len(_true_geom_closure(cl | {cand}, flats3, d))
                key = (-n_par, ncl, -cand)
                if best_step is None or key > best_step[0]:
                    best_step = (key, cand, n_par, hits[0] if hits else None)
            _, cand, n_par, f_known = best_step
            extra.append((cand, n_par, f_known))
            total += n_par
            if best is not None and total >= best[0]:
                aborted = True
                break
            cl = _true_geom_closure(cl | {cand}, flats3, d)
        if not aborted and (best is None or total < best[0]):
            best = (total, frame, extra)
    return best


def _close_symbolic(kn, flats3, d, R_poly, primitive=True):
    changed = True
    while changed:
        changed = False
        pts = []
        for f in flats3:
            in_kn = [i for i in f if i in kn]
            if len(in_kn) >= 2:
                p = kn[in_kn[0]].cross_product(kn[in_kn[1]])
                if not p.is_zero():
                    pts.append((f, _prim_vec(p, R_poly) if primitive else p))
        for idx in range(d):
            if idx in kn:
                continue
            inc = [p for f, p in pts if idx in f]
            if len(inc) >= 2:
                for a in range(len(inc)):
                    for b in range(a + 1, len(inc)):
                        nrm = inc[a].cross_product(inc[b])
                        if not nrm.is_zero():
                            if primitive:
                                nrm = _prim_vec(nrm, R_poly)
                            else:
                                for c in nrm:
                                    if c != 0:
                                        nrm = nrm / c
                                        break
                            kn[idx] = nrm
                            changed = True
                            break
                    if idx in kn:
                        break
    return kn


def realization_tangent_dimension(arrangement) -> int:
    r"""
    Exact Zariski tangent dimension of the realization space modulo ``PGL_3``.

    Computes ``nullity(J) - rank(gauge_orbit_tangent)`` for the rank-2
    concurrency Jacobian ``J``, valid even for near-pencils with
    positive-dimensional ``PGL_3`` stabilizer.

    INPUT:

    - ``arrangement`` -- an arrangement in dimension three over an exact field

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.four_generic_planes()
        sage: from hyperplane_arrangements import realization_tangent_dimension
        sage: realization_tangent_dimension(A)
        0
    """
    if arrangement.n != 3:
        raise ValueError("realization_tangent_dimension requires ambient dimension 3")
    _require_exact_field(arrangement.K, "realization_tangent_dimension")
    d = arrangement.num_planes
    if d <= 3:
        return 0
    K = arrangement.K
    mat = arrangement.mat
    rows = [vector(K, mat.row(i)) for i in range(d)]
    inv = rank2_invariants(arrangement)

    eqs = []
    for fl in inv["flats2"]:
        if len(fl) < 3:
            continue
        i0, i1 = fl[0], fl[1]
        p01 = rows[i0].cross_product(rows[i1])
        for ir in fl[2:]:
            p1r = rows[i1].cross_product(rows[ir])
            pr0 = rows[ir].cross_product(rows[i0])
            row_eq = [K.zero()] * (3 * d)
            for c in range(3):
                row_eq[3 * i0 + c] = p1r[c]
                row_eq[3 * i1 + c] = pr0[c]
                row_eq[3 * ir + c] = p01[c]
            eqs.append(row_eq)
    J = matrix(K, len(eqs), 3 * d, eqs) if eqs else matrix(K, 0, 3 * d)

    # Tangent space to the (GL_3 x (K^*)^d) orbit at (r_0, ..., r_{d-1}).
    gauge_rows = []
    for a in range(3):
        for b in range(3):
            g_row = [K.zero()] * (3 * d)
            for i in range(d):
                g_row[3 * i + b] = rows[i][a]
            gauge_rows.append(g_row)
    for i in range(d):
        s_row = [K.zero()] * (3 * d)
        for c in range(3):
            s_row[3 * i + c] = rows[i][c]
        gauge_rows.append(s_row)
    G = matrix(K, len(gauge_rows), 3 * d, gauge_rows)

    return int((3 * d - J.rank()) - G.rank())


def normalize_to_projective_frame(arrangement, frame=None):
    r"""
    Apply ``PGL_3(K)`` mapping a 4-line projective frame to standard position.

    Maps the four frame lines to ``[1,0,0], [0,1,0], [0,0,1], [1,1,1]``.
    Returns ``(normalized_arrangement, frame_tuple)``, preserving row order,
    multiplicities and the coordinate ring.

    INPUT:

    - ``arrangement`` -- an essential arrangement of planes in dimension three
      over an exact field

    - ``frame`` -- ordered row indices of a projective frame (default: find a
      frame)

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.four_generic_planes()
        sage: from hyperplane_arrangements import normalize_to_projective_frame
        sage: B, frame = normalize_to_projective_frame(A)
        sage: B.mat == A.mat
        True
    """
    if arrangement.n != 3 or int(arrangement.mat.rank()) != 3:
        raise ValueError("normalize_to_projective_frame requires an essential arrangement in dimension 3")
    _require_exact_field(arrangement.K, "normalize_to_projective_frame")
    K = arrangement.K
    d = arrangement.num_planes
    if frame is None:
        flats3 = [f for f in rank2_invariants(arrangement)["flats2"] if len(f) >= 3]
        frames, _ = _find_projective_frames(flats3, d, max_frames=1)
        if not frames:
            raise ValueError("arrangement contains no 4-line projective frame")
        frame = frames[0]
    else:
        frame = tuple(index(i) for i in frame)
        if len(frame) != 4 or len(set(frame)) != 4:
            raise ValueError("frame must contain 4 distinct hyperplane indices")
        if any(i < 0 or i >= d for i in frame):
            raise IndexError(f"frame index out of range for {d} planes")
        for sub in combinations(frame, 3):
            if arrangement.mat.matrix_from_rows(sub).det() == 0:
                raise ValueError("frame lines are not in general projective position")

    i0, i1, i2, i3 = frame
    B = matrix(K, [arrangement.mat.row(i0), arrangement.mat.row(i1), arrangement.mat.row(i2)])
    l3 = vector(K, arrangement.mat.row(i3))
    c = B.transpose().solve_right(l3)
    BD = matrix(K, [c[0] * B.row(0), c[1] * B.row(1), c[2] * B.row(2)])
    normalized = HyperplaneArrangement(
        arrangement.mat * BD.inverse(),
        multiplicity=arrangement.multiplicity,
        coordinate_ring=arrangement.S,
    )
    return normalized, frame


def _non_flat_triples(d, flats3):
    flat_sets = [set(f) for f in flats3]
    return [
        (i, j, k)
        for i, j, k in combinations(range(d), 3)
        if not any(i in fs and j in fs and k in fs for fs in flat_sets)
    ]


def _open_conditions(kn, nf_triples, R):
    """Nonvanishing factors of the determinants of all labelled bases.

    Every pair of distinct lines in the input extends to a basis in rank
    three. Keeping those determinants nonzero thus also excludes coincident
    lines and zero normals. An identically zero determinant gives an empty
    open set, even if no equations were required in the chart.
    """
    factored = set()
    conditions = {}
    for i, j, k in nf_triples:
        det = matrix(R, [kn[i], kn[j], kn[k]]).det()
        if not det:
            return [R.zero()]
        if det.is_constant():
            continue
        det = det * (~det.lc())
        if det in factored:
            continue
        factored.add(det)
        for factor, _ in det.factor():
            conditions[factor * (~factor.lc())] = None
    return list(conditions)


def realization_space(arrangement, *, max_frames=80, max_params=4, max_deg=18, decompose=True) -> dict:
    r"""
    Construct a compact ``QQ`` realization-space chart for a rank-3 arrangement.

    Searches up to ``max_frames`` 4-line projective frames minimizing the number
    of free pencil/affine parameters under iterative rank-2 geometric closure.
    Runs without OS signals (Windows-safe), using exact univariate GCD
    factorization for ``n_params == 1`` and degree-bounded minimal associated
    primes for ``2 <= n_params <= max_params``.  Also returns
    ``open_conditions``, the nonvanishing polynomial factors excluding
    coincident lines and extra collinearities from the component closures.

    INPUT:

    - ``arrangement`` -- an essential arrangement of planes in dimension three
      over an exact field

    - ``max_frames`` -- number of frames to try (default: 80)

    - ``max_params`` -- parameter limit for decomposition (default: 4)

    - ``max_deg`` -- degree bound for decomposition (default: 18)

    - ``decompose`` -- attempt prime decomposition (default: ``True``)

    OUTPUT: A dictionary with status and chart data. For the marked quotient in
    any rank, use
    :class:`~hyperplane_arrangements.lattice_realization.RealizationSpace`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.four_generic_planes()
        sage: from hyperplane_arrangements import realization_space
        sage: realization_space(A)['n_params']
        0
    """
    if arrangement.n != 3 or int(arrangement.mat.rank()) != 3:
        raise ValueError("realization_space requires an essential arrangement in dimension 3")
    _require_exact_field(arrangement.K, "realization_space")
    d = arrangement.num_planes
    flats3 = [f for f in rank2_invariants(arrangement)["flats2"] if len(f) >= 3]
    plan = _find_min_param_chart(flats3, d, max_frames=max_frames)
    if plan is None:
        return {
            "status": "no_projective_frame",
            "n_params": 0,
            "frame": None,
            "ring": None,
            "normals": [],
            "equations": [],
            "open_conditions": [],
            "reference_point": None,
            "components": [],
            "num_components": None,
            "max_dim": None,
        }

    n_params, frame, extra_info = plan
    if n_params == 0:
        kn = {
            frame[0]: vector(QQ, [1, 0, 0]),
            frame[1]: vector(QQ, [0, 1, 0]),
            frame[2]: vector(QQ, [0, 0, 1]),
            frame[3]: vector(QQ, [1, 1, 1]),
        }
        _close_symbolic(kn, flats3, d, QQ, primitive=False)
        if len(kn) < d:
            return {
                "status": "incomplete_closure",
                "n_params": 0,
                "frame": frame,
                "ring": QQ,
                "normals": [kn.get(i) for i in range(d)],
                "equations": [],
                "open_conditions": [],
                "reference_point": {},
                "components": [],
                "num_components": None,
                "max_dim": None,
            }
        empty = False
        for i in range(d):
            for j in range(i + 1, d):
                if kn[i].cross_product(kn[j]).is_zero():
                    empty = True
                    break
            if empty:
                break
        if not empty:
            for fl in flats3:
                i0, i1 = fl[0], fl[1]
                for k in fl[2:]:
                    if matrix(QQ, [kn[i0], kn[i1], kn[k]]).det() != 0:
                        empty = True
                        break
                if empty:
                    break
        if not empty:
            for i, j, k in _non_flat_triples(d, flats3):
                if matrix(QQ, [kn[i], kn[j], kn[k]]).det() == 0:
                    empty = True
                    break
        if empty:
            return {
                "status": "empty_in_char0",
                "n_params": 0,
                "frame": frame,
                "ring": QQ,
                "normals": [kn[i] for i in range(d)],
                "equations": [],
                "open_conditions": [],
                "reference_point": None,
                "components": [],
                "num_components": 0,
                "max_dim": -1,
            }
        return {
            "status": "rigid_over_QQ",
            "n_params": 0,
            "frame": frame,
            "ring": QQ,
            "normals": [kn[i] for i in range(d)],
            "equations": [],
            "open_conditions": [],
            "reference_point": {},
            "components": [{"ideal_gens": (), "dimension": 0}],
            "num_components": 1,
            "max_dim": 0,
        }

    if n_params > max_params:
        return {
            "status": "too_many_params",
            "n_params": n_params,
            "frame": frame,
            "extra_steps": extra_info,
            "ring": None,
            "normals": [],
            "equations": [],
            "open_conditions": [],
            "reference_point": None,
            "components": [],
            "num_components": None,
            "max_dim": None,
        }

    mat_norm = None
    K_ref = arrangement.K
    if K_ref.characteristic() == 0:
        arr_norm, _ = normalize_to_projective_frame(arrangement, frame=frame)
        mat_norm = arr_norm.mat

    param_names = [f"u{i}" for i in range(n_params)]
    R = PolynomialRing(QQ, param_names)
    gens = R.gens()
    kn = {
        frame[0]: vector(R, [1, 0, 0]),
        frame[1]: vector(R, [0, 1, 0]),
        frame[2]: vector(R, [0, 0, 1]),
        frame[3]: vector(R, [1, 1, 1]),
    }
    subs_ref = {} if mat_norm is not None else None
    g_ptr = 0
    for idx, n_par, f_known in extra_info:
        _close_symbolic(kn, flats3, d, R, primitive=True)
        if n_par == 1:
            in_kn = [i for i in f_known if i in kn]
            ia, ib = in_kn[0], in_kn[1]
            u_sym = gens[g_ptr]
            g_ptr += 1
            if mat_norm is not None:
                va = vector(K_ref, [c.subs(subs_ref) for c in kn[ia]])
                vb = vector(K_ref, [c.subs(subs_ref) for c in kn[ib]])
                r_idx = vector(K_ref, mat_norm.row(idx))
                sol = matrix(K_ref, [va, vb]).transpose().solve_right(r_idx)
                if sol[1] != 0:
                    subs_ref[u_sym] = sol[0] / sol[1]
                    kn[idx] = u_sym * kn[ia] + kn[ib]
                else:
                    subs_ref[u_sym] = K_ref.zero()
                    kn[idx] = kn[ia] + u_sym * kn[ib]
            else:
                kn[idx] = u_sym * kn[ia] + kn[ib]
        else:
            u1, u2 = gens[g_ptr], gens[g_ptr + 1]
            g_ptr += 2
            coord0 = 0
            if mat_norm is not None:
                r_idx = vector(K_ref, mat_norm.row(idx))
                coord0 = next(t for t in range(3) if r_idx[t] != 0)
                rem = [t for t in range(3) if t != coord0]
                subs_ref[u1] = r_idx[rem[0]] / r_idx[coord0]
                subs_ref[u2] = r_idx[rem[1]] / r_idx[coord0]
            rem = [t for t in range(3) if t != coord0]
            entries = [R.zero(), R.zero(), R.zero()]
            entries[coord0] = R.one()
            entries[rem[0]] = u1
            entries[rem[1]] = u2
            kn[idx] = vector(R, entries)

    _close_symbolic(kn, flats3, d, R, primitive=True)
    if len(kn) < d:
        return {
            "status": "incomplete_closure",
            "n_params": n_params,
            "frame": frame,
            "ring": R,
            "normals": [kn.get(i) for i in range(d)],
            "equations": [],
            "open_conditions": [],
            "reference_point": subs_ref,
            "components": [],
            "num_components": None,
            "max_dim": None,
        }

    equations = []
    seen_eq = set()
    for fl in flats3:
        i0, i1 = fl[0], fl[1]
        for k in fl[2:]:
            det = matrix(R, [kn[i0], kn[i1], kn[k]]).det()
            if det != 0:
                g_eq = gcd(det.coefficients()) if hasattr(det, "coefficients") else R.one()
                det_norm = det / g_eq if g_eq != 0 else det
                if det_norm not in seen_eq:
                    seen_eq.add(det_norm)
                    equations.append(det_norm)

    nf_triples = _non_flat_triples(d, flats3)
    open_conditions = _open_conditions(kn, nf_triples, R)
    if not decompose:
        return {
            "status": "parameterized",
            "n_params": n_params,
            "frame": frame,
            "ring": R,
            "normals": [kn[i] for i in range(d)],
            "equations": equations,
            "open_conditions": open_conditions,
            "reference_point": subs_ref,
            "components": [],
            "num_components": None,
            "max_dim": None,
        }

    # A component of the closed equations contributes exactly when none
    # of the open conditions vanishes identically on it.
    components = []
    if not equations:
        if R.zero() not in open_conditions:
            components.append({"ideal_gens": (R.zero(),), "dimension": n_params})
    elif n_params == 1:
        for fac, _ in gcd(equations).factor():
            fm = fac.monic()
            if fm.degree() >= 1 and all(cond % fm != 0 for cond in open_conditions):
                components.append({"ideal_gens": (fm,), "dimension": 0})
    else:
        if max(e.total_degree() for e in equations) > max_deg or len(equations) > 120:
            return {
                "status": "skipped_high_degree",
                "n_params": n_params,
                "frame": frame,
                "ring": R,
                "normals": [kn[i] for i in range(d)],
                "equations": equations,
                "open_conditions": open_conditions,
                "reference_point": subs_ref,
                "components": [],
                "num_components": None,
                "max_dim": None,
            }
        for prime in R.ideal(equations).minimal_associated_primes():
            if all(cond not in prime for cond in open_conditions):
                components.append({"ideal_gens": tuple(prime.gens()), "dimension": int(prime.dimension())})

    return {
        "status": "ok",
        "n_params": n_params,
        "frame": frame,
        "ring": R,
        "normals": [kn[i] for i in range(d)],
        "equations": equations,
        "open_conditions": open_conditions,
        "reference_point": subs_ref,
        "components": components,
        "num_components": len(components),
        "max_dim": max((c["dimension"] for c in components), default=-1),
    }


def _parameter_ring(parent):
    """Identify the parameter of a polynomial or rational function over QQ."""
    if hasattr(parent, "ring") and parent.is_field():
        parent = parent.ring()
    if isinstance(parent, PolynomialRing_generic) and parent.base_ring() == QQ:
        return parent
    return None


def _parse_univariate_family(family):
    items = list(family)
    if not items:
        raise ValueError("family must contain at least one hyperplane")
    first = items[0]
    S = first.parent() if hasattr(first, "parent") else None
    if isinstance(S, MPolynomialRing_base) and S.ngens() == 3:
        Ru = _parameter_ring(S.base_ring())
        raw_rows = []
        for f in items:
            if not hasattr(f, "parent") or f.parent() != S:
                raise ValueError("all family forms must belong to the same polynomial ring")
            if not f.is_homogeneous() or f.total_degree() != 1:
                raise ValueError("each family form must be a homogeneous linear form")
            raw_rows.append([f.monomial_coefficient(v) for v in S.gens()])
    else:
        raw_rows = [list(r) for r in items]
        if any(len(r) != 3 for r in raw_rows):
            raise ValueError("each family element must be a linear form in 3 variables or a 3-vector")
        rings = (_parameter_ring(c.parent()) for row in raw_rows for c in row if hasattr(c, "parent"))
        Ru = next((ring for ring in rings if ring is not None), None)
    if Ru is None:
        raise ValueError("expected a 1-parameter family over QQ[u] or Frac(QQ[u])")

    Fu = Ru.fraction_field()
    rows_u = []
    input_bad_factors = set()
    for i, r in enumerate(raw_rows):
        # Explicit conversion Fu(c) can silently rename v to u, lift a
        # finite-field residue to QQ or round a float to a simple fraction.
        try:
            fu_row = [Fu.coerce(QQ(c) if isinstance(c, Fraction) else c) for c in r]
        except TypeError as exc:
            raise ValueError(
                f"row {i} must have exact coefficients in a single parameter over QQ"
            ) from exc
        lcm_den = Ru.one()
        for c in fu_row:
            c_den = Ru(c.denominator())
            lcm_den = (lcm_den * c_den) // gcd(lcm_den, c_den)
        if lcm_den.degree() > 0:
            for fac, _ in lcm_den.factor():
                input_bad_factors.add(fac.monic())
        poly_row = [Ru(c.numerator()) * (lcm_den // Ru(c.denominator())) for c in fu_row]
        g = gcd(poly_row)
        if g == 0:
            raise ValueError("family contains a zero hyperplane")
        if g.degree() > 0:
            for fac, _ in g.factor():
                input_bad_factors.add(fac.monic())
        poly_row = [p // g for p in poly_row]
        den = ZZ.one()
        for p in poly_row:
            for coef in p.coefficients():
                cd = ZZ(coef.denominator())
                den = (den * cd) // gcd(den, cd)
        rows_u.append([p * den for p in poly_row])
    return Ru, rows_u, input_bad_factors


def _det_proj_matrix(Fp, rho, nrows, seed_tag):
    rng = random.Random(int(seed_tag) * 1000003 + rho * 97 + nrows * 31)
    p = int(Fp.order())
    rows = [[Fp(rng.randrange(p)) for _ in range(nrows)] for _ in range(rho)]
    return matrix(Fp, rho, nrows, rows)


def _strip_bad_factors(g_p, bad_polys_p):
    cur = g_p.monic()
    for bp in bad_polys_p:
        if bp == 0 or bp.degree() == 0:
            continue
        while True:
            common = gcd(cur, bp)
            if common.degree() == 0:
                break
            cur = (cur // common).monic()
    return cur


def _crt_poly_qq(h1, p1, h2, p2, Ru):
    if h1.degree() != h2.degree():
        return None
    mod = ZZ(p1) * ZZ(p2)
    coeffs = []
    for d in range(h1.degree() + 1):
        c_crt = crt([ZZ(h1[d].lift()), ZZ(h2[d].lift())], [ZZ(p1), ZZ(p2)])
        try:
            coeffs.append(rational_reconstruction(c_crt, mod))
        except Exception:
            return None
    return Ru(coeffs)


def univariate_jump_locus(
    family,
    *,
    degree=None,
    d1=None,
    primes=(1000003, 1000033),
    max_smith_cols=12,
    max_exact_cols=42,
) -> dict:
    r"""
    Locate iso-lattice specializations where ``dim D_0(A_u)_degree`` jumps up.

    Accepts a rank-3 family of homogeneous linear forms or 3-component rows
    over ``QQ[u]`` or its fraction field. All rows must use the same parameter
    and exact coefficients. Establishes generic freeness, ``mdr``,
    nullity, and pivot columns directly over ``Frac(QQ[u])``, excludes original
    zero-row/pole loci and the lattice-degeneration locus ``Delta_lat``, and
    certifies every candidate algebraic root ``u_0`` without OS signals.

    Reports ``status='exact_smith'`` or ``'exact_minor'`` when completeness over
    ``QQ[u]`` is rigorously proved (``rho <= max_exact_cols``), and
    ``'candidates_only'`` when only CRT-reconstructed candidates were verified.

    If ``degree`` is omitted, defaults to ``d1 - 1`` (where ``d1`` is given or
    taken from the generic Chern roots when generically free, or ``mdr - 1``
    otherwise), covering both Terao non-free loci and Ziegler ``mdr``-jump loci.

    INPUT:

    - ``family`` -- rows or linear forms with one rational parameter

    - ``degree`` -- homogeneous degree to test (default: infer as above)

    - ``d1`` -- optional first exponent for the default degree

    - ``primes`` -- primes for modular reconstruction (default: ``(1000003,
      1000033)``)

    - ``max_smith_cols`` -- rank limit for Smith form (default: 12)

    - ``max_exact_cols`` -- rank limit for the exact minor calculation (default:
      42)

    OUTPUT: A dictionary with generic data, excluded factors, candidates,
    certified roots and a completeness status.

    EXAMPLES::

        sage: from hyperplane_arrangements import univariate_jump_locus
        sage: R.<t> = QQ[]
        sage: rows = [(1,0,0), (0,1,0), (0,0,1), (1,1,t)]
        sage: report = univariate_jump_locus(rows, degree=1)
        sage: report["bad_factors"], report["certified_roots"]
        ([t], [])
    """
    Ru, rows_u, input_bad_factors = _parse_univariate_family(family)
    d = len(rows_u)
    Fu = Ru.fraction_field()
    M_Fu = matrix(Fu, rows_u)
    if M_Fu.rank() != 3:
        raise ValueError("the family must have generic rank 3")

    bad_factors = set(input_bad_factors)
    for i in range(d):
        vi = vector(Ru, rows_u[i])
        for j in range(i + 1, d):
            cp = vi.cross_product(vector(Ru, rows_u[j]))
            if cp.is_zero():
                raise ValueError(f"identically proportional planes {i}, {j}")
            g = gcd(list(cp))
            if g != 0 and g.degree() > 0:
                for fac, _ in g.factor():
                    bad_factors.add(fac.monic())
    for i, j, k in combinations(range(d), 3):
        det_ijk = matrix(Ru, [rows_u[i], rows_u[j], rows_u[k]]).det()
        if det_ijk != 0 and det_ijk.degree() > 0:
            for fac, _ in det_ijk.factor():
                bad_factors.add(fac.monic())

    # Establish generic invariants strictly over Frac(QQ[u]).
    # A non-degenerate rational fiber supplies a sound semicontinuity lower bound
    # on mdr (and certifies freeness directly when free).
    A_Fu = HyperplaneArrangement(M_Fu)

    u_gen = QQ(29) / QQ(31)
    if any(fac(u_gen) == 0 for fac in bad_factors):
        u_gen = QQ(2)
        while any(fac(u_gen) == 0 for fac in bad_factors):
            u_gen += 1
    mat_ugen = matrix(QQ, [[c(u_gen) for c in row] for row in rows_u])
    A_ugen = HyperplaneArrangement(mat_ugen)
    ft_ugen = freeness_test(A_ugen)
    if ft_ugen["is_free"] and ft_ugen["chern_exponents"] is not None:
        ft_gen = ft_ugen
        mdr_gen = int(ft_ugen["chern_exponents"][0])
    else:
        ft_gen = freeness_test(A_Fu, use_mod_filter=False)
        if ft_gen["is_free"] and ft_gen["chern_exponents"] is not None:
            mdr_gen = int(ft_gen["chern_exponents"][0])
        elif degree is None and d1 is None:
            lb = mdr(A_ugen)
            start_deg = max(1, int(lb)) if lb is not None else 1
            mdr_gen = None
            for s in range(start_deg, d):
                M_s, _ = tangency_matrix(A_Fu, s)
                if M_s.rank() < M_s.ncols():
                    mdr_gen = s
                    break
        else:
            mdr_gen = None

    if degree is not None:
        r = index(degree)
    elif d1 is not None:
        r = index(d1) - 1
    elif ft_gen["is_free"] and ft_gen["chern_exponents"] is not None:
        r = ft_gen["chern_exponents"][0] - 1
    elif mdr_gen is not None:
        r = mdr_gen - 1
    else:
        r = 0

    T_Fu = None
    piv_cols = ()
    rho = 0
    if r >= 1:
        T_Fu, _ = tangency_matrix(A_Fu, r)
        piv_cols = tuple(int(c) for c in T_Fu.pivots())
        rho = len(piv_cols)
        null_gen = int(T_Fu.ncols() - rho)
    elif r == 0:
        null_gen = len(non_euler_basis(A_Fu, 0))
    else:
        null_gen = 0

    result = {
        "generic_u": u_gen,
        "generic_free": ft_gen["is_free"],
        "generic_exponents": ft_gen["exponents"],
        "generic_mdr": mdr_gen,
        "target_degree": r,
        "generic_nullity": int(null_gen),
        "bad_factors": sorted(bad_factors, key=lambda p: (p.degree(), str(p))),
        "candidate_factors": [],
        "certified_roots": [],
        "status": "exact_trivial",
    }
    if r <= 0 or rho == 0:
        return result

    cleared_rows = []
    for row in T_Fu.rows():
        lcm_den = Ru.one()
        for c in row:
            den = Ru(c.denominator())
            lcm_den = (lcm_den * den) // gcd(lcm_den, den)
        row_poly = [Ru(c.numerator()) * (lcm_den // Ru(c.denominator())) for c in row]
        g = gcd(row_poly)
        if g != 0:
            cleared_rows.append([c // g for c in row_poly])
    T_poly = matrix(Ru, len(cleared_rows), T_Fu.ncols(), cleared_rows)
    T_sub = T_poly.matrix_from_columns(piv_cols)

    cand_factors = set()
    if rho <= max_smith_cols:
        D_qq = T_sub.smith_form(transformation=False)
        top_qq = D_qq[rho - 1, rho - 1]
        if top_qq != 0 and top_qq.degree() > 0:
            for fac, _ in top_qq.factor():
                fm = fac.monic()
                if fm.degree() >= 1 and fm not in bad_factors:
                    cand_factors.add(fm)
        result["status"] = "exact_smith"
    elif rho <= max_exact_cols:
        # Compute one (or the gcd of two) provably nonzero rho x rho minors over QQ[u].
        # Every rank-drop specialization u_0 MUST annihilate this polynomial.
        T_sub_Fu = T_sub.change_ring(Fu)
        row_pivs = list(int(ri) for ri in T_sub_Fu.transpose().pivots())
        elim_poly = T_sub.matrix_from_rows(row_pivs).det()
        extra_rows = [ri for ri in range(T_sub.nrows()) if ri not in row_pivs]
        if extra_rows and elim_poly.degree() > 0:
            for rep_pos in range(len(row_pivs)):
                found_second = False
                for er in extra_rows:
                    alt_rows = row_pivs[:rep_pos] + [er] + row_pivs[rep_pos + 1:]
                    det2 = T_sub.matrix_from_rows(alt_rows).det()
                    if det2 != 0:
                        elim_poly = gcd(elim_poly, det2)
                        found_second = True
                        break
                if found_second:
                    break
        if elim_poly != 0 and elim_poly.degree() > 0:
            for fac, _ in elim_poly.factor():
                fm = fac.monic()
                if fm.degree() >= 1 and fm not in bad_factors:
                    cand_factors.add(fm)
        result["status"] = "exact_minor"
    else:
        # Large-matrix fallback: multi-prime CRT candidate generation (NOT claimed complete).
        row_degs = sorted(
            (max((c.degree() for c in row if c != 0), default=0) for row in T_sub.rows()),
            reverse=True,
        )
        deg_bound = sum(row_degs[:rho])
        mod_survivors = []
        seen_primes = set()
        for p_raw in primes:
            p_int = int(p_raw)
            if p_int in seen_primes or not is_prime(p_int) or p_int <= deg_bound:
                continue
            seen_primes.add(p_int)
            Fp = GF(p_int)
            Rp = PolynomialRing(Fp, str(Ru.gen()))
            try:
                Tp = T_sub.change_ring(Rp)
                bad_p = [Rp(bf) for bf in bad_factors]
                u_gen_p = Fp(u_gen)
                Tev_gen = Tp.apply_map(lambda poly: poly(u_gen_p))
            except Exception:
                continue
            if Tev_gen.rank() < rho:
                continue
            nrows_p = Tp.nrows()
            R1 = R2 = None
            for tag in range(1, 20):
                cand = _det_proj_matrix(Fp, rho, nrows_p, tag)
                if (cand * Tev_gen).det() != 0:
                    if R1 is None:
                        R1 = cand
                    else:
                        R2 = cand
                        break
            if R1 is None or R2 is None:
                continue
            pts_u, vals1, vals2 = [], [], []
            u_eval = Fp(1)
            while len(pts_u) <= deg_bound:
                Tev = Tp.apply_map(lambda poly: poly(u_eval))
                pts_u.append(u_eval)
                vals1.append((R1 * Tev).det())
                vals2.append((R2 * Tev).det())
                u_eval += 1
            P1 = Rp.lagrange_polynomial(list(zip(pts_u, vals1)))
            P2 = Rp.lagrange_polynomial(list(zip(pts_u, vals2)))
            g_p = gcd(P1, P2)
            if g_p == 0:
                continue
            h_p = _strip_bad_factors(g_p, bad_p)
            if h_p.degree() >= 1:
                mod_survivors.append((p_int, h_p))
        if len(mod_survivors) >= 2:
            (p1, h1), (p2, h2) = mod_survivors[0], mod_survivors[1]
            h_qq = _crt_poly_qq(h1, p1, h2, p2, Ru)
            if h_qq is not None and h_qq.degree() > 0:
                for fac, _ in h_qq.factor():
                    fm = fac.monic()
                    if fm.degree() >= 1 and fm not in bad_factors:
                        cand_factors.add(fm)
        result["status"] = "candidates_only"

    sorted_cands = sorted(cand_factors, key=lambda p: (p.degree(), str(p)))
    result["candidate_factors"] = sorted_cands

    M_gen_mat = A_Fu._row_matroid()
    for fac in sorted_cands:
        if fac.degree() == 1:
            u0 = -fac[0]
            K_eval = QQ
        else:
            K_eval = NumberField(fac, "u0")
            u0 = K_eval.gen()
        mat_u0 = matrix(K_eval, [[c(u0) for c in row] for row in rows_u])
        if not is_distinct_planes(mat_u0):
            continue
        A_u0 = HyperplaneArrangement(mat_u0)
        if not M_gen_mat.is_isomorphic(A_u0._row_matroid()):
            continue
        null_u0 = len(non_euler_basis(A_u0, r))
        if null_u0 > null_gen:
            ft_u0 = freeness_test(A_u0, use_mod_filter=False)
            result["certified_roots"].append({
                "factor": fac,
                "root": u0,
                "field": K_eval,
                "nullity": int(null_u0),
                "is_free": ft_u0["is_free"],
                "mdr": mdr(A_u0, max_degree=r),
            })

    return result


univariate_nonfree_locus = univariate_jump_locus
