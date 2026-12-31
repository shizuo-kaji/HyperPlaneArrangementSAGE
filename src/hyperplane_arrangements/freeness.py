"""Fast non-Euler derivation bases, rank-3 freeness tests, and Terao comparators."""

from collections import Counter, defaultdict
from operator import index

from sage.arith.misc import next_prime
from sage.matrix.constructor import matrix
from sage.matrix.special import zero_matrix
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from .arrangement import HyperplaneArrangement
from .utils import homogeneous_exponents, is_distinct_planes
from .vector_field import VectorField, VectorFieldModule


_MOD_START_PRIME = 10000019
_MOD_MAX_TRIES = 40


def _require_exact_field(K, func_name):
    """Reject inexact fields whose rounding can corrupt projective incidence."""
    if hasattr(K, "is_exact") and not K.is_exact():
        raise ValueError(f"{func_name} requires an exact base field, got {K!r}")


def _normalize_proj(vec, K):
    """Scale a nonzero vector over ``K`` so its first nonzero entry is ``1``."""
    for c in vec:
        if c != 0:
            inv = ~c
            return tuple(x * inv for x in vec)
    raise ValueError("zero normal vector")


def _normalize_join(vec, K):
    """Canonical projective representative for a candidate hyperplane normal."""
    if K is QQ:
        from .chambers import normalize_normal
        return vector(K, normalize_normal(vec))
    return vector(K, _normalize_proj(vec, K))


def _essential_decomposition(arrangement):
    """Factor a rank-``r`` arrangement in ``K^n`` into ``A_ess`` in ``K^r`` plus lineality.

    Returns ``(r_mat, piv_rows, B_full, Binv, A_ess)`` where ``y = B_full * x``
    places the ``r_mat`` pivot hyperplanes at ``y_0 = 0, ..., y_{r_mat-1} = 0``
    and leaves ``y_{r_mat}, ..., y_{n-1}`` unconstrained.
    """
    K = arrangement.K
    n = arrangement.n
    piv_rows = tuple(int(i) for i in arrangement.mat.pivot_rows())
    r_mat = len(piv_rows)
    if r_mat == 0:
        return 0, (), matrix.identity(K, n), matrix.identity(K, n), None
    B_top = arrangement.mat.matrix_from_rows(piv_rows)
    piv_cols = set(int(c) for c in B_top.pivots())
    extra_rows = [
        [K.one() if j == c else K.zero() for j in range(n)]
        for c in range(n) if c not in piv_cols
    ]
    B_full = B_top.stack(matrix(K, len(extra_rows), n, extra_rows)) if extra_rows else B_top
    Binv = B_full.inverse()
    T_full = arrangement.mat * Binv
    A_ess = HyperplaneArrangement(T_full[:, :r_mat])
    return r_mat, piv_rows, B_full, Binv, A_ess


def _validate_basis_indices(arrangement, basis_indices):
    m = arrangement.n
    if basis_indices is None:
        idx = tuple(int(i) for i in arrangement.mat.pivot_rows())
        if len(idx) != m:
            raise ValueError("arrangement must be essential (rank == ambient dimension)")
        return idx
    idx = tuple(index(i) for i in basis_indices)
    if len(idx) != m or len(set(idx)) != m:
        raise ValueError(f"basis_indices must contain {m} distinct row indices")
    if any(i < 0 or i >= arrangement.num_planes for i in idx):
        raise IndexError(f"basis index out of range for {arrangement.num_planes} planes")
    B = arrangement.mat.matrix_from_rows(idx)
    if B.rank() != m:
        raise ValueError("basis_indices do not span the ambient space")
    return idx


def tangency_matrix(arrangement, degree, *, basis_indices=None):
    r"""
    Build the variable-elimination linear system for ``D_0(A)_degree``.

    Requires an essential central arrangement (``rank == n >= 1``) and
    ``degree >= 1``.  In coordinates ``y = B * x`` sending ``basis_indices``
    to ``y_0 = 0, ..., y_{n-1} = 0``, the Euler quotient representative has
    ``w_0 = 0`` and ``w_j = y_j * f_j(y)`` for ``1 <= j < n`` with ``f_j``
    homogeneous of degree ``degree - 1``.  Each remaining hyperplane eliminates
    one variable directly, introducing zero multiplier columns.

    Valid over every base field ``K``, including finite characteristic dividing
    the number of hyperplanes.

    Returns ``(M, (Binv, exps_dm1))``.

    INPUT:

    - ``arrangement`` -- an essential central arrangement over an exact field

    - ``degree`` -- positive integer

    - ``basis_indices`` -- indices of independent normal rows (default: pivot
      rows)

    OUTPUT: The constraint matrix and the data needed to lift its kernel to vector
    fields.

    EXAMPLES::

        sage: from hyperplane_arrangements.freeness import tangency_matrix
        sage: from hyperplane_arrangements import library
        sage: M, data = tangency_matrix(library.boolean(3), 1)
        sage: M.dimensions()
        (0, 2)
    """
    degree = index(degree)
    if degree < 1:
        raise ValueError("degree must be >= 1")
    m = arrangement.n
    if m < 1:
        raise ValueError("ambient dimension must be >= 1")
    K = arrangement.K
    _require_exact_field(K, "tangency_matrix")
    if arrangement.mat.rank() != m:
        raise ValueError("tangency_matrix requires an essential arrangement (rank == n)")

    idx = _validate_basis_indices(arrangement, basis_indices)
    idx_set = set(idx)
    B = arrangement.mat.matrix_from_rows(idx)
    Binv = B.inverse()
    if m == 1:
        return zero_matrix(K, 0, 0), (Binv, ())
    T = arrangement.mat * Binv

    exps_dm1 = tuple(homogeneous_exponents(degree - 1, m))
    ncols_block = len(exps_dm1)
    ncols = (m - 1) * ncols_block

    exps_rem = homogeneous_exponents(degree, m - 1)
    row_map = {e: r_idx for r_idx, e in enumerate(exps_rem)}
    nrows_per_plane = len(exps_rem)

    zero_exp = (0,) * (m - 1)
    rows_out = []
    for row_i in range(arrangement.num_planes):
        if row_i in idx_set:
            continue
        a = tuple(T.row(row_i))
        piv = next(t for t in range(m) if a[t] != 0)
        keep = [t for t in range(m) if t != piv]
        inv_piv = ~a[piv]
        c_terms = [(r, -a[keep[r]] * inv_piv) for r in range(m - 1) if a[keep[r]] != 0]

        # Build powers of (sum c_r z_r)^d only as needed for this plane.
        pow_cache = {0: {zero_exp: K.one()}}
        if m == 3:
            # Fast specialization for 2 remaining variables (common rank-3 case).
            p_coeff = -a[keep[0]] * inv_piv
            q_coeff = -a[keep[1]] * inv_piv
            for d_i in range(1, degree + 1):
                prev = pow_cache[d_i - 1]
                cur = {}
                for (e0, e1), val in prev.items():
                    if p_coeff != 0:
                        k0 = (e0 + 1, e1)
                        cur[k0] = cur.get(k0, K.zero()) + val * p_coeff
                    if q_coeff != 0:
                        k1 = (e0, e1 + 1)
                        cur[k1] = cur.get(k1, K.zero()) + val * q_coeff
                pow_cache[d_i] = {k: v for k, v in cur.items() if v != 0}
        else:
            for d_i in range(1, degree + 1):
                prev = pow_cache[d_i - 1]
                cur = {}
                for exp_prev, val in prev.items():
                    for r, coeff in c_terms:
                        nxt = list(exp_prev)
                        nxt[r] += 1
                        nxt_t = tuple(nxt)
                        cur[nxt_t] = cur.get(nxt_t, K.zero()) + val * coeff
                pow_cache[d_i] = {k: v for k, v in cur.items() if v != 0}

        plane_rows = [[K.zero()] * ncols for _ in range(nrows_per_plane)]
        active_js = [(j, a[j], (j - 1) * ncols_block) for j in range(1, m) if a[j] != 0]
        for col_idx, e in enumerate(exps_dm1):
            for j, aj, col_offset in active_js:
                if j == piv:
                    d_piv = e[piv] + 1
                    base_exp = [e[t] for t in keep]
                else:
                    d_piv = e[piv]
                    base_exp = [e[t] + (1 if t == j else 0) for t in keep]
                col = col_offset + col_idx
                for sub_exp, val in pow_cache[d_piv].items():
                    target_exp = tuple(base_exp[r] + sub_exp[r] for r in range(m - 1))
                    plane_rows[row_map[target_exp]][col] += aj * val
        rows_out.extend(plane_rows)

    M = matrix(K, len(rows_out), ncols, rows_out)
    return M, (Binv, exps_dm1)


def _lift_kernel_vec(vec, S, transform_data, y_vars=None):
    """Lift one kernel vector of :func:`tangency_matrix` to a Sage vector in ``S``."""
    Binv, exps_dm1 = transform_data
    K = S.base_ring()
    m = Binv.nrows()
    if y_vars is None:
        B = Binv.inverse()
        y_vars = list(B * vector(S, S.gens()))
    ncols_block = len(exps_dm1)
    w = [S.zero()]
    for j in range(1, m):
        offset = (j - 1) * ncols_block
        fj = S.zero()
        for col_idx, exp in enumerate(exps_dm1):
            coeff = vec[offset + col_idx]
            if coeff != 0:
                mon = S.one()
                for var, power in zip(y_vars, exp):
                    if power:
                        mon *= var ** power
                fj += K(coeff) * mon
        w.append(y_vars[j] * fj)
    return Binv * vector(S, w)


def non_euler_basis(arrangement, degree) -> VectorFieldModule:
    r"""
    Return a basis of a direct-sum complement to ``S_{degree-1} * theta_E`` in ``D(A)_degree``.

    Works for arbitrary ambient dimension ``n >= 0``, empty or non-essential
    arrangements, and any base field ``K`` (including positive characteristic
    dividing ``num_planes``).

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    - ``degree`` -- integer, the homogeneous degree

    OUTPUT: A vector field module whose generators form the requested vector space
    basis.

    EXAMPLES::

        sage: from hyperplane_arrangements import library, non_euler_basis
        sage: len(non_euler_basis(library.type_B(3), 3))
        1
    """
    degree = index(degree)
    S = arrangement.S
    n = arrangement.n
    _require_exact_field(arrangement.K, "non_euler_basis")
    if degree < 0 or n == 0:
        return VectorFieldModule([])
    if degree == 0:
        return VectorFieldModule([vector(S, list(v)) for v in arrangement.mat.right_kernel().basis()])
    if arrangement.num_planes == 0:
        gens = S.gens()
        basis = []
        exps = homogeneous_exponents(degree, n)
        for j in range(n):
            for exp in exps:
                if j == 0 and exp[0] > 0:
                    continue
                mon = S.one()
                for var, power in zip(gens, exp):
                    if power:
                        mon *= var ** power
                vec = [S.zero()] * n
                vec[j] = mon
                basis.append(vector(S, vec))
        return VectorFieldModule(basis)

    if arrangement.mat.rank() == n:
        piv_rows = arrangement.mat.pivot_rows()
        M, td = tangency_matrix(arrangement, degree, basis_indices=piv_rows)
        if M.ncols() == 0:
            return VectorFieldModule([])
        B = arrangement.mat.matrix_from_rows(piv_rows)
        y_vars = list(B * vector(S, S.gens()))
        basis = [_lift_kernel_vec(v, S, td, y_vars=y_vars) for v in M.right_kernel().basis()]
        return VectorFieldModule(basis)

    # Non-essential case: D(A) splits in y = (y_ess, y_lin) coordinates.
    r_mat, piv_rows, B_full, Binv, A_ess = _essential_decomposition(arrangement)
    y_vars = list(B_full * vector(S, S.gens()))
    y_ess = y_vars[:r_mat]
    y_lin = y_vars[r_mat:]
    n_lin = n - r_mat
    basis = []

    for s in range(1, degree + 1):
        M_s, (Binv_s, exps_sm1) = tangency_matrix(A_ess, s, basis_indices=piv_rows)
        if M_s.ncols() == 0:
            continue
        ker_s = M_s.right_kernel().basis()
        if not ker_s:
            continue
        lin_exps = homogeneous_exponents(degree - s, n_lin)
        lin_mons = []
        for le in lin_exps:
            mon = S.one()
            for var, power in zip(y_lin, le):
                if power:
                    mon *= var ** power
            lin_mons.append(mon)
        B_s = Binv_s.inverse()
        y_local = list(B_s * vector(S, y_ess))
        for kv in ker_s:
            w_ess = _lift_kernel_vec(kv, S, (Binv_s, exps_sm1), y_vars=y_local)
            base_w = list(w_ess) + [S.zero()] * n_lin
            for lmon in lin_mons:
                basis.append(Binv * vector(S, [lmon * c for c in base_w]))

    all_exps = homogeneous_exponents(degree, n)
    for exp in all_exps:
        mon = S.one()
        for var, power in zip(y_vars, exp):
            if power:
                mon *= var ** power
        for j in range(r_mat, n):
            w = [S.zero()] * n
            w[j] = mon
            basis.append(Binv * vector(S, w))

    return VectorFieldModule(basis)


def mdr(arrangement, max_degree=None, *, return_witness=False, essentialize=False):
    r"""
    Return the minimal degree of a non-Euler logarithmic derivation.

    Finds ``min {r >= 0 : D(A)_r != S_{r-1} * theta_E}`` (or ``None`` if no
    such derivation exists up to ``max_degree``, e.g. for a single hyperplane
    in dimension 1).  When ``essentialize=True``, degree-0 lineality fields
    are factored out before searching.  When ``return_witness=True``, returns
    ``(r, witness_field)`` (or ``(None, None)``).

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    - ``max_degree`` -- optional upper degree, inclusive (default: one less than
      the number of hyperplanes, bounded below by zero)

    - ``return_witness`` -- boolean (default: ``False``), include a derivation

    - ``essentialize`` -- boolean (default: ``False``), remove lineality

    EXAMPLES::

        sage: from hyperplane_arrangements import library, mdr
        sage: A, G = library.four_generic_planes()
        sage: mdr(A), mdr(A, max_degree=1)
        (2, None)
    """
    n = arrangement.n
    p = arrangement.num_planes
    _require_exact_field(arrangement.K, "mdr")
    if n == 0:
        return (None, None) if return_witness else None

    if max_degree is None:
        max_degree = max(0, p - 1)
    else:
        max_degree = index(max_degree)
        if max_degree < 0:
            return (None, None) if return_witness else None

    if p == 0:
        if essentialize:
            return (None, None) if return_witness else None
        if return_witness:
            vec = vector(arrangement.S, [arrangement.S.one() if j == 0 else arrangement.S.zero() for j in range(n)])
            return 0, VectorField(vec, arrangement.S)
        return 0

    r_mat = int(arrangement.mat.rank())
    if r_mat < n:
        if not essentialize:
            ker0 = arrangement.mat.right_kernel()
            if ker0.dimension() > 0:
                if return_witness:
                    return 0, VectorField(vector(arrangement.S, list(ker0.basis()[0])), arrangement.S)
                return 0
            return (None, None) if return_witness else None
        _, piv_rows, B_full, Binv, A_ess = _essential_decomposition(arrangement)
        res = mdr(A_ess, max_degree=max_degree, return_witness=return_witness, essentialize=False)
        if not return_witness:
            return res
        deg_w, w_ess = res
        if deg_w is None:
            return None, None
        y_ess = list(B_full * vector(arrangement.S, arrangement.S.gens()))[:r_mat]
        subst = dict(zip(A_ess.S.gens(), y_ess))
        lifted_ess = [arrangement.S(c.subs(subst)) for c in w_ess.v]
        lifted_all = lifted_ess + [arrangement.S.zero()] * (n - r_mat)
        return deg_w, VectorField(Binv * vector(arrangement.S, lifted_all), arrangement.S)

    piv_rows = tuple(int(i) for i in arrangement.mat.pivot_rows())
    for r in range(1, max_degree + 1):
        M, td = tangency_matrix(arrangement, r, basis_indices=piv_rows)
        if M.ncols() == 0:
            continue
        if not return_witness:
            if M.rank() < M.ncols():
                return r
        else:
            ker = M.right_kernel()
            if ker.dimension() > 0:
                v_old = _lift_kernel_vec(ker.basis()[0], arrangement.S, td)
                return r, VectorField(v_old, arrangement.S)
    return (None, None) if return_witness else None


def _wl2_signature(num_planes, flats2):
    """Permutation-invariant 2-round Weisfeiler-Leman signature of the line-flat graph."""
    if num_planes == 0:
        return ()
    if not flats2:
        return ((num_planes, (0,)),)
    inc = [[] for _ in range(num_planes)]
    for f_idx, fl in enumerate(flats2):
        for i in fl:
            inc[i].append(f_idx)
    line_colors = [len(inc[i]) for i in range(num_planes)]
    flat_colors = [len(fl) for fl in flats2]
    for _ in range(2):
        new_flat = [
            (flat_colors[f_idx], tuple(sorted(line_colors[i] for i in fl)))
            for f_idx, fl in enumerate(flats2)
        ]
        f_palette = {c: idx for idx, c in enumerate(sorted(set(new_flat)))}
        flat_colors = [f_palette[c] for c in new_flat]
        new_line = [
            (line_colors[i], tuple(sorted(flat_colors[f_idx] for f_idx in inc[i])))
            for i in range(num_planes)
        ]
        l_palette = {c: idx for idx, c in enumerate(sorted(set(new_line)))}
        line_colors = [l_palette[c] for c in new_line]
    line_summary = tuple(sorted(Counter(
        (len(inc[i]), tuple(sorted(len(flats2[f_idx]) for f_idx in inc[i])), line_colors[i])
        for i in range(num_planes)
    ).items()))
    flat_summary = tuple(sorted(Counter(
        (len(flats2[f_idx]), flat_colors[f_idx])
        for f_idx in range(len(flats2))
    ).items()))
    return (num_planes, line_summary, flat_summary)


def rank2_invariants(arrangement) -> dict:
    r"""
    Compute rank-2 flat combinatorics, Chern roots, and a two-round incidence signature.

    Uses ``O(p^2)`` cross products for ambient dimension 3 and falls back to
    the row matroid's ``flats(2)`` in other dimensions.

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    OUTPUT: A dictionary with rank-two flats, multiplicity counts, incidence
    signatures and characteristic data.

    EXAMPLES::

        sage: from hyperplane_arrangements import library, rank2_invariants
        sage: A, G = library.four_generic_planes()
        sage: rank2_invariants(A)['mult_counts']
        {2: 6}
    """
    p = arrangement.num_planes
    r_mat = int(arrangement.mat.rank())
    K = arrangement.K
    _require_exact_field(K, "rank2_invariants")
    if arrangement.n == 3 and p >= 2:
        rows = [vector(K, r) for r in arrangement.mat.rows()]
        pts = defaultdict(set)
        for i in range(p):
            ri = rows[i]
            for j in range(i + 1, p):
                cp = ri.cross_product(rows[j])
                if cp.is_zero():
                    raise ValueError(f"duplicate or dependent planes {i}, {j}")
                key = _normalize_proj(cp, K)
                pts[key].add(i)
                pts[key].add(j)
        flats2 = sorted(tuple(sorted(s)) for s in pts.values())
    elif r_mat >= 2:
        flats2 = sorted(tuple(sorted(int(i) for i in f)) for f in arrangement._row_matroid().flats(2))
    else:
        flats2 = []

    mult_counts = dict(sorted(Counter(len(f) for f in flats2).items()))
    b = int(sum(len(f) - 1 for f in flats2))
    c2 = int(b - (p - 1)) if p >= 1 else 0
    m_max = max(mult_counts, default=0)
    r_H = [0] * p
    for fl in flats2:
        for i in fl:
            r_H[i] += 1

    chern_exponents = None
    if r_mat == 3 and p >= 3:
        disc = (p - 1) ** 2 - 4 * c2
        if disc >= 0:
            sd = ZZ(disc).isqrt()
            if sd * sd == disc and (p - 1 - sd) % 2 == 0:
                d1 = int((p - 1 - sd) // 2)
                d2 = int((p - 1 + sd) // 2)
                if d1 >= 0:
                    chern_exponents = (d1, d2)

    return {
        "num_planes": p,
        "rank": r_mat,
        "flats2": flats2,
        "mult_counts": mult_counts,
        "b": b,
        "c2": c2,
        "m_max": int(m_max),
        "r_H": r_H,
        "max_r_H": max(r_H, default=0),
        "chern_exponents": chern_exponents,
        "wl2_signature": _wl2_signature(p, flats2),
    }


def _reduce_elem_mod_q(val, Fq, root_q, is_qq):
    if is_qq:
        return Fq(val)
    res = Fq.zero()
    pow_r = Fq.one()
    for c in val.list():
        if c:
            res += Fq(c) * pow_r
        pow_r *= root_q
    return res


def _modular_full_rank_check(arrangement, degree):
    """Try split primes ``q >= 10^7 + 19`` to certify ``dim D_0(A)_degree == 0``."""
    K = arrangement.K
    if K.characteristic() != 0:
        return False
    is_qq = (K == QQ)
    if not is_qq:
        # Restrict to absolute number fields over QQ.
        if not (hasattr(K, "defining_polynomial") and getattr(K, "base_field", lambda: None)() == QQ):
            return False
        def_poly = K.defining_polynomial()
    else:
        def_poly = None

    mat = arrangement.mat
    rows = [tuple(r) for r in mat.rows()]
    p, n = mat.dimensions()
    q = _MOD_START_PRIME
    for _ in range(_MOD_MAX_TRIES):
        q = int(next_prime(q))
        Fq = GF(q)
        root_q = Fq.zero()
        if not is_qq:
            Rp = Fq["t"]
            try:
                coeffs = [Fq(c) for c in def_poly.list()]
            except Exception:
                continue
            if coeffs[-1] == 0:
                continue
            roots = Rp(coeffs).roots(multiplicities=False)
            if not roots:
                continue
            root_q = roots[0]
        try:
            q_rows = [[_reduce_elem_mod_q(c, Fq, root_q, is_qq) for c in r] for r in rows]
        except Exception:
            continue
        mat_q = matrix(Fq, p, n, q_rows)
        if not is_distinct_planes(mat_q) or mat_q.rank() != n:
            continue
        A_q = HyperplaneArrangement(mat_q)
        M_q, _ = tangency_matrix(A_q, degree)
        if M_q.rank() == M_q.ncols():
            return True
    return False


def freeness_test(arrangement, *, weighted=False, use_mod_filter=True) -> dict:
    r"""
    Fast exact freeness and exponent certification.

    For rank 3, uses the Chern roots ``d1 + d2 = p - 1, d1 * d2 = c2`` and the
    Horrocks/Bogomolov criterion ``dim D_0(A)_{d1-1} == 0`` (checking
    ``dim D_0(A)_{d1} == 1`` as well in positive characteristic when
    ``d2 - d1 >= 3``).  In characteristic 0, ``use_mod_filter=True`` first
    tests full column rank modulo a split prime ``q >= 10^7 + 19`` to certify
    nullity 0 by semicontinuity.

    For rank >= 4, checks Terao's Factorization Theorem on the characteristic
    polynomial before falling back to ``arrangement.degrees()``.

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    - ``weighted`` -- boolean (default: ``False``), use the prescribed orders

    - ``use_mod_filter`` -- boolean (default: ``True``), allow a modular rank
      certificate

    OUTPUT: A dictionary recording freeness, exponents when free, and the method
    of proof.

    EXAMPLES::

        sage: from hyperplane_arrangements import library, freeness_test
        sage: freeness_test(library.type_B(3))['exponents']
        [1, 3, 5]
    """
    _require_exact_field(arrangement.K, "freeness_test")
    if weighted and arrangement.multiplicity is not None:
        degs = arrangement.degrees(weighted=True)
        is_fr = len(degs) == arrangement.n
        return {
            "is_free": is_fr,
            "exponents": degs if is_fr else None,
            "method": "weighted_syzygy",
            "chern_exponents": None,
            "nullity": None,
        }

    n = arrangement.n
    p = arrangement.num_planes
    r_mat = int(arrangement.mat.rank())
    zeros = [0] * (n - r_mat)

    if p == 0:
        return {
            "is_free": True,
            "exponents": [0] * n,
            "method": "rank_le_2",
            "chern_exponents": None,
            "nullity": None,
        }
    if r_mat == 1:
        return {
            "is_free": True,
            "exponents": zeros + [1],
            "method": "rank_le_2",
            "chern_exponents": None,
            "nullity": None,
        }
    if r_mat == 2:
        return {
            "is_free": True,
            "exponents": zeros + [1, p - 1],
            "method": "rank_le_2",
            "chern_exponents": None,
            "nullity": None,
        }
    if r_mat == 3:
        A_ess = arrangement if n == 3 else _essential_decomposition(arrangement)[4]
        inv = rank2_invariants(A_ess)
        ce = inv["chern_exponents"]
        if ce is None:
            return {
                "is_free": False,
                "exponents": None,
                "method": "chern_obstruction",
                "chern_exponents": None,
                "nullity": None,
            }
        d1, d2 = ce
        if d1 <= 1:
            return {
                "is_free": True,
                "exponents": zeros + [1, d1, d2],
                "method": "horrocks_chern",
                "chern_exponents": ce,
                "nullity": 0,
            }
        if use_mod_filter and _modular_full_rank_check(A_ess, d1 - 1):
            return {
                "is_free": True,
                "exponents": zeros + [1, d1, d2],
                "method": "modular_horrocks_chern",
                "chern_exponents": ce,
                "nullity": 0,
            }
        M, _ = tangency_matrix(A_ess, d1 - 1)
        nullity = int(M.ncols() - M.rank())
        if nullity > 0:
            return {
                "is_free": False,
                "exponents": None,
                "method": "horrocks_chern",
                "chern_exponents": ce,
                "nullity": nullity,
            }
        if A_ess.K.characteristic() != 0 and d2 - d1 >= 3:
            M1, _ = tangency_matrix(A_ess, d1)
            null1 = int(M1.ncols() - M1.rank())
            if null1 != 1:
                return {
                    "is_free": False,
                    "exponents": None,
                    "method": "horrocks_chern",
                    "chern_exponents": ce,
                    "nullity": 0,
                }
        return {
            "is_free": True,
            "exponents": zeros + [1, d1, d2],
            "method": "horrocks_chern",
            "chern_exponents": ce,
            "nullity": 0,
        }

    # Rank >= 4: Terao Factorization Theorem pre-filter.
    chi = arrangement.characteristic_polynomial()
    roots_zz = [(int(rt), int(mult)) for rt, mult in chi.roots(ring=ZZ) if rt >= 0]
    if sum(mult for _, mult in roots_zz) < n:
        return {
            "is_free": False,
            "exponents": None,
            "method": "terao_factorization",
            "chern_exponents": None,
            "nullity": None,
        }
    degs = arrangement.degrees()
    is_fr = len(degs) == n
    return {
        "is_free": is_fr,
        "exponents": degs if is_fr else None,
        "method": "syzygy",
        "chern_exponents": None,
        "nullity": None,
    }


def join_candidates(arrangement, *, min_multiplicity=3):
    r"""
    Return distinct new hyperplane normals joining pairs of rich points in rank 3.

    Requires an essential arrangement in ambient dimension 3.

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    - ``min_multiplicity`` -- minimum number of incident lines at each point
      (default: 3)

    EXAMPLES::

        sage: from hyperplane_arrangements import library, join_candidates
        sage: list(join_candidates(library.boolean(3)))
        []
    """
    if arrangement.n != 3 or int(arrangement.mat.rank()) != 3:
        raise ValueError("join_candidates requires an essential arrangement in dimension 3")
    K = arrangement.K
    _require_exact_field(K, "join_candidates")
    inv = rank2_invariants(arrangement)
    existing = {_normalize_proj(r, K) for r in arrangement.mat.rows()}
    pts = []
    for fl in inv["flats2"]:
        if len(fl) >= min_multiplicity:
            p = vector(K, arrangement.mat.row(fl[0])).cross_product(vector(K, arrangement.mat.row(fl[1])))
            if not p.is_zero():
                pts.append(p)
    seen = set()
    candidates = []
    for i in range(len(pts)):
        pi = pts[i]
        for j in range(i + 1, len(pts)):
            nrm = pi.cross_product(pts[j])
            if nrm.is_zero():
                continue
            key = _normalize_proj(nrm, K)
            if key in existing or key in seen:
                continue
            seen.add(key)
            candidates.append(_normalize_join(nrm, K))
    return candidates


def free_extensions(arrangement, candidates=None, *, min_multiplicity=3, use_mod_filter=True):
    r"""
    Test candidate hyperplane additions and return those yielding a free arrangement.

    Returns a list of ``(normal_vector, exponents)`` pairs.  When ``candidates``
    is omitted, uses :func:`join_candidates`.

    INPUT:

    - ``arrangement`` -- an arrangement over an exact field

    - ``candidates`` -- iterable of normals (default: use joins of rich points)

    - ``min_multiplicity`` -- minimum multiplicity for joins (default: 3)

    - ``use_mod_filter`` -- allow the modular rank test (default: ``True``)

    EXAMPLES::

        sage: from hyperplane_arrangements import library, free_extensions
        sage: free_extensions(library.boolean(3), [(1, 1, 0)])
        [((1, 1, 0), [1, 1, 2])]
    """
    K = arrangement.K
    _require_exact_field(K, "free_extensions")
    if candidates is None:
        candidates = join_candidates(arrangement, min_multiplicity=min_multiplicity)
    existing = {_normalize_proj(r, K) for r in arrangement.mat.rows()}
    seen = set()
    results = []
    for cand in candidates:
        vec = vector(K, list(cand))
        if len(vec) != arrangement.n or vec.is_zero():
            continue
        key = _normalize_proj(vec, K)
        if key in existing or key in seen:
            continue
        seen.add(key)
        ext = arrangement.addition(list(vec))
        ft = freeness_test(ext, use_mod_filter=use_mod_filter)
        if ft["is_free"]:
            results.append((_normalize_join(vec, K), ft["exponents"]))
    return results


def _verified_matroid_isomorphism(A, B):
    """Return a verified groundset bijection ``{i: j}`` preserving rank-2 flats, or ``None``."""
    if A.num_planes != B.num_planes or int(A.mat.rank()) != int(B.mat.rank()):
        return None
    M_A = A._row_matroid()
    M_B = B._row_matroid()
    isomorphic, iso = M_A.is_isomorphic(M_B, certificate=True)
    if not isomorphic or iso is None:
        return None
    iso_map = {int(k): int(v) for k, v in iso.items()}
    if set(iso_map) != set(range(A.num_planes)) or set(iso_map.values()) != set(range(B.num_planes)):
        return None
    if int(A.mat.rank()) >= 2:
        inv_A = rank2_invariants(A)
        inv_B = rank2_invariants(B)
        mapped = {tuple(sorted(iso_map[i] for i in fl)) for fl in inv_A["flats2"]}
        target = {tuple(sorted(fl)) for fl in inv_B["flats2"]}
        if mapped != target:
            return None
    return iso_map


def _comparison_degrees(arrangement, freeness):
    """Return ambient and essential mdr using certified exponents when available."""
    rank = int(arrangement.mat.rank())
    if rank < 2:
        essential = None
    elif freeness["is_free"]:
        # Sorted exponents start with the lineality zeros and one Euler
        # exponent. Another degree-one exponent is a valid non-Euler degree.
        essential = int(freeness["exponents"][arrangement.n - rank + 1])
    else:
        essential = mdr(arrangement, essentialize=True)
    return (0 if rank < arrangement.n else essential), essential


def compare_arrangements(A, B, *, check_poset=False) -> dict:
    r"""
    Compare combinatorics, freeness, and ``mdr`` of two arrangements.

    Pair flags require equal characteristic and isomorphic row matroids.
    The Ziegler comparison uses the essential degrees, so adding ambient
    coordinates does not change the flag.

    INPUT:

    - ``A`` -- first arrangement over an exact field

    - ``B`` -- second arrangement over an exact field

    - ``check_poset`` -- also compare the intersection posets (default: ``False``)

    OUTPUT: A dictionary with the row correspondence when one exists, invariants
    of both arrangements and pair flags.

    EXAMPLES::

        sage: from hyperplane_arrangements import library, compare_arrangements
        sage: A = library.boolean(3)
        sage: compare_arrangements(A, A)['same_matroid']
        True
    """
    _require_exact_field(A.K, "compare_arrangements")
    _require_exact_field(B.K, "compare_arrangements")
    same_char = int(A.K.characteristic()) == int(B.K.characteristic())
    iso_map = _verified_matroid_isomorphism(A, B)
    same_matroid = iso_map is not None
    poset_iso = None
    if check_poset:
        poset_iso = bool(A.intersection_lattice().is_isomorphic(B.intersection_lattice()))
    ft_A = freeness_test(A)
    ft_B = freeness_test(B)
    mdr_A, mdr_ess_A = _comparison_degrees(A, ft_A)
    mdr_B, mdr_ess_B = _comparison_degrees(B, ft_B)
    return {
        "same_characteristic": same_char,
        "same_matroid": same_matroid,
        "isomorphism": iso_map,
        "poset_isomorphic": poset_iso,
        "is_free_A": ft_A["is_free"],
        "is_free_B": ft_B["is_free"],
        "exponents_A": ft_A["exponents"],
        "exponents_B": ft_B["exponents"],
        "mdr_A": mdr_A,
        "mdr_B": mdr_B,
        "essential_mdr_A": mdr_ess_A,
        "essential_mdr_B": mdr_ess_B,
        "is_ziegler_pair": bool(same_matroid and same_char and mdr_ess_A != mdr_ess_B),
        "is_terao_pair": bool(same_matroid and same_char and ft_A["is_free"] != ft_B["is_free"]),
    }


def _verify_saito_determinant(arrangement):
    """Independent Saito determinant check: ``det(G) / Q(A)`` is a nonzero constant."""
    gens = list(arrangement.minimal_generators())
    if len(gens) != arrangement.n:
        return False
    if not all(arrangement.is_logarithmic(g.v) for g in gens):
        return False
    if arrangement.n == 0:
        return True
    det_g = matrix(arrangement.S, [g.v for g in gens]).det()
    q, rem = det_g.quo_rem(arrangement.Q)
    return rem == 0 and q != 0 and q.is_constant()


def _is_euler_multiple(arrangement, field):
    euler_v = arrangement.euler().v
    for j in range(arrangement.n):
        if euler_v[j] != 0:
            q, rem = field[j].quo_rem(euler_v[j])
            if rem != 0:
                return False
            return all(field[t] == q * euler_v[t] for t in range(arrangement.n))
    return True


def certify_terao_pair(A_free, B_nonfree, *, verify_saito=False, check_poset=True) -> dict:
    r"""
    Independently certify a Terao counterexample pair ``(A_free, B_nonfree)``.

    Requires both arrangements to be defined over exact fields of the same
    characteristic.  Works in both positive characteristic (e.g. Tsujie's
    ``F_121`` pair) and characteristic 0, using exact arithmetic only (no
    modular filter shortcuts).

    INPUT:

    - ``A_free`` -- the proposed free arrangement

    - ``B_nonfree`` -- the proposed nonfree arrangement

    - ``verify_saito`` -- add a determinant check (default: ``False``)

    - ``check_poset`` -- compare the intersection posets (default: ``True``)

    OUTPUT: A certificate dictionary. Inspect ``certified`` and the reason on
    failure.

    EXAMPLES::

        sage: from hyperplane_arrangements import library, certify_terao_pair
        sage: A = library.boolean(3)
        sage: certify_terao_pair(A, A)['certified']
        False
    """
    _require_exact_field(A_free.K, "certify_terao_pair")
    _require_exact_field(B_nonfree.K, "certify_terao_pair")
    char_A = int(A_free.K.characteristic())
    char_B = int(B_nonfree.K.characteristic())
    base = {
        "certified": False,
        "reason": None,
        "num_planes": int(A_free.num_planes),
        "characteristic_A": char_A,
        "characteristic_B": char_B,
        "is_char0_counterexample": False,
        "exponents_A": None,
        "mdr_B": None,
        "witness_B": None,
        "isomorphism": None,
    }
    if char_A != char_B:
        base["reason"] = f"characteristic mismatch: {char_A} != {char_B}"
        return base
    if A_free.n != B_nonfree.n or A_free.num_planes != B_nonfree.num_planes:
        base["reason"] = "dimension or hyperplane count mismatch"
        return base
    if not (is_distinct_planes(A_free.mat) and is_distinct_planes(B_nonfree.mat)):
        base["reason"] = "duplicate or zero normal vectors"
        return base

    iso_map = _verified_matroid_isomorphism(A_free, B_nonfree)
    if iso_map is None:
        base["reason"] = "matroids are not isomorphic"
        return base
    if check_poset and not A_free.intersection_lattice().is_isomorphic(B_nonfree.intersection_lattice()):
        base["reason"] = "intersection lattices are not isomorphic"
        return base

    ft_A = freeness_test(A_free, use_mod_filter=False)
    if not ft_A["is_free"]:
        base["reason"] = "A_free is not free"
        return base
    if verify_saito or int(A_free.mat.rank()) >= 4:
        if not _verify_saito_determinant(A_free):
            base["reason"] = "Saito determinant criterion failed for A_free"
            return base

    ft_B = freeness_test(B_nonfree, use_mod_filter=False)
    if ft_B["is_free"]:
        base["reason"] = "B_nonfree is free"
        return base

    mdr_B, witness_B = None, None
    if int(B_nonfree.mat.rank()) == 3:
        mdr_B, witness_B = mdr(B_nonfree, return_witness=True, essentialize=True)
        d1 = ft_A["exponents"][B_nonfree.n - 2]
        if mdr_B is None or mdr_B >= d1:
            base["reason"] = f"mdr(B_nonfree)={mdr_B} is not below d1={d1}"
            return base
        if witness_B is None or not B_nonfree.is_logarithmic(witness_B):
            base["reason"] = "witness_B failed logarithmic membership test"
            return base
        if _is_euler_multiple(B_nonfree, witness_B.v):
            base["reason"] = "witness_B is a multiple of the Euler field"
            return base

    base.update({
        "certified": True,
        "reason": None,
        "is_char0_counterexample": (char_A == 0 and char_B == 0),
        "exponents_A": ft_A["exponents"],
        "mdr_B": mdr_B,
        "witness_B": witness_B,
        "isomorphism": iso_map,
    })
    return base
