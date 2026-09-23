"""
A library of well-known hyperplane arrangements.
"""

from sage.all import matrix, QQ, vector
from .arrangement import HyperplaneArrangement
from .vector_field import VectorField


def braid(n, base_field=QQ):
    """
    Return the braid arrangement (Coxeter arrangement of type A_{n-1}) in R^n.
    The hyperplanes are x_i - x_j = 0 for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            row = [base_field(0)] * n
            row[i] = base_field(1)
            row[j] = base_field(-1)
            rows.append(row)
    if not rows:
        return HyperplaneArrangement(matrix(base_field, 0, n))
    return HyperplaneArrangement(matrix(base_field, rows))


def type_B(n, base_field=QQ):
    """
    Return the Coxeter arrangement of type B_n (also C_n) in R^n.
    The hyperplanes are x_i +/- x_j = 0 for 1 <= i < j <= n, and x_i = 0 for 1 <= i <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            row1 = [base_field(0)] * n
            row2 = [base_field(0)] * n
            row1[i] = base_field(1)
            row1[j] = base_field(-1)
            row2[i] = base_field(1)
            row2[j] = base_field(1)
            rows.append(row1)
            rows.append(row2)
        row3 = [base_field(0)] * n
        row3[i] = base_field(1)
        rows.append(row3)
    if not rows:
        return HyperplaneArrangement(matrix(base_field, 0, n))
    return HyperplaneArrangement(matrix(base_field, rows))


def type_D(n, base_field=QQ):
    """
    Return the Coxeter arrangement of type D_n in R^n.
    The hyperplanes are x_i +/- x_j = 0 for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            row1 = [base_field(0)] * n
            row2 = [base_field(0)] * n
            row1[i] = base_field(1)
            row1[j] = base_field(-1)
            row2[i] = base_field(1)
            row2[j] = base_field(1)
            rows.append(row1)
            rows.append(row2)
    if not rows:
        return HyperplaneArrangement(matrix(base_field, 0, n))
    return HyperplaneArrangement(matrix(base_field, rows))


def shi(n, base_field=QQ):
    """
    Return the cone of the Shi arrangement of type A_{n-1} in R^{n+1}.
    The affine hyperplanes are x_i - x_j = 0, 1 for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    normals = []
    offsets = []
    for i in range(n):
        for j in range(i + 1, n):
            normal = [0] * n
            normal[i] = 1
            normal[j] = -1
            normals.append(tuple(normal))
            offsets.append([0, 1])
    if not normals:
        return HyperplaneArrangement(matrix(base_field, [[1] + [0]*n]))
    return HyperplaneArrangement.cone_of_arrangement(normals, offsets, base_field=base_field)


def catalan(n, base_field=QQ):
    """
    Return the cone of the Catalan arrangement of type A_{n-1} in R^{n+1}.
    The affine hyperplanes are x_i - x_j = -1, 0, 1 for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    normals = []
    offsets = []
    for i in range(n):
        for j in range(i + 1, n):
            normal = [0] * n
            normal[i] = 1
            normal[j] = -1
            normals.append(tuple(normal))
            offsets.append([-1, 0, 1])
    if not normals:
        return HyperplaneArrangement(matrix(base_field, [[1] + [0]*n]))
    return HyperplaneArrangement.cone_of_arrangement(normals, offsets, base_field=base_field)


def linial(n, base_field=QQ):
    """
    Return the cone of the Linial arrangement of type A_{n-1} in R^{n+1}.
    The affine hyperplanes are x_i - x_j = 1 for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    normals = []
    offsets = []
    for i in range(n):
        for j in range(i + 1, n):
            normal = [0] * n
            normal[i] = 1
            normal[j] = -1
            normals.append(tuple(normal))
            offsets.append([1])
    if not normals:
        return HyperplaneArrangement(matrix(base_field, [[1] + [0]*n]))
    return HyperplaneArrangement.cone_of_arrangement(normals, offsets, base_field=base_field)


def ish(n, base_field=QQ):
    """
    Return the cone of the Ish arrangement in R^{n+1}.
    The affine hyperplanes are x_i - x_j = 0 for 1 <= i < j <= n,
    and x_1 - x_j = i for 1 <= i < j <= n.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    normals = []
    offsets = []
    for i in range(n):
        for j in range(i + 1, n):
            normal = [0] * n
            normal[i] = 1
            normal[j] = -1
            normals.append(tuple(normal))
            if i == 0:
                offsets.append(list(range(j + 1)))
            else:
                offsets.append([0])
    if not normals:
        return HyperplaneArrangement(matrix(base_field, [[1] + [0]*n]))
    return HyperplaneArrangement.cone_of_arrangement(normals, offsets, base_field=base_field)

SUPPORTED_EXCEPTIONAL_TYPES = ('E6', 'E7', 'E8', 'F4', 'G2', 'H3', 'H4')


def exceptional_coxeter(type_name, base_field=QQ):
    """
    Return the exceptional Coxeter arrangement of the given type.
    Supported types: 'E6', 'E7', 'E8', 'F4', 'G2', 'H3', 'H4'.

    For E, F and G types the ambient-space representation of the root system is
    used, over ``base_field``.

    H3 and H4 are not crystallographic: their mirrors need the golden ratio, so
    the arrangement is always built over ``QQ(tau)`` and ``base_field`` is
    ignored.  Note that these are large arrangements (15 and 60 hyperplanes over
    a number field), so construction and any lattice computation are slow.
    """
    type_name = type_name.upper()

    if type_name in ('E6', 'E7', 'E8', 'F4', 'G2'):
        from sage.all import RootSystem
        rs = RootSystem(type_name).ambient_space()
        roots = list(rs.positive_roots())
        rows = [list(r.to_vector()) for r in roots]
        return HyperplaneArrangement(matrix(base_field, rows))
        
    elif type_name in ('H3', 'H4'):
        from sage.all import NumberField, PolynomialRing, QQ, RLF
        import itertools
        
        # Golden ratio via NumberField for performance
        K = NumberField(PolynomialRing(QQ, 'x')([ -1, -1, 1 ]), 'tau', embedding=RLF(1.618034))
        tau = K.gen()
        inv_tau = 1 / tau
        
        if type_name == 'H3':
            all_roots = []
            for i in range(3):
                r = [0, 0, 0]
                r[i] = 1
                all_roots.append(r)
                
            base_perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
            for p in base_perms:
                for signs in itertools.product([1, -1], repeat=3):
                    val = [1, tau, inv_tau]
                    r = [0, 0, 0]
                    for i in range(3):
                        r[p[i]] = signs[i] * val[i]
                    all_roots.append(r)
                    
            pos_roots = []
            for r in all_roots:
                for x in r:
                    if x != 0:
                        if float(x) > 0:
                            pos_roots.append(r)
                        break
            
            return HyperplaneArrangement(matrix(K, pos_roots))
            
        elif type_name == 'H4':
            all_roots = []
            for i in range(4):
                r = [0]*4; r[i] = 1; all_roots.append(r)
                
            for signs in itertools.product([1, -1], repeat=4):
                all_roots.append([s for s in signs])
                
            def is_even(p):
                r"""
                Check if the value is even.
                """
                inversions = sum(1 for i in range(4) for j in range(i+1, 4) if p[i] > p[j])
                return inversions % 2 == 0
                
            even_perms = [p for p in itertools.permutations([0,1,2,3]) if is_even(p)]
            
            for p in even_perms:
                for signs in itertools.product([1, -1], repeat=3):
                    val = [0, 1, tau, inv_tau]
                    r = [0, 0, 0, 0]
                    r[p[0]] = 0
                    r[p[1]] = signs[0] * val[1]
                    r[p[2]] = signs[1] * val[2]
                    r[p[3]] = signs[2] * val[3]
                    all_roots.append(r)
                    
            pos_roots = []
            for r in all_roots:
                for x in r:
                    if x != 0:
                        if float(x) > 0:
                            pos_roots.append(r)
                        break
                        
            return HyperplaneArrangement(matrix(K, pos_roots))
            
    else:
        raise ValueError(
            f"Unknown exceptional Coxeter type: {type_name}; "
            f"supported types are {', '.join(SUPPORTED_EXCEPTIONAL_TYPES)}"
        )


# --------------------------------------------------------------------------- #
# Named examples
# --------------------------------------------------------------------------- #
#
# Arrangements that recur across the notebooks and the accompanying papers.
# They used to be re-typed as literal matrices in each notebook -- four separate
# copies of ``ntf_dim4`` alone -- which made it impossible to tell at a glance
# whether two sections were discussing the same object.  Define each once here;
# the recorded invariants are pinned by ``tests/test_library.py``.

def boolean(n, base_field=QQ):
    """The Boolean (coordinate) arrangement ``x_1 ... x_n = 0`` in ``R^n``.

    Free with exponents ``(1, ..., 1)``.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    rows = [[base_field(1 if j == i else 0) for j in range(n)] for i in range(n)]
    return HyperplaneArrangement(matrix(base_field, rows))


def boolean_plus_diagonal(n=3, base_field=QQ):
    """Boolean arrangement plus the diagonal ``x_1 + ... + x_n = 0``.

    For ``n = 3`` this is ``xyz(x + y + z) = 0``, the smallest SPOG example and
    the running example of ``LogarithmicVectorFieldsOfArrangements.ipynb``:
    not free, degrees ``[1, 2, 2, 2]``, ``pd = 1``.
    """
    if n <= 0:
        return HyperplaneArrangement(matrix(base_field, 0, 0))
    rows = [[base_field(1 if j == i else 0) for j in range(n)] for i in range(n)]
    rows.append([base_field(1)] * n)
    return HyperplaneArrangement(matrix(base_field, rows))


def spog_rank3(base_field=QQ):
    """Five planes in ``R^3``: the canonical SPOG example of the Saito notebook.

    ``xyz(x + y + z)(x + y + 2z) = 0``; not free, degrees ``[1, 2, 3, 3]``,
    ``pd = 1``, and ``ell + 1 = 4`` minimal generators.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 2],
    ]))


def pog_not_spog(base_field=QQ):
    """Seven planes in ``R^3`` that are plus-one generated but **not** SPOG.

    ``pd = 1`` with ``ell + 1 = 4`` generators, but the unique relation has no
    linear coefficient, so the extra SPOG hypothesis fails.  Degrees
    ``[1, 4, 4, 4]``.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
        [3, 1, -2], [3, 1, 0], [-4, -4, -3],
    ]))


def pd1_rank2_syzygies(base_field=QQ):
    """Seven planes in ``R^3`` with ``pd = 1`` but a rank-2 syzygy module.

    Five minimal generators, degrees ``[1, 4, 4, 5, 5]``: no ``ell + 1`` subset
    satisfies the height hypothesis of the generalized Saito criterion.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, -2, 0], [2, 1, 1], [0, 1, 0], [2, -1, 2],
        [-1, 0, -1], [-2, 2, 0], [2, 2, -1],
    ]))


def ntf_dim4(base_field=QQ):
    """Ten planes in ``R^4``: the dimension-4 example of ``Examples_NTF-2.ipynb``.

    Free with degrees ``[1, 3, 3, 3]``.  Its two-hyperplane deletions are the
    "close to free" arrangements of Chu (2025), and several of them realise
    ``pd = 2``; ``deletion([3, 5])`` and ``deletion([2, 9])`` are the ones the
    notebooks single out.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
        [-1, 1, 0, 0], [-1, 0, 1, 0], [0, -1, 1, 0],
        [0, 0, 0, 1], [0, 1, -1, 1], [-1, 1, -1, 1], [0, 0, -1, 1],
    ]))


def ntf_dim4_variant(base_field=QQ):
    """A second ten-plane free arrangement in ``R^4``, degrees ``[1, 3, 3, 3]``.

    Used alongside :func:`ntf_dim4` as an independent instance in which the
    degree sequence of a deletion properly contains ``(d_1, ..., d_ell, c_1, c_2)``.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1],
        [1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1],
        [0, 1, -1, 0], [0, 0, 1, -1], [0, 1, 0, 1],
    ]))


def braid_extended_dim4(base_field=QQ):
    """The rank-4 braid arrangement plus coordinates and two extra planes.

    Twelve planes in ``R^4``, free with degrees ``[1, 3, 4, 4]``.  This is the
    arrangement whose deletion survey the NTF sections walk through.
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1],
        [0, 1, -1, 0], [0, 1, 0, -1], [0, 0, 1, -1],
        [0, 1, -1, 1], [1, -1, 1, -1],
    ]))


def ziegler_pair(base_field=QQ):
    """Ziegler's pair: same intersection lattice, different exponents.

    Nine lines in ``P^2`` with six triple points and eighteen double points.  In
    ``B`` the six triple points lie on a smooth conic, in ``A`` they do not, and
    that is all that separates them: the intersection lattices are isomorphic,
    yet ``D(A)`` has degrees ``[1, 6, 6, 6, 6, 6, 6]`` and ``D(B)`` has
    ``[1, 5, 6, 6, 6]`` -- the standard demonstration that the degree sequence is
    not determined by the combinatorics.  (Their Ziegler multirestrictions all
    have exponents ``(3, 5)``, so those do not tell them apart.)

    The coordinates are those of Schenck--Tohaneanu, *The Orlik-Terao algebra
    and 2-formality*, Example 1.4 (arXiv:0901.0253), which are also Macaulay2's
    ``arrangement "Ziegler1"`` (``A``) and ``"Ziegler2"`` (``B``).

    Returns ``(A, B)``.
    """
    shared = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 1, 1], [2, 3, 1], [2, 3, 4]]
    A = HyperplaneArrangement(matrix(base_field, shared + [[3, 0, 5], [3, 4, 5]]))
    B = HyperplaneArrangement(matrix(base_field, shared + [[1, 0, 3], [1, 2, 3]]))
    return A, B


def edelman_reiner(base_field=QQ):
    """Edelman--Reiner's counter-example to Orlik's conjecture.

    Twenty-one planes in ``R^5``: the arrangement is free, yet one of its
    restrictions is not, disproving the conjecture that every restriction of a
    free arrangement is free.  **Computations on it are slow.**
    """
    rows = [[1 if j == i else 0 for j in range(5)] for i in range(5)]
    rows += [
        [1, 1, 1, 1, 1],
        [1, -1, 1, 1, 1], [1, 1, -1, 1, 1], [1, 1, 1, -1, 1], [1, 1, 1, 1, -1],
        [1, -1, -1, 1, 1], [1, -1, 1, -1, 1], [1, -1, 1, 1, -1],
        [1, -1, -1, 1, -1], [1, -1, 1, -1, -1], [1, -1, -1, -1, 1],
        [1, 1, -1, -1, 1], [1, 1, -1, 1, -1], [1, 1, -1, -1, -1],
        [1, 1, 1, -1, -1], [1, -1, -1, -1, -1],
    ]
    return HyperplaneArrangement(matrix(base_field, rows))


# ---------------------------------------------------------------------------
# Worked examples of the scaled-minor-ideal paper.
#
# Each of these returns ``(A, G)``: the arrangement together with the explicit
# candidate list the paper writes down.  The candidates are *not* the output of
# ``minimal_generators()`` -- the point of the criterion is that they are found
# by inspection and then certified -- so they are pinned here rather than
# recomputed.
# ---------------------------------------------------------------------------


def four_generic_planes(base_field=QQ):
    """Four generic planes with the paper's hand-written candidate derivations.

    ``Q(A) = xyz(x + y + z)``; the same arrangement as
    :func:`boolean_plus_diagonal` with ``n = 3``, but returned together with

    ``G = (theta_E, xy(d_x - d_y), yz(d_y - d_z), xz(d_x - d_z))``.

    The scaled minors are ``(0, z, x, -y)`` up to a global sign, so
    ``I_A(G) = m`` has height three: the criterion certifies that these four
    derivations -- written down by inspection -- are a minimal generating set,
    with unique relation ``z*theta_1 + x*theta_2 - y*theta_3 = 0``.  Note that
    ``g_1 = 0`` although its expected degree is positive.

    Returns ``(A, G)``.
    """
    A = boolean_plus_diagonal(3, base_field=base_field)
    x, y, z = A.v
    zero = A.S.zero()
    G = [
        VectorField(vector(A.S, [x, y, z]), A.S),
        VectorField(vector(A.S, [x * y, -x * y, zero]), A.S),
        VectorField(vector(A.S, [zero, y * z, -y * z]), A.S),
        VectorField(vector(A.S, [x * z, zero, -x * z]), A.S),
    ]
    return A, G


def boolean_redundant_list(base_field=QQ):
    """The Boolean arrangement with a redundant ``ell + 1`` candidate list.

    ``G = (x d_x, y d_y, z d_z, theta_E)`` generates ``D(A)``, but deleting
    ``theta_E`` already leaves a basis, so one scaled minor is a unit and
    ``I_A(G) = S`` is *improper*.  This is the situation the properness
    hypothesis of the main theorem excludes.

    Returns ``(A, G)``.
    """
    A = boolean(3, base_field=base_field)
    x, y, z = A.v
    zero = A.S.zero()
    G = [
        VectorField(vector(A.S, [x, zero, zero]), A.S),
        VectorField(vector(A.S, [zero, y, zero]), A.S),
        VectorField(vector(A.S, [zero, zero, z]), A.S),
        VectorField(vector(A.S, [x, y, z]), A.S),
    ]
    return A, G


def boolean_non_reflexive_list(base_field=QQ):
    """A ``p = ell + 2`` list with ``ht I_A(G) = 3`` that does *not* generate.

    For the Boolean arrangement in ``K^3`` with basis ``theta_i = x_i d_{x_i}``,

    ``G = (x theta_1, y theta_1, z theta_1, theta_2, theta_3)``.

    The three non-zero maximal minors are ``x_i Q(A)``, so ``I_A(G) = m`` has
    height three; yet ``E = m*theta_1 + S*theta_2 + S*theta_3`` is a proper,
    non-reflexive submodule with ``D(A)/E = S/m``.  The syzygy module has rank
    two but needs the three Koszul generators, so it is not free -- this is why
    the free-syzygy corollary does not apply, and it shows that for ``p > ell+1``
    the height condition alone does not imply generation.

    Returns ``(A, G)``.
    """
    A = boolean(3, base_field=base_field)
    x, y, z = A.v
    zero = A.S.zero()
    th1 = vector(A.S, [x, zero, zero])
    G = [
        VectorField(x * th1, A.S),
        VectorField(y * th1, A.S),
        VectorField(z * th1, A.S),
        VectorField(vector(A.S, [zero, y, zero]), A.S),
        VectorField(vector(A.S, [zero, zero, z]), A.S),
    ]
    return A, G


def free_with_artificial_power(base_field=QQ):
    """A non-generic *free* arrangement with ``I_A(G) = m^{(ell-2)k}``.

    ``Q(A) = xyz(x + y)`` is free with basis

    ``eta_1 = x d_x + y d_y``, ``eta_2 = xy(d_x - d_y)``, ``eta_3 = z d_z``,

    and is not generic, since ``x, y, x + y`` are dependent.  Here ``k = 1`` and
    ``d = (ell - 2)k = 1``.  For ``G = (eta_1, eta_2, x eta_3, y eta_3, z eta_3)``
    the non-zero maximal minors are ``+- x Q, +- y Q, +- z Q``, so
    ``I_A(G) = m = m^d`` -- even though ``SG`` is a proper submodule of
    ``D(A)``.  This is why the converse question about generic arrangements has
    to be restricted to lists that actually generate.

    Returns ``(A, G)``.
    """
    A = HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0],
    ]))
    x, y, z = A.v
    zero = A.S.zero()
    eta1 = vector(A.S, [x, y, zero])
    eta2 = vector(A.S, [x * y, -x * y, zero])
    eta3 = vector(A.S, [zero, zero, z])
    G = [
        VectorField(eta1, A.S),
        VectorField(eta2, A.S),
        VectorField(x * eta3, A.S),
        VectorField(y * eta3, A.S),
        VectorField(z * eta3, A.S),
    ]
    return A, G


def global_height_pd_failure(base_field=QQ):
    """The product ``A_3 x A_4`` in ``K^7`` where the *global* bound fails.

    ``A_3`` is the generic arrangement of four planes in ``K^3`` (``pd = 1``)
    and ``A_4`` the generic arrangement of five hyperplanes in ``K^4``
    (``pd = 2``), so ``pd_S D(A) = 2``.  The non-free locus is the union of
    ``{0} x K^4`` and ``K^3 x {0}``, of codimensions three and four, carrying
    local projective dimensions one and two.  Hence every generating set has

    ``ht I_A(G) = 3 < 4 = pd_S D(A) + 2``,

    while the local bound ``ht p >= pd D(A)_p + 2`` is attained on each
    component.  Use :meth:`HyperplaneArrangement.local_height_pd_report`.
    """
    A3 = boolean_plus_diagonal(3, base_field=base_field)
    A4 = boolean_plus_diagonal(4, base_field=base_field)
    return A3.product(A4)
