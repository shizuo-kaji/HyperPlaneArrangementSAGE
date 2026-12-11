"""
A library of well-known hyperplane arrangements.
"""

from itertools import combinations, permutations, product
from operator import index
from sage.all import ZZ, identity_matrix, matrix, QQ, random_vector, vector
from .arrangement import HyperplaneArrangement
from .utils import coordinate_vectors
from .vector_field import VectorField


def _pair_normal(n, i, j, sign=-1):
    row = [0] * n
    row[i], row[j] = 1, sign
    return row


def braid(n, base_field=QQ):
    """Braid arrangement x_i - x_j = 0 in dimension n."""
    rows = [_pair_normal(n, i, j) for i, j in combinations(range(n), 2)]
    return HyperplaneArrangement(matrix(base_field, len(rows), n, rows))


def _signed_arrangement(n, base_field, coordinates):
    rows = []
    signs = (-1,) if base_field.characteristic() == 2 else (-1, 1)
    for i in range(n):
        for j in range(i + 1, n):
            rows.extend(_pair_normal(n, i, j, sign) for sign in signs)
        if coordinates:
            rows.append([int(j == i) for j in range(n)])
    return HyperplaneArrangement(matrix(base_field, len(rows), n, rows))


def type_B(n, base_field=QQ):
    """Coxeter arrangement with mirrors x_i = ±x_j and x_i = 0."""
    return _signed_arrangement(n, base_field, coordinates=True)


def type_D(n, base_field=QQ):
    """Coxeter arrangement with mirrors x_i = ±x_j."""
    return _signed_arrangement(n, base_field, coordinates=False)


def _braid_cone(n, base_field, offsets):
    pairs = list(combinations(range(n), 2))
    normals = matrix(base_field, len(pairs), n, [_pair_normal(n, i, j) for i, j in pairs])
    return HyperplaneArrangement.cone(normals, [offsets(i, j) for i, j in pairs],
                                     base_field=base_field)


def shi(n, base_field=QQ):
    """Cone of the Shi arrangement x_i - x_j = 0, 1."""
    return _braid_cone(n, base_field, lambda i, j: (0, 1))


def catalan(n, base_field=QQ):
    """Cone of the Catalan arrangement x_i - x_j = -1, 0, 1."""
    return _braid_cone(n, base_field, lambda i, j: (-1, 0, 1))


def linial(n, base_field=QQ):
    """Cone of the Linial arrangement x_i - x_j = 1."""
    return _braid_cone(n, base_field, lambda i, j: (1,))


def ish(n, base_field=QQ):
    """Cone of the Ish arrangement with x_1 - x_j shifted by 0 through j-1."""
    return _braid_cone(n, base_field, lambda i, j: range(j + 1) if i == 0 else (0,))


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
        
    if type_name not in ('H3', 'H4'):
        raise ValueError(f"Unknown exceptional Coxeter type: {type_name}; "
                         f"supported types are {', '.join(SUPPORTED_EXCEPTIONAL_TYPES)}")

    from sage.all import NumberField, PolynomialRing, RLF
    K = NumberField(PolynomialRing(QQ, 'x')([-1, -1, 1]), 'tau', embedding=RLF(1.618034))
    tau = K.gen()
    n = int(type_name[1])
    rows = list(identity_matrix(K, n).rows())
    values = [1, tau, 1 / tau]
    if n == 4:
        rows.extend((1, *tail) for tail in product((1, -1), repeat=3))
        values.insert(0, 0)

    for perm in permutations(range(n)):
        inversions = sum(a > b for a, b in combinations(perm, 2))
        if inversions % 2:
            continue
        # The nonzero entries are positive before signing. Retain one
        # representative per mirror by fixing the first nonzero sign.
        active = sorted((position, value) for position, value in zip(perm, values) if value)
        for tail in product((1, -1), repeat=len(active) - 1):
            row = [0] * n
            for (position, value), sign in zip(active, (1, *tail)):
                row[position] = sign * value
            rows.append(row)
    return HyperplaneArrangement(matrix(K, rows))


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
    return HyperplaneArrangement(identity_matrix(base_field, n))


def generic(n, num_planes, base_field=QQ):
    """Return a random generic central arrangement with ``num_planes`` planes in dimension ``n``."""
    n, num_planes = index(n), index(num_planes)
    if n < 0 or num_planes < 0 or (n <= 1 and num_planes > n):
        raise ValueError('no such generic central arrangement in this dimension')
    if num_planes == 0:
        return HyperplaneArrangement(matrix(base_field, 0, n))
    rows = coordinate_vectors(n) + [[1] * n]
    while len(rows) < num_planes:
        dependent = True
        radius = num_planes
        while dependent:
            dependent = False
            candidate = random_vector(ZZ, n, x=-radius, y=radius + 1)
            radius += 1
            for basis in combinations(rows, n - 1):
                if (matrix(ZZ, basis).stack(candidate)).det() == 0:
                    dependent = True
                    break
            if not dependent:
                rows.append(candidate)
    return HyperplaneArrangement(matrix(base_field, num_planes, n, rows[:num_planes]))


def boolean_plus_diagonal(n=3, base_field=QQ):
    """Boolean arrangement plus the diagonal ``x_1 + ... + x_n = 0``.

    For ``n = 3`` this is ``xyz(x + y + z) = 0``, the smallest SPOG example and
    the running example of ``logarithmic_vector_fields.ipynb``:
    not free, degrees ``[1, 2, 2, 2]``, ``pd = 1``.
    """
    A = boolean(n, base_field)
    return A.addition([1] * n) if n > 1 else A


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
    """Ten planes in ``R^4``: the dimension-4 example of ``close_to_free.ipynb``.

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
    """Ziegler's pair has isomorphic intersection lattices and different minimal generator degrees.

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
    ``I_A(G) = S``. This is the free case of the one-extra-generator criterion.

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
