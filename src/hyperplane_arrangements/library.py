r"""
Named hyperplane arrangements and worked examples

Most constructors return a single
:class:`~hyperplane_arrangements.arrangement.HyperplaneArrangement`.
The affine families :func:`shi`, :func:`catalan`, :func:`linial` and
:func:`ish` return cones with the hyperplane at infinity in row zero.
Restricting to this row recovers the directions with their multiplicities.

EXAMPLES::

    sage: from hyperplane_arrangements import library
    sage: library.shi(3).restriction(0).multiplicity
    [2, 2, 2]
    sage: library.ish(3).restriction(0).multiplicity
    [2, 3, 1]

The worked examples of the Saito criterion return an arrangement and an
explicit list of candidate derivations. Compare two lists whose scaled
minor ideals have the same height::

    sage: for example in (library.four_generic_planes, library.boolean_non_reflexive_list):
    ....:     A, G = example()
    ....:     test = A.saito(G)
    ....:     print(test.scaled_minor_ideal_height(), test.generates())
    3 True
    3 False

Unless otherwise specified, the recorded degrees and incidence data
refer to the default field. Reduction modulo a prime may change them or
identify two of the displayed hyperplanes.
"""

from itertools import combinations, permutations, product
from operator import index

from sage.matrix.constructor import matrix
from sage.matrix.special import identity_matrix
from sage.modules.free_module_element import random_vector, vector
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from .arrangement import HyperplaneArrangement
from .utils import coordinate_vectors
from .vector_field import VectorField


def _pair_normal(n, i, j, sign=-1):
    row = [0] * n
    row[i], row[j] = 1, sign
    return row


def braid(n, base_field=QQ):
    r"""
    Return the braid arrangement.

    INPUT:

    - ``n`` -- nonnegative integer, the ambient dimension
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The hyperplanes `x_i-x_j=0` for `1\leq i<j\leq n`, in the
    original `n` coordinates. The diagonal line belongs to their
    intersection for `n>0`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.braid(4)
        sage: A.num_planes, A.n, A.mat.rank()
        (6, 4, 3)
    """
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
    r"""
    Return the Coxeter arrangement of type `B_n`.

    INPUT:

    - ``n`` -- nonnegative integer, the ambient dimension
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The mirrors `x_i=0` and `x_i=\pm x_j` for `i<j`.
    In characteristic two the two signs give a single mirror.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.type_B(3).num_planes
        9
        sage: library.type_B(3, GF(2)).num_planes
        6
    """
    return _signed_arrangement(n, base_field, coordinates=True)


def type_D(n, base_field=QQ):
    r"""
    Return the Coxeter arrangement of type `D_n`.

    INPUT:

    - ``n`` -- nonnegative integer, the ambient dimension
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The mirrors `x_i=\pm x_j` for `i<j`, with repeated mirrors
    removed in characteristic two.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.type_D(3).num_planes
        6
        sage: library.type_D(3, GF(2)).mat == library.braid(3, GF(2)).mat
        True
    """
    return _signed_arrangement(n, base_field, coordinates=False)


def _braid_cone(n, base_field, offsets):
    pairs = list(combinations(range(n), 2))
    normals = matrix(base_field, len(pairs), n, [_pair_normal(n, i, j) for i, j in pairs])
    return HyperplaneArrangement.cone(normals, [offsets(i, j) for i, j in pairs],
                                     base_field=base_field)


def shi(n, base_field=QQ):
    r"""
    Return the cone of the Shi arrangement.

    INPUT:

    - ``n`` -- number of affine coordinates before coning
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The cone in `n+1` coordinates of `x_i-x_j=0,1` for `i<j`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.shi(3)
        sage: A.mat.dimensions(), A.restriction(0).multiplicity
        ((7, 4), [2, 2, 2])
    """
    return _braid_cone(n, base_field, lambda i, j: (0, 1))


def catalan(n, base_field=QQ):
    r"""
    Return the cone of the Catalan arrangement.

    INPUT:

    - ``n`` -- number of affine coordinates before coning
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The cone in `n+1` coordinates of `x_i-x_j=-1,0,1` for `i<j`.
    Coincident translates are included once.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.catalan(3).num_planes
        10
        sage: library.catalan(3, GF(2)).num_planes
        7
    """
    return _braid_cone(n, base_field, lambda i, j: (-1, 0, 1))


def linial(n, base_field=QQ):
    r"""
    Return the cone of the Linial arrangement.

    INPUT:

    - ``n`` -- number of affine coordinates before coning
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT: The cone in `n+1` coordinates of `x_i-x_j=1` for `i<j`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.linial(3).mat
        [ 0  0  0  1]
        [ 1 -1  0 -1]
        [ 1  0 -1 -1]
        [ 0  1 -1 -1]
    """
    return _braid_cone(n, base_field, lambda i, j: (1,))


def ish(n, base_field=QQ):
    r"""
    Return the cone of the Ish arrangement.

    INPUT:

    - ``n`` -- number of affine coordinates before coning
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The cone of the braid arrangement together with
    `x_1-x_j=k` for `2\leq j\leq n` and `1\leq k<j`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.ish(3)
        sage: A.mat.dimensions(), A.restriction(0).multiplicity
        ((7, 4), [2, 3, 1])
    """
    return _braid_cone(n, base_field, lambda i, j: range(j + 1) if i == 0 else (0,))


SUPPORTED_EXCEPTIONAL_TYPES = ('E6', 'E7', 'E8', 'F4', 'G2', 'H3', 'H4')


def exceptional_coxeter(type_name, base_field=QQ):
    r"""
    Return an exceptional Coxeter arrangement.

    INPUT:

    - ``type_name`` -- one of ``'E6'``, ``'E7'``, ``'E8'``, ``'F4'``,
      ``'G2'``, ``'H3'`` or ``'H4'``, ignoring case
    - ``base_field`` -- coefficient field (default: ``QQ``), ignored for
      types `H_3` and `H_4`

    OUTPUT:

    For types `E,F,G` the normal rows are the positive roots in Sage's
    ambient space representation. For `H_3` and `H_4` the mirrors are
    defined over `\mathbb{Q}(\tau)` with `\tau=(1+\sqrt{5})/2`.

    The two noncrystallographic cases have 15 and 60 mirrors respectively.
    Lattice computations over their number field can be slow.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.exceptional_coxeter('G2').mat.dimensions()
        (6, 3)
        sage: H = library.exceptional_coxeter('h3')
        sage: H.num_planes, H.K.degree()
        (15, 2)
    """
    type_name = type_name.upper()

    if type_name in ('E6', 'E7', 'E8', 'F4', 'G2'):
        from sage.combinat.root_system.root_system import RootSystem

        rs = RootSystem(type_name).ambient_space()
        roots = list(rs.positive_roots())
        rows = [list(r.to_vector()) for r in roots]
        return HyperplaneArrangement(matrix(base_field, rows))

    if type_name not in ('H3', 'H4'):
        raise ValueError(f"Unknown exceptional Coxeter type: {type_name}; "
                         f"supported types are {', '.join(SUPPORTED_EXCEPTIONAL_TYPES)}")

    from sage.rings.number_field.number_field import NumberField
    from sage.rings.real_lazy import RLF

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
    r"""
    Return the Boolean arrangement.

    INPUT:

    - ``n`` -- nonnegative integer, the ambient dimension
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The coordinate hyperplanes `x_1\cdots x_n=0`, free with
    all exponents equal to one.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.boolean(4).degrees()
        [1, 1, 1, 1]
    """
    return HyperplaneArrangement(identity_matrix(base_field, n))


def generic(n, num_planes, base_field=QQ):
    r"""
    Construct a generic central arrangement using random integer rows.

    INPUT:

    - ``n`` -- nonnegative integer, the ambient dimension
    - ``num_planes`` -- nonnegative number of hyperplanes. In dimensions
      zero and one it cannot exceed ``n``.
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    An arrangement over ``base_field`` with ``num_planes`` normal rows.

    ALGORITHM:

    Start with the coordinate vectors and the all-ones vector, truncating
    if needed. Accept a new random integer vector only when it completes
    every set of `n-1` earlier rows to a basis over the rationals. This
    check precedes the change of field, so genericity can be lost in
    positive characteristic.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.generic(3, 4).mat
        [1 0 0]
        [0 1 0]
        [0 0 1]
        [1 1 1]

    TESTS::

        sage: library.generic(1, 2)
        Traceback (most recent call last):
        ...
        ValueError: no such generic central arrangement in this dimension
    """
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
    r"""
    Return the Boolean arrangement with the sum hyperplane added.

    INPUT:

    - ``n`` -- ambient dimension (default: 3)
    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The coordinate arrangement with `x_1+\cdots+x_n=0` added for
    `n>1`. For `n=3` this is the strictly plus-one generated arrangement
    `xyz(x+y+z)=0` in ``logarithmic_vector_fields.ipynb``.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.boolean_plus_diagonal()
        sage: A.degrees(), bool(A.is_spog())
        ([1, 2, 2, 2], True)
        sage: library.boolean_plus_diagonal(1).num_planes
        1
    """
    A = boolean(n, base_field)
    return A.addition([1] * n) if n > 1 else A


def spog_rank3(base_field=QQ):
    r"""
    Return five strictly plus-one generated planes in dimension three.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The arrangement `xyz(x+y+z)(x+y+2z)=0`. Over `\mathbb{Q}` its
    derivation module has four minimal generators and one relation.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.spog_rank3()
        sage: A.degrees(), bool(A.is_spog())
        ([1, 2, 3, 3], True)
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 2],
    ]))


def pog_not_spog(base_field=QQ):
    r"""
    Return a plus-one generated arrangement that fails strictness.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    Seven planes of rank three. The unique relation among the four
    minimal generators has no linear coefficient.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.pog_not_spog()
        sage: A.degrees(), bool(A.is_spog())
        ([1, 4, 4, 4], False)
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
        [3, 1, -2], [3, 1, 0], [-4, -4, -3],
    ]))


def pd1_rank2_syzygies(base_field=QQ):
    r"""
    Return a rank-three example with a rank-two syzygy module.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    Seven planes with five minimal generators of the derivation
    module, of projective dimension one. No four-element sublist
    satisfies the generalized Saito height hypothesis.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.pd1_rank2_syzygies().degrees()
        [1, 4, 4, 5, 5]
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, -2, 0], [2, 1, 1], [0, 1, 0], [2, -1, 2],
        [-1, 0, -1], [-2, 2, 0], [2, 2, -1],
    ]))


def ntf_dim4(base_field=QQ):
    r"""
    Return the ten-plane example in ``close_to_free.ipynb``.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    A free rank-four arrangement with exponents `(1,3,3,3)`.
    Its two-plane deletions include the examples ``[3, 5]`` and ``[2, 9]``
    used to study arrangements close to free in the sense of Chu (2025).

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.ntf_dim4()
        sage: A.degrees()
        [1, 3, 3, 3]
        sage: A.deletion([3, 5]).degrees()
        [1, 3, 3, 3, 3, 3, 3]
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
        [-1, 1, 0, 0], [-1, 0, 1, 0], [0, -1, 1, 0],
        [0, 0, 0, 1], [0, 1, -1, 1], [-1, 1, -1, 1], [0, 0, -1, 1],
    ]))


def ntf_dim4_variant(base_field=QQ):
    r"""
    Return a second ten-plane example for deletion surveys.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    A free arrangement in dimension four with the same exponents as
    :func:`ntf_dim4`. Its deletions give independent examples with more
    than two additional generators.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.ntf_dim4_variant()
        sage: A.mat.dimensions(), A.degrees()
        ((10, 4), [1, 3, 3, 3])
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1],
        [1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1],
        [0, 1, -1, 0], [0, 0, 1, -1], [0, 1, 0, 1],
    ]))


def braid_extended_dim4(base_field=QQ):
    r"""
    Extend the braid arrangement in four coordinates.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    A free arrangement of twelve planes. Add the coordinate planes and
    the planes `x_2-x_3+x_4=0` and `x_1-x_2+x_3-x_4=0` to :func:`braid`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.braid_extended_dim4()
        sage: A.num_planes, A.degrees()
        (12, [1, 3, 4, 4])
    """
    return HyperplaneArrangement(matrix(base_field, [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1],
        [0, 1, -1, 0], [0, 1, 0, -1], [0, 0, 1, -1],
        [0, 1, -1, 1], [1, -1, 1, -1],
    ]))


def disconnected_real_rows(t):
    r"""
    Return the normal rows of a one-parameter family of fifteen planes.

    INPUT:

    - ``t`` -- cross-ratio parameter, a scalar or an indeterminate

    OUTPUT:

    A list of fifteen triples. The incidences force the first twelve
    projective points once the first four are put in standard position.
    Only the last three rows vary.

    See ``disconnected_realizations.ipynb`` for the construction and
    :func:`disconnected_real_pair` for two specializations.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: R.<t> = QQ[]
        sage: M = matrix(R, library.disconnected_real_rows(t))
        sage: M.matrix_from_rows([11, 12, 13]).det()
        t^2 - 5*t + 5
    """
    return [
        (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1),
        (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, -1, 0),
        (0, 2, 1), (1, -1, 1), (1, 5, 4), (1, 5, 5),
        (1, t, 0), (0, 1, t), (1, 0, -t),
    ]


def disconnected_real_pair():
    r"""
    Return two realizations of the same chirotope in different real components.

    OUTPUT:

    The two arrangements from :func:`disconnected_real_rows` at
    `t=4/3` and `t=15/4`, in that order.

    The two roots of `t^2-5t+5` separate the parameters over the reals.
    The lattice has only the identity automorphism, so forgetting the
    labels leaves the two real components distinct.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, B = library.disconnected_real_pair()
        sage: A.lattice_isotopy(B, field='real').status
        'real_wall'
        sage: A.lattice_isotopy(B).isotopic
        True
    """
    return tuple(HyperplaneArrangement(disconnected_real_rows(t))
                 for t in (QQ(4)/3, QQ(15)/4))


_ZIEGLER_FIXED_ROWS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1),
    (2, 1, 1), (2, 3, 1), (2, 3, 4),
)


def ziegler_family_rows(u):
    r"""
    Interpolate the normal rows of :func:`ziegler_pair`.

    INPUT:

    - ``u`` -- a scalar or an indeterminate

    OUTPUT:

    Nine triples giving the first arrangement at `u=5/3` and the second
    at `u=3`, up to row scaling.

    With an indeterminate the rows can be passed to
    :func:`~hyperplane_arrangements.realization.univariate_jump_locus`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: R.<u> = QQ[]
        sage: library.ziegler_family_rows(u)[-2:]
        [(1, 0, u), (2, u + 1, 2*u)]
    """
    return [*_ZIEGLER_FIXED_ROWS, (1, 0, u), (2, u + 1, 2 * u)]


def ziegler_pair(base_field=QQ):
    r"""
    Return Ziegler's pair of arrangements with isomorphic intersection lattices.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    A pair ``(A, B)`` of arrangements of nine projective lines. Each has
    six triple points and eighteen double points. The six triple points
    lie on a smooth conic only for ``B``.

    The Ziegler multirestrictions all have exponents `(3,5)`, whereas
    the degrees of the minimal generators distinguish the arrangements.
    The coordinates follow Schenck and Tohăneanu, *The Orlik-Terao
    algebra and 2-formality*, Example 1.4 (arXiv:0901.0253), also used
    for ``Ziegler1`` and ``Ziegler2`` in Macaulay2.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, B = library.ziegler_pair()
        sage: A.intersection_lattice().is_isomorphic(B.intersection_lattice())
        True
        sage: A.degrees(), B.degrees()
        ([1, 6, 6, 6, 6, 6, 6], [1, 5, 6, 6, 6])
    """
    A = HyperplaneArrangement(matrix(base_field, [*_ZIEGLER_FIXED_ROWS, (3, 0, 5), (3, 4, 5)]))
    B = HyperplaneArrangement(matrix(base_field, [*_ZIEGLER_FIXED_ROWS, (1, 0, 3), (1, 2, 3)]))
    return A, B


def edelman_reiner(base_field=QQ):
    r"""
    Return the Edelman--Reiner counterexample to Orlik's conjecture.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    A free arrangement of 21 hyperplanes in dimension five admitting a
    nonfree restriction. Computing its restrictions can be expensive.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.edelman_reiner().mat.dimensions()
        (21, 5)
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
    r"""
    Return four generic planes with explicit logarithmic derivations.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The pair ``(A, G)`` with `Q(A)=xyz(x+y+z)` as in
    :func:`boolean_plus_diagonal` and the candidate list

    .. MATH::

        G=(\theta_E,xy(\partial_x-\partial_y),yz(\partial_y-\partial_z),
           xz(\partial_x-\partial_z)).

    The signed cofactors give the relation
    `zG_1+xG_2-yG_3=0` with zero-based indices. The coefficient of
    `G_0` vanishes despite its positive expected degree. The scaled
    minor ideal is the maximal homogeneous ideal of height three, so
    the criterion certifies a minimal generating list.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.four_generic_planes()
        sage: test = A.saito(G)
        sage: test.cofactors()
        [0, x2, x0, -x1]
        sage: test.generates(), test.scaled_minor_ideal_height()
        (True, 3)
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
    r"""
    Return a redundant generating list for the Boolean arrangement.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The pair ``(A, G)`` for the three coordinate planes with
    `G=(x\partial_x,y\partial_y,z\partial_z,\theta_E)`. The first
    three generators form a basis and the scaled minor ideal is the
    unit ideal.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.boolean_redundant_list()
        sage: A.saito(G).scaled_minor_ideal().is_one()
        True
        sage: A.saito(G[:-1]).generates()
        True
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
    r"""
    Return five candidates spanning a proper nonreflexive submodule.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The pair ``(A, G)`` for the three coordinate planes. With
    `\theta_i=x_i\partial_{x_i}` the list is
    `G=(x\theta_1,y\theta_1,z\theta_1,\theta_2,\theta_3)`.

    The three nonzero maximal minors are `x_i Q(A)` up to sign, so
    the scaled minor ideal is `\mathfrak m=(x,y,z)`. The quotient
    `D(A)/SG` is `S/\mathfrak m` as an ungraded module. The rank-two
    syzygy module needs three Koszul generators. This illustrates why
    height alone cannot certify generation with more than one extra
    candidate.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.boolean_non_reflexive_list()
        sage: test = A.saito(G)
        sage: test.scaled_minor_ideal_height(), test.generates()
        (3, False)
        sage: test.syzygy_matrix().nrows()
        3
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
    r"""
    Return a free arrangement with a prescribed scaled minor ideal.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The pair ``(A, G)`` with `Q(A)=xyz(x+y)`. Given the basis
    `\eta_1=x\partial_x+y\partial_y`, `\eta_2=xy(\partial_x-\partial_y)`,
    `\eta_3=z\partial_z`, the list is
    `G=(\eta_1,\eta_2,x\eta_3,y\eta_3,z\eta_3)`.

    The nonzero maximal minors are `xQ,yQ,zQ` up to sign. Thus
    `I_A(G)=\mathfrak m^{(\ell-2)k}` with `\ell=3` and `k=1`.
    The forms `x,y,x+y` are dependent and the list spans a proper
    submodule, so any converse using this ideal to detect genericity
    must require generation.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, G = library.free_with_artificial_power()
        sage: A.degrees()
        [1, 1, 2]
        sage: A.saito(G).scaled_minor_ideal() == A.S.ideal(A.v)
        True
        sage: A.saito(G).generates()
        False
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
    r"""
    Return a product for which the global height bound fails.

    INPUT:

    - ``base_field`` -- coefficient field (default: ``QQ``)

    OUTPUT:

    The product `A_3\times A_4` in dimension seven, where `A_i` is
    :func:`boolean_plus_diagonal` in dimension `i`.

    The two components of the nonfree locus have codimensions three
    and four and local projective dimensions one and two respectively.
    The local bound is attained on each component, whereas a generating
    list satisfies `\operatorname{ht} I_A(G)=3<4` globally. See
    :meth:`~hyperplane_arrangements.saito.SaitoCriterion.local_height_pd_report`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.global_height_pd_failure()
        sage: A.mat.dimensions()
        (9, 7)
    """
    A3 = boolean_plus_diagonal(3, base_field=base_field)
    A4 = boolean_plus_diagonal(4, base_field=base_field)
    return A3.product(A4)


# ---------------------------------------------------------------------------
# Complex reflection arrangements and Terao / Generalized-Terao benchmarks.
# ---------------------------------------------------------------------------


def _norm_first_one(vec, K):
    for c in vec:
        if c != 0:
            inv = ~c
            return tuple(K(x) * inv for x in vec)
    raise ValueError('zero normal vector')


def _finite_matrix_group(gens, I):
    def key(M):
        for c in M.list():
            if c != 0:
                inv = ~c
                return tuple(x * inv for x in M.list())
        raise ValueError('zero matrix')

    seen = {key(I): I}
    queue = [I]
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = cur * g
            k = key(nxt)
            if k not in seen:
                seen[k] = nxt
                queue.append(nxt)
    return list(seen.values())


def monomial(r, p=1, n=3, base_field=None):
    r"""
    Return the imprimitive reflection arrangement of `G(r,p,n)`.

    INPUT:

    - ``r`` -- positive integer, the order of the root of unity
    - ``p`` -- positive divisor of ``r`` (default: 1)
    - ``n`` -- positive ambient dimension (default: 3)
    - ``base_field`` -- (default: ``None``) a field containing a primitive
      `r`-th root of unity. By default use ``QQ`` for `r` at most two
      and ``CyclotomicField(r)`` otherwise.

    OUTPUT:

    The mirrors `x_i-\zeta_r^k x_j=0` for `i<j`, `0\leq k<r`, together
    with the coordinate hyperplanes when `p<r`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.monomial(3, 1).num_planes
        12
        sage: library.monomial(3, 3).num_planes
        9

    TESTS::

        sage: library.monomial(3, 2)
        Traceback (most recent call last):
        ...
        ValueError: require r >= 1, p >= 1, n >= 1, and p dividing r
    """
    from sage.misc.functional import cyclotomic_polynomial
    from sage.rings.number_field.number_field import CyclotomicField

    r, p, n = index(r), index(p), index(n)
    if r < 1 or p < 1 or n < 1 or r % p != 0:
        raise ValueError('require r >= 1, p >= 1, n >= 1, and p dividing r')
    if base_field is None:
        K = QQ if r <= 2 else CyclotomicField(r)
    else:
        K = base_field
    if r == 1:
        zeta = K.one()
    elif r == 2:
        zeta = -K.one()
    elif base_field is None:
        zeta = K.gen()
    else:
        poly = cyclotomic_polynomial(r).change_ring(K)
        roots = poly.roots(multiplicities=False)
        if not roots:
            raise ValueError(f'base_field does not contain a primitive {r}-th root of unity')
        zeta = roots[0]

    rows = []
    if p < r:
        for i in range(n):
            row = [K.zero()] * n
            row[i] = K.one()
            rows.append(row)
    for i in range(n):
        for j in range(i + 1, n):
            power = K.one()
            for _ in range(r):
                row = [K.zero()] * n
                row[i] = K.one()
                row[j] = -power
                rows.append(row)
                power *= zeta
    return HyperplaneArrangement(matrix(K, len(rows), n, rows))


def hessian(*, extended=False):
    r"""
    Return the Hessian reflection arrangement or its extension.

    INPUT:

    - ``extended`` -- boolean (default: ``False``), whether to use `G_{26}`

    OUTPUT:

    Over ``CyclotomicField(3)``, the 12 mirrors of `G_{25}` with exponents
    `(1,4,7)`, or the 21 mirrors of `G_{26}` with exponents `(1,7,13)`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: library.hessian().num_planes
        12
        sage: library.hessian(extended=True).num_planes
        21
    """
    from sage.rings.number_field.number_field import CyclotomicField

    K = CyclotomicField(3)
    w = K.gen()
    rows = [(K(1), K(0), K(0)), (K(0), K(1), K(0)), (K(0), K(0), K(1))]
    rows.extend((K(1), w ** a, w ** b) for a in range(3) for b in range(3))
    if extended:
        rows.extend((K(1), -(w ** a), K(0)) for a in range(3))
        rows.extend((K(0), K(1), -(w ** a)) for a in range(3))
        rows.extend((-(w ** a), K(0), K(1)) for a in range(3))
    return HyperplaneArrangement(matrix(K, len(rows), 3, rows))


def klein_g24():
    r"""
    Return the Klein reflection arrangement `G_{24}`.

    OUTPUT:

    An arrangement of 21 mirrors over `\mathbb{Q}(\sqrt{-7})` with
    exponents `(1,9,11)`. There are 28 rank-two flats of multiplicity
    three and 21 of multiplicity four.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.klein_g24()
        sage: A.mat.dimensions(), A.K.degree()
        ((21, 3), 2)
    """
    from sage.rings.number_field.number_field import NumberField

    x = PolynomialRing(QQ, 'x').gen()
    K = NumberField(x ** 2 + x + 2, 'al')
    al = K.gen()
    base = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    ]
    rows = {_norm_first_one(r, K) for r in base}
    for pos in range(3):
        rem = [i for i in range(3) if i != pos]
        for s1 in (1, -1):
            for s2 in (1, -1):
                entry = [K.zero(), K.zero(), K.zero()]
                entry[rem[0]] = K.one()
                entry[rem[1]] = K(s1)
                entry[pos] = K(s2) * al
                rows.add(_norm_first_one(entry, K))
    return HyperplaneArrangement(matrix(K, sorted(rows)))


def wiman_g27():
    r"""
    Return the Wiman reflection arrangement `G_{27}`.

    OUTPUT:

    The 45 mirrors over `\mathbb{Q}(\sqrt{-3},\sqrt{5})` of the
    projective group `A_6` of order 360. The arrangement is free
    with exponents `(1,19,25)` and `c_2=475`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.wiman_g27()
        sage: A.mat.dimensions(), A.K.degree()
        ((45, 3), 4)
    """
    from sage.rings.number_field.number_field import NumberField

    x = PolynomialRing(QQ, 'x').gen()
    K_rel = NumberField([x ** 2 + 3, x ** 2 - 5], ['s3', 's5'])
    K = K_rel.absolute_field('g')
    from_rel = K.structure()[1]
    s3 = from_rel(K_rel.gens()[0])
    s5 = from_rel(K_rel.gens()[1])
    w = (-1 + s3) / 2
    w2 = (-1 - s3) / 2
    tau = (1 + s5) / 2
    itau = tau - 1
    conj = next(f for f in K.automorphisms() if f(s3) == -s3 and f(s5) == s5)

    I3 = matrix.identity(K, 3)

    def unitary_reflection(v):
        denom = sum(conj(c) * c for c in v)
        outer = matrix(K, 3, 3, [[2 * v[i] * conj(v[j]) / denom for j in range(3)] for i in range(3)])
        return I3 - outer

    gens = [
        unitary_reflection([K.one(), K.zero(), K.zero()]),
        unitary_reflection([K.zero(), K.one(), K.zero()]),
        unitary_reflection([K.zero(), K.zero(), K.one()]),
        unitary_reflection([tau, itau, K.one()]),
        unitary_reflection([itau, w * tau, w2]),
    ]
    group = _finite_matrix_group(gens, I3)
    e0 = vector(K, [1, 0, 0])
    mirrors = sorted({_norm_first_one(list(M * e0), K) for M in group})
    return HyperplaneArrangement(matrix(K, mirrors))


def tsujie_t27(base_field=None, psi=None):
    r"""
    Return Tsujie's arrangement of 27 planes in nine cyclic orbits.

    INPUT:

    - ``base_field`` -- (default: ``None``) field containing a root of
      `t^3-t^2-1`. If omitted, use the parent of ``psi`` when given.
      With neither argument, adjoin a root to `\mathbb{Q}`.
    - ``psi`` -- (default: ``None``) a root of `t^3-t^2-1`. If omitted,
      take a root in the specified field.

    OUTPUT:

    The arrangement obtained from nine three-element orbits under
    `(x,y,z)\mapsto(y,z,\psi x)` (arXiv:2611.35004).

    The default realization is free with exponents `(1,13,13)`.
    The counts of flats of multiplicities `2,3,4,7` are `63,30,12,6`,
    respectively. See also :func:`tsujie_terao_pair`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A = library.tsujie_t27()
        sage: A.num_planes, A.K.degree()
        (27, 3)
    """
    from sage.rings.number_field.number_field import NumberField

    if psi is None:
        if base_field is None:
            t = PolynomialRing(QQ, 't').gen()
            K = NumberField(t ** 3 - t ** 2 - 1, 'psi')
            psi = K.gen()
        else:
            K = base_field
            t = PolynomialRing(K, 't').gen()
            roots = (t ** 3 - t ** 2 - 1).roots(multiplicities=False)
            if not roots:
                raise ValueError('base_field does not contain a root of t^3 - t^2 - 1')
            psi = roots[0]
    else:
        K = psi.parent() if base_field is None else base_field
        psi = K(psi)
        if psi ** 3 - psi ** 2 - 1 != 0:
            raise ValueError('psi must satisfy psi^3 - psi^2 - 1 == 0')

    p = psi
    p2, p3, p4 = p ** 2, p ** 3, p ** 4
    one, zero = K.one(), K.zero()
    rows = [
        # Orbit 0
        (one, zero, zero), (zero, one, zero), (zero, zero, one),
        # Orbit 1
        (one, -one, zero), (zero, one, -one), (-p, zero, one),
        # Orbit 2
        (one, zero, -one), (-p, one, zero), (zero, -p, one),
        # Orbit 3
        (one, -one, one), (p, one, -one), (-p, p, one),
        # Orbit 4
        (one, -p2, one), (p, one, -p2), (-p3, p, one),
        # Orbit 5
        (one, -p2, p2), (p3, one, -p2), (-p3, p3, one),
        # Orbit 6
        (one, p, -p), (-p2, one, p), (p2, -p2, one),
        # Orbit 7
        (one, p, -p3), (-p4, one, p), (p2, -p4, one),
        # Orbit 8
        (one, p3, -p3), (-p4, one, p3), (p4, -p4, one),
    ]
    return HyperplaneArrangement(matrix(K, len(rows), 3, rows))


def tsujie_terao_pair():
    r"""
    Return Tsujie's pair over a field with 121 elements.

    OUTPUT:

    A pair ``(A, B)`` obtained from :func:`tsujie_t27` with parameters
    `s` and `5` in `\mathbb{F}_{11}[s]/(s^2+4s+9)`, respectively.

    The intersection lattices are isomorphic. The first arrangement is
    free with exponents `(1,13,13)` and the second is nonfree with
    `\operatorname{mdr}(B)=11`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, B = library.tsujie_terao_pair()
        sage: A.K.cardinality(), A.num_planes, B.num_planes
        (121, 27, 27)
    """
    from sage.rings.finite_rings.finite_field_constructor import GF

    s11 = PolynomialRing(GF(11), 's').gen()
    F121 = GF(121, 's', modulus=s11 ** 2 + 4 * s11 + 9)
    s = F121.gen()
    return tsujie_t27(F121, s), tsujie_t27(F121, F121(5))


def anghel_stan_gst_pair():
    r"""
    Return the Anghel--Anghel--Stan pair in characteristic zero.

    OUTPUT:

    A pair ``(A, B)`` of 21-plane arrangements over ``CyclotomicField(8)``
    corresponding to `\tau=-1` and `\tau=16` in arXiv:2612.11666.

    The two lattices are isomorphic and have `54,24,3` rank-two flats
    of multiplicities `2,3,8` respectively. The minimal relation degrees
    are `9` and `11`.

    EXAMPLES::

        sage: from hyperplane_arrangements import library
        sage: A, B = library.anghel_stan_gst_pair()
        sage: A.num_planes, B.num_planes, A.K == B.K
        (21, 21, True)
    """
    from sage.rings.number_field.number_field import CyclotomicField

    K = CyclotomicField(8)
    z8 = K.gen()
    I = z8 ** 2
    one, zero = K.one(), K.zero()

    def build_rows(roots2, roots4):
        rows = [(one, zero, zero), (zero, one, zero), (zero, zero, one)]
        rows.extend((one, r, zero) for r in roots2)
        rows.extend((one, r, zero) for r in roots4)
        rows.extend([(zero, one, one), (zero, one, -one)])
        rows.extend((zero, r, one) for r in roots4)
        rows.extend([(one, zero, one), (one, zero, -one)])
        rows.extend((one, zero, r) for r in roots4)
        return HyperplaneArrangement(matrix(K, len(rows), 3, rows))

    A = build_rows([I, -I], [z8, z8 ** 3, z8 ** 5, z8 ** 7])
    B = build_rows([K(4), K(-4)], [K(2) * (I ** k) for k in range(4)])
    return A, B
