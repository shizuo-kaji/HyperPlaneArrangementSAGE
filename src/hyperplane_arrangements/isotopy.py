r"""
Real and complex lattice isotopies

An isotopy joins two arrangements through arrangements with the same
marked intersection lattice. The configuration of four lines below
requires a complex detour if we keep the given order of the rows.

EXAMPLES::

    sage: from hyperplane_arrangements import RealizationSpace, lattice_isotopy
    sage: S = RealizationSpace(matroids.Uniform(2, 4))
    sage: A, B = S.specialize(-1), S.specialize(2)
    sage: lattice_isotopy(A, B, field='real').status
    'opposite_signs'
    sage: lattice_isotopy(A, B).path.height
    1

For a prescribed family of normal rows, see
:class:`~hyperplane_arrangements.lattice_family.LatticeFamily`.
"""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from itertools import combinations
from operator import index

from sage.matrix.constructor import matrix
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA, QQbar
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .arrangement import HyperplaneArrangement
from .lattice_family import _detour_height, _hits_root, _parameter_at
from .lattice_realization import RealizationSpace, _evaluation, _isomorphisms


def _row_order(permutation, n):
    labels = tuple(range(n))
    if permutation is None:
        return labels
    if isinstance(permutation, Mapping):
        if set(permutation) != set(labels):
            raise ValueError("permutation must map each source row to a target row")
        permutation = [permutation[i] for i in labels]
    try:
        order = tuple(index(i) for i in permutation)
    except TypeError as exc:
        raise ValueError("permutation must contain row indices or be 'auto'") from exc
    if tuple(sorted(order)) != labels:
        raise ValueError("permutation must list each target row exactly once")
    return order


def _common_field(A, B, field):
    if field not in ("real", "complex"):
        raise ValueError("field must be 'real' or 'complex'")
    if A.K == B.K == QQ:
        return QQ
    K = AA if field == "real" else QQbar
    for source in (A.K, B.K):
        if not source.is_exact() or not K.has_coerce_map_from(source):
            raise ValueError(f"provide exact coefficients with a {field} algebraic embedding")
    return K


def _complete_frame(rows):
    """Complete a full row rank matrix to an invertible square matrix."""
    if rows.is_square():
        return rows
    basis = matrix.identity(rows.base_ring(), rows.ncols())
    return rows.stack(basis.matrix_from_rows(rows.nonpivots()))


def _real_operations(start, end):
    """Factor end * start^-1 into elementary moves connected to the identity.

    Clear columns by additions without row swaps, then scale by positive
    numbers. Each remaining pair of minus signs is a half-turn. Recording
    inverses in reverse order gives a path starting at the identity.
    """
    change = end * start.inverse()
    n = change.nrows()
    inverse = []

    def shear(i, j, factor):
        change.add_multiple_of_row(i, j, factor)
        inverse.append(("shear", i, j, -factor))

    for j in range(n):
        if not change[j, j]:
            i = next(i for i in range(j+1, n) if change[i, j])
            shear(j, i, 1)
        for i in range(n):
            if i != j and change[i, j]:
                shear(i, j, -change[i, j] / change[j, j])
    minus = []
    for i in range(n):
        value = change[i, i]
        if value < 0:
            minus.append(i)
        if abs(value) != 1:
            inverse.append(("scale", i, i, abs(value)))
    if len(minus) % 2:
        raise ArithmeticError("inconsistent real frame orientations")
    for i, j in zip(minus[::2], minus[1::2]):
        inverse.append(("rotate", i, j, 0))
    return tuple(reversed(inverse))


def _real_lift(frame, operations, s, field):
    result = copy(frame.change_ring(field))
    for kind, i, j, factor in operations:
        if kind == "shear":
            result.add_multiple_of_row(i, j, s*factor)
        elif kind == "scale":
            result.rescale_row(i, 1+s*(factor-1))
        else:
            # The determinant is (1-2s)^2 + (4s(1-s))^2 > 0.
            a, b = 1-2*s, 4*s*(1-s)
            x, y = result.row(i), result.row(j)
            result.set_row(i, a*x - b*y)
            result.set_row(j, b*x + a*y)
    return result


@dataclass(frozen=True, repr=False)
class LatticeIsotopy(SageObject):
    r"""
    A certified path of ordered hyperplanes.

    Obtain a path from the ``path`` attribute of a successful
    :func:`lattice_isotopy` result. The tuples ``start`` and ``end``
    are points of the normalized chart ``space``. The path lifts these
    points to the original ambient coordinates. If ``via`` is a tuple,
    the real path visits this intermediate chart point at time `1/2`.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: S = RealizationSpace(matroids.Uniform(2, 4))
        sage: P = S.specialize(-1).lattice_isotopy(S.specialize(2)).path
        sage: P.start, P.end, P.permutation
        ((-1,), (2,), (0, 1, 2, 3))
        sage: S.coordinates(P.at(1)) == P.end
        True
    """

    field: str
    height: int
    permutation: tuple
    space: RealizationSpace
    start: tuple
    end: tuple
    _left: object
    _right: object
    _operations: tuple
    via: tuple | None = None

    def _repr_(self):
        r"""
        Return a string representation of this isotopy.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: A = RealizationSpace(matroids.Uniform(2, 3)).specialize()
            sage: A.lattice_isotopy(A, field='real').path
            Lattice isotopy over the real numbers (3 hyperplanes, height=0, via=None)
        """
        return (f"Lattice isotopy over the {self.field} numbers "
                f"({len(self.permutation)} hyperplanes, height={self.height}, via={self.via})")

    def parameter_at(self, s):
        r"""
        Return the interpolation parameter at time ``s``.

        INPUT:

        - ``s`` -- a real algebraic number in `[0,1]`

        OUTPUT:

        The exact number `s+ihs(1-s)`, where `h` is ``self.height``.
        Real paths have `h=0`.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: P = S.specialize(-1).lattice_isotopy(S.specialize(2)).path
            sage: P.parameter_at(1/2) == 1/2 + QQbar.gen()/4
            True
        """
        return _parameter_at(QQ.zero(), QQ.one(), self.height, s)

    def at(self, s):
        r"""
        Evaluate the path in the original ambient space.

        INPUT:

        - ``s`` -- a real algebraic number in `[0,1]`

        OUTPUT:

        An arrangement in source row order. Row `i` ends at the target
        hyperplane ``self.permutation[i]``. Either endpoint may use
        nonzero scalar multiples of the original normal vectors.

        EXAMPLES::

            sage: from hyperplane_arrangements import RealizationSpace
            sage: S = RealizationSpace(matroids.Uniform(2, 4))
            sage: P = S.specialize(2).lattice_isotopy(S.specialize(3), field='real').path
            sage: S.coordinates(P.at(1/2))
            (5/2,)

        TESTS::

            sage: P.at(-1)
            Traceback (most recent call last):
            ...
            ValueError: path time must be real and in [0, 1]
        """
        t = self.parameter_at(s)
        K = self._left.base_ring()
        if t.imag() or K == QQbar:
            K = QQbar
        elif t.parent() == AA:
            K = AA
        t = K(t)
        start, end, u = self.start, self.end, t
        if self.via is not None:
            if 2*t <= 1:
                end, u = self.via, 2*t
            else:
                start, u = self.via, 2*t-1
        point = tuple(x + u*(y-x) for x, y in zip(start, end))
        _, evaluate = self.space._point(point, K)
        rows = matrix(K, len(self.space.labels), self.space.rank,
                      [evaluate(f) for f in self.space.normals.list()])
        if self.field == "real":
            lift = _real_lift(self._left, self._operations, t, K)
        else:
            lift = self._left.change_ring(K) + t*(self._right - self._left)
        return HyperplaneArrangement(rows * lift.matrix_from_rows(range(self.space.rank)))


@dataclass(frozen=True)
class IsotopyResult:
    r"""
    The outcome of :func:`lattice_isotopy`.

    The attribute ``isotopic`` is ``True`` for a certified path,
    ``False`` for a proof of nonexistence, and ``None`` if undecided.
    The string ``status`` identifies the reason. Inspect ``path`` on
    success and ``obstruction`` for a witness polynomial when available.
    The attribute ``tried`` counts the correspondences tested.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace
        sage: S = RealizationSpace(matroids.Uniform(2, 4))
        sage: A, B = S.specialize(-1), S.specialize(2)
        sage: result = A.lattice_isotopy(B, field='real')
        sage: result.isotopic, result.status, result.obstruction
        (False, 'opposite_signs', u0)
        sage: result.path is None
        True
    """

    isotopic: bool | None
    status: str
    permutation: tuple | None
    path: LatticeIsotopy | None = None
    obstruction: object = None
    tried: int = 1


def lattice_isotopy(A, B, *, field="complex", permutation=None, basis=None,
                    max_minors=100_000, max_permutations=256, max_bends=16):
    r"""
    Test for a lattice isotopy and construct a path when possible.

    INPUT:

    - ``A``, ``B`` -- central arrangements of the same ambient dimension
      with exact rational or embedded algebraic coefficients.
      Multiplicities are ignored.

    - ``field`` -- ``'complex'`` (default) or ``'real'``

    - ``permutation`` -- (default: ``None``, the identity) a sequence or
      dictionary sending source positions to target positions. Use
      ``'auto'`` to search over isomorphisms of the intersection lattices.

    - ``basis`` -- (default: ``None``) an ordered basis of source row
      indices for the realization chart, chosen automatically if omitted

    - ``max_minors`` -- (default: 100000) bound on the number of maximal
      row minors in the chart

    - ``max_permutations`` -- (default: 256) maximum number of
      correspondences to test in automatic mode

    - ``max_bends`` -- (default: 16) maximum number of intermediate
      points to try for a real path with two segments

    OUTPUT:

    An :class:`IsotopyResult`. With automatic relabeling a negative
    answer requires ruling out all correspondences. Reaching the search
    limit with untested isomorphisms leaves the question open.

    ALGORITHM:

    Interpolate in the normalized chart. Check the incidence identities
    and avoid the zeros of forbidden minors by a complex detour or a
    real path with at most one bend. Lift the path through invertible
    frames. Failure to interpolate alone gives no obstruction.

    EXAMPLES::

        sage: from hyperplane_arrangements import RealizationSpace, lattice_isotopy
        sage: S = RealizationSpace(matroids.Uniform(2, 4))
        sage: A, B = S.specialize(-1), S.specialize(2)
        sage: lattice_isotopy(A, B).status
        'certified'
        sage: lattice_isotopy(A, B, field='real').isotopic
        False
        sage: lattice_isotopy(A, B, field='real', permutation='auto').isotopic
        True

    Limiting the search to the identity gives an undecided result::

        sage: r = lattice_isotopy(A, B, field='real', permutation='auto',
        ....:                     max_permutations=1)
        sage: r.isotopic is None, r.status
        (True, 'permutation_limit')
    """
    K = _common_field(A, B, field)
    auto = isinstance(permutation, str) and permutation == "auto"
    order = None if auto else _row_order(permutation, A.num_planes)
    max_bends = index(max_bends)
    if max_bends < 0:
        raise ValueError("max_bends must be nonnegative")
    if auto and index(max_permutations) < 1:
        raise ValueError("max_permutations must be positive")
    if A.n != B.n:
        raise ValueError("the ambient dimensions must agree")
    if A.num_planes != B.num_planes or A.mat.rank() != B.mat.rank():
        return IsotopyResult(False, "different_lattice", order, tried=0)
    space = RealizationSpace(A, basis=basis, max_minors=max_minors)
    p, left, _ = space._normalize(A.mat.change_ring(K))
    left = _complete_frame(left)
    if not auto:
        return _marked_isotopy(space, p, left, B, order, field, max_bends)
    tried = 0
    unknown = False
    M = B._row_matroid()
    other = [subset for subset in combinations(range(B.num_planes), space.rank)
             if not M.is_basis(subset)]
    for order in _isomorphisms(space, other):
        if tried == max_permutations:
            return IsotopyResult(None, "permutation_limit", None, tried=tried)
        tried += 1
        result = _marked_isotopy(space, p, left, B, order, field, max_bends)
        if result.isotopic:
            return replace(result, tried=tried)
        if result.status == "different_lattice":
            raise ArithmeticError("lattice correspondence failed the realization check")
        unknown |= result.isotopic is None
    if unknown:
        return IsotopyResult(None, "inconclusive", None, tried=tried)
    status = "all_obstructed" if tried else "different_lattice"
    return IsotopyResult(False, status, None, tried=tried)


def _restriction(space, R, p, q):
    if not p:
        return lambda f: R(f.constant_coefficient())
    return space.ring.hom([x + R.gen()*(y-x) for x, y in zip(p, q)], R)


def _real_bend(space, R, p, q, limit):
    """Try corners of the coordinate box, testing both entire segments."""
    def regular(a, b):
        restrict = _restriction(space, R, a, b)
        if any(restrict(f) for f in space.equations):
            return False
        return all(not _hits_root(restrict(g), QQ.zero(), QQ.one(), 0)
                   for g in space.open_conditions)

    changing = [i for i, (a, b) in enumerate(zip(p, q)) if a != b]
    for size in range(1, len(changing)):
        for subset in combinations(changing, size):
            if not limit:
                return None
            limit -= 1
            mid = tuple(b if i in subset else a for i, (a, b) in enumerate(zip(p, q)))
            if (all(g(*mid) for g in space.open_conditions)
                    and regular(p, mid) and regular(mid, q)):
                return mid
    return None


def _marked_isotopy(space, p, left, B, order, field, max_bends):
    K = left.base_ring()
    try:
        q, right, _ = space._normalize(B.mat.matrix_from_rows(order).change_ring(K))
    except ValueError:
        return IsotopyResult(False, "different_lattice", order)
    right = _complete_frame(right)
    if field == "real":
        if left.det() * right.det() < 0:
            # Changing all frame rows of a support component by one scalar
            # preserves its projective rows. With no unused ambient direction
            # and only even components, the orientation is intrinsic.
            if B.n > space.rank:
                flip = (space.rank,)
            else:
                flip = next((c for c in space._components if len(c) % 2), None)
            if flip is None:
                return IsotopyResult(False, "opposite_orientation", order)
            for j in flip:
                right.rescale_row(j, -1)
        _, at_p = _evaluation(space.ring, p, K)
        _, at_q = _evaluation(space.ring, q, K)
        for f in space.open_conditions:
            if at_p(f)*at_q(f) < 0:
                return IsotopyResult(False, "opposite_signs", order, obstruction=f)

    R = PolynomialRing(K, "t")
    restrict = _restriction(space, R, p, q)
    failed = [f for f in space.equations if restrict(f)]
    if failed:
        # Check all equations before reporting a failed interpolation.
        for f in failed:
            if len(f.variables()) == 1:
                return IsotopyResult(False, "discrete_coordinate", order, obstruction=f)
        if not space.tangent_dimension(p, field=K) or not space.tangent_dimension(q, field=K):
            return IsotopyResult(False, "isolated_endpoint", order)
        if field == "complex":
            return IsotopyResult(None, "nonlinear_incidence", order, obstruction=failed[0])
    forbidden = [restrict(f) for f in space.open_conditions]
    operations = ()
    via = None
    if field == "complex":
        # The same parameter can avoid zeros of the lift determinant too.
        forbidden.append((left.change_ring(R) + R.gen()*(right-left)).det())
    else:
        operations = _real_operations(left, right)
    height = None if failed else _detour_height(forbidden, QQ.zero(), QQ.one(), field)
    if height is None:
        # A forbidden univariate value separates all paths by continuity,
        # even if two roots lie between endpoints with the same sign.
        for f, g in zip(space.open_conditions, forbidden):
            if len(f.variables()) == 1 and _hits_root(g, QQ.zero(), QQ.one(), 0):
                return IsotopyResult(False, "real_wall", order, obstruction=f)
        via = _real_bend(space, R, p, q, max_bends)
        if via is None:
            if failed:
                return IsotopyResult(None, "nonlinear_incidence", order, obstruction=failed[0])
            return IsotopyResult(None, "blocked_segment", order)
        height = 0
    left.set_immutable()
    right.set_immutable()
    path = LatticeIsotopy(field, height, order, space, p, q, left, right, operations, via)
    return IsotopyResult(True, "certified", order, path=path)
