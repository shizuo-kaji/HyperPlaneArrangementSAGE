"""Convert affine equations a·x=c to Sage arrangements using one coordinate convention."""
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from sage.matrix.constructor import matrix
from sage.rings.rational_field import QQ

from .utils import _normal_key, remove_duplicate_planes

if TYPE_CHECKING:
    from .arrangement import HyperplaneArrangement
    from .minimal_region_nd import OffsetSearch, SolutionND


@dataclass(frozen=True)
class RestrictionSearchResult:
    r"""
    A realized configuration, its cone, and comparison with the input.

    ``matches_input`` is just a comparison of counts. With an offset-space
    search, ``is_minimal`` records a proved answer for the original cone,
    or None when the bounds do not decide that question.

    INPUT:

    - ``solution`` -- an affine arrangement with its chamber count

    - ``cone`` -- the central arrangement obtained by homogenization

    - ``matches_input`` -- whether chamber counts agree

    - ``certificate`` -- optional result of the exact offset search (default:
      ``None``)

    - ``is_minimal`` -- optional decision on minimality of the input (default:
      ``None``)

    EXAMPLES::

        sage: from hyperplane_arrangements import HyperplaneArrangement
        sage: A = HyperplaneArrangement.cone([(1,0),(0,1)], [[1],[0]])
        sage: r = A.search_restriction(method="exact")
        sage: r.matches_input, r.is_minimal
        (True, True)
    """
    solution: 'SolutionND'
    cone: 'HyperplaneArrangement'
    matches_input: bool
    certificate: 'OffsetSearch | None' = None
    is_minimal: bool | None = None


def _equations(normals, offsets_by_dir, field, *, dimension=None):
    """Distinct rows (a, -c), preserving the input order and ambient dimension."""
    def coefficient(value):
        if isinstance(value, Fraction):
            from .chambers import as_fraction
            value = as_fraction(value)
        return field(value)

    width = normals.ncols() if hasattr(normals, 'ncols') else None
    normals = [tuple(coefficient(a) for a in row) for row in normals]
    groups = list(offsets_by_dir)
    if len(normals) != len(groups):
        raise ValueError('normals and offsets must have the same length')
    if width is None:
        width = len(normals[0]) if normals else (dimension or 0)
    if dimension is not None and width != dimension:
        raise ValueError(f'expected normals of dimension {dimension}')

    rows, seen = [], set()
    for normal, offsets in zip(normals, groups):
        if len(normal) != width or not any(normal):
            raise ValueError('normals must be nonzero vectors of the same dimension')
        for offset in offsets:
            row = (*normal, -coefficient(offset))
            key = _normal_key(row)
            if key not in seen:
                seen.add(key)
                rows.append(row)
    return matrix(field, len(rows), width + 1, rows)


def to_sage_affine(normals, offsets_by_dir, *, base_field=QQ):
    r"""
    Native Sage affine arrangement for the equations a·x=c.

    INPUT:

    - ``normals`` -- sequence of nonzero normals

    - ``offsets_by_dir`` -- one sequence of offsets per supplied direction

    - ``base_field`` -- coefficient field (default: the rationals)

    EXAMPLES::

        sage: from hyperplane_arrangements.affine import to_sage_affine
        sage: A = to_sage_affine([(1,0),(0,1)], [[0,1],[0]])
        sage: A.n_regions()
        6
    """
    from sage.geometry.hyperplane_arrangement.arrangement import HyperplaneArrangements
    rows = _equations(normals, offsets_by_dir, base_field)
    parent = HyperplaneArrangements(base_field, tuple(f'x{i}' for i in range(rows.ncols() - 1)))
    variables = parent.gens()
    return parent([row[-1] + sum(a*x for a, x in zip(row[:-1], variables))
                   for row in rows]) if rows.nrows() else parent()


def yoshinaga_multi_bound(normals, offsets_by_dir, *, base_field=QQ):
    r"""
    Yoshinaga's chamber bound from the exponents of the planar multirestriction.

    INPUT:

    - ``normals`` -- sequence of nonzero normals

    - ``offsets_by_dir`` -- one sequence of offsets per supplied direction

    - ``base_field`` -- coefficient field (default: the rationals)

    OUTPUT: Product of the two multirestriction exponents incremented by one.

    EXAMPLES::

        sage: from hyperplane_arrangements.affine import yoshinaga_multi_bound
        sage: yoshinaga_multi_bound([(1,0),(0,1)], [[0,1],[0]])
        6
    """
    from .arrangement import HyperplaneArrangement
    rows = _equations(normals, offsets_by_dir, base_field, dimension=2)
    directions, counts = remove_duplicate_planes(rows[:, :2])
    arrangement = HyperplaneArrangement(directions, multiplicity=counts)
    d1, d2 = arrangement.degrees(weighted=True)
    return int((1 + d1) * (1 + d2))
