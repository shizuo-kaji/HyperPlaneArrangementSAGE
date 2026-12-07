"""Convert affine equations a·x=c to Sage arrangements using one coordinate convention."""
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from sage.matrix.constructor import matrix
from sage.rings.rational_field import QQ

from .utils import _normal_key, remove_duplicate_planes

if TYPE_CHECKING:
    from .arrangement import HyperplaneArrangement
    from .minimal_region_nd import SolutionND


@dataclass(frozen=True)
class RestrictionSearchResult:
    """A realized affine configuration, its cone, and comparison with the input."""
    solution: 'SolutionND'
    cone: 'HyperplaneArrangement'
    matches_input: bool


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
    """Native Sage affine arrangement for the equations a·x=c."""
    from sage.geometry.hyperplane_arrangement.arrangement import HyperplaneArrangements
    rows = _equations(normals, offsets_by_dir, base_field)
    parent = HyperplaneArrangements(base_field, tuple(f'x{i}' for i in range(rows.ncols() - 1)))
    variables = parent.gens()
    return parent([row[-1] + sum(a*x for a, x in zip(row[:-1], variables))
                   for row in rows]) if rows.nrows() else parent()


def yoshinaga_multi_bound(normals, offsets_by_dir, *, base_field=QQ):
    """Yoshinaga's chamber bound from the exponents of the planar multirestriction."""
    from .arrangement import HyperplaneArrangement
    rows = _equations(normals, offsets_by_dir, base_field, dimension=2)
    directions, counts = remove_duplicate_planes(rows[:, :2])
    arrangement = HyperplaneArrangement(directions, multiplicity=counts)
    d1, d2 = arrangement.compute_multi_minimal_generators().degrees()
    return int((1 + d1) * (1 + d2))
