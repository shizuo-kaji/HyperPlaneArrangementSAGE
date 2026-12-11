"""Homogeneous generators for the module of piecewise wall-tangent fields."""

from itertools import combinations_with_replacement
from math import prod

from sage.libs.singular.function_factory import singular_function
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.structure.sequence import Sequence

from .piecewise import PiecewiseField
from .utils import minbase
from .vector_field import VectorField, VectorFieldModule


def homogeneous_generators(complex_, smoothness):
    """Project the syzygies of the simultaneous jump equations to cell fields."""
    d = complex_.d
    S = complex_.cells[0].domain.S
    x, x0 = S.gens()[:d], S.gen(d)
    faces = complex_.interior_faces()
    target = S ** (d * len(faces))
    source = S ** (d * len(complex_.cells))
    columns, projections, images = [], [], []

    # Each local generator gives two vectors: its jumps in the equations
    # and the actual field it contributes on its own cell.
    for c, cell in enumerate(complex_.cells):
        for generator in cell.domain.arrangement.tangential_generators():
            local = list(generator[:d])
            field = [0] * source.rank()
            field[c*d:(c+1)*d] = local
            jumps = [0] * target.rank()
            for e, (left, right, _) in enumerate(faces):
                if c == left:
                    jumps[e*d:(e+1)*d] = local
                elif c == right:
                    jumps[e*d:(e+1)*d] = [-p for p in local]
            if any(jumps):
                columns.append(target(jumps))
                projections.append(source(field))
            else:
                images.append(source(field))

    # An interface contributes h^(r+1) times a free vector. On a lower
    # dimensional contact, use all generators of I(face)^(r+1) instead.
    for e, (_, _, face) in enumerate(faces):
        forms = [eq[0]*x0 + sum(a*t for a, t in zip(eq[1:], x))
                 for eq in face.equations_list()]
        for factors in combinations_with_replacement(forms, smoothness + 1):
            power = prod(factors)
            for q in range(d):
                column = [0] * target.rank()
                column[e*d + q] = -power
                columns.append(target(column))
                projections.append(source.zero())

    if columns:
        relations = singular_function('syz')(Sequence(columns))
        projection = matrix(S, projections)
        images.extend(relation * projection for relation in relations)

    # The system is graded with column shifts given by local generator
    # degrees. Split the projected vectors explicitly in the usual grading.
    generators = []
    for field in images:
        parts = [p.homogeneous_components() for p in field]
        for degree in sorted({n for part in parts for n in part}):
            generators.append(source([part.get(degree, 0) for part in parts]))
    minimal = minbase(generators) if generators else []
    return VectorFieldModule([VectorField(g, S) for g in minimal])


def affine_component(complex_, generators, degree):
    """Restrict the degree-k graded component to x0=1 and unpack the cells."""
    d = complex_.d
    S = complex_.cells[0].domain.S
    result = []
    for homogeneous in generators.graded_component(degree):
        flat = [p.subs({S.gen(d): 1}) for p in homogeneous]
        locals_ = [VectorField(vector(S, flat[c*d:(c+1)*d]), S)
                   for c in range(len(complex_.cells))]
        result.append(PiecewiseField(complex_, locals_))
    return result
