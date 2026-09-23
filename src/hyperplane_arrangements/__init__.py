"""Hyperplane arrangement utilities for Sage."""

from .arrangement import HyperplaneArrangement
from .vector_field import VectorField, VectorFieldModule
from .polyhedral_domain import ConvexPolyhedralDomain, InterpolationData, FitReport
from .piecewise import (PolyhedralComplex, PiecewiseField, l_shape,
                        square_annulus, irregular_annulus, plus_shape)
from .tangential_field import ConvexPolygonFlow, Vortex
from .minimal_region import GreedyCutAllSolver, CppGreedyCutAllSolver, Solution
from . import library

__all__ = [
    'HyperplaneArrangement',
    'VectorField',
    'VectorFieldModule',
    'ConvexPolyhedralDomain',
    'InterpolationData',
    'FitReport',
    'PolyhedralComplex',
    'PiecewiseField',
    'l_shape',
    'square_annulus',
    'irregular_annulus',
    'plus_shape',
    'ConvexPolygonFlow',
    'Vortex',
    'GreedyCutAllSolver',
    'CppGreedyCutAllSolver',
    'Solution',
    'library',
]
