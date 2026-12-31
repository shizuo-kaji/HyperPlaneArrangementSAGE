r"""
Hyperplane arrangements and logarithmic vector fields

Import the desired objects by name. The chamber counters can also be
imported in a standard Python interpreter without initializing Sage.

EXAMPLES::

    sage: from hyperplane_arrangements import HyperplaneArrangement
    sage: A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]])
    sage: A.n_regions(), A.degrees()
    (6, [1, 2])
    sage: from hyperplane_arrangements.chambers import chamber_count
    sage: chamber_count([(1, 0), (0, 1)], [[0, 1], [0, 1]])
    9

Use the projection from the normal matrix to its labeled intersection
lattice to compare a realization with the moduli of all realizations::

    sage: from hyperplane_arrangements import RealizationSpace
    sage: S = RealizationSpace(A.intersection_lattice())
    sage: S.coordinates(A), S.number_of_connected_components()
    ((), 1)
"""
from importlib import import_module


_EXPORTS = {
    'HyperplaneArrangement': 'arrangement',
    'MinimalFreeResolution': 'log_resolution',
    'LogarithmicForms': 'log_forms',
    'SaitoCriterion': 'saito',
    'VectorField': 'vector_field',
    'VectorFieldModule': 'vector_field',
    'ConvexPolyhedralDomain': 'polyhedral_domain',
    'InterpolationData': 'fit',
    'FitReport': 'fit',
    'PolyhedralComplex': 'piecewise',
    'PiecewiseField': 'piecewise',
    'LocalLegendreField': 'legendre_fit',
    'LegendreFitPlan': 'legendre_fit',
    'PolynomialModel': 'coefficient_model',
    'block_loo_score': 'degree_selection',
    'block_loo_scores': 'degree_selection',
    'l_shape': 'piecewise',
    'square_annulus': 'piecewise',
    'irregular_annulus': 'piecewise',
    'plus_shape': 'piecewise',
    'non_euler_basis': 'freeness',
    'mdr': 'freeness',
    'rank2_invariants': 'freeness',
    'freeness_test': 'freeness',
    'join_candidates': 'freeness',
    'free_extensions': 'freeness',
    'compare_arrangements': 'freeness',
    'certify_terao_pair': 'freeness',
    'normalize_to_projective_frame': 'realization',
    'realization_tangent_dimension': 'realization',
    'realization_space': 'realization',
    'RealizationSpace': 'lattice_realization',
    'RealizationComponent': 'connected',
    'LatticeFamily': 'lattice_family',
    'lattice_isotopy': 'isotopy',
    'IsotopyResult': 'isotopy',
    'LatticeIsotopy': 'isotopy',
    'univariate_jump_locus': 'realization',
    'univariate_nonfree_locus': 'realization',
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load the dependencies of the requested public object on first use."""
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = import_module('.' + _EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
