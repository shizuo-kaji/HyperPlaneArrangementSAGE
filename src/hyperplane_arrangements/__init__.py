"""Hyperplane arrangements, polynomial fields, and Sage-independent chamber counters."""
from importlib import import_module


_EXPORTS = {
    'HyperplaneArrangement': 'arrangement',
    'SaitoCriterion': 'saito',
    'VectorField': 'vector_field',
    'VectorFieldModule': 'vector_field',
    'ConvexPolyhedralDomain': 'polyhedral_domain',
    'InterpolationData': 'fit',
    'FitReport': 'fit',
    'PolyhedralComplex': 'piecewise',
    'PiecewiseField': 'piecewise',
    'LocalLegendreField': 'legendre_fit',
    'PolynomialModel': 'coefficient_model',
    'block_loo_score': 'degree_selection',
    'block_loo_scores': 'degree_selection',
    'l_shape': 'piecewise',
    'square_annulus': 'piecewise',
    'irregular_annulus': 'piecewise',
    'plus_shape': 'piecewise',
    'ConvexPolygonFlow': 'tangential_field',
    'Vortex': 'tangential_field',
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
