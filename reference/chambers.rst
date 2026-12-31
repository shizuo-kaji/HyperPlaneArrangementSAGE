Real affine chambers
====================

For parallel families supply one normal and a list of offsets per family.
The equation is `a\cdot x=c` in the supplied scale. Coincident equations
count once. Compare the exact count with a native Sage arrangement::

    sage: from hyperplane_arrangements.chambers import chamber_count
    sage: from hyperplane_arrangements.affine import to_sage_affine
    sage: normals = [(1, 0), (0, 1), (1, -2)]
    sage: offsets = [(2,), (0, 1), (0, 2)]
    sage: chamber_count(normals, offsets)
    12
    sage: to_sage_affine(normals, offsets).n_regions()
    12

The functions below can also be imported with standard Python. Use
``fractions.Fraction`` for nonintegral rational inputs in that case.

Counting and flats
------------------

.. currentmodule:: hyperplane_arrangements.chambers

.. autofunction:: chamber_count
.. autofunction:: chamber_profile
.. autoclass:: ChamberProfile
.. autofunction:: build_flats
.. autoclass:: Flat
.. autofunction:: mobius_chamber_count

Searching offsets
-----------------

.. currentmodule:: hyperplane_arrangements.minimal_region_nd

.. autofunction:: search_offset_space
.. autofunction:: search_offset_pool

.. currentmodule:: hyperplane_arrangements.chamber_bounds

.. autofunction:: restriction_chamber_bound
.. autofunction:: chamber_lower_bound
