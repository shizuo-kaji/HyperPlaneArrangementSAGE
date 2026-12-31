.. linkall

Getting started
===============

Install the package in an environment that contains SageMath and Singular.
For example, from the repository root in a conda environment named
``sage``, run

.. code-block:: console

    $ conda activate sage
    $ python -m pip install -e .

For distributions with a bundled Python, use ``sage -pip install -e .``.
Open Sage or a SageMath notebook kernel. Each example marked ``sage:``
runs in this environment. Use ``A.saito?`` in a worksheet to read a
method's documentation.

An arrangement from normal rows
--------------------------------

Every row defines one central hyperplane. The row positions, starting at
zero, serve as labels. For example, four planes in dimension three give
four independent choices of three rows::

    sage: from hyperplane_arrangements import HyperplaneArrangement
    sage: A = HyperplaneArrangement([[1,0,0], [0,1,0], [0,0,1], [1,1,1]])
    sage: A.mat.rank(), A.num_planes, A.n_regions()
    (3, 4, 14)
    sage: L = A.intersection_lattice()
    sage: L.cardinality()
    12

A defining polynomial can retain multiplicities. The ordinary module
uses the reduced divisor, while the weighted computation keeps the
orders of the factors::

    sage: R.<x,y> = PolynomialRing(QQ)
    sage: B = HyperplaneArrangement.from_polynomial(x^2 * y)
    sage: B.degrees(), B.degrees(weighted=True)
    ([1, 1], [1, 2])

A list of generators and its relations
---------------------------------------

Here the Euler field and three quadratic fields generate. The unique
minimal relation has degree three::

    sage: A.degrees()
    [1, 2, 2, 2]
    sage: report = A.saito().check_generalized_saito(verify=True)
    sage: report["generates"], report["relation_degree"]
    (True, 3)

Recover the projective realization from the lattice alone::

    sage: from hyperplane_arrangements import RealizationSpace
    sage: S = RealizationSpace(L)
    sage: S.dimension(), S.coordinates(A)
    (0, ())
    sage: S.number_of_connected_components(field="real")
    1

See :doc:`derivations` for generation criteria and :doc:`realizations`
for higher-dimensional charts and paths.
