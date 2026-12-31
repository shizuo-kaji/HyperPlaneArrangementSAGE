.. linkall

Signs, faces and oriented matroids
==================================

For exact real normal rows, the sign of each linear form at a point
gives one entry of a covector. A zero entry means the point lies on the
corresponding hyperplane. A covector without zeros is a tope.

Sage's native arrangement
-------------------------

The native Sage arrangement enumerates the faces together with their
sign vectors. Here three lines through the origin give one vertex, six
rays and six chambers::

    sage: from hyperplane_arrangements import HyperplaneArrangement
    sage: A = HyperplaneArrangement([[1, 0], [0, 1], [1, 1]])
    sage: B = A.to_sage()
    sage: covectors = {tuple(s) for s, face in B.closed_faces()}
    sage: topes = {s for s in covectors if all(s)}
    sage: len(covectors), len(topes), len(B.regions())
    (13, 6, 6)
    sage: p = vector(QQ, [1, -2])
    sage: tuple(B.sign_vector(p)) in topes
    True

The entries of ``B.sign_vector(p)`` follow ``B.hyperplanes()``. Conversion
may reorder or normalize the hyperplanes. To keep the original row labels
and their chosen orientations, evaluate the actual normal matrix::

    sage: tuple(a.sign() for a in A.mat * p)
    (1, -1, -1)
    sage: tuple(a.sign() for a in A.mat * vector(QQ, [1, -1]))
    (1, -1, 0)

Chirotopes and signed circuits
------------------------------

For rank `r`, choose a basis of the column space. The signs of the
`r\times r` row minors in increasing order determine the chirotope
by alternation. Changing the column basis changes at most the common
sign. Negating one row reorients its label::

    sage: from itertools import combinations
    sage: M = A.mat.matrix_from_columns(A.mat.pivots())
    sage: chi = {I: M.matrix_from_rows(I).det().sign()
    ....:        for I in combinations(range(M.nrows()), M.ncols())}
    sage: sorted(chi.items())
    [((0, 1), 1), ((0, 2), 1), ((1, 2), -1)]

To recover a signed circuit, start from a minimal dependent set of rows.
Its relation is unique up to a nonzero scalar. The two possible signs
give opposite signed circuits::

    sage: N = Matroid(matrix=A.mat.transpose())
    sage: I = sorted(N.circuit())
    sage: I
    [0, 1, 2]
    sage: relation = A.mat.matrix_from_rows(I).left_kernel().basis()[0]
    sage: tuple((a / relation[0]).sign() for a in relation)
    (1, 1, -1)

These computations use the supplied representation. The ordinary matroid
and its intersection lattice alone do not store the orientations. A real
projective realization chart allows every nonzero row scaling. Even the
same chirotope can occur in different real connected components, as in
the following pair::

    sage: from hyperplane_arrangements import library
    sage: A, B = library.disconnected_real_pair()
    sage: def signs(M):
    ....:     return tuple(M.matrix_from_rows(I).det().sign()
    ....:                  for I in combinations(range(M.nrows()), 3))
    sage: signs(A.mat) == signs(B.mat)
    True
    sage: S = A.lattice_realization_space()
    sage: S.component_of(A, "real").contains(B)
    False

See the `Sage hyperplane arrangement reference
<https://doc.sagemath.org/html/en/reference/discrete_geometry/sage/geometry/hyperplane_arrangement/arrangement.html>`_
for the native face and region operations.
