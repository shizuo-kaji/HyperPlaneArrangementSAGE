import pytest

from conftest import require_sage

require_sage()

from sage.all import matrix, QQ, ZZ
from hyperplane_arrangements import HyperplaneArrangement, library


def test_characteristic_polynomials_of_four_planes_and_one_line():
    A = library.boolean_plus_diagonal()
    poly = A.characteristic_polynomial()
    t = poly.parent().gen()
    assert poly.degree() == 3
    assert poly == t**3 - 4*t**2 + 6*t - 3
    assert HyperplaneArrangement([[1, 0]]).characteristic_polynomial() == t**2 - t


def test_flats_and_covers_use_original_rows_over_the_coefficient_field():
    from itertools import combinations
    from sage.all import GF

    # The first three normals are dependent in characteristic two only.
    rows = [(0, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1)]
    for field in (QQ, GF(2)):
        A = HyperplaneArrangement(matrix(field, rows))
        carriers = set()
        for n in range(len(rows) + 1):
            for subset in combinations(range(len(rows)), n):
                normals = A.mat.matrix_from_rows(subset)
                span = normals.row_space()
                flat = tuple(i for i, v in enumerate(A.mat.rows()) if v in span)
                assert A.flat_closure(subset) == (normals.rank(), flat)
                carriers.add(flat)
        lattice = A.intersection_lattice()
        assert set(lattice) == carriers
        for lower in carriers:
            supersets = [f for f in carriers if set(lower) < set(f)]
            expected = {f for f in supersets if not any(set(g) < set(f) for g in supersets)}
            assert set(lattice.upper_covers(lower)) == expected
        assert A.characteristic_polynomial().list() == A.to_sage().characteristic_polynomial().list()
        if field is QQ:
            assert A.n_regions() == A.to_sage().n_regions()
        else:
            with pytest.raises(TypeError):
                A.n_regions()


def test_nonessential_and_empty_chamber_polynomials():
    # A_3 in dimension four has a one-dimensional lineality space.
    A = library.braid(4)
    chi = A.characteristic_polynomial()
    t = chi.parent().gen()
    assert chi == t * (t-1) * (t-2) * (t-3)
    assert A.n_regions() == 24
    assert A.poincare_polynomial().list() == [1, 6, 11, 6]

    for ambient_dim in (0, 1, 2, 3):
        empty = HyperplaneArrangement(matrix(QQ, 0, ambient_dim))
        assert empty.characteristic_polynomial() == t**ambient_dim
        assert empty.n_regions() == 1
        assert empty.poincare_polynomial() == 1
        assert empty.s_invariant() == 0
        assert list(empty.intersection_lattice()) == [()]


def test_native_conversion_supports_geometric_queries():
    A = HyperplaneArrangement([[1, 0], [0, 1]])
    native = A.to_sage()
    H = native.parent().gens()[0]
    assert native.is_separating_hyperplane([1, 1], [-1, 1], H)
    assert not native.is_separating_hyperplane([1, 1], [1, -1], H)
    assert native.has_good_reduction(ZZ(3))
    base = native.regions()[0]
    assert native.poset_of_regions(base, numbered_labels=False).bottom() == base
