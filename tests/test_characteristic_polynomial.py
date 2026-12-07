import pytest
from sage.all import matrix, QQ, ZZ
from hyperplane_arrangements.arrangement import HyperplaneArrangement

def test_characteristic_polynomial():
    # Braid arrangement A_3 in R^3: t^3 - 4t^2 + 6t - 3
    # Hyperplanes: x_1=0, x_2=0, x_3=0, x_1+x_2+x_3=0 (generic actually, so boolean + 1 generic)
    mat = matrix(QQ, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    A = HyperplaneArrangement(mat)
    poly = A.characteristic_polynomial()
    
    assert poly.degree() == 3
    t = poly.parent().gen()
    expected = t**3 - 4*t**2 + 6*t - 3
    assert poly == expected

    # Empty arrangement in R^3
    mat_empty = matrix(QQ, 0, 3)
    A_empty = HyperplaneArrangement(mat_empty)
    poly_empty = A_empty.characteristic_polynomial()
    expected_empty = t**3
    assert poly_empty == expected_empty
    
    # 1 plane in R^2: t^2 - t
    mat_1 = matrix(QQ, [[1, 0]])
    A_1 = HyperplaneArrangement(mat_1)
    poly_1 = A_1.characteristic_polynomial()
    expected_1 = t**2 - t
    assert poly_1 == expected_1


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
    from hyperplane_arrangements import library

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
        assert empty.n_bounded_regions() == 1
        assert empty.poincare_polynomial() == 1
        assert empty.s_invariant() == 0
        assert list(empty.intersection_lattice()) == [()]


def test_minimum_seed_in_generic_arrangement_and_nonspanning_seed():
    generic = HyperplaneArrangement(matrix(QQ, [[1, i, i*i, i**3] for i in range(10)]))
    assert generic.minimal_constructive_subset(k=2) == tuple(range(10))
    with pytest.raises(ValueError):
        generic.minimal_constructive_subset(k=2, max_size=9)

    # Three coplanar normals cannot trigger a rank-three closure, even though
    # Sage's unrestricted k-closure would complete their rank-two flat.
    A = HyperplaneArrangement(matrix(QQ, [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0],
                                        [1, -1, 0, 0], [0, 0, 1, 0]]), multiplicity=[1, 2, 3, 4, 1])
    assert A.constructive_closure([0, 1, 2], k=3) == (0, 1, 2)
    assert A.minimal_constructive_subset(k=3) == (0, 1, 4)
    assert A.localisation([0, 1]).multiplicity == [1, 2, 3, 4]
    assert A.localisation([]).mat.dimensions() == (0, 4)



def test_native_conversion_supports_geometric_queries():
    A = HyperplaneArrangement([[1, 0], [0, 1]])
    native = A.to_sage()
    H = native.parent().gens()[0]
    assert native.is_separating_hyperplane([1, 1], [-1, 1], H)
    assert not native.is_separating_hyperplane([1, 1], [1, -1], H)
    assert native.has_good_reduction(ZZ(3))
    assert A.n_bounded_regions() == 0
    base = native.regions()[0]
    assert native.poset_of_regions(base, numbered_labels=False).bottom() == base
