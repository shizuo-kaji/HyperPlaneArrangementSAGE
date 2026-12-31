"""Path lifting, exact obstructions and the distinction between markings."""
from itertools import combinations, permutations

import pytest

from conftest import require_sage

require_sage()

from sage.all import AA, GF, QQ, QQbar, RDF, matrix, matroids

from hyperplane_arrangements import (
    HyperplaneArrangement as HA, LatticeFamily, LatticeIsotopy, RealizationSpace,
    lattice_isotopy, library,
)


def pencil(x):
    return HA([[1, 0], [0, 1], [1, 1], [1, x]])


def assert_path(A, B, result):
    """Recompute the marked intersection poset independently along the lift."""
    assert result.isotopic is True and result.status == "certified"
    path = result.path
    assert isinstance(path, LatticeIsotopy)
    assert path.permutation == result.permutation
    carriers = set(A.intersection_lattice())
    for time in [0, QQ(1)/4, QQ(1)/2, AA(2).sqrt()/2, 1]:
        C = path.at(time)
        assert C.n == A.n
        assert set(C.intersection_lattice()) == carriers
        if path.field == "real":
            assert C.K in (QQ, AA)
        if time == 0 or time == 1:
            expected = A.mat if not time else B.mat.matrix_from_rows(path.permutation)
            for u, v in zip(expected, C.mat):
                assert matrix(QQbar, [u, v]).rank() == 1


def test_real_cross_ratio_components_and_complex_detour():
    A, B = pencil(-1), pencil(2)
    result = A.lattice_isotopy(B, field="real")
    assert result.isotopic is False and result.status == "opposite_signs"
    assert result.path is None and result.obstruction
    result = lattice_isotopy(A, B)
    assert_path(A, B, result)
    assert result.path.height == 1
    assert result.path.parameter_at(QQ(1)/2) == QQ(1)/2 + QQbar.gen()/4
    C = pencil(-3)
    assert_path(A, C, A.lattice_isotopy(C, field="real"))
    for s in (-1, 2, 0.5, QQbar.gen()):
        with pytest.raises(ValueError):
            result.path.at(s)


def test_real_orientation_and_the_effect_of_an_extra_coordinate():
    A = pencil(-1)
    B = HA(A.mat.matrix_from_columns([1, 0]))
    check = A.lattice_isotopy(B, field="real")
    assert check.status == "opposite_orientation" and check.isotopic is False
    # Only the determinant of the ambient lift blocks the straight path.
    result = A.lattice_isotopy(B)
    assert result.path.start == result.path.end and result.path.height == 1
    assert_path(A, B, result)
    C = HA(A.mat.augment(matrix(QQ, 4, 1)))
    D = HA(B.mat.augment(matrix(QQ, 4, 1)))
    assert_path(C, D, C.lattice_isotopy(D, field="real"))


@pytest.mark.parametrize("field", ["real", "complex"])
def test_row_scales_coordinate_changes_and_noninvolutive_permutation(field):
    rows = matrix(QQ, [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [2, 1, 1]])
    shift = matrix(QQ, [[0, -1, 1], [2, 3, 0], [1, -1, 5]])
    target = matrix.diagonal(QQ, [-3, -2, 7, 5, -1]) * rows * shift
    A, B = HA(rows), HA(target.matrix_from_rows([2, 0, 1, 4, 3]))
    order = (1, 2, 0, 4, 3)
    assert_path(A, B, A.lattice_isotopy(B, field=field, permutation=order))
    assert_path(A, B, A.lattice_isotopy(B, field=field, permutation=dict(enumerate(order))))
    assert_path(A, B, A.lattice_isotopy(B, field=field, permutation="auto"))


def test_nonessential_moving_pencil_lifts_to_original_ambient_coordinates():
    A = HA([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 3, 0]])
    B = HA([[0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 5, 1]])
    for field in ["real", "complex"]:
        assert_path(A, B, A.lattice_isotopy(B, field=field))


def test_real_even_order_contact_on_a_multivariate_wall_is_not_an_obstruction():
    S = RealizationSpace(matroids.Uniform(3, 6))
    A, B = S.specialize((-3, 2, 4, -3)), S.specialize((-3, 4, 2, -3))
    direct = A.lattice_isotopy(B, field="real", max_bends=0)
    assert direct.isotopic is None and direct.status == "blocked_segment"
    assert direct.path is None
    with pytest.raises(ValueError, match="open"):
        S.specialize((-3, 3, 3, -3))
    result = A.lattice_isotopy(B, field="real")
    assert result.path.via == (-3, 2, 2, -3)
    assert_path(A, B, result)
    assert_path(A, B, A.lattice_isotopy(B))


def test_same_oriented_matroid_in_different_real_components():
    A, B = library.disconnected_real_pair()
    S = A.lattice_realization_space()
    t, = S.ring.gens()
    a, b = QQ(4)/3, QQ(15)/4
    assert S.coordinates(A) == (a,) and S.coordinates(B) == (b,)
    assert not S.equations and t*t - 5*t + 5 in S.open_conditions
    assert list(S.automorphisms()) == [tuple(range(15))]
    for triple in combinations(range(15), 3):
        assert (A.mat.matrix_from_rows(triple).det().sign()
                == B.mat.matrix_from_rows(triple).det().sign())
    family = LatticeFamily(library.disconnected_real_rows(QQ["u"].gen()))
    walls = family.real_walls()
    assert [x for x in walls if a < x < b] == [
        (5-AA(5).sqrt())/2, (5+AA(5).sqrt())/2]
    assert S.as_family().real_walls() == walls
    real = A.lattice_isotopy(B, field="real")
    assert real.status == "real_wall" and real.isotopic is False
    assert real.obstruction == t*t - 5*t + 5
    assert A.lattice_isotopy(B, field="real", permutation="auto").isotopic is False
    complex_path = A.lattice_isotopy(B)
    assert complex_path.isotopic is True and complex_path.path.height == 1
    assert set(complex_path.path.at(QQ(1)/2).intersection_lattice()) == set(A.intersection_lattice())


def test_conjugate_points_marked_and_unmarked():
    L = HA([[1, i, j] for i in range(3) for j in range(3) if i or j],
           base_field=GF(3)).intersection_lattice()
    S = RealizationSpace(L)
    A, B = map(S.specialize, S.points())
    result = A.lattice_isotopy(B)
    assert result.isotopic is False and result.status == "discrete_coordinate"
    assert result.obstruction == S.equations[0]
    limited = A.lattice_isotopy(B, permutation="auto", max_permutations=1)
    assert limited.isotopic is None and limited.status == "permutation_limit"
    assert limited.tried == 1 and limited.permutation is None
    result = A.lattice_isotopy(B, permutation="auto")
    assert result.tried > 1
    assert_path(A, B, result)
    iso = set(S.automorphisms())
    assert result.permutation in iso and len(iso) == 48


def test_unmarked_real_obstruction_requires_exhausting_all_correspondences():
    A = HA([[1, i, i*i] for i in range(6)])
    B = HA([[0, 1, 2], [0, 1, -2], [1, 2, 0], [1, -2, 0], [2, 0, 1], [-2, 0, 1]])
    assert set(A.intersection_lattice()) == set(B.intersection_lattice())
    for limit, status, answer in ((719, "permutation_limit", None), (720, "all_obstructed", False)):
        check = A.lattice_isotopy(B, permutation="auto", field="real", max_permutations=limit)
        assert check.tried == limit and check.status == status
        assert check.isotopic is answer and check.path is None
    assert_path(A, B, A.lattice_isotopy(B))


def test_all_nonbases_checked_and_each_possible_correspondence_visited_once():
    A = HA([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 3, 1], [3, 2, 1]])
    B = HA(A.mat.matrix_from_rows([5, 4, 0, 1, 2, 3]))
    assert A.lattice_isotopy(B).status == "different_lattice"
    C = HA([[1, i, i*i] for i in range(6)])
    check = A.lattice_isotopy(C, permutation="auto")
    assert check.isotopic is False and check.status == "different_lattice" and not check.tried

    def dependent(rows):
        return {frozenset(I) for I in combinations(range(6), 3)
                if not rows.matrix_from_rows(I).det()}

    left, right = dependent(A.mat), dependent(B.mat)
    expected = {order for order in permutations(range(6))
                if {frozenset(order[i] for i in subset) for subset in left} == right}
    result = A.lattice_isotopy(B, permutation="auto")
    assert_path(A, B, result)
    got = [tuple(result.permutation[i] for i in order)
           for order in A.lattice_realization_space().automorphisms()]
    assert len(got) == len(expected) and set(got) == expected


def test_images_in_dimension_zero_and_boolean_arrangements():
    for d in (0, 1, 4):
        A = HA(matrix(QQ, 0, d))
        assert_path(A, A, A.lattice_isotopy(A, permutation="auto"))
    A = HA(matrix.identity(QQ, 4))
    B = HA(A.mat.matrix_from_columns([1, 0, 2, 3]))
    assert_path(A, B, A.lattice_isotopy(B, field="real"))


def test_reject_unrelated_or_ambiguous_input():
    A = pencil(2)
    for field in [RDF, GF(5)]:
        with pytest.raises(ValueError, match="exact"):
            A.lattice_isotopy(HA(A.mat.change_ring(field)))
    with pytest.raises(ValueError, match="field"):
        A.lattice_isotopy(A, field="finite")
    with pytest.raises(ValueError, match="ambient"):
        A.lattice_isotopy(HA(matrix.identity(QQ, 3)))
    for order in [(0, 1, 2), (0, 1, 1, 3), (1, 2, 3, 4), {1: 2}]:
        with pytest.raises(ValueError, match="permutation"):
            A.lattice_isotopy(A, permutation=order)
    with pytest.raises(ValueError, match="max_permutations"):
        A.lattice_isotopy(A, permutation="auto", max_permutations=0)
    with pytest.raises(ValueError, match="max_bends"):
        A.lattice_isotopy(A, max_bends=-1)
    assert A.lattice_isotopy(HA(matrix.identity(QQ, 2))).isotopic is False
