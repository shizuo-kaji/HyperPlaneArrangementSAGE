"""Single- and double-deletion survey regressions."""
from sage.all import QQ, matrix

from hyperplane_arrangements import HyperplaneArrangement
from hyperplane_arrangements.deletions import deletion_survey, format_deletion_survey


def test_deletion_survey_matches_a_hand_written_sweep():
    """The survey must reproduce exactly what the notebook loops computed."""
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,1,2]]))
    records = deletion_survey(A)
    assert [r['index'] for r in records] == list(range(A.num_planes))

    for record in records:
        i = record['index']
        deletion = A.deletion([i])
        assert record['deletion_degrees'] == deletion.degrees()
        assert record['restriction_degrees'] == A.restriction(i).degrees()
        # pairs are expanded only when the single deletion is not free
        if deletion.is_free:
            assert record['pairs'] == []
        else:
            assert [e['indices'] for e in record['pairs']] == \
                [(i, j) for j in range(i + 1, A.num_planes)]
            for entry in record['pairs']:
                assert entry['degrees'] == A.deletion(list(entry['indices'])).degrees()


def test_deletion_survey_pairs_and_skip_free_flags():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,1,2]]))
    assert all(r['pairs'] == [] for r in deletion_survey(A, pairs=False))
    # with skip_free off, even a free single deletion gets its pairs expanded
    records = deletion_survey(A, [0], skip_free=False)
    assert records[0]['deletion_is_free']
    assert len(records[0]['pairs']) == A.num_planes - 1


def test_deletion_survey_extended_fields():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,1,2]]))
    records = deletion_survey(A, [2], extended=True)
    entry = records[0]['pairs'][0]
    i, j = entry['indices']
    assert entry['localization_degrees'] == A.localization([i, j]).degrees()
    assert entry['restriction_ij_degrees'] == A.deletion([i]).restriction(j - 1).degrees()
    assert entry['restriction_ji_degrees'] == A.deletion([j]).restriction(i).degrees()


def test_format_deletion_survey_is_text():
    A = HyperplaneArrangement(matrix(QQ, [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]))
    text = format_deletion_survey(deletion_survey(A))
    assert 'Looking at 0-th plane' in text
    assert isinstance(text, str)
