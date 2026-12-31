"""Multiple deletions and single- and double-deletion surveys."""

import pytest

from conftest import require_sage

require_sage()

from hyperplane_arrangements import library
from hyperplane_arrangements.deletions import deletion_survey, format_deletion_survey


@pytest.mark.parametrize("factory,indices,planes,degrees", [
    (library.ntf_dim4, [2, 4, 9], 7, [1, 2, 2, 2]),
    (library.ntf_dim4_variant, [1, 2], 8, [1, 3, 3, 3, 3, 3, 3]),
    (library.braid_extended_dim4, [0, 1], 10, [1, 3, 3, 4, 4]),
    (library.braid_extended_dim4, [0, 7], 10, [1, 3, 4, 4, 4, 5]),
    (library.braid_extended_dim4, [1, 9], 10, [1, 3, 4, 4, 4, 4]),
])
def test_multiple_deletions(factory, indices, planes, degrees):
    deleted = factory().deletion(indices)
    assert deleted.num_planes == planes
    assert deleted.degrees() == degrees


@pytest.fixture
def survey_arrangement():
    return library.boolean_plus_diagonal().addition([1, 1, 2])


def test_deletion_survey_matches_a_hand_written_sweep(survey_arrangement):
    """The survey must reproduce exactly what the notebook loops computed."""
    A = survey_arrangement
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


def test_deletion_survey_pairs_and_skip_free_flags(survey_arrangement):
    A = survey_arrangement
    assert all(r['pairs'] == [] for r in deletion_survey(A, pairs=False))
    # with skip_free off, even a free single deletion gets its pairs expanded
    records = deletion_survey(A, [0], skip_free=False)
    assert records[0]['deletion_is_free']
    assert len(records[0]['pairs']) == A.num_planes - 1


def test_deletion_survey_extended_fields(survey_arrangement):
    A = survey_arrangement
    records = deletion_survey(A, [2], extended=True)
    entry = records[0]['pairs'][0]
    i, j = entry['indices']
    assert entry['localization_degrees'] == A.localization([i, j]).degrees()
    assert entry['restriction_ij_degrees'] == A.deletion([i]).restriction(j - 1).degrees()
    assert entry['restriction_ji_degrees'] == A.deletion([j]).restriction(i).degrees()


def test_format_deletion_survey_is_text():
    A = library.boolean_plus_diagonal()
    text = format_deletion_survey(deletion_survey(A))
    assert 'Looking at 0-th plane' in text
    assert isinstance(text, str)
