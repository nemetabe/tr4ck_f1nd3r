import pandas as pd
import pytest

from tr4ck_f1nd3r.models.similarity import SimilarityModel

INDEX = [3, 7, 8, 12]  # gaps, as left behind by the cold/warm split


@pytest.fixture
def model():
    tracks = pd.DataFrame({
        "id": [10, 20, 30, 40],
        "artist": ["Alpha", None, "Beta", "Alpha"],
        "title": ["One", "Two (Mix)", "Three", "Four"],
        "bpm": [13000.0, 13400.0, 13000.0, 15000.0],
    }, index=INDEX)
    features = pd.DataFrame(
        [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [1.0, 0.0]], index=INDEX)
    return SimilarityModel(tracks, features)


def test_ranks_closest_first_without_the_query(model):
    result = model.find_similar(10, bpm_tolerance=None)
    assert result["id"].tolist() == [40, 20, 30]
    assert result["similarity"].iloc[0] == pytest.approx(1.0)
    assert result["similarity"].iloc[-1] == pytest.approx(-1.0)


def test_tolerance_is_in_real_bpm(model):
    assert model.find_similar(10, bpm_tolerance=5)["id"].tolist() == [20, 30]
    assert model.find_similar(10, bpm_tolerance=3)["id"].tolist() == [30]


def test_n_limits_results(model):
    assert len(model.find_similar(10, n=1)) == 1


def test_no_candidates_gives_empty_result(model):
    result = model.find_similar(40, bpm_tolerance=1)
    assert result.empty
    assert "similarity" in result.columns


def test_unknown_track_raises(model):
    with pytest.raises(KeyError):
        model.find_similar(999)


def test_misaligned_inputs_are_rejected(model):
    with pytest.raises(ValueError, match="aligned"):
        SimilarityModel(model.tracks, pd.DataFrame([[1.0]] * 4, index=INDEX))


def test_search_matches_all_words_and_missing_artists(model):
    assert model.search("ALPHA four")["id"].tolist() == [40]
    assert model.search("(mix)")["id"].tolist() == [20]
