"""MMR reproduces the worked example of Lecture 5.1"""

import numpy as np
import pandas as pd
import pytest

from rec_system.reranking.mmr import genre_vectors, minmax, mmr

# Slide 8: items with genres (Action, Drama, Comedy) and Ann's relevance
MOVIES = pd.DataFrame(
    {
        "item_id": [1, 4, 3, 5, 2],
        "genres": [
            ["Action", "Drama"],
            ["Action", "Drama"],
            ["Drama", "Comedy"],
            ["Action"],
            ["Comedy"],
        ],
    }
)
RELEVANCE = np.array([0.95, 0.90, 0.70, 0.60, 0.40])  # i1, i4, i3, i5, i2


def ild(vectors: np.ndarray) -> float:
    """Mean pairwise 1 - cosine within a list."""
    sim = vectors @ vectors.T
    upper = np.triu_indices(len(vectors), k=1)
    return float(np.mean(1 - sim[upper]))


def test_slide_8_distances():
    v = genre_vectors(MOVIES, [1, 4, 3, 2])
    assert 1 - v[0] @ v[1] == pytest.approx(0.0)  # d(i1, i4)
    assert 1 - v[0] @ v[2] == pytest.approx(0.5)  # d(i1, i3)
    assert 1 - v[0] @ v[3] == pytest.approx(1.0)  # d(i1, i2)
    assert 1 - v[2] @ v[3] == pytest.approx(0.29, abs=0.01)  # d(i3, i2)


def test_slide_9_mmr_picks_i1_i2_i3():
    vectors = genre_vectors(MOVIES, MOVIES["item_id"])
    picked = mmr(RELEVANCE, vectors, k=3, lam=0.5)
    assert [int(MOVIES["item_id"][p]) for p in picked] == [1, 2, 3]
    assert ild(vectors[picked]) == pytest.approx(0.60, abs=0.01)  # was 0.33
    assert RELEVANCE[picked].sum() == pytest.approx(2.05)  # was 2.55


def test_lambda_one_keeps_the_base_ranking():
    vectors = genre_vectors(MOVIES, MOVIES["item_id"])
    assert mmr(RELEVANCE, vectors, k=3, lam=1.0) == [0, 1, 2]
    assert ild(vectors[[0, 1, 2]]) == pytest.approx(0.33, abs=0.01)


def test_minmax():
    assert minmax(np.array([2.0, 4.0, 3.0])).tolist() == [0.0, 1.0, 0.5]
    assert minmax(np.array([5.0, 5.0])).tolist() == [1.0, 1.0]
