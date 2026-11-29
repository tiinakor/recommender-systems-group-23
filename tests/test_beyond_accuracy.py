"""Beyond-accuracy metrics on examples small enough to check by hand."""

import numpy as np
import pandas as pd
import pytest

from rec_system.evaluation.beyond_accuracy import (
    calibration_error,
    gini,
    intra_list_diversity,
    long_tail_share,
)
from rec_system.reranking.mmr import genre_vectors

# Lecture 5.1, slide 8: genres (Action, Drama, Comedy)
GENRES = {
    1: ["Action", "Drama"],
    4: ["Action", "Drama"],
    3: ["Drama", "Comedy"],
    2: ["Comedy"],
}
ITEMS = list(GENRES)
ROW = {item: row for row, item in enumerate(ITEMS)}


def movies():
    return pd.DataFrame({"item_id": ITEMS, "genres": [GENRES[i] for i in ITEMS]})


def test_ild_matches_slide_8_and_9():
    v = genre_vectors(movies(), ITEMS)
    assert intra_list_diversity({"ann": [1, 4, 3]}, v, ROW) == pytest.approx(
        0.33, abs=0.01
    )
    assert intra_list_diversity({"ann": [1, 2, 3]}, v, ROW) == pytest.approx(
        0.60, abs=0.01
    )


def test_gini_equal_and_concentrated():
    assert gini({"a": [1, 2], "b": [3, 4]}, ITEMS) == pytest.approx(0.0)
    # One movie gets every slot, three get none: Gini = (n - 1) / n = 0.75
    assert gini({"a": [1], "b": [1]}, ITEMS) == pytest.approx(0.75)


def test_calibration_error_zero_when_list_matches_history():
    multi_hot = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=float)
    same = calibration_error({"u": [1]}, {"u": [4]}, multi_hot, ROW)
    assert same == pytest.approx(0.0, abs=1e-9)
    # History all Action/Drama, list all Comedy: large divergence
    off = calibration_error({"u": [2]}, {"u": [1]}, multi_hot, ROW)
    assert off > 1.0


def test_long_tail_share():
    assert long_tail_share({"a": [1, 2], "b": [3, 4]}, popular={1, 4}) == 0.5
