"""Maximal Marginal Relevance re-ranking on genre vectors"""

import numpy as np
import pandas as pd

from rec_system.metrics import top_k_unseen


def genre_vectors(movies: pd.DataFrame, item_ids) -> np.ndarray:
    """Unit-length multi-hot genre vector for each id in `item_ids` (same order).

    A dot product of two rows is then their cosine similarity.
    """
    genres = sorted({g for movie_genres in movies["genres"] for g in movie_genres})
    genres_of = dict(zip(movies["item_id"], movies["genres"]))
    vectors = np.array(
        [[g in genres_of.get(item, ()) for g in genres] for item in item_ids],
        dtype=float,
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def mmr(
    relevance: np.ndarray, unit_vectors: np.ndarray, k: int = 10, lam: float = 0.5
) -> list[int]:
    """Greedy MMR over one candidate list; returns positions into the candidates.

    relevance:    one score per candidate, ideally on [0, 1]
    unit_vectors: one unit-length feature row per candidate (same order)
    """
    similarity = unit_vectors @ unit_vectors.T
    remaining = list(range(len(relevance)))
    selected: list[int] = []
    max_sim = np.zeros(len(relevance))  # max similarity to anything selected so far

    while remaining and len(selected) < k:
        scores = lam * relevance[remaining] - (1 - lam) * max_sim[remaining]
        best = remaining[int(np.argmax(scores))]  # first one wins a tie
        selected.append(best)
        remaining.remove(best)
        max_sim = np.maximum(max_sim, similarity[best])
    return selected


def minmax(scores: np.ndarray) -> np.ndarray:
    """Rescale to [0, 1] so lambda trades off on the same scale for every user."""
    low, high = scores.min(), scores.max()
    if high == low:
        return np.ones_like(scores)
    return (scores - low) / (high - low)


def recommend_mmr(
    model_data: dict,
    user_item_matrix: pd.DataFrame,
    user_id: int,
    item_vectors: np.ndarray,
    lam: float = 0.5,
    n: int = 10,
    n_candidates: int = 100,
) -> list[int]:
    """ALS top-`n_candidates` unseen movies, re-ranked to `n` with MMR.

    `item_vectors` must have one row per column of the training matrix
    (model_data["item_ids"] order).
    """
    row = model_data["user_rows"].get(user_id)
    if row is None:
        return []

    scores = model_data["Q"] @ model_data["P"][row]
    rated = user_item_matrix.loc[user_id]
    seen = set(rated.index[rated.to_numpy() > 0])
    candidates = top_k_unseen(scores, model_data["item_ids"], seen, k=n_candidates)

    position = {item: i for i, item in enumerate(model_data["item_ids"])}
    idx = np.array([position[item] for item in candidates])
    picked = mmr(minmax(scores[idx]), item_vectors[idx], k=n, lam=lam)
    return [candidates[p] for p in picked]
