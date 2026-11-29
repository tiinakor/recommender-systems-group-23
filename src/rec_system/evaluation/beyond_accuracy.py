"""Beyond-accuracy metrics for top-k lists (Lecture 5.1, slide 7).

Two per-list metrics (averaged over users) and two per-system metrics:

- intra_list_diversity: mean pairwise distance inside each list, where the
  distance between two movies is 1 - cosine of their multi-hot genre vectors.
- calibration_error: KL divergence between the genre distribution of a user's
  liked training movies and the genre distribution of their list (Steck, 2018).
- gini: inequality of how often each catalogue movie is recommended, counting
  movies that are never recommended (0 = equal exposure, 1 = one movie gets all).
- long_tail_share: share of recommended slots that go to long-tail movies.
Catalogue coverage is already computed by rec_system.metrics.evaluate.
"""

import numpy as np


def intra_list_diversity(
    recommendations: dict, unit_vectors: np.ndarray, row_of_item: dict
) -> float:
    """Mean over lists (with at least 2 items) of the mean pairwise 1 - cosine."""
    values = []
    for items in recommendations.values():
        if len(items) < 2:
            continue
        v = unit_vectors[[row_of_item[i] for i in items]]
        sim = v @ v.T
        upper = np.triu_indices(len(items), k=1)
        values.append(np.mean(1.0 - sim[upper]))
    return float(np.mean(values)) if values else float("nan")


def gini(recommendations: dict, catalogue) -> float:
    """Gini coefficient of recommendation counts over the whole catalogue."""
    counts = dict.fromkeys(catalogue, 0)
    for items in recommendations.values():
        for item in items:
            counts[item] = counts.get(item, 0) + 1
    x = np.sort(np.array(list(counts.values()), dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float((2 * np.sum(ranks * x)) / (n * x.sum()) - (n + 1) / n)


def genre_distribution(
    items, genre_matrix: np.ndarray, row_of_item: dict
) -> np.ndarray:
    """p(g | items): each movie spreads weight 1 evenly over its genres (Steck, 2018)."""
    rows = genre_matrix[[row_of_item[i] for i in items]]
    per_movie = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1)
    total = per_movie.sum(axis=0)
    return total / total.sum() if total.sum() > 0 else total


def calibration_error(
    recommendations: dict,
    history: dict,
    genre_matrix: np.ndarray,
    row_of_item: dict,
    alpha: float = 0.01,
) -> float:
    """Mean over users of KL(p || q~), q~ = (1 - alpha) q + alpha p.

    p is the genre distribution of the user's history, q that of their list.
    Mixing a little p into q keeps the divergence finite when the list misses a
    genre the user has (Steck, 2018). Users without history or list are skipped.
    """
    values = []
    for user, items in recommendations.items():
        liked = history.get(user)
        if not items or not liked:
            continue
        p = genre_distribution(liked, genre_matrix, row_of_item)
        q = genre_distribution(items, genre_matrix, row_of_item)
        q = (1 - alpha) * q + alpha * p
        mask = p > 0
        values.append(np.sum(p[mask] * np.log(p[mask] / q[mask])))
    return float(np.mean(values)) if values else float("nan")


def long_tail_share(recommendations: dict, popular: set) -> float:
    """Share of all recommended slots that go to movies outside `popular`."""
    slots = [i for items in recommendations.values() for i in items]
    return float(np.mean([i not in popular for i in slots])) if slots else float("nan")
