"""Sweep the MMR trade-off parameter on top of ALS (Part 3, Track A).

For each seed, ALS is fitted once with its tuned Part 2 settings; every lambda
then re-ranks the same top-100 candidates, so the curve shows the effect of
lambda alone. lambda = 1 is plain ALS, the base recommender.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from rec_system.evaluation.beyond_accuracy import (
    calibration_error,
    gini,
    intra_list_diversity,
    long_tail_share,
)
from rec_system.metrics import DEFAULT_THRESHOLD, evaluate, relevant_items
from rec_system.models import als
from rec_system.reranking.mmr import genre_vectors, recommend_mmr
from rec_system.tuning.tune import SEEDS, mean_ci

LAMBDAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
N_CANDIDATES = 100


def mmr_sweep(
    als_params: dict,
    train_ratings: pd.DataFrame,
    train_matrix: pd.DataFrame,
    held_out: pd.DataFrame,
    movies: pd.DataFrame,
    catalogue,
    lambdas=LAMBDAS,
    seeds=SEEDS,
    n_candidates: int = N_CANDIDATES,
    k: int = 10,
) -> pd.DataFrame:
    """One row per (seed, lambda) with accuracy and beyond-accuracy metrics."""
    users = list(relevant_items(held_out, DEFAULT_THRESHOLD))
    liked = train_ratings[train_ratings["rating"] >= DEFAULT_THRESHOLD]
    history = liked.groupby("user_id")["item_id"].apply(list).to_dict()
    counts = train_ratings["item_id"].value_counts()
    popular = set(counts[counts >= counts.quantile(0.80)].index)  # as in Part 2.4

    rows = []
    for seed in seeds:
        model = als.fit_als(train_matrix, **als_params, seed=seed)
        unit = genre_vectors(movies, model["item_ids"])
        multi_hot = (unit > 0).astype(float)
        row_of_item = {item: r for r, item in enumerate(model["item_ids"])}

        for lam in lambdas:
            recs = {
                u: recommend_mmr(
                    model,
                    train_matrix,
                    u,
                    unit,
                    lam=lam,
                    n=k,
                    n_candidates=n_candidates,
                )
                for u in users
            }
            summary, _ = evaluate(recs, held_out, len(catalogue), k=k)
            rows.append(
                {
                    "lambda": lam,
                    "seed": seed,
                    "precision@10": summary["precision@10"],
                    "recall@10": summary["recall@10"],
                    "ndcg@10": summary["ndcg@10"],
                    "ild": intra_list_diversity(recs, unit, row_of_item),
                    "coverage": summary["coverage"],
                    "gini": gini(recs, catalogue),
                    "calibration_error": calibration_error(
                        recs, history, multi_hot, row_of_item
                    ),
                    "long_tail_share": long_tail_share(recs, popular),
                    "n_users_evaluated": summary["n_users_evaluated"],
                }
            )
        print(f"[mmr sweep] seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def summarise_sweep(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per lambda, with 95% CIs for NDCG@10 and ILD."""
    metrics = [
        "precision@10",
        "recall@10",
        "ndcg@10",
        "ild",
        "coverage",
        "gini",
        "calibration_error",
        "long_tail_share",
    ]
    rows = []
    for lam, group in runs.groupby("lambda", sort=False):
        row = {"lambda": lam, **{m: group[m].mean() for m in metrics}}
        for m in ("ndcg@10", "ild"):
            _, low, high = mean_ci(group[m])
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = low, high
        row["n_seeds"] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_frontier(summary: pd.DataFrame, path) -> None:
    """NDCG@10 against each beyond-accuracy metric, one point per lambda."""
    panels = [
        ("ild", "Intra-list diversity (1 - cosine on genres)"),
        ("coverage", "Catalogue coverage"),
        ("gini", "Gini of recommendation counts (lower = more equal)"),
        ("calibration_error", "Calibration error (KL, lower = better)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (metric, label) in zip(axes.flat, panels):
        ax.plot(summary[metric], summary["ndcg@10"], "o-", color="#2a6f97")
        ax.errorbar(
            summary[metric],
            summary["ndcg@10"],
            yerr=[
                summary["ndcg@10"] - summary["ndcg@10_ci_low"],
                summary["ndcg@10_ci_high"] - summary["ndcg@10"],
            ],
            fmt="none",
            ecolor="#2a6f97",
            capsize=2,
        )
        for _, r in summary.iterrows():
            ax.annotate(
                f"{r['lambda']:.1f}",
                (r[metric], r["ndcg@10"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
        ax.set_xlabel(label)
        ax.set_ylabel("NDCG@10")
        ax.grid(alpha=0.3)
    fig.suptitle(
        "ALS + MMR on test: accuracy against beyond-accuracy (labels = lambda)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
