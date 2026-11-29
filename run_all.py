"""Reproduce every number and figure in the report."""

import argparse
import dataclasses
import functools
import json
from pathlib import Path

import pandas as pd

from rec_system.data import load_movies, load_ratings
from rec_system.eda import run_eda
from rec_system.evaluation.disaggregated_evaluation import (
    evaluate_all_models_disaggregated,
)
from rec_system.evaluation.evaluate import evaluate_model, save_evaluation_results
from rec_system.evaluation.sparsity import sparsity_runs, summarise_sparsity
from rec_system.matrices import build_user_item_matrix
from rec_system.metrics import relevant_items
from rec_system.metrics_check import check_against_sklearn, check_slide_8
from rec_system.models.baseline import item_knn, most_popular
from rec_system.models.registry import MODELS
from rec_system.reranking.sweep import mmr_sweep, plot_frontier, summarise_sweep
from rec_system.split import split_ratings
from rec_system.tuning.hyperparameter_optimization import tune_item_knn
from rec_system.tuning.tune import (
    paired_tests,
    seed_runs,
    summarise_seeds,
    tune_model,
)

REPO_ROOT = Path(__file__).resolve().parent
SUMMARY_COLUMNS = [
    "model",
    "precision@10",
    "recall@10",
    "ndcg@10",
    "coverage",
    "n_users_evaluated",
]


def evaluate_most_popular_variants(
    ratings: pd.DataFrame,
    matrix: pd.DataFrame,
    held_out: pd.DataFrame,
    n_catalogue_items: int,
) -> list[dict]:
    """Fit every Most Popular variant on `ratings` and score it on `held_out`."""
    summaries = []
    for name, (positive_only, window_days) in most_popular.VARIANTS.items():
        model = most_popular.fit_most_popular(
            ratings, positive_only=positive_only, window_days=window_days
        )
        summary, _, _ = evaluate_model(
            f"most_popular_{name}",
            model,
            most_popular.recommend,
            matrix,
            held_out,
            n_catalogue_items,
        )
        summaries.append(summary)
    return summaries


PART2_MODELS = ("item_knn", "bpr", "als", "user_knn", "content_based")


def run_part2(train, validation, test, movies, n_catalogue_items, results_dir):
    """Tune each Part 2 model with the same budget, then score its best settings on test over seeds."""
    train_matrix = build_user_item_matrix(train)
    final_matrix = build_user_item_matrix(
        pd.concat([train, validation], ignore_index=True)
    )

    specs = {}
    for name in PART2_MODELS:
        spec = MODELS[name]
        if spec.needs_movies:
            spec = dataclasses.replace(
                spec, fit=functools.partial(spec.fit, movies=movies)
            )
        specs[name] = spec

    best_params, seed_tables, summaries, per_user, recommendations = {}, [], [], {}, {}
    for name, spec in specs.items():
        tuning, best_params[name] = tune_model(
            spec, train_matrix, validation, n_catalogue_items
        )
        tuning.to_csv(results_dir / f"part2_tuning_{name}.csv", index=False)

        runs, per_user[name], recommendations[name] = seed_runs(
            spec, best_params[name], final_matrix, test, n_catalogue_items
        )
        seed_tables.append(runs)
        summaries.append(summarise_seeds(runs))

    (results_dir / "part2_best_params.json").write_text(
        json.dumps(best_params, indent=2)
    )
    pd.concat(seed_tables).to_csv(results_dir / "part2_test_seed_runs.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(results_dir / "part2_test_summary.csv", index=False)

    print("\nPart 2 test results (mean and 95% CI over seeds):")
    print(summary.round(4).to_string(index=False))

    tests = paired_tests(per_user)
    tests.to_csv(results_dir / "part2_paired_tests.csv", index=False)
    print("\nPaired Wilcoxon tests on per-user NDCG@10 (Holm-adjusted p-values):")
    print(tests.round(4).to_string(index=False))

    # Disaggregated results by user activity and item popularity (test set)
    final_train = pd.concat([train, validation], ignore_index=True)
    catalogue = pd.concat([final_train, test])["item_id"].unique()
    disaggregated = evaluate_all_models_disaggregated(
        recommendations, final_train, test, catalogue, n_catalogue_items
    )
    disaggregated.to_csv(results_dir / "part2_disaggregated.csv", index=False)
    print("\nDisaggregated test results (mean over seeds):")
    print(disaggregated.drop(columns=["definition"]).round(4).to_string(index=False))

    # Sparsity ablation: same tuned settings, 50% and 20% of the training ratings
    full_runs = pd.concat(seed_tables).assign(training_fraction=1.0)
    sparse_runs = pd.concat(
        [
            sparsity_runs(spec, best_params[name], final_train, test, n_catalogue_items)
            for name, spec in specs.items()
        ]
    )
    all_runs = pd.concat([full_runs, sparse_runs], ignore_index=True)
    all_runs.to_csv(results_dir / "part2_sparsity_runs.csv", index=False)
    sparsity = summarise_sparsity(all_runs)
    sparsity.to_csv(results_dir / "part2_sparsity_summary.csv", index=False)
    print("\nSparsity ablation on test (mean and 95% CI over seeds):")
    print(sparsity.round(4).to_string(index=False))


def run_part3(train, validation, test, movies, catalogue, results_dir, figures_dir):
    """Track A: MMR re-ranking on top of ALS, swept over lambda (Lecture 5.1)."""
    als_params = json.loads((results_dir / "part2_best_params.json").read_text())["als"]
    final_train = pd.concat([train, validation], ignore_index=True)
    known_validation = validation[validation["user_id"].isin(train["user_id"])]

    # Validation: fitted on train, for choosing an operating point
    val_runs = mmr_sweep(
        als_params,
        train,
        build_user_item_matrix(train),
        known_validation,
        movies,
        catalogue,
    )
    val_summary = summarise_sweep(val_runs)
    val_summary.to_csv(results_dir / "part3_mmr_sweep_validation.csv", index=False)

    # Test: fitted on train + validation, reported in the Results Sheet
    test_runs = mmr_sweep(
        als_params,
        final_train,
        build_user_item_matrix(final_train),
        test,
        movies,
        catalogue,
    )
    test_runs.to_csv(results_dir / "part3_mmr_sweep_test_runs.csv", index=False)
    test_summary = summarise_sweep(test_runs)
    test_summary.to_csv(results_dir / "part3_mmr_sweep_test.csv", index=False)
    plot_frontier(test_summary, figures_dir / "part3_mmr_frontier.png")

    print("\nPart 3 (Track A) MMR sweep on test, mean over seeds:")
    print(test_summary.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Path to the ml-1m folder"
    )
    parser.add_argument(
        "--only-part3",
        action="store_true",
        help="Skip Parts 1-2 and reuse results/part2_best_params.json",
    )
    args = parser.parse_args()

    results_dir = REPO_ROOT / "results"
    figures_dir = REPO_ROOT / "reports" / "figures"

    # Load and split data
    ratings = load_ratings(args.data_dir)
    movies = load_movies(args.data_dir)
    n_catalogue_items = ratings["item_id"].nunique()
    catalogue = ratings["item_id"].unique()

    train, validation, test = split_ratings(ratings)

    if args.only_part3:
        run_part3(train, validation, test, movies, catalogue, results_dir, figures_dir)
        return

    run_eda(args.data_dir, results_dir, figures_dir)

    train_matrix = build_user_item_matrix(train)

    # Tune Item-KNN on validation users who have training history
    tuning_results, best_params = tune_item_knn(
        train_matrix=train_matrix,
        validation_data=validation,
        n=10,
        threshold=4,
        n_catalogue_items=n_catalogue_items,
    )
    tuning_results.to_csv(results_dir / "item_knn_tuning.csv", index=False)
    (results_dir / "item_knn_best_params.json").write_text(
        json.dumps(best_params, indent=2)
    )

    # Most Popular variants on the same validation users, for a fair comparison
    known_validation = validation[validation["user_id"].isin(train_matrix.index)]
    validation_summaries = evaluate_most_popular_variants(
        train, train_matrix, known_validation, n_catalogue_items
    )
    pd.DataFrame(validation_summaries)[SUMMARY_COLUMNS].to_csv(
        results_dir / "most_popular_validation.csv", index=False
    )

    # Refit every baseline on train + validation and score it once on test
    final_train = pd.concat([train, validation], ignore_index=True)
    final_matrix = build_user_item_matrix(final_train)

    knn_model = item_knn.fit_item_knn(final_matrix, **best_params)
    knn_summary, knn_per_user, knn_recommendations = evaluate_model(
        "item_knn",
        knn_model,
        item_knn.recommend,
        final_matrix,
        test,
        n_catalogue_items,
    )
    save_evaluation_results(knn_summary, knn_per_user, results_dir, "item_knn_test")

    test_summaries = [knn_summary] + evaluate_most_popular_variants(
        final_train, final_matrix, test, n_catalogue_items
    )
    test_results = pd.DataFrame(test_summaries)[SUMMARY_COLUMNS]
    test_results.to_csv(results_dir / "part1_test_results.csv", index=False)

    print("\nPart 1 test results:")
    print(test_results.round(4).to_string(index=False))

    # The brief requires self-written metrics to agree with a reference on a sample
    slide_check = check_slide_8()
    slide_check.to_csv(results_dir / "metrics_check_slide8.csv", index=False)
    sklearn_check = check_against_sklearn(knn_recommendations, relevant_items(test))
    sklearn_check.to_csv(results_dir / "metrics_check_sklearn.csv", index=False)
    max_gap = (sklearn_check["ndcg@10"] - sklearn_check["ndcg@10_sklearn"]).abs().max()

    print("\nMetrics check against Lecture 3.1, slide 8:")
    print(slide_check.round(2).to_string(index=False))
    print(
        f"Metrics check against scikit-learn on {len(sklearn_check)} test users: "
        f"largest NDCG@10 difference {max_gap:.2e}"
    )
    run_part2(train, validation, test, movies, n_catalogue_items, results_dir)
    run_part3(train, validation, test, movies, catalogue, results_dir, figures_dir)


if __name__ == "__main__":
    main()
