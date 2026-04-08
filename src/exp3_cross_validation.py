"""
Experiment 3: Scikit-Learn Cross-Validation and Hyperparameter Tuning

Implements k-fold cross-validation and systematic hyperparameter search
(GridSearchCV and RandomizedSearchCV) to identify optimal model configurations
and produce unbiased performance estimates.

Using scikit-learn model_selection API — Context7 confirmed (/websites/scikit-learn_stable)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.datasets import load_iris, load_digits
from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_iris_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the Iris dataset.

    Returns
    -------
    X : feature matrix (150, 4)
    y : target vector (150,)
    """
    iris = load_iris()
    return iris.data, iris.target


def load_digits_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the Digits dataset.

    Returns
    -------
    X : feature matrix (1797, 64)
    y : target vector (1797,)
    """
    digits = load_digits()
    return digits.data, digits.target


# ---------------------------------------------------------------------------
# Cross-validation comparison
# ---------------------------------------------------------------------------

def run_cross_validation_comparison(
    X: np.ndarray,
    y: np.ndarray,
    model: object | None = None,
    cv_folds: list[int] | None = None,
) -> dict[int, dict]:
    """Run cross-validation with multiple fold counts and compare variance.

    Parameters
    ----------
    X : feature matrix
    y : target vector
    model : sklearn estimator (default KNeighborsClassifier(n_neighbors=5))
    cv_folds : list of fold counts to evaluate (default [5, 10])

    Returns
    -------
    results : dict mapping n_folds → {'scores', 'mean', 'std'}
    """
    if model is None:
        model = KNeighborsClassifier(n_neighbors=5)
    if cv_folds is None:
        cv_folds = [5, 10]

    results: dict[int, dict] = {}

    for cv in cv_folds:
        # Using scikit-learn cross_val_score — Context7 confirmed
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        results[cv] = {
            "scores": scores,
            "mean": scores.mean(),
            "std": scores.std(),
        }
        print(f"\n{cv}-fold CV (KNeighborsClassifier, n_neighbors=5):")
        print(f"  Scores: {np.round(scores, 4)}")
        print(f"  Mean:   {scores.mean():.4f}")
        print(f"  Std:    {scores.std():.4f}")

    return results


# ---------------------------------------------------------------------------
# GridSearchCV
# ---------------------------------------------------------------------------

def run_grid_search_knn(
    X: np.ndarray,
    y: np.ndarray,
) -> GridSearchCV:
    """Exhaustive hyperparameter search for KNeighborsClassifier on Iris.

    Hyperparameter grid:
        n_neighbors : [1, 3, 5, 7, 9, 11]
        weights     : ['uniform', 'distance']
        metric      : ['euclidean', 'manhattan']

    Parameters
    ----------
    X : feature matrix
    y : target vector

    Returns
    -------
    grid_search : fitted GridSearchCV object
    """
    param_grid = {
        "n_neighbors": [1, 3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }

    # Using scikit-learn GridSearchCV — Context7 confirmed
    grid_search = GridSearchCV(
        KNeighborsClassifier(),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    grid_search.fit(X, y)

    print(f"\nGridSearchCV (KNeighborsClassifier on Iris):")
    print(f"  Best params:  {grid_search.best_params_}")
    print(f"  Best CV score: {grid_search.best_score_:.4f}")

    # Display top-5 results as DataFrame
    cv_df = pd.DataFrame(grid_search.cv_results_)
    top5 = cv_df.sort_values("mean_test_score", ascending=False).head(5)[
        ["param_n_neighbors", "param_weights", "param_metric",
         "mean_test_score", "std_test_score"]
    ]
    print(f"\n  Top-5 parameter combinations:\n{top5.to_string(index=False)}")

    return grid_search


# ---------------------------------------------------------------------------
# RandomizedSearchCV
# ---------------------------------------------------------------------------

def run_randomized_search_svc(
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int = 20,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """Randomized hyperparameter search for SVC on Digits dataset.

    Hyperparameter distributions:
        C      : [0.1, 1, 10, 100]
        gamma  : [1, 0.1, 0.01, 0.001]
        kernel : ['rbf', 'linear', 'poly']

    Parameters
    ----------
    X : feature matrix
    y : target vector
    n_iter : number of parameter settings sampled (default 20)
    random_state : seed for reproducibility (default 42)

    Returns
    -------
    rand_search : fitted RandomizedSearchCV object
    """
    param_distributions = {
        "C": [0.1, 1, 10, 100],
        "gamma": [1, 0.1, 0.01, 0.001],
        "kernel": ["rbf", "linear", "poly"],
    }

    # Using scikit-learn RandomizedSearchCV — Context7 confirmed
    rand_search = RandomizedSearchCV(
        SVC(),
        param_distributions,
        n_iter=n_iter,
        cv=5,
        scoring="accuracy",
        random_state=random_state,
        n_jobs=-1,
        return_train_score=True,
    )
    rand_search.fit(X, y)

    print(f"\nRandomizedSearchCV (SVC on Digits, n_iter={n_iter}):")
    print(f"  Best params:   {rand_search.best_params_}")
    print(f"  Best CV score: {rand_search.best_score_:.4f}")

    return rand_search


# ---------------------------------------------------------------------------
# Final evaluation on held-out test set
# ---------------------------------------------------------------------------

def evaluate_best_model(
    best_estimator: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Best Model",
) -> float:
    """Evaluate the best estimator on a held-out test set.

    Parameters
    ----------
    best_estimator : fitted sklearn estimator
    X_test : test feature matrix
    y_test : test target vector
    model_name : label for printing

    Returns
    -------
    test_accuracy : float
    """
    y_pred = best_estimator.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\n{model_name} — Test set accuracy: {test_acc:.4f}")
    return test_acc


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_cv_score_comparison(
    cv_results: dict[int, dict],
    save_path: str | None = None,
) -> None:
    """Box plot comparing score distributions across fold counts.

    Parameters
    ----------
    cv_results : output of run_cross_validation_comparison
    save_path : file path to save the figure (optional)
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [f"{k}-fold" for k in cv_results]
    data = [v["scores"] for v in cv_results.values()]
    ax.boxplot(data, labels=labels, patch_artist=True,
               boxprops=dict(facecolor="lightblue"))
    ax.set_title("Exp 3 — Cross-Validation Score Distribution")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("CV Strategy")
    ax.set_ylim(0.8, 1.05)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_grid_search_heatmap(
    grid_search: GridSearchCV,
    save_path: str | None = None,
) -> None:
    """Heatmap of GridSearchCV mean test scores (n_neighbors vs metric).

    Parameters
    ----------
    grid_search : fitted GridSearchCV object
    save_path : file path to save the figure (optional)
    """
    cv_df = pd.DataFrame(grid_search.cv_results_)

    # Pivot for uniform weights only for clarity
    pivot_data = cv_df[cv_df["param_weights"] == "uniform"].pivot_table(
        index="param_n_neighbors",
        columns="param_metric",
        values="mean_test_score",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot_data.values, cmap="YlGn", aspect="auto")
    plt.colorbar(im, ax=ax, label="Mean CV Accuracy")
    ax.set_xticks(range(len(pivot_data.columns)))
    ax.set_xticklabels(pivot_data.columns)
    ax.set_yticks(range(len(pivot_data.index)))
    ax.set_yticklabels(pivot_data.index)
    ax.set_xlabel("Metric")
    ax.set_ylabel("n_neighbors")
    ax.set_title("Exp 3 — GridSearchCV: KNN Accuracy (uniform weights)")

    for i in range(pivot_data.shape[0]):
        for j in range(pivot_data.shape[1]):
            ax.text(j, i, f"{pivot_data.values[i, j]:.3f}",
                    ha="center", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_search_comparison(
    grid_search: GridSearchCV,
    rand_search: RandomizedSearchCV,
    save_path: str | None = None,
) -> None:
    """Bar chart comparing best CV scores of GridSearch vs RandomizedSearch.

    Parameters
    ----------
    grid_search : fitted GridSearchCV
    rand_search : fitted RandomizedSearchCV
    save_path : file path to save the figure (optional)
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    names = ["GridSearchCV\n(KNN, Iris)", "RandomizedSearchCV\n(SVC, Digits)"]
    scores = [grid_search.best_score_, rand_search.best_score_]
    colors = ["steelblue", "coral"]
    bars = ax.bar(names, scores, color=colors, edgecolor="k", width=0.5)
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{score:.4f}",
            ha="center", va="bottom", fontsize=11,
        )
    ax.set_ylim(0.8, 1.05)
    ax.set_ylabel("Best CV Accuracy")
    ax.set_title("Exp 3 — GridSearch vs RandomizedSearch Best Scores")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_3(results_dir: str = "results") -> dict:
    """Run the full Experiment 3 pipeline and return all results.

    Parameters
    ----------
    results_dir : directory to save plots and metrics

    Returns
    -------
    all_results : dict with 'cv_comparison', 'grid_search', 'rand_search' sub-dicts
    """
    import os
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "="*70)
    print("EXPERIMENT 3: Cross-Validation and Hyperparameter Tuning")
    print("="*70)

    # --- Load datasets ---
    X_iris, y_iris = load_iris_data()
    X_digits, y_digits = load_digits_data()

    # --- Cross-validation comparison (5-fold vs 10-fold) ---
    print("\n--- Cross-Validation Comparison (Iris) ---")
    cv_results = run_cross_validation_comparison(X_iris, y_iris, cv_folds=[5, 10])
    plot_cv_score_comparison(
        cv_results,
        save_path=f"{results_dir}/exp3_cv_comparison.png",
    )

    # --- GridSearchCV on Iris ---
    print("\n--- GridSearchCV: KNeighborsClassifier on Iris ---")
    grid_search = run_grid_search_knn(X_iris, y_iris)
    plot_grid_search_heatmap(
        grid_search,
        save_path=f"{results_dir}/exp3_gridsearch_heatmap.png",
    )

    # --- RandomizedSearchCV on Digits ---
    print("\n--- RandomizedSearchCV: SVC on Digits ---")
    rand_search = run_randomized_search_svc(X_digits, y_digits)
    plot_search_comparison(
        grid_search, rand_search,
        save_path=f"{results_dir}/exp3_search_comparison.png",
    )

    # --- Final evaluation on held-out test set ---
    print("\n--- Final Evaluation on Held-Out Test Sets ---")
    X_iris_train, X_iris_test, y_iris_train, y_iris_test = train_test_split(
        X_iris, y_iris, test_size=0.3, random_state=42
    )
    X_dig_train, X_dig_test, y_dig_train, y_dig_test = train_test_split(
        X_digits, y_digits, test_size=0.3, random_state=42
    )

    # Refit best KNN on iris train, evaluate on iris test
    best_knn = grid_search.best_estimator_
    best_knn.fit(X_iris_train, y_iris_train)
    knn_test_acc = evaluate_best_model(best_knn, X_iris_test, y_iris_test, "Best KNN (Iris)")

    # Refit best SVC on digits train, evaluate on digits test
    best_svc = rand_search.best_estimator_
    best_svc.fit(X_dig_train, y_dig_train)
    svc_test_acc = evaluate_best_model(best_svc, X_dig_test, y_dig_test, "Best SVC (Digits)")

    return {
        "cv_comparison": cv_results,
        "grid_search": grid_search,
        "rand_search": rand_search,
        "knn_test_accuracy": knn_test_acc,
        "svc_test_accuracy": svc_test_acc,
    }


if __name__ == "__main__":
    run_experiment_3()
