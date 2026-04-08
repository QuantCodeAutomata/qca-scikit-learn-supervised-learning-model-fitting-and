"""
Experiment 4: Scikit-Learn Unsupervised Learning — Clustering and Dimensionality Reduction

Applies and evaluates KMeans clustering, PCA-based dimensionality reduction,
and evaluation using internal clustering metrics.

Using scikit-learn cluster/decomposition/metrics API — Context7 confirmed (/websites/scikit-learn_stable)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.datasets import load_iris, make_blobs, load_digits
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_iris_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the Iris dataset.

    Returns
    -------
    X : feature matrix (150, 4)
    y : true species labels (150,)
    target_names : list of species names
    """
    iris = load_iris()
    return iris.data, iris.target, list(iris.target_names)


def load_blobs_data(
    n_samples: int = 500,
    n_features: int = 10,
    centers: int = 4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate isotropic Gaussian blobs for clustering.

    Parameters
    ----------
    n_samples : total number of samples
    n_features : number of features
    centers : number of cluster centers
    random_state : seed for reproducibility

    Returns
    -------
    X : feature matrix (n_samples, n_features)
    y : true cluster labels (n_samples,)
    """
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=centers,
        random_state=random_state,
    )
    return X, y


def load_digits_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the Digits dataset for PCA demonstration.

    Returns
    -------
    X : feature matrix (1797, 64)
    y : digit labels (1797,)
    """
    digits = load_digits()
    return digits.data, digits.target


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def standardize(
    X: np.ndarray,
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize features to zero mean and unit variance.

    Parameters
    ----------
    X : input feature matrix

    Returns
    -------
    X_scaled : standardized feature matrix
    scaler : fitted StandardScaler
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# ---------------------------------------------------------------------------
# KMeans sweep
# ---------------------------------------------------------------------------

def kmeans_sweep(
    X: np.ndarray,
    k_range: range | None = None,
    random_state: int = 42,
    n_init: int = 10,
) -> dict[int, dict]:
    """Fit KMeans for each k in k_range and record inertia and silhouette score.

    Parameters
    ----------
    X : standardized feature matrix
    k_range : range of k values to evaluate (default range(2, 11))
    random_state : seed for reproducibility
    n_init : number of KMeans initializations (default 10)

    Returns
    -------
    sweep_results : dict mapping k → {'inertia', 'silhouette', 'labels', 'model'}
    """
    if k_range is None:
        k_range = range(2, 11)

    sweep_results: dict[int, dict] = {}

    for k in k_range:
        # Using scikit-learn KMeans — Context7 confirmed
        km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = km.fit_predict(X)
        inertia = km.inertia_
        sil = silhouette_score(X, labels)

        sweep_results[k] = {
            "inertia": inertia,
            "silhouette": sil,
            "labels": labels,
            "model": km,
        }
        print(f"  k={k:2d}  inertia={inertia:10.2f}  silhouette={sil:.4f}")

    return sweep_results


def select_optimal_k(sweep_results: dict[int, dict]) -> int:
    """Select optimal k as the one with the highest silhouette score.

    Parameters
    ----------
    sweep_results : output of kmeans_sweep

    Returns
    -------
    optimal_k : int
    """
    optimal_k = max(sweep_results, key=lambda k: sweep_results[k]["silhouette"])
    print(f"\nOptimal k (max silhouette): {optimal_k}")
    return optimal_k


# ---------------------------------------------------------------------------
# Final clustering and Davies-Bouldin score
# ---------------------------------------------------------------------------

def fit_final_kmeans(
    X: np.ndarray,
    k: int,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[np.ndarray, KMeans, float]:
    """Fit KMeans with the optimal k and compute Davies-Bouldin score.

    Parameters
    ----------
    X : standardized feature matrix
    k : number of clusters
    random_state : seed for reproducibility
    n_init : number of KMeans initializations

    Returns
    -------
    labels : cluster assignment array
    model : fitted KMeans model
    db_score : Davies-Bouldin score (lower is better)
    """
    km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    labels = km.fit_predict(X)
    # Using scikit-learn davies_bouldin_score — Context7 confirmed
    db_score = davies_bouldin_score(X, labels)
    print(f"\nFinal KMeans (k={k}):")
    print(f"  Silhouette score:     {silhouette_score(X, labels):.4f}")
    print(f"  Davies-Bouldin score: {db_score:.4f}")
    return labels, km, db_score


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def apply_pca_2d(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """Reduce data to 2 principal components.

    Parameters
    ----------
    X : feature matrix

    Returns
    -------
    X_2d : 2-D projection (n_samples, 2)
    pca : fitted PCA object
    """
    # Using scikit-learn PCA — Context7 confirmed
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)
    print(f"\nPCA (2 components) explained variance ratio: "
          f"{pca.explained_variance_ratio_}")
    return X_2d, pca


def apply_pca_full(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """Apply PCA retaining all components to analyse explained variance.

    Parameters
    ----------
    X : feature matrix

    Returns
    -------
    X_pca : full PCA projection
    pca : fitted PCA object
    """
    pca = PCA(n_components=None, random_state=42)
    X_pca = pca.fit_transform(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumvar, 0.95)) + 1
    print(f"\nPCA (full) — components for 95% variance: {n_95}")
    return X_pca, pca


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_elbow_and_silhouette(
    sweep_results: dict[int, dict],
    dataset_name: str = "Dataset",
    save_path: str | None = None,
) -> None:
    """Plot inertia elbow curve and silhouette score vs k.

    Parameters
    ----------
    sweep_results : output of kmeans_sweep
    dataset_name : label for plot title
    save_path : file path to save the figure (optional)
    """
    ks = sorted(sweep_results.keys())
    inertias = [sweep_results[k]["inertia"] for k in ks]
    silhouettes = [sweep_results[k]["silhouette"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ks, inertias, "bo-", linewidth=2, markersize=7)
    ax1.set_title(f"Elbow Curve — {dataset_name}")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.grid(True, alpha=0.3)

    ax2.plot(ks, silhouettes, "rs-", linewidth=2, markersize=7)
    ax2.set_title(f"Silhouette Score — {dataset_name}")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"Exp 4 — KMeans Sweep ({dataset_name})", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_pca_scatter(
    X_2d: np.ndarray,
    labels_kmeans: np.ndarray,
    labels_true: np.ndarray,
    class_names: list[str] | None = None,
    save_path: str | None = None,
) -> None:
    """2D PCA scatter plot coloured by KMeans labels and true labels.

    Parameters
    ----------
    X_2d : 2-D PCA projection
    labels_kmeans : KMeans cluster assignments
    labels_true : ground-truth class labels
    class_names : names for true classes
    save_path : file path to save the figure (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # KMeans labels
    scatter1 = ax1.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=labels_kmeans, cmap="tab10", alpha=0.7, edgecolors="k", linewidths=0.3,
    )
    ax1.set_title("PCA 2D — KMeans Cluster Labels")
    ax1.set_xlabel("PC 1")
    ax1.set_ylabel("PC 2")
    plt.colorbar(scatter1, ax=ax1, label="Cluster")

    # True labels
    scatter2 = ax2.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=labels_true, cmap="tab10", alpha=0.7, edgecolors="k", linewidths=0.3,
    )
    ax2.set_title("PCA 2D — True Species Labels")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")
    if class_names:
        handles = [
            plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=plt.cm.tab10(i / len(class_names)),
                       markersize=8, label=name)
            for i, name in enumerate(class_names)
        ]
        ax2.legend(handles=handles, title="Species")

    plt.suptitle("Exp 4 — Iris PCA 2D Scatter", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_cumulative_variance(
    pca: PCA,
    n_95: int,
    save_path: str | None = None,
) -> None:
    """Plot cumulative explained variance ratio for digits PCA.

    Parameters
    ----------
    pca : fitted PCA object with all components
    n_95 : number of components needed for 95% variance
    save_path : file path to save the figure (optional)
    """
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(cumvar) + 1), cumvar, "b-", linewidth=1.5)
    ax.axhline(0.95, color="r", linestyle="--", label="95% threshold")
    ax.axvline(n_95, color="g", linestyle="--", label=f"{n_95} components")
    ax.set_title("Exp 4 — Digits PCA: Cumulative Explained Variance")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_4(results_dir: str = "results") -> dict:
    """Run the full Experiment 4 pipeline and return all results.

    Parameters
    ----------
    results_dir : directory to save plots and metrics

    Returns
    -------
    all_results : dict with clustering and PCA sub-dicts
    """
    import os
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "="*70)
    print("EXPERIMENT 4: Unsupervised Learning — Clustering and PCA")
    print("="*70)

    # --- Load datasets ---
    X_iris, y_iris, target_names = load_iris_data()
    X_blobs, y_blobs = load_blobs_data()
    X_digits, y_digits = load_digits_data()

    # --- Standardize ---
    X_iris_scaled, _ = standardize(X_iris)
    X_blobs_scaled, _ = standardize(X_blobs)

    # --- KMeans sweep on Iris ---
    print("\n--- KMeans Sweep on Iris ---")
    iris_sweep = kmeans_sweep(X_iris_scaled)
    plot_elbow_and_silhouette(
        iris_sweep, dataset_name="Iris",
        save_path=f"{results_dir}/exp4_iris_elbow_silhouette.png",
    )
    iris_optimal_k = select_optimal_k(iris_sweep)
    iris_labels, iris_km, iris_db = fit_final_kmeans(X_iris_scaled, iris_optimal_k)

    # --- KMeans sweep on Blobs ---
    print("\n--- KMeans Sweep on Blobs ---")
    blobs_sweep = kmeans_sweep(X_blobs_scaled)
    plot_elbow_and_silhouette(
        blobs_sweep, dataset_name="Blobs (4 centers)",
        save_path=f"{results_dir}/exp4_blobs_elbow_silhouette.png",
    )
    blobs_optimal_k = select_optimal_k(blobs_sweep)
    blobs_labels, blobs_km, blobs_db = fit_final_kmeans(X_blobs_scaled, blobs_optimal_k)

    # Validate silhouette > 0.5 for blobs
    blobs_sil = silhouette_score(X_blobs_scaled, blobs_labels)
    assert blobs_sil > 0.5, f"Blobs silhouette {blobs_sil:.4f} should exceed 0.5"

    # --- PCA on Iris (2D scatter) ---
    print("\n--- PCA 2D Visualisation on Iris ---")
    X_iris_2d, iris_pca_2d = apply_pca_2d(X_iris_scaled)
    plot_pca_scatter(
        X_iris_2d, iris_labels, y_iris, class_names=target_names,
        save_path=f"{results_dir}/exp4_iris_pca_scatter.png",
    )

    # --- PCA on Digits (cumulative variance) ---
    print("\n--- PCA Full on Digits ---")
    X_digits_pca, digits_pca = apply_pca_full(X_digits)
    cumvar = np.cumsum(digits_pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumvar, 0.95)) + 1
    plot_cumulative_variance(
        digits_pca, n_95,
        save_path=f"{results_dir}/exp4_digits_pca_variance.png",
    )

    print(f"\n--- Summary ---")
    print(f"Iris optimal k:   {iris_optimal_k}  (DB score: {iris_db:.4f})")
    print(f"Blobs optimal k:  {blobs_optimal_k}  (DB score: {blobs_db:.4f})")
    print(f"Digits PCA 95% variance: {n_95} components")

    return {
        "iris": {
            "sweep": iris_sweep,
            "optimal_k": iris_optimal_k,
            "labels": iris_labels,
            "db_score": iris_db,
            "pca_2d": iris_pca_2d,
        },
        "blobs": {
            "sweep": blobs_sweep,
            "optimal_k": blobs_optimal_k,
            "labels": blobs_labels,
            "db_score": blobs_db,
            "silhouette": blobs_sil,
        },
        "digits_pca": {
            "pca": digits_pca,
            "n_components_95": n_95,
        },
    }


if __name__ == "__main__":
    run_experiment_4()
