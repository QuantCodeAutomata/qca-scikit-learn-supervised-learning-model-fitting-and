"""
Tests for Experiment 4: Unsupervised Learning — Clustering and PCA.

Validates:
- KMeans sweep produces valid inertia and silhouette scores
- Optimal k selection logic
- Davies-Bouldin score computation
- PCA dimensionality reduction
- Silhouette > 0.5 for blobs data
- PCA 95% variance threshold for digits
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.exp4_unsupervised import (
    load_iris_data,
    load_blobs_data,
    load_digits_data,
    standardize,
    kmeans_sweep,
    select_optimal_k,
    fit_final_kmeans,
    apply_pca_2d,
    apply_pca_full,
)


# ---------------------------------------------------------------------------
# Data loading tests
# ---------------------------------------------------------------------------

def test_iris_data_shape() -> None:
    """Iris dataset should have 150 samples and 4 features."""
    X, y, target_names = load_iris_data()
    assert X.shape == (150, 4)
    assert y.shape == (150,)
    assert len(target_names) == 3


def test_blobs_data_shape() -> None:
    """Blobs dataset should have 500 samples and 10 features."""
    X, y = load_blobs_data(n_samples=500, n_features=10, centers=4)
    assert X.shape == (500, 10)
    assert y.shape == (500,)


def test_blobs_data_centers() -> None:
    """Blobs dataset should have exactly 4 true cluster centers."""
    X, y = load_blobs_data(centers=4)
    assert len(np.unique(y)) == 4


def test_digits_data_shape() -> None:
    """Digits dataset should have 1797 samples and 64 features."""
    X, y = load_digits_data()
    assert X.shape == (1797, 64)
    assert y.shape == (1797,)


# ---------------------------------------------------------------------------
# Standardization tests
# ---------------------------------------------------------------------------

def test_standardize_mean_zero() -> None:
    """Standardized data should have mean ≈ 0."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    assert abs(X_scaled.mean()) < 1e-10


def test_standardize_std_one() -> None:
    """Standardized data should have std ≈ 1."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    assert abs(X_scaled.std() - 1.0) < 1e-6


def test_standardize_shape_preserved() -> None:
    """Standardization should not change data shape."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    assert X_scaled.shape == X.shape


# ---------------------------------------------------------------------------
# KMeans sweep tests
# ---------------------------------------------------------------------------

def test_kmeans_sweep_keys() -> None:
    """Sweep results should contain all k values in the range."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 6))
    assert set(sweep.keys()) == {2, 3, 4, 5}


def test_kmeans_sweep_inertia_decreasing() -> None:
    """Inertia should decrease (or stay equal) as k increases."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 8))
    ks = sorted(sweep.keys())
    inertias = [sweep[k]["inertia"] for k in ks]
    for i in range(len(inertias) - 1):
        assert inertias[i] >= inertias[i + 1] - 1e-6, (
            f"Inertia increased from k={ks[i]} to k={ks[i+1]}"
        )


def test_kmeans_sweep_silhouette_range() -> None:
    """Silhouette scores should be in [-1, 1]."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 6))
    for k, res in sweep.items():
        assert -1.0 <= res["silhouette"] <= 1.0, (
            f"k={k} silhouette {res['silhouette']} out of [-1, 1]"
        )


def test_kmeans_sweep_labels_shape() -> None:
    """Labels array should have same length as input data."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 5))
    for k, res in sweep.items():
        assert len(res["labels"]) == len(X_scaled)


def test_kmeans_sweep_labels_unique_count() -> None:
    """Number of unique labels should equal k."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 6))
    for k, res in sweep.items():
        assert len(np.unique(res["labels"])) == k, (
            f"k={k}: unique labels {len(np.unique(res['labels']))} != {k}"
        )


# ---------------------------------------------------------------------------
# Optimal k selection tests
# ---------------------------------------------------------------------------

def test_select_optimal_k_returns_valid_k() -> None:
    """Optimal k should be one of the keys in sweep_results."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 8))
    optimal_k = select_optimal_k(sweep)
    assert optimal_k in sweep.keys()


def test_select_optimal_k_maximizes_silhouette() -> None:
    """Optimal k should have the highest silhouette score."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 8))
    optimal_k = select_optimal_k(sweep)
    max_sil = max(sweep[k]["silhouette"] for k in sweep)
    assert sweep[optimal_k]["silhouette"] == max_sil


# ---------------------------------------------------------------------------
# Final KMeans tests
# ---------------------------------------------------------------------------

def test_fit_final_kmeans_returns_correct_types() -> None:
    """fit_final_kmeans should return labels, KMeans model, and float DB score."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    labels, model, db_score = fit_final_kmeans(X_scaled, k=3)
    assert isinstance(labels, np.ndarray)
    assert isinstance(model, KMeans)
    assert isinstance(db_score, float)


def test_fit_final_kmeans_db_score_positive() -> None:
    """Davies-Bouldin score should be positive."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    _, _, db_score = fit_final_kmeans(X_scaled, k=3)
    assert db_score > 0, f"DB score {db_score} should be positive"


def test_blobs_silhouette_above_threshold() -> None:
    """Blobs data with optimal k should have silhouette > 0.5."""
    X, _ = load_blobs_data(n_samples=500, n_features=10, centers=4)
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 8))
    optimal_k = select_optimal_k(sweep)
    labels, _, _ = fit_final_kmeans(X_scaled, optimal_k)
    sil = silhouette_score(X_scaled, labels)
    assert sil > 0.5, f"Blobs silhouette {sil:.4f} should exceed 0.5"


def test_blobs_optimal_k_is_four() -> None:
    """Optimal k for blobs with 4 centers should be 4."""
    X, _ = load_blobs_data(n_samples=500, n_features=10, centers=4)
    X_scaled, _ = standardize(X)
    sweep = kmeans_sweep(X_scaled, k_range=range(2, 8))
    optimal_k = select_optimal_k(sweep)
    assert optimal_k == 4, f"Expected optimal k=4, got {optimal_k}"


# ---------------------------------------------------------------------------
# PCA tests
# ---------------------------------------------------------------------------

def test_pca_2d_output_shape() -> None:
    """PCA 2D should produce (n_samples, 2) output."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    X_2d, pca = apply_pca_2d(X_scaled)
    assert X_2d.shape == (150, 2)


def test_pca_2d_explained_variance_positive() -> None:
    """PCA explained variance ratios should be positive."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    _, pca = apply_pca_2d(X_scaled)
    assert all(v > 0 for v in pca.explained_variance_ratio_)


def test_pca_2d_explained_variance_sum_leq_one() -> None:
    """Sum of 2-component explained variance should be ≤ 1."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    _, pca = apply_pca_2d(X_scaled)
    assert sum(pca.explained_variance_ratio_) <= 1.0 + 1e-10


def test_pca_full_cumulative_variance_reaches_one() -> None:
    """Full PCA cumulative variance should reach 1.0."""
    X, y = load_digits_data()
    _, pca = apply_pca_full(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    assert abs(cumvar[-1] - 1.0) < 1e-6


def test_pca_full_95_variance_components_range() -> None:
    """Digits PCA should need between 20 and 64 components for 95% variance."""
    X, y = load_digits_data()
    _, pca = apply_pca_full(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_95 = int(np.searchsorted(cumvar, 0.95)) + 1
    assert 20 <= n_95 <= 64, (
        f"Expected 20-64 components for 95% variance, got {n_95}"
    )


def test_pca_full_output_shape() -> None:
    """Full PCA output should have shape (n_samples, n_features)."""
    X, y = load_digits_data()
    X_pca, pca = apply_pca_full(X)
    assert X_pca.shape[0] == X.shape[0]
    assert X_pca.shape[1] <= X.shape[1]


def test_pca_components_orthogonal() -> None:
    """PCA components should be orthogonal (dot product ≈ 0)."""
    X, _, _ = load_iris_data()
    X_scaled, _ = standardize(X)
    _, pca = apply_pca_2d(X_scaled)
    dot = np.dot(pca.components_[0], pca.components_[1])
    assert abs(dot) < 1e-10, f"PCA components not orthogonal: dot={dot}"
