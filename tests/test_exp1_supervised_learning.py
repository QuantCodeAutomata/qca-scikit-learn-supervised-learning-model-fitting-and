"""
Tests for Experiment 1: Supervised Learning Model Fitting and Evaluation Pipeline.

Validates:
- Correct data loading and splitting
- Model fitting and prediction without errors
- Classification metrics shape and range
- Regression metrics (positive R²)
- Reproducibility with random_state=42
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_diabetes
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import accuracy_score, r2_score

from src.exp1_supervised_learning import (
    load_classification_data,
    load_regression_data,
    split_data,
    run_classification_models,
    run_regression_models,
)


# ---------------------------------------------------------------------------
# Data loading tests
# ---------------------------------------------------------------------------

def test_load_classification_data_shape() -> None:
    """Iris dataset should have 150 samples and 4 features."""
    X, y, target_names = load_classification_data()
    assert X.shape == (150, 4), f"Expected (150, 4), got {X.shape}"
    assert y.shape == (150,), f"Expected (150,), got {y.shape}"
    assert len(target_names) == 3


def test_load_regression_data_shape() -> None:
    """Diabetes dataset should have 442 samples and 10 features."""
    X, y = load_regression_data()
    assert X.shape == (442, 10), f"Expected (442, 10), got {X.shape}"
    assert y.shape == (442,), f"Expected (442,), got {y.shape}"


def test_load_classification_data_no_nan() -> None:
    """Iris dataset should contain no NaN values."""
    X, y, _ = load_classification_data()
    assert not np.isnan(X).any(), "Iris X contains NaN"
    assert not np.isnan(y).any(), "Iris y contains NaN"


def test_load_regression_data_no_nan() -> None:
    """Diabetes dataset should contain no NaN values."""
    X, y = load_regression_data()
    assert not np.isnan(X).any(), "Diabetes X contains NaN"
    assert not np.isnan(y).any(), "Diabetes y contains NaN"


# ---------------------------------------------------------------------------
# Train/test split tests
# ---------------------------------------------------------------------------

def test_split_data_sizes() -> None:
    """70/30 split should produce correct sample counts."""
    X, y, _ = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3, random_state=42)
    assert X_train.shape[0] + X_test.shape[0] == 150
    assert abs(X_test.shape[0] / 150 - 0.3) < 0.05


def test_split_data_reproducibility() -> None:
    """Same random_state should produce identical splits."""
    X, y, _ = load_classification_data()
    X_train1, X_test1, _, _ = split_data(X, y, random_state=42)
    X_train2, X_test2, _, _ = split_data(X, y, random_state=42)
    np.testing.assert_array_equal(X_train1, X_train2)
    np.testing.assert_array_equal(X_test1, X_test2)


def test_split_data_different_seeds() -> None:
    """Different random_state values should produce different splits."""
    X, y, _ = load_classification_data()
    X_train1, _, _, _ = split_data(X, y, random_state=42)
    X_train2, _, _, _ = split_data(X, y, random_state=0)
    assert not np.array_equal(X_train1, X_train2)


# ---------------------------------------------------------------------------
# Classification model tests
# ---------------------------------------------------------------------------

def test_classification_models_accuracy_above_85() -> None:
    """Both classifiers should achieve >85% accuracy on Iris."""
    X, y, target_names = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_classification_models(X_train, X_test, y_train, y_test, target_names)

    for name, res in results.items():
        assert res["accuracy"] > 0.85, (
            f"{name} accuracy {res['accuracy']:.4f} should be > 0.85"
        )


def test_classification_confusion_matrix_shape() -> None:
    """Confusion matrix should be square with shape (n_classes, n_classes)."""
    X, y, target_names = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_classification_models(X_train, X_test, y_train, y_test, target_names)

    n_classes = len(np.unique(y))
    for name, res in results.items():
        cm = res["confusion_matrix"]
        assert cm.shape == (n_classes, n_classes), (
            f"{name} CM shape {cm.shape} != ({n_classes}, {n_classes})"
        )


def test_classification_confusion_matrix_sum() -> None:
    """Confusion matrix row sums should equal test set class counts."""
    X, y, target_names = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_classification_models(X_train, X_test, y_train, y_test, target_names)

    for name, res in results.items():
        cm = res["confusion_matrix"]
        assert cm.sum() == len(y_test), (
            f"{name} CM total {cm.sum()} != {len(y_test)}"
        )


def test_classification_accuracy_range() -> None:
    """Accuracy should be between 0 and 1."""
    X, y, target_names = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_classification_models(X_train, X_test, y_train, y_test, target_names)

    for name, res in results.items():
        assert 0.0 <= res["accuracy"] <= 1.0, (
            f"{name} accuracy {res['accuracy']} out of [0, 1]"
        )


def test_classification_report_is_string() -> None:
    """Classification report should be a non-empty string."""
    X, y, target_names = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_classification_models(X_train, X_test, y_train, y_test, target_names)

    for name, res in results.items():
        assert isinstance(res["classification_report"], str)
        assert len(res["classification_report"]) > 0


# ---------------------------------------------------------------------------
# Regression model tests
# ---------------------------------------------------------------------------

def test_regression_models_positive_r2() -> None:
    """Both regression models should yield positive R² on Diabetes."""
    X, y = load_regression_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_regression_models(X_train, X_test, y_train, y_test)

    for name, res in results.items():
        assert res["R2"] > 0, (
            f"{name} R² {res['R2']:.4f} should be positive"
        )


def test_regression_models_mae_positive() -> None:
    """MAE should be non-negative."""
    X, y = load_regression_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_regression_models(X_train, X_test, y_train, y_test)

    for name, res in results.items():
        assert res["MAE"] >= 0, f"{name} MAE {res['MAE']} should be >= 0"


def test_regression_models_mse_positive() -> None:
    """MSE should be non-negative."""
    X, y = load_regression_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_regression_models(X_train, X_test, y_train, y_test)

    for name, res in results.items():
        assert res["MSE"] >= 0, f"{name} MSE {res['MSE']} should be >= 0"


def test_regression_prediction_shape() -> None:
    """Predictions should have the same length as y_test."""
    X, y = load_regression_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_regression_models(X_train, X_test, y_train, y_test)

    for name, res in results.items():
        assert len(res["y_pred"]) == len(y_test), (
            f"{name} prediction length mismatch"
        )


def test_linear_regression_r2_above_threshold() -> None:
    """LinearRegression should achieve R² > 0.4 on Diabetes."""
    X, y = load_regression_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = run_regression_models(X_train, X_test, y_train, y_test)
    assert results["LinearRegression"]["R2"] > 0.4, (
        f"LinearRegression R² {results['LinearRegression']['R2']:.4f} should be > 0.4"
    )


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_knn_single_neighbor() -> None:
    """KNN with n_neighbors=1 should perfectly fit training data."""
    X, y, _ = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, knn.predict(X_train))
    assert train_acc == 1.0, "KNN(n=1) should have 100% training accuracy"


def test_logistic_regression_reproducibility() -> None:
    """LogisticRegression with same random_state should give identical predictions."""
    X, y, _ = load_classification_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    lr1 = LogisticRegression(max_iter=1000, random_state=42)
    lr1.fit(X_train, y_train)
    pred1 = lr1.predict(X_test)

    lr2 = LogisticRegression(max_iter=1000, random_state=42)
    lr2.fit(X_train, y_train)
    pred2 = lr2.predict(X_test)

    np.testing.assert_array_equal(pred1, pred2)
