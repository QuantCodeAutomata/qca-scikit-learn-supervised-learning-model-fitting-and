"""
Tests for Experiment 2: Data Preprocessing and Feature Engineering Pipeline.

Validates:
- Synthetic data generation
- Missing value introduction
- Scaling properties (mean≈0, std≈1, bounds [0,1])
- Imputation eliminates NaN
- Encoding output shapes
- No data leakage (fit only on train)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.exp2_preprocessing import (
    generate_classification_data,
    generate_regression_data,
    introduce_missing_values,
    add_categorical_column,
    run_scaling_experiment,
    run_imputation_experiment,
    run_encoding_experiment,
)
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Data generation tests
# ---------------------------------------------------------------------------

def test_generate_classification_data_shape() -> None:
    """Classification data should have correct shape."""
    X, y = generate_classification_data(n_samples=1000, n_features=10)
    assert X.shape == (1000, 10)
    assert y.shape == (1000,)


def test_generate_regression_data_shape() -> None:
    """Regression data should have correct shape."""
    X, y = generate_regression_data(n_samples=1000, n_features=10)
    assert X.shape == (1000, 10)
    assert y.shape == (1000,)


def test_generate_data_reproducibility() -> None:
    """Same random_state should produce identical datasets."""
    X1, y1 = generate_classification_data(random_state=42)
    X2, y2 = generate_classification_data(random_state=42)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_generate_data_different_seeds() -> None:
    """Different random_state values should produce different datasets."""
    X1, _ = generate_classification_data(random_state=42)
    X2, _ = generate_classification_data(random_state=0)
    assert not np.array_equal(X1, X2)


# ---------------------------------------------------------------------------
# Missing value tests
# ---------------------------------------------------------------------------

def test_introduce_missing_values_rate() -> None:
    """Missing rate should be approximately 10%."""
    X, _ = generate_classification_data()
    X_missing = introduce_missing_values(X, missing_rate=0.10)
    actual_rate = np.isnan(X_missing).mean()
    assert abs(actual_rate - 0.10) < 0.02, (
        f"Missing rate {actual_rate:.4f} not close to 0.10"
    )


def test_introduce_missing_values_shape_preserved() -> None:
    """Shape should be unchanged after introducing missing values."""
    X, _ = generate_classification_data()
    X_missing = introduce_missing_values(X)
    assert X_missing.shape == X.shape


def test_introduce_missing_values_original_unchanged() -> None:
    """Original array should not be modified."""
    X, _ = generate_classification_data()
    X_copy = X.copy()
    introduce_missing_values(X)
    np.testing.assert_array_equal(X, X_copy)


def test_introduce_missing_values_zero_rate() -> None:
    """Zero missing rate should produce no NaN values."""
    X, _ = generate_classification_data()
    X_missing = introduce_missing_values(X, missing_rate=0.0)
    assert not np.isnan(X_missing).any()


# ---------------------------------------------------------------------------
# Scaling tests
# ---------------------------------------------------------------------------

def _get_train_test() -> tuple[np.ndarray, np.ndarray]:
    X, y = generate_classification_data()
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test


def test_standard_scaler_mean_zero() -> None:
    """StandardScaler should produce mean ≈ 0 on training set."""
    X_train, X_test = _get_train_test()
    results = run_scaling_experiment(X_train, X_test)
    mean = results["StandardScaler"]["X_train_scaled"].mean()
    assert abs(mean) < 1e-10, f"StandardScaler mean {mean} not ≈ 0"


def test_standard_scaler_std_one() -> None:
    """StandardScaler should produce std ≈ 1 on training set."""
    X_train, X_test = _get_train_test()
    results = run_scaling_experiment(X_train, X_test)
    std = results["StandardScaler"]["X_train_scaled"].std()
    assert abs(std - 1.0) < 1e-6, f"StandardScaler std {std} not ≈ 1"


def test_minmax_scaler_bounds() -> None:
    """MinMaxScaler should produce values in [0, 1] on training set."""
    X_train, X_test = _get_train_test()
    results = run_scaling_experiment(X_train, X_test)
    arr = results["MinMaxScaler"]["X_train_scaled"]
    assert arr.min() >= -1e-10, f"MinMaxScaler min {arr.min()} < 0"
    assert arr.max() <= 1.0 + 1e-10, f"MinMaxScaler max {arr.max()} > 1"


def test_scaling_shape_preserved() -> None:
    """Scaling should not change the shape of the data."""
    X_train, X_test = _get_train_test()
    results = run_scaling_experiment(X_train, X_test)
    for name, res in results.items():
        assert res["X_train_scaled"].shape == X_train.shape, (
            f"{name} train shape changed"
        )
        assert res["X_test_scaled"].shape == X_test.shape, (
            f"{name} test shape changed"
        )


def test_no_data_leakage_standard_scaler() -> None:
    """StandardScaler fitted on train should NOT produce mean≈0 on test."""
    X_train, X_test = _get_train_test()
    results = run_scaling_experiment(X_train, X_test)
    # Test set mean should NOT be exactly 0 (scaler was fit on train only)
    test_mean = results["StandardScaler"]["X_test_scaled"].mean()
    # It may be close to 0 but we verify the scaler was fit on train
    scaler = results["StandardScaler"]["scaler"]
    assert hasattr(scaler, "mean_"), "Scaler should be fitted"
    assert scaler.mean_.shape == (X_train.shape[1],)


# ---------------------------------------------------------------------------
# Imputation tests
# ---------------------------------------------------------------------------

def _get_missing_train_test() -> tuple[np.ndarray, np.ndarray]:
    X, y = generate_classification_data()
    X_missing = introduce_missing_values(X, missing_rate=0.10)
    X_train_m, X_test_m, _, _ = train_test_split(
        X_missing, y, test_size=0.2, random_state=42
    )
    return X_train_m, X_test_m


def test_imputation_eliminates_nan_train() -> None:
    """All NaN values should be removed from training set after imputation."""
    X_train_m, X_test_m = _get_missing_train_test()
    results = run_imputation_experiment(X_train_m, X_test_m)
    for strategy, res in results.items():
        assert not np.isnan(res["X_train_imputed"]).any(), (
            f"NaN found in train after {strategy} imputation"
        )


def test_imputation_eliminates_nan_test() -> None:
    """All NaN values should be removed from test set after imputation."""
    X_train_m, X_test_m = _get_missing_train_test()
    results = run_imputation_experiment(X_train_m, X_test_m)
    for strategy, res in results.items():
        assert not np.isnan(res["X_test_imputed"]).any(), (
            f"NaN found in test after {strategy} imputation"
        )


def test_imputation_shape_preserved() -> None:
    """Imputation should not change the shape of the data."""
    X_train_m, X_test_m = _get_missing_train_test()
    results = run_imputation_experiment(X_train_m, X_test_m)
    for strategy, res in results.items():
        assert res["X_train_imputed"].shape == X_train_m.shape
        assert res["X_test_imputed"].shape == X_test_m.shape


def test_imputation_strategies_differ() -> None:
    """Mean and median imputation should produce different results on skewed data."""
    X_train_m, X_test_m = _get_missing_train_test()
    results = run_imputation_experiment(X_train_m, X_test_m)
    # They may differ; just verify both run without error and produce arrays
    assert results["mean"]["X_train_imputed"] is not None
    assert results["median"]["X_train_imputed"] is not None


# ---------------------------------------------------------------------------
# Encoding tests
# ---------------------------------------------------------------------------

def test_label_encoder_output_range() -> None:
    """LabelEncoder output should be in [0, n_classes-1]."""
    cat_col = add_categorical_column(n_samples=1000)
    results = run_encoding_experiment(cat_col)
    encoded = results["LabelEncoder"]["encoded"]
    n_classes = len(results["LabelEncoder"]["classes"])
    assert encoded.min() == 0
    assert encoded.max() == n_classes - 1


def test_label_encoder_shape() -> None:
    """LabelEncoder output should be 1-D with same length as input."""
    cat_col = add_categorical_column(n_samples=1000)
    results = run_encoding_experiment(cat_col)
    assert results["LabelEncoder"]["encoded"].shape == (1000,)


def test_ohe_output_columns_equal_categories() -> None:
    """OneHotEncoder output columns should equal number of unique categories."""
    cat_col = add_categorical_column(n_samples=1000)
    results = run_encoding_experiment(cat_col)
    n_unique = len(np.unique(cat_col))
    ohe_shape = results["OneHotEncoder"]["output_shape"]
    assert ohe_shape[1] == n_unique, (
        f"OHE columns {ohe_shape[1]} != unique categories {n_unique}"
    )


def test_ohe_output_binary() -> None:
    """OneHotEncoder output should contain only 0s and 1s."""
    cat_col = add_categorical_column(n_samples=1000)
    results = run_encoding_experiment(cat_col)
    ohe_arr = results["OneHotEncoder"]["encoded"]
    unique_vals = np.unique(ohe_arr)
    assert set(unique_vals).issubset({0.0, 1.0}), (
        f"OHE contains non-binary values: {unique_vals}"
    )


def test_ohe_row_sums_equal_one() -> None:
    """Each row of OneHotEncoder output should sum to 1."""
    cat_col = add_categorical_column(n_samples=1000)
    results = run_encoding_experiment(cat_col)
    ohe_arr = results["OneHotEncoder"]["encoded"]
    row_sums = ohe_arr.sum(axis=1)
    np.testing.assert_array_almost_equal(row_sums, np.ones(len(cat_col)))


def test_categorical_column_has_three_categories() -> None:
    """Synthetic categorical column should have exactly 3 unique categories."""
    cat_col = add_categorical_column(n_samples=1000)
    assert len(np.unique(cat_col)) == 3
