"""
Experiment 2: Scikit-Learn Data Preprocessing and Feature Engineering Pipeline

Implements and validates standard data preprocessing techniques including
scaling, normalization, encoding, and imputation.

Using scikit-learn preprocessing API — Context7 confirmed (/websites/scikit-learn_stable)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    Normalizer,
    LabelEncoder,
    OneHotEncoder,
)
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_classification_data(
    n_samples: int = 1000,
    n_features: int = 10,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic classification dataset.

    Parameters
    ----------
    n_samples : number of samples
    n_features : number of features
    random_state : seed for reproducibility

    Returns
    -------
    X : feature matrix of shape (n_samples, n_features)
    y : target vector of shape (n_samples,)
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        random_state=random_state,
    )
    return X, y


def generate_regression_data(
    n_samples: int = 1000,
    n_features: int = 10,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic regression dataset.

    Parameters
    ----------
    n_samples : number of samples
    n_features : number of features
    random_state : seed for reproducibility

    Returns
    -------
    X : feature matrix of shape (n_samples, n_features)
    y : target vector of shape (n_samples,)
    """
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        random_state=random_state,
    )
    return X, y


def introduce_missing_values(
    X: np.ndarray,
    missing_rate: float = 0.10,
    random_state: int = 42,
) -> np.ndarray:
    """Randomly set a fraction of values to NaN.

    Parameters
    ----------
    X : input feature matrix
    missing_rate : fraction of values to set to NaN (default 0.10)
    random_state : seed for reproducibility

    Returns
    -------
    X_missing : copy of X with NaN values introduced
    """
    rng = np.random.default_rng(random_state)
    X_missing = X.copy().astype(float)
    n_total = X_missing.size
    n_missing = int(n_total * missing_rate)
    flat_indices = rng.choice(n_total, size=n_missing, replace=False)
    row_idx, col_idx = np.unravel_index(flat_indices, X_missing.shape)
    X_missing[row_idx, col_idx] = np.nan
    return X_missing


def add_categorical_column(
    n_samples: int = 1000,
    categories: list[str] | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Generate a synthetic categorical column with 3 categories.

    Parameters
    ----------
    n_samples : number of samples
    categories : list of category labels (default ['cat_A','cat_B','cat_C'])
    random_state : seed for reproducibility

    Returns
    -------
    cat_col : 1-D array of category strings
    """
    if categories is None:
        categories = ["cat_A", "cat_B", "cat_C"]
    rng = np.random.default_rng(random_state)
    cat_col = rng.choice(categories, size=n_samples)
    return cat_col


# ---------------------------------------------------------------------------
# Scaling experiments
# ---------------------------------------------------------------------------

def run_scaling_experiment(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> dict[str, dict]:
    """Apply StandardScaler, MinMaxScaler, and Normalizer.

    All scalers are fit ONLY on X_train to prevent data leakage.

    Parameters
    ----------
    X_train : training feature matrix
    X_test : test feature matrix

    Returns
    -------
    results : dict mapping scaler name → {'X_train_scaled', 'X_test_scaled', 'scaler'}
    """
    # Using scikit-learn scalers — Context7 confirmed
    scalers = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "Normalizer": Normalizer(),
    }

    results: dict[str, dict] = {}

    for name, scaler in scalers.items():
        scaler.fit(X_train)  # Fit ONLY on training data — no data leakage
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        results[name] = {
            "scaler": scaler,
            "X_train_scaled": X_train_scaled,
            "X_test_scaled": X_test_scaled,
        }

        train_mean = X_train_scaled.mean()
        train_std = X_train_scaled.std()
        train_min = X_train_scaled.min()
        train_max = X_train_scaled.max()

        print(f"\n{name}:")
        print(f"  Train mean={train_mean:.6f}, std={train_std:.6f}")
        print(f"  Train min={train_min:.6f}, max={train_max:.6f}")

    return results


# ---------------------------------------------------------------------------
# Imputation experiments
# ---------------------------------------------------------------------------

def run_imputation_experiment(
    X_train_missing: np.ndarray,
    X_test_missing: np.ndarray,
) -> dict[str, dict]:
    """Apply SimpleImputer with mean, median, and most_frequent strategies.

    Imputers are fit ONLY on X_train to prevent data leakage.

    Parameters
    ----------
    X_train_missing : training data with NaN values
    X_test_missing : test data with NaN values

    Returns
    -------
    results : dict mapping strategy → {'X_train_imputed', 'X_test_imputed', 'imputer'}
    """
    # Using scikit-learn SimpleImputer — Context7 confirmed
    strategies = ["mean", "median", "most_frequent"]
    results: dict[str, dict] = {}

    for strategy in strategies:
        imputer = SimpleImputer(strategy=strategy)
        imputer.fit(X_train_missing)  # Fit ONLY on training data
        X_train_imputed = imputer.transform(X_train_missing)
        X_test_imputed = imputer.transform(X_test_missing)

        train_nan_count = np.isnan(X_train_imputed).sum()
        test_nan_count = np.isnan(X_test_imputed).sum()

        results[strategy] = {
            "imputer": imputer,
            "X_train_imputed": X_train_imputed,
            "X_test_imputed": X_test_imputed,
        }

        print(f"\nSimpleImputer(strategy='{strategy}'):")
        print(f"  NaN remaining in train: {train_nan_count}")
        print(f"  NaN remaining in test:  {test_nan_count}")

    return results


# ---------------------------------------------------------------------------
# Encoding experiments
# ---------------------------------------------------------------------------

def run_encoding_experiment(
    cat_col: np.ndarray,
) -> dict[str, dict]:
    """Apply LabelEncoder and OneHotEncoder to a categorical column.

    Parameters
    ----------
    cat_col : 1-D array of category strings

    Returns
    -------
    results : dict with 'LabelEncoder' and 'OneHotEncoder' sub-dicts
    """
    # Using scikit-learn encoders — Context7 confirmed
    results: dict[str, dict] = {}

    # LabelEncoder
    le = LabelEncoder()
    le.fit(cat_col)
    encoded_labels = le.transform(cat_col)
    results["LabelEncoder"] = {
        "encoder": le,
        "encoded": encoded_labels,
        "classes": le.classes_,
    }
    print(f"\nLabelEncoder classes: {le.classes_}")
    print(f"  Encoded sample (first 10): {encoded_labels[:10]}")

    # OneHotEncoder — sparse_output=False for easy array inspection
    ohe = OneHotEncoder(sparse_output=False)
    cat_2d = cat_col.reshape(-1, 1)
    ohe.fit(cat_2d)
    ohe_encoded = ohe.transform(cat_2d)
    n_unique = len(np.unique(cat_col))

    results["OneHotEncoder"] = {
        "encoder": ohe,
        "encoded": ohe_encoded,
        "n_categories": n_unique,
        "output_shape": ohe_encoded.shape,
    }
    print(f"\nOneHotEncoder:")
    print(f"  Unique categories: {n_unique}")
    print(f"  Output shape: {ohe_encoded.shape}")
    assert ohe_encoded.shape[1] == n_unique, (
        f"OHE columns ({ohe_encoded.shape[1]}) != unique categories ({n_unique})"
    )

    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_scaling_comparison(
    X_train: np.ndarray,
    scaling_results: dict[str, dict],
    feature_idx: int = 0,
    save_path: str | None = None,
) -> None:
    """Plot distribution of a single feature before and after scaling.

    Parameters
    ----------
    X_train : original training data
    scaling_results : output of run_scaling_experiment
    feature_idx : which feature column to visualise
    save_path : file path to save the figure (optional)
    """
    n_scalers = len(scaling_results)
    fig, axes = plt.subplots(1, n_scalers + 1, figsize=(5 * (n_scalers + 1), 4))

    axes[0].hist(X_train[:, feature_idx], bins=30, color="steelblue", edgecolor="k")
    axes[0].set_title("Original")
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Count")

    for ax, (name, res) in zip(axes[1:], scaling_results.items()):
        ax.hist(
            res["X_train_scaled"][:, feature_idx],
            bins=30, color="coral", edgecolor="k",
        )
        ax.set_title(name)
        ax.set_xlabel("Value")

    plt.suptitle("Exp 2 — Feature Scaling Comparison (Feature 0)", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_missing_value_heatmap(
    X_missing: np.ndarray,
    save_path: str | None = None,
) -> None:
    """Heatmap showing location of missing values.

    Parameters
    ----------
    X_missing : data matrix with NaN values
    save_path : file path to save the figure (optional)
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    mask = np.isnan(X_missing[:100])  # Show first 100 rows for clarity
    ax.imshow(mask.T, aspect="auto", cmap="Reds", interpolation="nearest")
    ax.set_title("Exp 2 — Missing Value Locations (first 100 rows)")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Feature index")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_2(results_dir: str = "results") -> dict:
    """Run the full Experiment 2 pipeline and return all results.

    Parameters
    ----------
    results_dir : directory to save plots and metrics

    Returns
    -------
    all_results : dict with 'scaling', 'imputation', 'encoding' sub-dicts
    """
    import os
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "="*70)
    print("EXPERIMENT 2: Data Preprocessing and Feature Engineering Pipeline")
    print("="*70)

    # --- Generate data ---
    print("\n--- Generating synthetic datasets ---")
    X_cls, y_cls = generate_classification_data()
    X_reg, y_reg = generate_regression_data()

    # --- Introduce missing values ---
    np.random.seed(42)
    X_cls_missing = introduce_missing_values(X_cls, missing_rate=0.10)
    X_reg_missing = introduce_missing_values(X_reg, missing_rate=0.10)

    missing_pct_cls = np.isnan(X_cls_missing).mean() * 100
    missing_pct_reg = np.isnan(X_reg_missing).mean() * 100
    print(f"Classification data missing: {missing_pct_cls:.2f}%")
    print(f"Regression data missing:     {missing_pct_reg:.2f}%")

    # --- Train/test split (80/20) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42
    )
    X_train_m, X_test_m, _, _ = train_test_split(
        X_cls_missing, y_cls, test_size=0.2, random_state=42
    )

    # --- Scaling ---
    print("\n--- Scaling Experiments ---")
    scaling_results = run_scaling_experiment(X_train, X_test)
    plot_scaling_comparison(
        X_train, scaling_results,
        save_path=f"{results_dir}/exp2_scaling_comparison.png",
    )

    # Validate StandardScaler: mean≈0, std≈1 on training set
    ss_train = scaling_results["StandardScaler"]["X_train_scaled"]
    assert abs(ss_train.mean()) < 1e-10, "StandardScaler mean not ≈ 0"
    assert abs(ss_train.std() - 1.0) < 1e-6, "StandardScaler std not ≈ 1"

    # Validate MinMaxScaler: bounded [0,1] on training set
    mm_train = scaling_results["MinMaxScaler"]["X_train_scaled"]
    assert mm_train.min() >= -1e-10, "MinMaxScaler min < 0"
    assert mm_train.max() <= 1.0 + 1e-10, "MinMaxScaler max > 1"

    # --- Imputation ---
    print("\n--- Imputation Experiments ---")
    plot_missing_value_heatmap(
        X_train_m,
        save_path=f"{results_dir}/exp2_missing_values_heatmap.png",
    )
    imputation_results = run_imputation_experiment(X_train_m, X_test_m)

    # Validate: no NaN after imputation
    for strategy, res in imputation_results.items():
        assert not np.isnan(res["X_train_imputed"]).any(), (
            f"NaN found in train after {strategy} imputation"
        )
        assert not np.isnan(res["X_test_imputed"]).any(), (
            f"NaN found in test after {strategy} imputation"
        )

    # --- Encoding ---
    print("\n--- Encoding Experiments ---")
    cat_col = add_categorical_column(n_samples=1000)
    encoding_results = run_encoding_experiment(cat_col)

    return {
        "scaling": scaling_results,
        "imputation": imputation_results,
        "encoding": encoding_results,
    }


if __name__ == "__main__":
    run_experiment_2()
