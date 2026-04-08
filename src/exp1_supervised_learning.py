"""
Experiment 1: Scikit-Learn Supervised Learning Model Fitting and Evaluation Pipeline

Implements and evaluates standard supervised learning models covering model
instantiation, training, prediction, and performance metric computation for
both classification and regression tasks.

Using scikit-learn API — Context7 confirmed (/websites/scikit-learn_stable)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_classification_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the Iris dataset for classification experiments.

    Returns
    -------
    X : np.ndarray of shape (150, 4)
    y : np.ndarray of shape (150,)
    target_names : list[str]
    """
    iris = load_iris()
    return iris.data, iris.target, list(iris.target_names)


def load_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the Diabetes dataset for regression experiments.

    Returns
    -------
    X : np.ndarray of shape (442, 10)
    y : np.ndarray of shape (442,)
    """
    diabetes = load_diabetes()
    return diabetes.data, diabetes.target


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split dataset into train and test sets.

    Parameters
    ----------
    X : feature matrix
    y : target vector
    test_size : fraction of data for testing (default 0.3)
    random_state : seed for reproducibility (default 42)

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------------
# Classification pipeline
# ---------------------------------------------------------------------------

def run_classification_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    target_names: list[str],
) -> dict[str, dict]:
    """Fit and evaluate KNeighborsClassifier and LogisticRegression.

    Parameters
    ----------
    X_train, X_test : feature matrices
    y_train, y_test : target vectors
    target_names : class label names

    Returns
    -------
    results : dict mapping model name → metrics dict
    """
    # Using scikit-learn KNeighborsClassifier and LogisticRegression — Context7 confirmed
    models: dict[str, object] = {
        "KNeighborsClassifier": KNeighborsClassifier(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    }

    results: dict[str, dict] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=target_names)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": y_pred,
        }

        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Confusion Matrix:\n{cm}")
        print(f"Classification Report:\n{report}")

    return results


# ---------------------------------------------------------------------------
# Regression pipeline
# ---------------------------------------------------------------------------

def run_regression_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, dict]:
    """Fit and evaluate LinearRegression and SVR.

    Parameters
    ----------
    X_train, X_test : feature matrices
    y_train, y_test : target vectors

    Returns
    -------
    results : dict mapping model name → metrics dict
    """
    # Using scikit-learn LinearRegression and SVR — Context7 confirmed
    models: dict[str, object] = {
        "LinearRegression": LinearRegression(),
        "SVR": SVR(),
    }

    results: dict[str, dict] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {
            "model": model,
            "MAE": mae,
            "MSE": mse,
            "R2": r2,
            "y_pred": y_pred,
        }

        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"MAE:  {mae:.4f}")
        print(f"MSE:  {mse:.4f}")
        print(f"R²:   {r2:.4f}")

    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    classification_results: dict[str, dict],
    target_names: list[str],
    save_path: str | None = None,
) -> None:
    """Plot confusion matrices for all classification models.

    Parameters
    ----------
    classification_results : output of run_classification_models
    target_names : class label names
    save_path : file path to save the figure (optional)
    """
    n_models = len(classification_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, classification_results.items()):
        cm = res["confusion_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.4f}")
        plt.colorbar(im, ax=ax)
        tick_marks = np.arange(len(target_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(target_names, rotation=45)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(target_names)
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")

        # Annotate cells
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

    plt.suptitle("Exp 1 — Classification Confusion Matrices", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_regression_predictions(
    regression_results: dict[str, dict],
    y_test: np.ndarray,
    save_path: str | None = None,
) -> None:
    """Scatter plot of actual vs predicted values for regression models.

    Parameters
    ----------
    regression_results : output of run_regression_models
    y_test : true target values
    save_path : file path to save the figure (optional)
    """
    n_models = len(regression_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, regression_results.items()):
        y_pred = res["y_pred"]
        ax.scatter(y_test, y_pred, alpha=0.6, edgecolors="k", linewidths=0.5)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
        ax.set_title(f"{name}\nR²={res['R2']:.4f}  MAE={res['MAE']:.2f}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend()

    plt.suptitle("Exp 1 — Regression: Actual vs Predicted", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment_1(results_dir: str = "results") -> dict:
    """Run the full Experiment 1 pipeline and return all metrics.

    Parameters
    ----------
    results_dir : directory to save plots and metrics

    Returns
    -------
    all_results : dict with 'classification' and 'regression' sub-dicts
    """
    import os
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "="*70)
    print("EXPERIMENT 1: Supervised Learning Model Fitting and Evaluation")
    print("="*70)

    # --- Classification ---
    print("\n--- Classification (Iris Dataset) ---")
    X_cls, y_cls, target_names = load_classification_data()
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = split_data(X_cls, y_cls)

    cls_results = run_classification_models(
        X_train_cls, X_test_cls, y_train_cls, y_test_cls, target_names
    )
    plot_confusion_matrices(
        cls_results, target_names,
        save_path=f"{results_dir}/exp1_confusion_matrices.png",
    )

    # --- Regression ---
    print("\n--- Regression (Diabetes Dataset) ---")
    X_reg, y_reg = load_regression_data()
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = split_data(X_reg, y_reg)

    reg_results = run_regression_models(
        X_train_reg, X_test_reg, y_train_reg, y_test_reg
    )
    plot_regression_predictions(
        reg_results, y_test_reg,
        save_path=f"{results_dir}/exp1_regression_predictions.png",
    )

    return {"classification": cls_results, "regression": reg_results}


if __name__ == "__main__":
    run_experiment_1()
