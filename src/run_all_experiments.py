"""
Main runner: executes all four experiments and saves results to results/RESULTS.md.
"""

from __future__ import annotations

import os
import sys
import datetime

# Ensure src is importable when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.exp1_supervised_learning import run_experiment_1
from src.exp2_preprocessing import run_experiment_2
from src.exp3_cross_validation import run_experiment_3
from src.exp4_unsupervised import run_experiment_4

import numpy as np


RESULTS_DIR = "results"


def build_results_markdown(
    exp1: dict,
    exp2: dict,
    exp3: dict,
    exp4: dict,
) -> str:
    """Compile all experiment metrics into a Markdown report.

    Parameters
    ----------
    exp1, exp2, exp3, exp4 : result dicts from each experiment runner

    Returns
    -------
    md : Markdown string
    """
    lines: list[str] = []
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        "# Experiment Results",
        f"_Generated: {ts}_",
        "",
        "---",
        "",
    ]

    # -----------------------------------------------------------------------
    # Experiment 1
    # -----------------------------------------------------------------------
    lines += [
        "## Experiment 1 — Supervised Learning Model Fitting and Evaluation",
        "",
        "### Classification (Iris Dataset — 70/30 split, random_state=42)",
        "",
        "| Model | Accuracy |",
        "|-------|----------|",
    ]
    for name, res in exp1["classification"].items():
        lines.append(f"| {name} | {res['accuracy']:.4f} |")

    lines += [""]
    for name, res in exp1["classification"].items():
        lines += [
            f"**{name} — Confusion Matrix:**",
            "```",
            str(res["confusion_matrix"]),
            "```",
            "",
            f"**{name} — Classification Report:**",
            "```",
            res["classification_report"],
            "```",
        ]

    lines += [
        "### Regression (Diabetes Dataset — 70/30 split, random_state=42)",
        "",
        "| Model | MAE | MSE | R² |",
        "|-------|-----|-----|----|",
    ]
    for name, res in exp1["regression"].items():
        lines.append(
            f"| {name} | {res['MAE']:.4f} | {res['MSE']:.4f} | {res['R2']:.4f} |"
        )
    lines += ["", "---", ""]

    # -----------------------------------------------------------------------
    # Experiment 2
    # -----------------------------------------------------------------------
    lines += [
        "## Experiment 2 — Data Preprocessing and Feature Engineering",
        "",
        "### Scaling Results (training set statistics)",
        "",
        "| Scaler | Mean | Std | Min | Max |",
        "|--------|------|-----|-----|-----|",
    ]
    for name, res in exp2["scaling"].items():
        arr = res["X_train_scaled"]
        lines.append(
            f"| {name} | {arr.mean():.6f} | {arr.std():.6f} "
            f"| {arr.min():.6f} | {arr.max():.6f} |"
        )

    lines += [
        "",
        "### Imputation Results (NaN counts after imputation)",
        "",
        "| Strategy | Train NaN | Test NaN |",
        "|----------|-----------|----------|",
    ]
    for strategy, res in exp2["imputation"].items():
        train_nan = int(np.isnan(res["X_train_imputed"]).sum())
        test_nan = int(np.isnan(res["X_test_imputed"]).sum())
        lines.append(f"| {strategy} | {train_nan} | {test_nan} |")

    lines += [
        "",
        "### Encoding Results",
        "",
        "| Encoder | Output Shape |",
        "|---------|-------------|",
    ]
    le_res = exp2["encoding"]["LabelEncoder"]
    ohe_res = exp2["encoding"]["OneHotEncoder"]
    lines += [
        f"| LabelEncoder | {le_res['encoded'].shape} |",
        f"| OneHotEncoder | {ohe_res['output_shape']} |",
        "",
        "---",
        "",
    ]

    # -----------------------------------------------------------------------
    # Experiment 3
    # -----------------------------------------------------------------------
    lines += [
        "## Experiment 3 — Cross-Validation and Hyperparameter Tuning",
        "",
        "### Cross-Validation Comparison (KNN n_neighbors=5, Iris)",
        "",
        "| CV Folds | Mean Accuracy | Std |",
        "|----------|--------------|-----|",
    ]
    for cv, res in exp3["cv_comparison"].items():
        lines.append(f"| {cv} | {res['mean']:.4f} | {res['std']:.4f} |")

    gs = exp3["grid_search"]
    rs = exp3["rand_search"]
    lines += [
        "",
        "### GridSearchCV — KNeighborsClassifier (Iris)",
        "",
        f"- **Best params:** {gs.best_params_}",
        f"- **Best CV accuracy:** {gs.best_score_:.4f}",
        "",
        "### RandomizedSearchCV — SVC (Digits)",
        "",
        f"- **Best params:** {rs.best_params_}",
        f"- **Best CV accuracy:** {rs.best_score_:.4f}",
        "",
        "### Final Test Set Evaluation",
        "",
        "| Model | Test Accuracy |",
        "|-------|--------------|",
        f"| Best KNN (Iris) | {exp3['knn_test_accuracy']:.4f} |",
        f"| Best SVC (Digits) | {exp3['svc_test_accuracy']:.4f} |",
        "",
        "---",
        "",
    ]

    # -----------------------------------------------------------------------
    # Experiment 4
    # -----------------------------------------------------------------------
    lines += [
        "## Experiment 4 — Unsupervised Learning: Clustering and PCA",
        "",
        "### KMeans Clustering Results",
        "",
        "| Dataset | Optimal k | Silhouette Score | Davies-Bouldin Score |",
        "|---------|-----------|-----------------|---------------------|",
    ]
    iris_optimal_k = exp4["iris"]["optimal_k"]
    iris_sil = exp4["iris"]["sweep"][iris_optimal_k]["silhouette"]
    lines += [
        f"| Iris | {iris_optimal_k} | "
        f"{iris_sil:.4f} | "
        f"{exp4['iris']['db_score']:.4f} |",
        f"| Blobs | {exp4['blobs']['optimal_k']} | "
        f"{exp4['blobs']['silhouette']:.4f} | "
        f"{exp4['blobs']['db_score']:.4f} |",
    ]

    n_95 = exp4["digits_pca"]["n_components_95"]
    lines += [
        "",
        "### PCA — Digits Dataset",
        "",
        f"- **Components for 95% explained variance:** {n_95}",
        "",
        "### Saved Plots",
        "",
        "| Plot | File |",
        "|------|------|",
        "| Iris elbow + silhouette | `exp4_iris_elbow_silhouette.png` |",
        "| Blobs elbow + silhouette | `exp4_blobs_elbow_silhouette.png` |",
        "| Iris PCA 2D scatter | `exp4_iris_pca_scatter.png` |",
        "| Digits cumulative variance | `exp4_digits_pca_variance.png` |",
        "",
        "---",
        "",
    ]

    # -----------------------------------------------------------------------
    # Plots index
    # -----------------------------------------------------------------------
    lines += [
        "## All Generated Plots",
        "",
        "| Experiment | Plot | File |",
        "|------------|------|------|",
        "| Exp 1 | Confusion matrices | `exp1_confusion_matrices.png` |",
        "| Exp 1 | Regression actual vs predicted | `exp1_regression_predictions.png` |",
        "| Exp 2 | Scaling comparison | `exp2_scaling_comparison.png` |",
        "| Exp 2 | Missing value heatmap | `exp2_missing_values_heatmap.png` |",
        "| Exp 3 | CV score comparison | `exp3_cv_comparison.png` |",
        "| Exp 3 | GridSearch heatmap | `exp3_gridsearch_heatmap.png` |",
        "| Exp 3 | Search strategy comparison | `exp3_search_comparison.png` |",
        "| Exp 4 | Iris elbow + silhouette | `exp4_iris_elbow_silhouette.png` |",
        "| Exp 4 | Blobs elbow + silhouette | `exp4_blobs_elbow_silhouette.png` |",
        "| Exp 4 | Iris PCA 2D scatter | `exp4_iris_pca_scatter.png` |",
        "| Exp 4 | Digits cumulative variance | `exp4_digits_pca_variance.png` |",
        "",
    ]

    return "\n".join(lines)


def main() -> None:
    """Run all experiments and save results."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n" + "#"*70)
    print("# RUNNING ALL EXPERIMENTS")
    print("#"*70)

    exp1 = run_experiment_1(RESULTS_DIR)
    exp2 = run_experiment_2(RESULTS_DIR)
    exp3 = run_experiment_3(RESULTS_DIR)
    exp4 = run_experiment_4(RESULTS_DIR)

    md = build_results_markdown(exp1, exp2, exp3, exp4)
    results_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(results_path, "w") as f:
        f.write(md)

    print(f"\n{'='*70}")
    print(f"All results saved to {results_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
