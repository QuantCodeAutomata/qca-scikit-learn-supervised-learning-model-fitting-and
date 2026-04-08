# Experiment Results
_Generated: 2026-04-08 12:19:29_

---

## Experiment 1 — Supervised Learning Model Fitting and Evaluation

### Classification (Iris Dataset — 70/30 split, random_state=42)

| Model | Accuracy |
|-------|----------|
| KNeighborsClassifier | 1.0000 |
| LogisticRegression | 1.0000 |

**KNeighborsClassifier — Confusion Matrix:**
```
[[19  0  0]
 [ 0 13  0]
 [ 0  0 13]]
```

**KNeighborsClassifier — Classification Report:**
```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        19
  versicolor       1.00      1.00      1.00        13
   virginica       1.00      1.00      1.00        13

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45

```
**LogisticRegression — Confusion Matrix:**
```
[[19  0  0]
 [ 0 13  0]
 [ 0  0 13]]
```

**LogisticRegression — Classification Report:**
```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        19
  versicolor       1.00      1.00      1.00        13
   virginica       1.00      1.00      1.00        13

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45

```
### Regression (Diabetes Dataset — 70/30 split, random_state=42)

| Model | MAE | MSE | R² |
|-------|-----|-----|----|
| LinearRegression | 41.9194 | 2821.7510 | 0.4773 |
| SVR | 56.4147 | 4525.8102 | 0.1616 |

---

## Experiment 2 — Data Preprocessing and Feature Engineering

### Scaling Results (training set statistics)

| Scaler | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| StandardScaler | 0.000000 | 1.000000 | -3.852421 | 3.857972 |
| MinMaxScaler | 0.490866 | 0.161846 | 0.000000 | 1.000000 |
| Normalizer | -0.005241 | 0.316184 | -0.874917 | 0.911268 |

### Imputation Results (NaN counts after imputation)

| Strategy | Train NaN | Test NaN |
|----------|-----------|----------|
| mean | 0 | 0 |
| median | 0 | 0 |
| most_frequent | 0 | 0 |

### Encoding Results

| Encoder | Output Shape |
|---------|-------------|
| LabelEncoder | (1000,) |
| OneHotEncoder | (1000, 3) |

---

## Experiment 3 — Cross-Validation and Hyperparameter Tuning

### Cross-Validation Comparison (KNN n_neighbors=5, Iris)

| CV Folds | Mean Accuracy | Std |
|----------|--------------|-----|
| 5 | 0.9733 | 0.0249 |
| 10 | 0.9667 | 0.0447 |

### GridSearchCV — KNeighborsClassifier (Iris)

- **Best params:** {'metric': 'euclidean', 'n_neighbors': 11, 'weights': 'distance'}
- **Best CV accuracy:** 0.9867

### RandomizedSearchCV — SVC (Digits)

- **Best params:** {'kernel': 'rbf', 'gamma': 0.001, 'C': 10}
- **Best CV accuracy:** 0.9722

### Final Test Set Evaluation

| Model | Test Accuracy |
|-------|--------------|
| Best KNN (Iris) | 1.0000 |
| Best SVC (Digits) | 0.9907 |

---

## Experiment 4 — Unsupervised Learning: Clustering and PCA

### KMeans Clustering Results

| Dataset | Optimal k | Silhouette Score | Davies-Bouldin Score |
|---------|-----------|-----------------|---------------------|
| Iris | 2 | 0.5818 | 0.5933 |
| Blobs | 4 | 0.7253 | 0.4003 |

### PCA — Digits Dataset

- **Components for 95% explained variance:** 29

### Saved Plots

| Plot | File |
|------|------|
| Iris elbow + silhouette | `exp4_iris_elbow_silhouette.png` |
| Blobs elbow + silhouette | `exp4_blobs_elbow_silhouette.png` |
| Iris PCA 2D scatter | `exp4_iris_pca_scatter.png` |
| Digits cumulative variance | `exp4_digits_pca_variance.png` |

---

## All Generated Plots

| Experiment | Plot | File |
|------------|------|------|
| Exp 1 | Confusion matrices | `exp1_confusion_matrices.png` |
| Exp 1 | Regression actual vs predicted | `exp1_regression_predictions.png` |
| Exp 2 | Scaling comparison | `exp2_scaling_comparison.png` |
| Exp 2 | Missing value heatmap | `exp2_missing_values_heatmap.png` |
| Exp 3 | CV score comparison | `exp3_cv_comparison.png` |
| Exp 3 | GridSearch heatmap | `exp3_gridsearch_heatmap.png` |
| Exp 3 | Search strategy comparison | `exp3_search_comparison.png` |
| Exp 4 | Iris elbow + silhouette | `exp4_iris_elbow_silhouette.png` |
| Exp 4 | Blobs elbow + silhouette | `exp4_blobs_elbow_silhouette.png` |
| Exp 4 | Iris PCA 2D scatter | `exp4_iris_pca_scatter.png` |
| Exp 4 | Digits cumulative variance | `exp4_digits_pca_variance.png` |
