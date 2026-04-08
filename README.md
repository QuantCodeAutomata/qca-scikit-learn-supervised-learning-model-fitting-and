# Scikit-Learn Supervised Learning Model Fitting and Evaluation

A comprehensive Python repository implementing and evaluating standard machine learning
workflows using Scikit-Learn, covering supervised learning, preprocessing, cross-validation,
and unsupervised learning.

## Experiments

### Experiment 1 — Supervised Learning Pipeline
- **Classification** (Iris): KNeighborsClassifier, LogisticRegression
- **Regression** (Diabetes): LinearRegression, SVR
- Metrics: accuracy, confusion matrix, classification report, MAE, MSE, R²

### Experiment 2 — Data Preprocessing & Feature Engineering
- Scaling: StandardScaler, MinMaxScaler, Normalizer
- Imputation: SimpleImputer (mean, median, most_frequent)
- Encoding: LabelEncoder, OneHotEncoder
- Validates no data leakage (fit only on training data)

### Experiment 3 — Cross-Validation & Hyperparameter Tuning
- 5-fold and 10-fold cross-validation comparison
- GridSearchCV for KNeighborsClassifier on Iris
- RandomizedSearchCV for SVC on Digits
- Final evaluation on held-out test sets

### Experiment 4 — Unsupervised Learning: Clustering & PCA
- KMeans sweep (k=2..10) with elbow and silhouette analysis
- Optimal k selection via silhouette score
- Davies-Bouldin score evaluation
- PCA 2D visualisation of Iris clusters
- Digits PCA cumulative variance analysis

## Repository Structure

```
.
├── src/
│   ├── exp1_supervised_learning.py
│   ├── exp2_preprocessing.py
│   ├── exp3_cross_validation.py
│   ├── exp4_unsupervised.py
│   └── run_all_experiments.py
├── tests/
│   ├── test_exp1_supervised_learning.py
│   ├── test_exp2_preprocessing.py
│   ├── test_exp3_cross_validation.py
│   └── test_exp4_unsupervised.py
├── results/
│   └── RESULTS.md
├── requirements.txt
├── pytest.ini
└── README.md
```

## Usage

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run all experiments
```bash
python -m src.run_all_experiments
```

### Run individual experiments
```bash
python -m src.exp1_supervised_learning
python -m src.exp2_preprocessing
python -m src.exp3_cross_validation
python -m src.exp4_unsupervised
```

### Run tests
```bash
pytest
```

## Results

All experiment results, metrics, and plots are saved to the `results/` directory.
See `results/RESULTS.md` for a full summary of all metrics.

## Requirements

- Python 3.8+
- scikit-learn >= 1.0
- numpy >= 1.26
- pandas >= 2.2
- matplotlib >= 3.4
