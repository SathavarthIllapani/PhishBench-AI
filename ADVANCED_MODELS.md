# Phase 10 — Do more advanced models generalize better?

## Why this matters

Imagine teaching a student at one school and asking them to take an exam at a different school. A more powerful student may still struggle if the two schools teach different lessons. We ask whether replacing the original classifiers with XGBoost or an approximate RBF support-vector machine changes that outcome.

XGBoost builds a sequence of small decision trees that correct one another. The approximate RBF SVM uses a nonlinear feature transformation, then learns a dividing boundary. Both have an unweighted and a class-balanced configuration.

## Fair comparison

- Two datasets, both training directions, and both overlap rules from Phase 4. Host-only excludes overlapping exact URLs and hosts; strict also excludes identical vectors in the ten shared measurements.
- The source and target data hashes, split counts, label counts and shared feature lists match the saved Phase 4 reports. The four older configurations below are historical Phase 4 results, not new fits.
- All four new models are trained on the entire retained source set, with a fixed seed of 42. The target set is never used to tune features or parameters.
- XGBoost uses 100 histogram trees, maximum depth 6, learning rate 0.1 and a probability threshold of 0.5. The approximate RBF SVM uses a median imputer, standardization, a 128-component Nyström RBF approximation (gamma=0.1), and a linear SVM (C=1) with margin threshold 0. These steps are fitted only on source records.
- All metrics are evaluated on the same cleaned target records for a given direction. AUC uses each model’s continuous score. SVM margins are not probabilities; XGBoost probabilities are not calibrated risk estimates.

## Results

F1 balances precision and recall; balanced accuracy (BA) averages sensitivity and specificity; ROC AUC measures ranking; FPR is the percentage of legitimate sites wrongly flagged. Higher F1, BA and AUC are better, lower FPR is better. All are percentages below. AP is average precision (the PR-AUC convention of the original reports).

### PhiUSIIL → URL-Phish (host-only)

Training rows: 226,364; target rows: 115,231.

| Model | F1 | BA | ROC AUC | AP | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression · baseline | 26.43% | 53.26% | 64.36% | 24.34% | 98.56% | 92.04% |
| Random forest · baseline | 26.16% | 52.60% | 48.79% | 13.93% | 98.64% | 93.44% |
| Logistic regression · weighted | 26.44% | 53.28% | 64.33% | 24.31% | 98.64% | 92.08% |
| Random forest · weighted | 26.16% | 52.61% | 50.95% | 14.61% | 98.66% | 93.45% |
| XGBoost · baseline | 26.16% | 52.62% | 51.77% | 14.84% | 98.68% | 93.44% |
| Approximate RBF SVM · baseline | 26.14% | 52.56% | 59.79% | 24.94% | 98.45% | 93.32% |
| XGBoost · weighted | 26.17% | 52.62% | 51.77% | 14.84% | 98.69% | 93.45% |
| Approximate RBF SVM · weighted | 26.14% | 52.56% | 60.11% | 25.07% | 98.47% | 93.34% |

Highest observed F1: Logistic regression · weighted (26.44%). Highest balanced accuracy: Logistic regression · weighted (53.28%). Highest ROC AUC: Logistic regression · baseline (64.36%).

### URL-Phish → PhiUSIIL (host-only)

Training rows: 103,478; target rows: 235,370.

| Model | F1 | BA | ROC AUC | AP | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression · baseline | 51.51% | 67.11% | 52.79% | 66.31% | 35.09% | 0.86% |
| Random forest · baseline | 60.23% | 71.46% | 75.29% | 80.01% | 43.34% | 0.42% |
| Logistic regression · weighted | 53.46% | 59.72% | 54.83% | 68.14% | 52.83% | 33.39% |
| Random forest · weighted | 67.05% | 74.59% | 73.07% | 77.63% | 53.04% | 3.86% |
| XGBoost · baseline | 61.71% | 72.24% | 74.03% | 78.93% | 44.84% | 0.37% |
| Approximate RBF SVM · baseline | 56.88% | 69.59% | 72.60% | 76.72% | 40.38% | 1.19% |
| XGBoost · weighted | 68.96% | 75.61% | 73.18% | 78.26% | 56.00% | 4.78% |
| Approximate RBF SVM · weighted | 57.56% | 64.07% | 67.28% | 72.54% | 54.94% | 26.80% |

Highest observed F1: XGBoost · weighted (68.96%). Highest balanced accuracy: XGBoost · weighted (75.61%). Highest ROC AUC: Random forest · baseline (75.29%).

### PhiUSIIL → URL-Phish (strict)

Training rows: 42,132; target rows: 115,231.

| Model | F1 | BA | ROC AUC | AP | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression · baseline | 28.48% | 57.83% | 53.67% | 24.60% | 91.87% | 76.22% |
| Random forest · baseline | 26.16% | 52.61% | 53.90% | 15.35% | 98.66% | 93.44% |
| Logistic regression · weighted | 23.98% | 50.04% | 54.96% | 23.89% | 71.40% | 71.31% |
| Random forest · weighted | 26.11% | 52.49% | 48.35% | 13.85% | 98.41% | 93.43% |
| XGBoost · baseline | 26.18% | 52.64% | 62.59% | 38.15% | 98.73% | 93.44% |
| Approximate RBF SVM · baseline | 26.56% | 54.13% | 66.12% | 32.58% | 86.94% | 78.67% |
| XGBoost · weighted | 26.09% | 52.45% | 60.46% | 28.17% | 98.32% | 93.42% |
| Approximate RBF SVM · weighted | 24.08% | 49.69% | 64.17% | 31.94% | 76.18% | 76.80% |

Highest observed F1: Logistic regression · baseline (28.48%). Highest balanced accuracy: Logistic regression · baseline (57.83%). Highest ROC AUC: Approximate RBF SVM · baseline (66.12%).

### URL-Phish → PhiUSIIL (strict)

Training rows: 28,580; target rows: 235,370.

| Model | F1 | BA | ROC AUC | AP | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression · baseline | 49.57% | 61.09% | 48.59% | 61.48% | 41.47% | 19.29% |
| Random forest · baseline | 56.63% | 69.46% | 62.46% | 68.59% | 40.16% | 1.24% |
| Logistic regression · weighted | 41.43% | 38.27% | 49.33% | 62.79% | 52.88% | 76.34% |
| Random forest · weighted | 51.85% | 59.21% | 61.79% | 68.59% | 49.67% | 31.25% |
| XGBoost · baseline | 55.15% | 65.50% | 66.76% | 71.63% | 45.47% | 14.47% |
| Approximate RBF SVM · baseline | 54.64% | 68.66% | 62.28% | 71.67% | 37.88% | 0.57% |
| XGBoost · weighted | 50.54% | 54.68% | 61.13% | 68.74% | 54.12% | 44.76% |
| Approximate RBF SVM · weighted | 53.79% | 60.40% | 57.27% | 68.91% | 52.39% | 31.59% |

Highest observed F1: Random forest · baseline (56.63%). Highest balanced accuracy: Random forest · baseline (69.46%). Highest ROC AUC: XGBoost · baseline (66.76%).

## Interpretation

Weighted XGBoost raised the best observed host-only F1 by 1.908 percentage points (67.050% to 68.958%) in the URL-Phish → PhiUSIIL direction, but the original weighted logistic regression remained strongest by F1 in the reverse direction. No new model beat the earlier best F1 in either strict direction. The best model depends on the direction, overlap rule and chosen metric. A high F1 may accompany a high false-positive rate, especially when the training class mix differs from the target. Balanced accuracy and ranking help reveal this limitation. These are descriptive, single-seed comparisons; differences do not demonstrate statistical superiority. The results cannot isolate the effect of dataset shift from other design choices.

## Pros and cons

| Benefit | Limitation |
|---|---|
| Compares eight setups on identical target records | Models use fixed settings, not equally optimized hyperparameters |
| Adds a nonlinear boosting model and a scalable nonlinear SVM approximation | Nyström approximation is not the exact RBF kernel SVM from the motivating paper |
| Reports false alarms and ranking, not just F1 | Thresholds are fixed and scores are not calibrated |
| Uses real records, overlap audits and no live website visits | Two historical datasets cannot establish future deployment performance |

## Reproduce locally

Install the optional CPU dependencies and use the same two dataset files from Phase 4.

```bash
python -m pip install -r requirements-advanced.txt
python advanced_models.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" \
  --urlphish "data/Dataset.csv" --output results/advanced_models_local.json
python -m unittest discover -s tests -v
```

The tested environment recorded these versions: numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0, xgboost 3.5.0. Training durations depend on hardware. The [aggregate report](results/advanced_models.json) includes individual confusion matrices, parameters and overlap audits. No raw URLs or trained models are included.

## Next question

Use paired host-level uncertainty tests on identical held-out records across all model families, and distinguish uncertainty due to training randomness from uncertainty due to the sampled test hosts.
