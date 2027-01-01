# Phase 12 — Can we trust the model's confidence?

## Idea in 30 seconds

If a model predicts a 90% chance of phishing for a group of websites, roughly nine in ten should really be phishing for those probabilities to be reliable. An accurate label is not the same as a reliable probability. We investigate whether making probabilities more reliable on one dataset also helps on another.

## Design

- Both dataset directions and both external overlap protocols from Phases 4–11; the same input hashes, features and external retained-source/target row counts are verified.
- Split retained source rows into five stratified groups using connected components of exact hosts and exact feature fingerprints. Use the first fold for calibration and all other folds to fit the original eight fixed configurations. No shared exact hosts or feature fingerprints between those inner source partitions.
- Use a nearly unregularized logistic sigmoid (C=1,000,000) on the source calibration fold. Transform raw probability scores using their logit, clipped to [0.000001, 0.999999] before the transformation. For the approximate RBF SVM, use the decision margin directly. Its margin is not a raw probability.
- No target test labels are used to fit the base models or the calibration map, to choose methods, or to tune thresholds. As before, target covariates are used in the external overlap purge. Target labels are used for evaluation and retrospective interpretation.
- Compare raw and calibrated estimates from the same fitted model on the same target records. Since the base models use fewer rows than Phases 10–11, do not directly attribute differences versus those earlier reports to calibration. This analysis is exploratory, not a new independent held-out benchmark.

## Measurements

| Metric | Meaning |
|---|---|
| Brier | Mean squared difference between probability and binary outcome (lower is better) |
| Log loss | Penalizes low probability assigned to the true outcome (lower is better) |
| ECE | Weighted absolute difference between mean predicted probability and observed phishing rate across ten fixed equal-width bins (lower is better) |
| High confidence | Predictions with confidence ≥ 0.90 in either class, including errors and coverage |
| F1 / balanced accuracy / ROC AUC | Classification and ranking, reported separately from calibration |

## Source partitions

| Train → test | Protocol | Fit rows | Calibration rows | Calibration phishing share |
|---|---|---:|---:|---:|
| PhiUSIIL → URL-Phish | host-only | 181,130 | 45,234 | 43.17% |
| URL-Phish → PhiUSIIL | host-only | 82,782 | 20,696 | 12.21% |
| PhiUSIIL → URL-Phish | strict | 33,706 | 8,426 | 95.87% |
| URL-Phish → PhiUSIIL | strict | 22,863 | 5,717 | 18.79% |

## Results

Across the 24 probability-producing paired comparisons, source calibration decreased target Brier score in **9/24** and increased it in **15/24** (ties: 0). It reduced ECE in **10/24** and log loss in **11/24**. Lower is better for all three. The eight SVM fits have calibrated probabilities but no comparable raw probability metric. Counts are descriptive across overlapping evaluations, not independent trials.

### Weighted XGBoost (highlighted in Phase 11)

| Train → test | Protocol | Raw Brier | Cal. Brier | Raw ECE | Cal. ECE | Raw high-confidence error rate | Cal. high-confidence error rate |
|---|---|---:|---:|---:|---:|---:|---:|
| PhiUSIIL → URL-Phish | host-only | 0.8014 | 0.8014 | 0.8009 | 0.8009 | 80.28% (114,990) | 80.26% (115,032) |
| URL-Phish → PhiUSIIL | host-only | 0.1886 | 0.2167 | 0.1382 | 0.2193 | 22.05% (117,553) | 21.94% (196,294) |
| PhiUSIIL → URL-Phish | strict | 0.8012 | 0.8014 | 0.8015 | 0.8011 | 80.23% (115,145) | 80.52% (114,583) |
| URL-Phish → PhiUSIIL | strict | 0.2211 | 0.2123 | 0.2409 | 0.2053 | 17.53% (75,591) | 24.90% (114,936) |

For the host-only PhiUSIIL → URL-Phish weighted XGBoost model, 92,314 of 114,990 raw high-confidence decisions were wrong (80.28%). Source calibration barely changed that result: 92,323 of 115,032 high-confidence decisions were wrong (80.26%). This shows that a high score from a shifted model is not proof of accuracy.

Numbers in parentheses are the number of high-confidence predictions; changing their number changes their composition, so the error rates are not on an identical subset.

![Weighted XGBoost reliability diagrams](results/calibration_reliability.svg)

Each plotted mark represents a nonempty probability bin. The diagonal shows perfect reliability. Bin sizes vary; this plot does not show uncertainty intervals.

## Full metric table

In each cell raw → calibrated (margin SVM: calibrated only). The constant-source reference is a classifier that predicts the source calibration fold's phishing share for every target row. Its Brier score is computed analytically using the target prevalence for evaluation only; it is not fitted to target labels.

### PhiUSIIL → URL-Phish (host-only)

Target phishing share: 14.40%; source constant-predictor Brier: 0.2060.

| Model | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Logistic regression · baseline | 0.7129 → 0.7401 | 12.4767 → 11.0808 | 0.7380 → 0.7589 |
| Random forest · baseline | 0.7950 → 0.8006 | 24.6351 → 15.2425 | 0.7972 → 0.8008 |
| Logistic regression · weighted | 0.7210 → 0.7389 | 12.2880 → 10.6493 | 0.7443 → 0.7581 |
| Random forest · weighted | 0.7991 → 0.8015 | 26.7067 → 20.0052 | 0.7991 → 0.8014 |
| XGBoost · baseline | 0.8014 → 0.8014 | 8.0221 → 7.8632 | 0.8010 → 0.8010 |
| Approximate RBF SVM · baseline | N/A → 0.7912 | N/A → 13.3994 | N/A → 0.7951 |
| XGBoost · weighted | 0.8014 → 0.8014 | 8.1381 → 7.7855 | 0.8009 → 0.8009 |
| Approximate RBF SVM · weighted | N/A → 0.7893 | N/A → 12.9762 | N/A → 0.7938 |

### URL-Phish → PhiUSIIL (host-only)

Target phishing share: 42.71%; source constant-predictor Brier: 0.3377.

| Model | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Logistic regression · baseline | 0.2551 → 0.2544 | 1.1790 → 1.1775 | 0.2149 → 0.2134 |
| Random forest · baseline | 0.2106 → 0.2118 | 0.9477 → 1.1195 | 0.2204 → 0.2235 |
| Logistic regression · weighted | 0.2946 → 0.2456 | 1.0213 → 1.1324 | 0.3490 → 0.2087 |
| Random forest · weighted | 0.1932 → 0.2271 | 0.8226 → 1.1222 | 0.1429 → 0.2319 |
| XGBoost · baseline | 0.2116 → 0.2117 | 0.9199 → 0.9380 | 0.2153 → 0.2155 |
| Approximate RBF SVM · baseline | N/A → 0.2266 | N/A → 0.8760 | N/A → 0.2172 |
| XGBoost · weighted | 0.1886 → 0.2167 | 0.6814 → 0.9932 | 0.1382 → 0.2193 |
| Approximate RBF SVM · weighted | N/A → 0.2374 | N/A → 1.0635 | N/A → 0.2169 |

### PhiUSIIL → URL-Phish (strict)

Target phishing share: 14.40%; source constant-predictor Brier: 0.7870.

| Model | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Logistic regression · baseline | 0.6561 → 0.6497 | 6.4091 → 8.9898 | 0.6782 → 0.6582 |
| Random forest · baseline | 0.7957 → 0.7993 | 24.7013 → 13.3933 | 0.8049 → 0.8041 |
| Logistic regression · weighted | 0.6400 → 0.6420 | 6.4161 → 11.4678 | 0.6302 → 0.6319 |
| Random forest · weighted | 0.7909 → 0.7985 | 22.1437 → 9.8158 | 0.7935 → 0.8021 |
| XGBoost · baseline | 0.8011 → 0.8012 | 7.8917 → 8.1124 | 0.7998 → 0.8003 |
| Approximate RBF SVM · baseline | N/A → 0.6814 | N/A → 6.8939 | N/A → 0.6815 |
| XGBoost · weighted | 0.8012 → 0.8014 | 7.4322 → 8.3332 | 0.8015 → 0.8011 |
| Approximate RBF SVM · weighted | N/A → 0.6867 | N/A → 10.3994 | N/A → 0.6744 |

### URL-Phish → PhiUSIIL (strict)

Target phishing share: 42.71%; source constant-predictor Brier: 0.3019.

| Model | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Logistic regression · baseline | 0.2951 → 0.2992 | 1.0437 → 1.1290 | 0.3082 → 0.3081 |
| Random forest · baseline | 0.2054 → 0.2053 | 0.6539 → 0.6642 | 0.1164 → 0.1442 |
| Logistic regression · weighted | 0.3991 → 0.2842 | 1.1341 → 1.1119 | 0.4620 → 0.2859 |
| Random forest · weighted | 0.1986 → 0.2122 | 0.6178 → 0.6962 | 0.1125 → 0.1492 |
| XGBoost · baseline | 0.2054 → 0.2046 | 0.7094 → 0.7075 | 0.1731 → 0.1555 |
| Approximate RBF SVM · baseline | N/A → 0.2356 | N/A → 0.8848 | N/A → 0.2144 |
| XGBoost · weighted | 0.2211 → 0.2123 | 0.6786 → 0.7648 | 0.2409 → 0.2053 |
| Approximate RBF SVM · weighted | N/A → 0.2446 | N/A → 1.0736 | N/A → 0.2073 |

## Pros and cons

| Pros | Cons |
|---|---|
| Separate source calibration data and identical target evaluation records | Strong target shift can destroy calibration even when source calibration works |
| Confidence quality and high-confidence mistakes measured, not only F1 | Brier combines calibration and discrimination; ECE depends on binning and sample |
| Source components prevent exact host and feature overlap in fitting versus calibration | Related hosts, near-duplicates and dependence remain possible |
| Works on aggregated offline records; no websites visited | Single seed, two datasets, descriptive findings; no production risk guarantees |

## Reproduce

```bash
python -m pip install -r requirements-advanced.txt
python calibration.py --phiusiil 'data/phiusiil+phishing+url+dataset.zip' \
  --urlphish 'data/Dataset.csv' --output results/calibration_local.json
python -m unittest discover -s tests -v
```

Optional diagram generation: install matplotlib separately, then run `python plot_calibration.py --report results/calibration_local.json --output results/calibration_local.svg`. For a different configuration use `--model` with its exact report name.

The [JSON report](results/calibration.json) preserves all 32 fits, 24 raw and 32 calibrated probability audits, the SVM margin classification metrics, aggregate bin counts, source calibration parameters, split audits, input hashes and versions. No raw URLs or individual predictions are saved.

Next: test a source-only bias-mitigation strategy with an explicitly defined selection rule and compare its outcomes against these fixed-model baselines.
