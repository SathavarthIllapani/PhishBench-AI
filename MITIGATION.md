# Phase 13 — Component-class balanced learning

## Main idea

In earlier experiments, many different website addresses shared identical measurements. Giving every record the same influence can let a repeated pattern dominate training. This phase tests a simple source-only reweighting strategy that reduces the influence of heavily repeated components within each label class. It is a proposed mitigation to investigate, not an established novel algorithm or a guaranteed improvement.

**Example:** if 1,000 legitimate records belong to one component and ten legitimate records belong to another, component balancing gives the two component-class cells the same total training weight. The smaller cell has more weight per record. If class balancing is also enabled, phishing and legitimate examples each receive half the total weight.

## Method and controls

- Compute connected components using shared normalized exact hosts or identical numeric feature fingerprints among the retained source rows. Labels are not used to build components.
- Four fixed schemes form a 2×2 factorial: class mass follows the empirical source prevalence or is balanced; component-class mass follows row frequency or is equal within each class. For a row in class c and component g, the component-balanced weight is class mass divided by (number of nonempty components in class c × count of class-c records in component g). Weights have mean one. Only the final estimator is weighted; feature preprocessing remains unchanged.
- Compare logistic regression, random forest and XGBoost with the same hyperparameters, thresholds, seed, target records and retained source records as Phase 10. Class balancing is implemented by explicit sample weights rather than estimator class-weight arguments; effective class mass is equivalent. The new comparison uses matched reruns, not earlier scores.
- All weights use source rows and labels only. External overlap exclusion still uses target covariates as in Phase 4; target labels are used only to calculate metrics. No selection or optimization based on target performance.
- Compare component balancing against uniform weights, and component+class balancing against class balance alone, on the identical target set. Paired 95% percentile intervals use 2,000 jointly resampled exact target hosts. These are marginal descriptive intervals, not simultaneous bounds or a significance claim. Fixed fits are conditional on this one training sample.

## Overall result

Across 24 matched component-reweighting comparisons, balanced accuracy increased in **6**, decreased in **18**, and was unchanged in **0**. 5 marginal intervals lay entirely above zero and 18 entirely below zero. These are descriptive counts from overlapping evaluations, so they cannot be treated as independent trials.

## Weight concentration audit

Effective sample size is the weight-based quantity (sum of weights)² / sum of squared weights. It is not an estimate of independent observations; lower values indicate concentrated weights.

| Train → test | Protocol | Source rows | Components | Largest component rows | ESS (uniform) | ESS (component+class) |
|---|---|---:|---:|---:|---:|---:|
| PhiUSIIL → URL-Phish | host-only | 226,364 | 16,673 | 10,527 | 226,364 | 5,499 |
| URL-Phish → PhiUSIIL | host-only | 103,478 | 10,959 | 4,509 | 103,478 | 13,000 |
| PhiUSIIL → URL-Phish | strict | 42,132 | 15,042 | 812 | 42,132 | 2,058 |
| URL-Phish → PhiUSIIL | strict | 28,580 | 9,168 | 1,998 | 28,580 | 9,182 |

## Performance overview

Each row shows the best observed balanced accuracy among the three families for each weighting scheme. Best observed scores are retrospective summaries, not a source-only model-selection rule.

| Train → test | Protocol | Uniform | Class-balanced | Component | Component + class |
|---|---|---:|---:|---:|---:|
| PhiUSIIL → URL-Phish | host-only | 53.261% | 53.284% | 56.826% | 57.551% |
| URL-Phish → PhiUSIIL | host-only | 72.238% | 75.609% | 67.398% | 59.076% |
| PhiUSIIL → URL-Phish | strict | 57.826% | 52.494% | 57.580% | 52.473% |
| URL-Phish → PhiUSIIL | strict | 69.460% | 59.211% | 68.901% | 57.675% |

## Matched mitigation comparisons

Delta = component variant minus its matching baseline, in percentage points. Positive BA and F1 and negative FPR are desirable; metrics may disagree. The JSON includes all individual model metrics and weight audits.

| Train → test | Protocol | Model | Baseline weighting | BA delta (pp) | Descriptive 95% interval (pp) | F1 delta (pp) | FPR delta (pp) |
|---|---|---|---|---:|---:|---:|---:|
| PhiUSIIL → URL-Phish | host-only | Logistic regression | uniform | +3.565 | [+2.549, +4.591] | +1.508 | -17.179 |
| PhiUSIIL → URL-Phish | host-only | Logistic regression | class-balanced | +4.268 | [+3.557, +4.983] | +1.898 | -15.473 |
| PhiUSIIL → URL-Phish | host-only | Random forest | uniform | -0.107 | [-0.155, -0.067] | -0.050 | -0.020 |
| PhiUSIIL → URL-Phish | host-only | Random forest | class-balanced | -0.114 | [-0.164, -0.073] | -0.053 | -0.019 |
| PhiUSIIL → URL-Phish | host-only | XGBoost | uniform | -0.131 | [-0.185, -0.085] | -0.061 | -0.021 |
| PhiUSIIL → URL-Phish | host-only | XGBoost | class-balanced | -0.164 | [-0.225, -0.109] | -0.076 | -0.022 |
| URL-Phish → PhiUSIIL | host-only | Logistic regression | uniform | -6.174 | [-6.667, -5.779] | -15.185 | -0.413 |
| URL-Phish → PhiUSIIL | host-only | Logistic regression | class-balanced | -14.990 | [-15.296, -14.734] | -10.610 | +26.236 |
| URL-Phish → PhiUSIIL | host-only | Random forest | uniform | -4.060 | [-4.348, -3.762] | -8.549 | -0.327 |
| URL-Phish → PhiUSIIL | host-only | Random forest | class-balanced | -17.754 | [-17.996, -17.533] | -14.723 | +37.612 |
| URL-Phish → PhiUSIIL | host-only | XGBoost | uniform | -5.029 | [-5.272, -4.773] | -10.479 | -0.332 |
| URL-Phish → PhiUSIIL | host-only | XGBoost | class-balanced | -16.533 | [-16.767, -16.308] | -14.598 | +33.623 |
| PhiUSIIL → URL-Phish | strict | Logistic regression | uniform | -0.247 | [-0.424, -0.080] | -0.136 | -0.996 |
| PhiUSIIL → URL-Phish | strict | Logistic regression | class-balanced | -1.677 | [-2.208, -1.123] | -0.992 | +0.075 |
| PhiUSIIL → URL-Phish | strict | Random forest | uniform | -0.036 | [-0.064, -0.015] | -0.017 | -0.006 |
| PhiUSIIL → URL-Phish | strict | Random forest | class-balanced | -0.021 | [-0.039, -0.006] | -0.010 | +0.000 |
| PhiUSIIL → URL-Phish | strict | XGBoost | uniform | -0.098 | [-0.143, -0.061] | -0.046 | -0.008 |
| PhiUSIIL → URL-Phish | strict | XGBoost | class-balanced | -0.036 | [-0.066, -0.010] | -0.017 | +0.000 |
| URL-Phish → PhiUSIIL | strict | Logistic regression | uniform | +0.524 | [-0.150, +0.997] | -3.388 | -7.926 |
| URL-Phish → PhiUSIIL | strict | Logistic regression | class-balanced | +0.709 | [+0.416, +0.940] | -0.721 | -3.917 |
| URL-Phish → PhiUSIIL | strict | Random forest | uniform | -0.560 | [-0.757, -0.393] | -1.449 | -0.613 |
| URL-Phish → PhiUSIIL | strict | Random forest | class-balanced | -6.496 | [-6.647, -6.348] | -4.767 | +11.957 |
| URL-Phish → PhiUSIIL | strict | XGBoost | uniform | +3.199 | [+2.993, +3.414] | -0.464 | -13.984 |
| URL-Phish → PhiUSIIL | strict | XGBoost | class-balanced | +2.994 | [+2.777, +3.190] | +3.833 | -0.701 |

Largest observed increase in BA: PhiUSIIL → URL-Phish (host-only), Logistic regression, class-balanced → component+class-balanced: +4.268 pp.
Smallest observed BA change: URL-Phish → PhiUSIIL (host-only), Random forest, class-balanced → component+class-balanced: -17.754 pp.

The improvement for class-balanced logistic regression in the host-only PhiUSIIL → URL-Phish direction included a 15.473 pp reduction in false-positive rate, whereas the reverse-direction class-balanced random forest lost 17.754 pp of balanced accuracy and added 37.612 pp to its false-positive rate. Weight-based effective sample size also fell sharply. These outcomes argue against blindly equalizing components. A future study could predefine weight caps or shrinkage and validate them on independent collections rather than tuning on these targets.

## Pros and cons

| Pros | Cons |
|---|---|
| No target labels needed for weighting; fixed four-way matched comparison | Existing datasets informed prior exploratory choices; independent confirmation is still missing |
| Reduces repeated component-class influence without deleting rows | Tiny components may receive large weights and noisy labels may be amplified |
| Can isolate class balancing from component balancing | Does not correct all dataset shift, page collection bias, or near-duplicate relations |
| Reports false positives, recall and uncertainty in addition to F1 | Fixed thresholds and one seed; marginal intervals are not multiplicity-adjusted |
| All original unweighted confusion matrices reproduced exactly | Weight-based ESS is descriptive and target hosts may not be independent |

## Reproduce

```bash
python -m pip install -r requirements-advanced.txt
python mitigation.py --phiusiil 'data/phiusiil+phishing+url+dataset.zip' \
  --urlphish 'data/Dataset.csv' --output results/mitigation_local.json
python -m unittest discover -s tests -v
```

See [aggregate results](results/mitigation.json) for 48 model fits, 24 matched comparisons, weight audits, external overlap audits and input hashes. No raw URLs, row weights or individual predictions are included.

Next: consolidate the research questions, evidence, limitations and reproduction into a manuscript-style report and professor-ready demonstration. Do not claim novelty or production effectiveness without further evidence.
