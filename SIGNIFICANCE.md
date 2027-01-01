# Phase 11 — Is the improvement statistically meaningful?

## Main idea (layman terms)

Two students take the same exam. One scores slightly higher than the other. Does the difference reflect a consistent advantage, or might another sample of exam questions produce a different result? We compare trained phishing classifiers on the same test records and ask a similar question.

PhishBench reports balanced accuracy, which averages the percentage of phishing sites caught and the percentage of legitimate sites correctly accepted. It gives both classes equal importance even when a dataset contains far more of one type. F1 remains a secondary descriptive measure.

## Protocol

- Retrain all eight Phase 4/10 configurations on the same retained training sets, seed 42, with the same ten measurements and fixed score thresholds. No tuning on the target set.
- Four experiments: both dataset directions under host-only and strict overlap rules. All 28 unordered model pairs are tested per experiment, a family of 112 tests.
- Primary statistic: difference in balanced accuracy (B minus A). Under the null hypothesis that the two model identities are independently exchangeable within each normalized exact target host, randomly swap the entire host’s model assignments. The class denominators stay fixed. The two-sided Monte Carlo p-value uses 9,999 swaps with the plus-one correction, so the minimum possible unadjusted value is 0.0001.
- Apply Holm step-down correction across all 112 p-values at family-wise alpha 0.05. The p-value is not the probability a model is better or the probability the null is true.
- Resample exact hosts jointly with replacement 5,000 times to estimate 95% percentile intervals for balanced-accuracy and F1 differences. These are unadjusted descriptive intervals, not simultaneous confidence bounds. The test and intervals are conditional on fixed trained models, not estimates of uncertainty over retraining.
- The statistical choices were made after earlier dataset exploration; this is a follow-up analysis, not a preregistered independent confirmation. Exact hosts can remain related; exchangeability and independent host sampling are assumptions and may fail. No claim is made about future live traffic.

## Summary

The tables express differences in percentage points (pp), not relative percent improvement. A positive difference means B scored higher. The best observed configuration is selected descriptively and is not proof of universal superiority. All 112 comparisons, including nonsignificant ones, are available in the aggregate JSON.

| Protocol | Train → test | Highest observed BA | BA | Holm-significant pairs |
|---|---|---|---:|---:|
| host-only | PhiUSIIL → URL-Phish | Logistic regression · weighted | 53.284% | 12/28 |
| host-only | URL-Phish → PhiUSIIL | XGBoost · weighted | 75.609% | 28/28 |
| strict | PhiUSIIL → URL-Phish | Logistic regression · baseline | 57.826% | 27/28 |
| strict | URL-Phish → PhiUSIIL | Random forest · baseline | 69.460% | 28/28 |

In total, **95/112** comparisons reject the specified exchangeability null after Holm correction. All 32 refit confusion matrices match the earlier aggregate reports exactly (verified by the report-generation checks). This checks reproducibility of aggregate counts, not the identity of earlier individual predictions, which were never stored.

## Direct comparison of weighted Random Forest and weighted XGBoost

This pair is highlighted because the Phase 10 report discussed their F1 difference. The primary test still uses balanced accuracy, not F1.

| Protocol | Train → test | BA delta (XGB − RF), pp | Descriptive 95% interval, pp | F1 delta, pp | Holm p | Reject? |
|---|---|---:|---:|---:|---:|---|
| host-only | PhiUSIIL → URL-Phish | +0.015 | [+0.003, +0.030] | +0.007 | 0.3474 | No |
| host-only | URL-Phish → PhiUSIIL | +1.017 | [+0.826, +1.202] | +1.909 | 0.0112 | Yes |
| strict | PhiUSIIL → URL-Phish | -0.047 | [-0.077, -0.023] | -0.022 | 0.0112 | Yes |
| strict | URL-Phish → PhiUSIIL | -4.529 | [-4.730, -4.324] | -1.310 | 0.0112 | Yes |

The host-only URL-Phish → PhiUSIIL result supports a difference in balanced accuracy under the stated null. The strict result in that direction favors weighted Random Forest instead. In the reverse host-only direction, the small observed difference was not significant after correction; its unadjusted confidence interval excludes zero, illustrating why a marginal interval and a Holm-adjusted test need not agree. The strict reverse difference is statistically detectable but very small (0.047 pp). Statistical significance is not the same as practical value.

## Pros and cons

| Strength | Limitation |
|---|---|
| Paired evaluation uses exactly the same test records for each model | Results are conditional on those fitted models and these two datasets |
| Whole-host swaps and resampling preserve same-host dependence | Relationships across exact hosts (subdomains, shared campaigns) may violate the assumptions |
| Holm accounts for the multiple comparisons in the defined family | Does not account for all past exploratory decisions or future comparisons |
| Effect sizes and intervals quantify direction and practical magnitude | Intervals are marginal, not simultaneous, and do not capture retraining randomness |
| Recorded inputs, settings and reproduced aggregate confusion matrices | The original per-record predictions were not stored; matching counts cannot establish identical predictions |

## Run it locally

```bash
python -m pip install -r requirements-advanced.txt
python significance.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" \
  --urlphish "data/Dataset.csv" --output results/significance_local.json
python -m unittest discover -s tests -v
```

The saved [aggregate report](results/significance.json) includes all 112 pairwise differences, intervals, raw and adjusted p-values, model counts, split audits, dataset hashes and resampling settings. It contains no individual predictions or raw URLs. The approximate RBF SVM is unchanged from Phase 10.

Next: investigate whether model scores are calibrated as estimates of phishing risk under dataset shift without tuning on the target test labels.
