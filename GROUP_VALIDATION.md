# Does the false-alarm pattern repeat?

In Phase 6 we observed high false-alarm rates for unfamiliar address measurements. Here we let every one of the 235,370 cleaned PhiUSIIL records appear on an exam once. Four other parts are used for studying. We compare two ways of constructing the five parts (folds).

- **Full grouping** keeps identical 47-feature measurement patterns and exact domains together. An address-only model may still see familiar 19-feature patterns across the split.
- **Address grouping** keeps identical 19-feature address patterns and exact domains together. Because the address measurements are a subset of the full measurements, identical full vectors cannot cross either.

Both use GroupKFold, which balances row counts as far as group sizes allow. The splitter is deterministic and does not stratify by label. Labels are excluded from group construction. We checked exact-domain and full-vector hash disjointness in all ten folds and address-vector hash disjointness in the five address-grouped folds. The two baseline classifiers retain Phase 6 settings and train only on the 19 address columns. The model seed is 42, and the threshold stays 0.5. We do not tune on these test folds.

## What happened?

With full grouping the random forest falsely flagged 15 of 133,778 familiar legitimate records (0.011%) and 98 of 1,072 unfamiliar legitimate records (9.142%). Its unfamiliar false-alarm rate was higher in 5 of five folds.

When grouping the address representation itself, every test measurement pattern is unfamiliar. The random forest F1 is 99.574%, and 130 of 134,850 legitimate rows were flagged (0.096%).

These are pooled out-of-fold counts. Each website contributes exactly one held-out prediction per protocol and model. F1 is recomputed from the combined counts (it is not the average of the five fold F1 values). N/A means no legitimate records for computing a false-alarm rate.

| Grouping | Model | Test subset | Rows | Legitimate | False alarms | False-alarm rate | F1 |
|---|---|---|---:|---:|---:|---:|---:|
| full | Logistic regression · baseline | all | 235,370 | 134,850 | 49 | 0.036% | 99.545% |
| full | Logistic regression · baseline | familiar | 187,517 | 133,778 | 9 | 0.007% | 99.501% |
| full | Logistic regression · baseline | unfamiliar | 47,853 | 1,072 | 40 | 3.731% | 99.595% |
| full | Random forest · baseline | all | 235,370 | 134,850 | 113 | 0.084% | 99.595% |
| full | Random forest · baseline | familiar | 187,517 | 133,778 | 15 | 0.011% | 99.567% |
| full | Random forest · baseline | unfamiliar | 47,853 | 1,072 | 98 | 9.142% | 99.627% |
| address | Logistic regression · baseline | all | 235,370 | 134,850 | 54 | 0.040% | 99.543% |
| address | Logistic regression · baseline | unfamiliar | 235,370 | 134,850 | 54 | 0.040% | 99.543% |
| address | Random forest · baseline | all | 235,370 | 134,850 | 130 | 0.096% | 99.574% |
| address | Random forest · baseline | unfamiliar | 235,370 | 134,850 | 130 | 0.096% | 99.574% |

## Fold-level checks

| Grouping | Fold | Model | Familiar legitimate | Familiar FPR | Unfamiliar legitimate | Unfamiliar FPR |
|---|---:|---|---:|---:|---:|---:|
| full | 1 | Logistic regression · baseline | 26,935 | 0.007% | 202 | 5.941% |
| full | 1 | Random forest · baseline | 26,935 | 0.007% | 202 | 12.376% |
| full | 2 | Logistic regression · baseline | 26,659 | 0.008% | 202 | 1.485% |
| full | 2 | Random forest · baseline | 26,659 | 0.008% | 202 | 6.931% |
| full | 3 | Logistic regression · baseline | 26,734 | 0.004% | 217 | 3.226% |
| full | 3 | Random forest · baseline | 26,734 | 0.015% | 217 | 9.217% |
| full | 4 | Logistic regression · baseline | 26,730 | 0.004% | 202 | 3.960% |
| full | 4 | Random forest · baseline | 26,730 | 0.007% | 202 | 7.921% |
| full | 5 | Logistic regression · baseline | 26,720 | 0.011% | 249 | 4.016% |
| full | 5 | Random forest · baseline | 26,720 | 0.019% | 249 | 9.237% |
| address | 1 | Logistic regression · baseline | 0 | N/A | 27,061 | 0.044% |
| address | 1 | Random forest · baseline | 0 | N/A | 27,061 | 0.070% |
| address | 2 | Logistic regression · baseline | 0 | N/A | 25,550 | 0.082% |
| address | 2 | Random forest · baseline | 0 | N/A | 25,550 | 0.117% |
| address | 3 | Logistic regression · baseline | 0 | N/A | 26,712 | 0.037% |
| address | 3 | Random forest · baseline | 0 | N/A | 26,712 | 0.079% |
| address | 4 | Logistic regression · baseline | 0 | N/A | 27,685 | 0.025% |
| address | 4 | Random forest · baseline | 0 | N/A | 27,685 | 0.144% |
| address | 5 | Logistic regression · baseline | 0 | N/A | 27,842 | 0.014% |
| address | 5 | Random forest · baseline | 0 | N/A | 27,842 | 0.072% |

Full grouping creates 184,939 groups, the largest containing 1,192 rows. Address grouping creates 31,562, the largest containing 8,269 rows. Large connected groups can make class proportions differ across folds. See the [aggregate JSON](results/group_validation.json) for each partition's class counts, confusion matrix, and fitted-model metrics.

## Limitations

This is a follow-up on a dataset already examined in Phase 6. The familiar and unfamiliar subgroups differ in class mix and potentially many other properties. These data cannot establish causation. The two protocols construct different folds and training sets. Their score differences should not be attributed solely to exact feature overlap. These splits do not account for registrable-domain membership, near-duplicates or chronology. Fold results are dependent because the training partitions overlap, so ranges are descriptive and not confidence intervals.

Related work: Haque, Shreyas and Selvarani, [Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection](https://doi.org/10.1109/ICOSICS70095.2026.11746849), ICOSICS 2026, Section V-H and conclusion. The paper applies group-constrained cross-validation and suggests extending this type of audit to PhiUSIIL. Our experiment uses different data and grouping rules and focuses on false alarms among unfamiliar measured patterns. Scientific novelty remains to be established.

## Reproduce

```bash
python group_validation.py "data/phiusiil+phishing+url+dataset.zip" --output results/group_validation_local.json
```

Run all software tests with `python -m unittest discover -s tests -v`. The original dataset stays local.
