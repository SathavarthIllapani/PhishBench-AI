# Which clues do the models use?

We tested a simple idea about PhiUSIIL. If legitimate pages tend to contain more material, a detector might learn to recognize the amount of content on a page. We asked three separate questions about this idea.

## 1. Do the two kinds of pages look different in the training data?

These are medians. For example, half the legitimate training pages have at least 25 images. The count refers to the stored measurement. A zero could also reflect the way the dataset was collected.

| Measurement | Legitimate | Phishing |
|---|---:|---:|
| `NoOfImage` | 25 | 0 |
| `NoOfSelfRef` | 76 | 0 |
| `NoOfEmptyRef` | 1 | 0 |
| `NoOfExternalRef` | 45 | 0 |
| `LineOfCode` | 1103 | 11 |
| `LargestLineLength` | 3068 | 134 |
| `NoOfCSS` | 6 | 0 |
| `NoOfJS` | 14 | 0 |

## 2. Can a model learn without these clues?

We retrained each model on the same 176,881 rows and scored the same 58,489 test records used in Phase 3. LR means logistic regression and RF means random forest. Weighted models give extra weight to the less common class. The four score columns show phishing F1.

| Measurements used | Count | LR | RF | Weighted LR | Weighted RF | Matching test rows |
|---|---:|---:|---:|---:|---:|---:|
| All 47 | 47 | 99.919% | 99.974% | 99.931% | 99.968% | 0 |
| Address only | 19 | 99.547% | 99.643% | 99.559% | 99.633% | 46,945 |
| Without image count | 46 | 99.913% | 99.978% | 99.921% | 99.978% | 1 |
| Without link counts | 44 | 99.919% | 99.958% | 99.919% | 99.960% | 76 |
| Without page size | 45 | 99.915% | 99.966% | 99.921% | 99.960% | 5,829 |
| Without CSS and JavaScript counts | 45 | 99.935% | 99.966% | 99.927% | 99.968% | 107 |
| Without all eight | 39 | 99.838% | 99.866% | 99.834% | 99.858% | 20,559 |

The last column counts test records with the same numeric fingerprint as at least one training record **after selecting features**. Different sites can have the same measurements. No exact domain crosses the split. We left these rows in place so that every model takes the same exam.

### Address-only results by measurement overlap

The 19 address measurements come from PhiUSIIL. Phases 4 and 5 used ten independently computed measurements. They answer a different question.

| Model | Fingerprint | Test rows | Phishing rows | Legitimate rows | Missed | False alarms | False-alarm rate | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression · baseline | matched | 46,945 | 13,482 | 33,463 | 104 | 1 | 0.003% | 99.609% |
| Logistic regression · baseline | unmatched | 11,544 | 11,242 | 302 | 109 | 9 | 2.980% | 99.473% |
| Random forest · baseline | matched | 46,945 | 13,482 | 33,463 | 91 | 5 | 0.015% | 99.643% |
| Random forest · baseline | unmatched | 11,544 | 11,242 | 302 | 54 | 26 | 8.609% | 99.644% |
| Logistic regression · weighted | matched | 46,945 | 13,482 | 33,463 | 104 | 2 | 0.006% | 99.605% |
| Logistic regression · weighted | unmatched | 11,544 | 11,242 | 302 | 101 | 10 | 3.311% | 99.504% |
| Random forest · weighted | matched | 46,945 | 13,482 | 33,463 | 91 | 5 | 0.015% | 99.643% |
| Random forest · weighted | unmatched | 11,544 | 11,242 | 302 | 48 | 37 | 12.252% | 99.622% |

**Why F1 needs a companion metric.** Among the 11,544 unmatched rows, 11,242 are phishing. Even labeling everything as phishing would yield 98.67% F1 while wrongly flagging every legitimate page. The baseline random forest flagged 26 of the 302 legitimate pages. False-alarm rate divides false alarms by the number of legitimate pages, not by all test pages.

This extra breakdown was added after observing high address-only overlap. Both subsets use the same fitted models. Their class proportions and difficulty can differ, so the difference in F1 cannot measure how much overlap helped.

## 3. Does an already trained model rely on the clues?

We kept the full model fixed and shuffled each group of columns together across the test rows. For example, all three link counts move together from one page to another. This breaks their association with the original page while preserving relationships within that group.

Each value is the mean **drop in F1 in percentage points** over five shuffles. A positive number means performance fell. A negative number means it improved. The same five permutations were used across models and groups.

| Shuffled group | LR | RF | Weighted LR | Weighted RF |
|---|---:|---:|---:|---:|
| Images | +0.1960 | +0.0129 | +0.3657 | +0.0247 |
| Links | +0.7685 | +1.0417 | +1.5630 | +0.6333 |
| Size | +0.2575 | +5.2220 | +0.4023 | +0.6635 |
| Resources | +0.2704 | +0.0182 | +0.3958 | +0.0202 |
| Combined | +4.1962 | +24.7199 | +7.2043 | +23.9589 |

Images means image count only. Links includes self, empty and external references. Size covers lines of code and longest line. Resources covers CSS and JavaScript counts. Combined moves all eight measurements together.

Retraining can let a model substitute correlated clues. Shuffling can create unrealistic combinations. Neither test establishes causation or predicts performance on future websites. These are exploratory results from one previously examined test set and one training seed.

## Reproduce the experiment

Follow the [setup guide](README.md), activate the environment and use the original PhiUSIIL ZIP. The local output path keeps the published results intact.

```bash
python shortcuts.py "data/phiusiil+phishing+url+dataset.zip" --seed 42 --repeats 5 --output results/shortcuts_local.json
```

The [aggregate report](results/shortcuts.json) includes the input hash, exact columns, class counts, five individual permutation drops per group, false alarms and missed detections. The threshold is 0.5. Model fitting and preprocessing use the training partition. The split uses connected components built from exact domains and the original 47-feature fingerprints before selecting columns.
