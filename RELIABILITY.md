# How stable are the Phase 4 scores?

Imagine two exam questions. Would the same student score differently after studying again? Would the same answers look better or worse on a different sample of questions? We measured both effects separately.

## What changed when we trained again?

Each row uses the other dataset for training. We held the training and test records fixed and ran seeds 42 through 51. The range shows the lowest and highest F1 across those runs. The last column counts the most predictions that changed in **one** run compared with seed 42. A changed prediction can fix a mistake or introduce one.

## What changed when we sampled the test set again?

For the original seed 42 models, we drew as many hosts as the test set contained, with replacement. Each selected host brought all its records along. We used the same draws for every model on that target. The middle 95% of 2,000 resampled F1 scores gives the interval below. This interval applies to seed 42, **not** to the ten-run mean.

| Test dataset | Exclusion rule | Model | Mean F1 | Ten-run range | Seed 42 F1 | 95% host interval | Max changes |
|---|---|---|---:|---:|---:|---:|---:|
| URL-Phish | strict | Logistic regression · baseline | 28.48% | 28.48%–28.48% | 28.48% | 24.81%–33.00% | 0 |
| URL-Phish | strict | Random forest · baseline | 26.17% | 26.16%–26.18% | 26.16% | 22.94%–30.16% | 66 |
| URL-Phish | strict | Logistic regression · weighted | 23.98% | 23.98%–23.98% | 23.98% | 19.74%–29.08% | 0 |
| URL-Phish | strict | Random forest · weighted | 26.11% | 26.09%–26.11% | 26.11% | 22.89%–30.11% | 16 |
| URL-Phish | host-only | Logistic regression · baseline | 26.43% | 26.43%–26.43% | 26.43% | 23.08%–30.57% | 0 |
| URL-Phish | host-only | Random forest · baseline | 26.16% | 26.15%–26.16% | 26.16% | 22.83%–30.27% | 8 |
| URL-Phish | host-only | Logistic regression · weighted | 26.44% | 26.44%–26.44% | 26.44% | 23.10%–30.59% | 0 |
| URL-Phish | host-only | Random forest · weighted | 26.16% | 26.16%–26.17% | 26.16% | 22.84%–30.27% | 13 |
| PhiUSIIL | strict | Logistic regression · baseline | 49.57% | 49.57%–49.57% | 49.57% | 48.16%–51.34% | 0 |
| PhiUSIIL | strict | Random forest · baseline | 56.42% | 55.60%–56.97% | 56.63% | 55.13%–58.61% | 7,338 |
| PhiUSIIL | strict | Logistic regression · weighted | 41.43% | 41.43%–41.43% | 41.43% | 40.17%–42.99% | 0 |
| PhiUSIIL | strict | Random forest · weighted | 55.23% | 51.85%–62.09% | 51.85% | 50.55%–53.52% | 36,098 |
| PhiUSIIL | host-only | Logistic regression · baseline | 51.51% | 51.51%–51.51% | 51.51% | 50.22%–52.83% | 0 |
| PhiUSIIL | host-only | Random forest · baseline | 60.88% | 60.23%–61.40% | 60.23% | 58.87%–61.97% | 2,542 |
| PhiUSIIL | host-only | Logistic regression · weighted | 53.46% | 53.46%–53.46% | 53.46% | 52.16%–55.04% | 0 |
| PhiUSIIL | host-only | Random forest · weighted | 64.92% | 63.59%–67.05% | 67.05% | 65.91%–68.40% | 10,151 |

The targets contain 115,231 records from URL-Phish and 235,370 from PhiUSIIL. Both protocols exclude matching addresses and exact hosts from training. Strict also excludes records with the same ten measurements. This can remove unrelated sites and substantially change the training class balance.

## Did class weighting help?

These are paired differences in F1 **percentage points** at seed 42. Positive values favor weighting. Subtracting the two scores within every resample preserves the fact that both models faced the same examples.

| Test dataset | Rule | Model | Weighted minus baseline | 95% host interval |
|---|---|---|---:|---:|
| URL-Phish | strict | Logistic regression | -4.502 | -5.191 to -3.796 |
| URL-Phish | strict | Random forest | -0.053 | -0.072 to -0.035 |
| URL-Phish | host-only | Logistic regression | +0.012 | +0.001 to +0.023 |
| URL-Phish | host-only | Random forest | +0.004 | -0.000 to +0.009 |
| PhiUSIIL | strict | Logistic regression | -8.141 | -8.721 to -7.540 |
| PhiUSIIL | strict | Random forest | -4.782 | -5.211 to -4.383 |
| PhiUSIIL | host-only | Logistic regression | +1.957 | +1.179 to +2.872 |
| PhiUSIIL | host-only | Random forest | +6.818 | +6.253 to +7.418 |

## How to interpret the evidence

- The intervals condition on the original fits and exclusions. They do not account for selecting another training collection, time period, or random seed. Exact hosts may still share a parent domain or campaign.
- The comparisons are exploratory, with no correction for multiple comparisons. Avoid choosing models on these test results and reporting the same data as a fresh validation.
- Logistic regression uses the default deterministic solver in this setup. Repeating it is a reproducibility check. Each random forest uses 60 trees. The decision threshold stays at 0.5.
- F1 is twice the number of true positives divided by twice the true positives plus false positives and false negatives. A zero denominator returns zero. We group identical host-level confusion counts for efficient multinomial sampling. Hosts with identical counts retain their full sampling weight.
- The [aggregate JSON](results/reliability.json) records input hashes, versions, splits, seeds, sample standard deviations and confusion counts. Arrays follow each evaluation's model order. No raw addresses or per-site predictions are included.

## Reproduce the experiment

Use the [installation and dataset instructions](README.md) and activate the environment. Run from the repository root.

```bash
python reliability.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" --urlphish "data/Dataset.csv" --output results/reliability_local.json
```

This trains 160 model configurations across runs. Use `--seeds 42 43 --resamples 100` for a quicker check. The saved study used the default ten seeds and 2,000 resamples. A different input archive can give a different file hash even when the extracted data match.
