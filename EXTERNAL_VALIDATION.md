# Phase 16 — Third-collection external validation

## Status

**Completed.** The student supplied the original publisher CSV after the initial download returned HTTP 403. The SHA-256 matched the frozen version exactly; all 12 source-only fits and 48 subset evaluations completed. The [local frozen protocol](EXTERNAL_VALIDATION_PROTOCOL.md) remains unchanged, and the [aggregate results](results/external_validation.json) record its original hash.

## Get the target data

Tandin Wangchuk (2026), *Phishing URL dataset*, Mendeley Data, V1: [10.17632/3jddhy2f6s.1](https://doi.org/10.17632/3jddhy2f6s.1).

1. Download the original file `dataset2.csv` from the [publisher's version 1 landing page](https://data.mendeley.com/datasets/3jddhy2f6s/1). The publisher reports 149,726 URL records (94,919 legitimate, 54,807 phishing), Common Crawl CC-MAIN-2024-33 and PhishTank, CC BY 4.0.
2. Keep the CSV unchanged in Downloads or the ignored local data directory. Do not open any recorded phishing URLs. Verify the SHA-256 on macOS with `shasum -a 256 "$HOME/Downloads/dataset2.csv"`; expected value: `fccce1a99282b3cd8a1fe08fa83350fe44f7afc4c8889a6d0a94ef9c4d7897e3`.
3. Use the previously verified PhiUSIIL and URL-Phish V2 input files. The evaluator rejects altered or different versions. It maps semantic label names or uses the two distinct published raw class counts to establish binary label direction, then checks both counts. The source adapter uses the existing Phase 4 cleaning rules. The verified target headers are `URL` and `Label`; the frozen published count mapping succeeded. If column names are ambiguous in another export, specify the documented header names with `--target-url-column` and `--target-label-column`. Never infer label semantics from model results.

Run from the repository root:

```bash
python external_validation.py \
  --phiusiil "$HOME/Downloads/phiusiil+phishing+url+dataset.zip" \
  --urlphish "$HOME/Downloads/Dataset.csv" \
  --target "$HOME/Downloads/dataset2.csv" \
  --output results/external_validation_local.json
```

The evaluator trains all twelve fixed configurations before parsing target rows, then performs one external evaluation. No target labels or predictions are used to tune the model or threshold. Expect a longer run for pooled random forests. Exported JSON is aggregate-only; no website addresses or model files are written. Do not add the raw CSV to Git.

## Real source audit (not a third-dataset result)

| Historical training preparation | Rows |
|---|---:|
| PhiUSIIL | 235,370 |
| URL-Phish V2 | 115,231 |
| Combined before deduplication | 350,601 |
| Equivalent exact-URL rows removed | 595 |
| Conflicting exact-URL rows removed | 0 |
| Pooled final | 350,006 |
| Pooled phishing | 117,110 |
| Pooled legitimate | 232,896 |

See [source audit JSON](results/external_validation_source_audit.json). To reproduce this stage without obtaining the third file:

```bash
python external_validation.py \
  --phiusiil "$HOME/Downloads/phiusiil+phishing+url+dataset.zip" \
  --urlphish "$HOME/Downloads/Dataset.csv" \
  --source-audit --output results/external_validation_source_audit.json
```

## Real third-dataset results (January 2027)

The published 149,726 rows have the expected raw class counts. Fixed cleaning removes 19,950 repeated exact-URL records and two invalid records, leaving 129,774 rows (54,804 phishing; 74,970 legitimate). There are zero conflicting-label URL groups. Across the full cleaned target, 4,111 rows share exact URLs, 39,698 share exact hosts, 70,000 share registrable keys and 54,202 share exact numeric fingerprints with the original historical source rows. These flags overlap and must not be added together.

| Target subset (common across all models) | Rows | Coverage | Phishing | Legitimate |
|---|---:|---:|---:|---:|
| Full | 129,774 | 100.00% | 54,804 | 74,970 |
| Registrable-domain-disjoint | 59,774 | 46.06% | 16,069 | 43,705 |
| Registrable + detected near links disjoint | 57,593 | 44.38% | 16,026 | 41,567 |
| Registrable + near + feature disjoint | 5,018 | 3.87% | 3,605 | 1,413 |

The near screen covers 72,718 of 480,375 combined original cleaned source/target rows (15.14%); 44 oversized buckets were skipped for approximate comparison. There are 787 detected representative cross-boundary links on the full target and zero in the near-disjoint subsets. This does not establish zero semantic duplicates.

### All fixed model evaluations (F1 %, retrospective descriptive results)

| Training source | Model | Full | Domain | Domain + near | Strict + features |
|---|---|---:|---:|---:|---:|
| PhiUSIIL | LR baseline | 58.368 | 40.523 | 41.637 | 82.935 |
| PhiUSIIL | RF baseline | 58.607 | 41.210 | 42.343 | 83.560 |
| PhiUSIIL | LR weighted | 58.394 | 40.572 | 41.687 | 83.058 |
| PhiUSIIL | RF weighted | 58.611 | 41.215 | 42.348 | 83.560 |
| URL-Phish | LR baseline | 50.772 | 24.228 | 24.586 | 67.107 |
| URL-Phish | RF baseline | 58.165 | 29.158 | 29.764 | 71.441 |
| URL-Phish | LR weighted | 56.784 | 35.142 | 36.059 | 75.474 |
| URL-Phish | RF weighted | 59.961 | 35.219 | 36.118 | 76.086 |
| Pooled | LR baseline | 52.098 | 25.625 | 25.984 | 74.254 |
| Pooled | RF baseline | 59.117 | 35.657 | 36.552 | 78.568 |
| Pooled | LR weighted | 54.319 | 30.918 | 31.430 | 78.919 |
| Pooled | RF weighted | 60.036 | 38.014 | 38.997 | 81.616 |
| Diagnostic always-phishing reference (not a fitted model) | — | 59.383 | 42.374 | 43.538 | 83.614 |

The always-phishing reference is arithmetic from the recorded class counts: F1 = 2P/(N+P), balanced accuracy 50%, false-positive rate 100%. It is a post-result descriptive reference, not a new model-selection criterion.

| Subset | Highest balanced accuracy (among 12) | Model |
|---|---:|---|
| Full | 58.624% | URL-Phish RF baseline |
| Domain | 48.311% | PhiUSIIL RF weighted |
| Domain + near | 48.300% | PhiUSIIL RF weighted |
| Strict + features | 52.677% | URL-Phish RF weighted |

The full-target highest F1 (60.036%, pooled weighted RF) has balanced accuracy 54.935%, FPR 79.917% and recall 89.787%. Its registrable-key bootstrap F1 interval is 51.01–67.62%, conditional on this fit and these observed target clusters. The domain-disjoint and domain+near highest F1 are lower than an always-phishing classifier on those respective subsets. The strict highest F1 (83.560%, tied RF baseline/weighted trained on PhiUSIIL) flags **all 1,413 legitimate examples** as phishing, so balanced accuracy is only 49.945%. The strict subset's phishing share rises to 71.84% from 42.23% in the full target.

These results support the need to report class composition, balanced accuracy, false alarms, and coverage alongside F1. They do not establish causal leakage effects because the thresholds and trained models are held fixed but subset composition changes. The strict high F1 is not a successful mitigation, and pooled training is not universally better. No real-world deployment claim is supported.

## Why this matters

- Earlier cross-dataset experiments repeatedly used the same two collections. A third release supplies an additional test, not automatically an independent sample of future campaigns.
- Twelve source-only fits (four configurations × three source regimes) are evaluated on the same target; the same predictions are scored on progressively disjoint subsets. This avoids changing the training model for each overlap protocol.
- The primary full target may contain overlap; report the secondary disjoint subsets and their coverage as well. They can differ in class prevalence and difficulty, so metric differences are not causal leakage estimates.
- The source-only method uses no target covariates when training. Target covariates are used only to define diagnostic masks. The target label-cleaning rule is fixed and neither outcome selection nor post-hoc tuning is allowed. Cluster intervals are conditional on the fitted model and observed domain groups.
- The Phase 15 near-match screen is limited, the PSL snapshot may be dated, and source/target feeds can be related. No claim of zero semantic overlap, temporal separation, novelty, or deployment readiness.

The test suite covers label mapping, hash rejection, disjointness, deduplication, bootstrap, and the end-to-end pipeline on synthetic fixtures. These tests are software evidence, not real third-collection performance.
