# Phase 16 — Third-collection external validation

## Status

**Implementation and historical source audit complete. Real external evaluation pending.** The publisher's versioned dataset metadata and file checksum were accessible, but the actual CSV download returned HTTP 403 in the research environment. No third-dataset rows or scores were obtained. The local frozen protocol is in [EXTERNAL_VALIDATION_PROTOCOL.md](EXTERNAL_VALIDATION_PROTOCOL.md).

## Get the target data

Tandin Wangchuk (2026), *Phishing URL dataset*, Mendeley Data, V1: [10.17632/3jddhy2f6s.1](https://doi.org/10.17632/3jddhy2f6s.1).

1. Download the original file `dataset2.csv` from the [publisher's version 1 landing page](https://data.mendeley.com/datasets/3jddhy2f6s/1). The publisher reports 149,726 URL records (94,919 legitimate, 54,807 phishing), Common Crawl CC-MAIN-2024-33 and PhishTank, CC BY 4.0.
2. Keep the CSV unchanged in Downloads or the ignored local data directory. Do not open any recorded phishing URLs. Verify the SHA-256 on macOS with `shasum -a 256 "$HOME/Downloads/dataset2.csv"`; expected value: `fccce1a99282b3cd8a1fe08fa83350fe44f7afc4c8889a6d0a94ef9c4d7897e3`.
3. Use the previously verified PhiUSIIL and URL-Phish V2 input files. The evaluator rejects altered or different versions. It maps semantic label names or uses the two distinct published raw class counts to establish binary label direction, then checks both counts. The source adapter uses the existing Phase 4 cleaning rules. The actual target header and label schema have not yet been inspected; if the recognized column names are ambiguous, specify the documented header names with `--target-url-column` and `--target-label-column`. Never infer label semantics from model results.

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

## Why this matters

- Earlier cross-dataset experiments repeatedly used the same two collections. A third release supplies an additional test, not automatically an independent sample of future campaigns.
- Twelve source-only fits (four configurations × three source regimes) are evaluated on the same target; the same predictions are scored on progressively disjoint subsets. This avoids changing the training model for each overlap protocol.
- The primary full target may contain overlap; report the secondary disjoint subsets and their coverage as well. They can differ in class prevalence and difficulty, so metric differences are not causal leakage estimates.
- The source-only method uses no target covariates when training. Target covariates are used only to define diagnostic masks. The target label-cleaning rule is fixed and neither outcome selection nor post-hoc tuning is allowed. Cluster intervals are conditional on the fitted model and observed domain groups.
- The Phase 15 near-match screen is limited, the PSL snapshot may be dated, and source/target feeds can be related. No claim of zero semantic overlap, temporal separation, novelty, or deployment readiness.

The test suite covers label mapping, hash rejection, disjointness, deduplication, bootstrap, and the end-to-end pipeline on synthetic fixtures. These tests are software evidence, not real third-collection performance.
