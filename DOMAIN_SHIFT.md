# Are the two datasets teaching different lessons?

A detector may learn a pattern that works in its study material but means something very different in another collection. Phase 8 checks this directly using the same ten URL measurements and cleaned data as Phases 4 and 5.

No model is retrained or selected using target labels in this audit. We examine labels retrospectively to understand the existing results. We use empirical CDF distance (Kolmogorov–Smirnov distance, 0 to 1). Zero means identical empirical distributions. One means complete separation at some threshold. This is a descriptive distance even for discrete features; no p-values are reported. We also calculate ROC AUC for each raw feature as a score with higher values meaning phishing, preserving direction. An AUC below 0.5 indicates inverse ranking, not necessarily an uninformative feature. These are not model AUCs.

## Original cleaned collections

| Feature | Overall distance | Legitimate distance | Phishing distance | Raw AUC PhiUSIIL | Raw AUC URL-Phish |
|---|---:|---:|---:|---:|---:|
| path_length | 0.639 | 0.889 | 0.323 | 0.798 | 0.668 |
| other_char_count | 0.405 | 0.618 | 0.128 | 0.791 | 0.610 |
| has_https | 0.350 | 0.651 | 0.428 | 0.243 | 0.782 |
| host_length | 0.245 | 0.244 | 0.156 | 0.624 | 0.619 |
| letter_count | 0.172 | 0.189 | 0.121 | 0.657 | 0.744 |
| url_length | 0.129 | 0.123 | 0.122 | 0.721 | 0.772 |
| host_dot_count | 0.107 | 0.142 | 0.190 | 0.485 | 0.358 |
| digit_count | 0.098 | 0.018 | 0.093 | 0.728 | 0.768 |
| query_length | 0.013 | 0.020 | 0.086 | 0.530 | 0.564 |
| fragment_length | 0.001 | 0.002 | 0.003 | 0.504 | 0.504 |

The strongest distribution difference is path length (overall distance 0.639; legitimate distance 0.889). The largest clear directional reversal is the explicit HTTPS scheme indicator (AUC 0.243 versus 0.782). We flag reversals of at least 0.05 from chance in both collections as descriptive examples; the threshold is a reporting convention, not a statistical test.

### Inspect the stored scheme representation

| Dataset | Class | Rows | Explicit HTTPS | Explicit HTTP | No scheme delimiter | Other explicit |
|---|---|---:|---:|---:|---:|---:|
| PhiUSIIL | legitimate | 134,850 | 134,850 | 0 | 0 | 0 |
| PhiUSIIL | phishing | 100,520 | 48,885 | 51,635 | 0 | 0 |
| URL-Phish | legitimate | 98,641 | 34,467 | 64,174 | 0 | 0 |
| URL-Phish | phishing | 16,590 | 15,168 | 1,422 | 0 | 0 |

Our extractor counts absent schemes as zero for the HTTPS indicator. Every cleaned record here has an explicit HTTP or HTTPS scheme. Missing scheme delimiters therefore do not explain the reversal in these files. Neither a stored scheme nor an address string establishes actual transport security or website legitimacy. Different collection or upstream formatting conventions may help explain the reversed association, but these data cannot establish the cause. The diagnostic must not be used as a stand-alone security decision.

## What changes when overlapping training records are excluded?

| Direction | Rule | Original phishing share | Retained phishing share | Retained rows | Largest within-source distance |
|---|---|---:|---:|---:|---:|---|
| PhiUSIIL → URL-Phish | host-only | 42.71% | 43.13% | 226,364 | host_length (0.017) |
| PhiUSIIL → URL-Phish | strict | 42.71% | 95.86% | 42,132 | digit_count (0.588) |
| URL-Phish → PhiUSIIL | host-only | 14.40% | 12.22% | 103,478 | path_length (0.034) |
| URL-Phish → PhiUSIIL | strict | 14.40% | 18.78% | 28,580 | path_length (0.420) |

The strict ten-feature equality rule removes many records from both sources. Particularly when PhiUSIIL is used for training, this yields a source population with a very different phishing share. Thus the strict/host-only comparison mixes overlap handling with selection effects. The directional association reversal of the HTTPS measurement persists under both overlap rules in both directions.

## Implications and limitations

- The class-conditional distances separate some effects of class prevalence from feature distribution changes. They do not identify the cause of the differences.
- Correlated features, class-specific sampling and formatting practices may influence the fitted models. Raw-feature AUC measures one feature's ordering, not its joint contribution to a model.
- The existing cross-dataset performance drop is consistent with these differences but is not explained causally by this audit.
- This is retrospective analysis of previously examined datasets. Future work should consider training-only feature-selection rules on independent validation data. The audit does not establish scientific novelty or production performance.
- All analyses use stored strings, no network requests to listed sites, and only aggregate counts and stats are exported.

Inspired by Section V-K of Haque, Shreyas and Selvarani, [Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection](https://doi.org/10.1109/ICOSICS70095.2026.11746849), ICOSICS 2026. Their feature-shift analysis uses other datasets. We apply comparable questions to our common lexical representation of PhiUSIIL and URL-Phish.

## Reproduce

```bash
python domain_shift.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" --urlphish "data/Dataset.csv" --output results/domain_shift_local.json
```

The [aggregate report](results/domain_shift.json) contains class-specific medians, quartiles, zero shares, distances, raw feature AUCs, data hashes and exact training-population audits for both directions and overlap protocols.
