# Research plan — PhishBench AI
Working title: **PhishBench: A Leakage-Aware and Bias-Aware Benchmarking Framework for Evaluating the Generalization of Machine Learning-Based Phishing Detection Systems**

## Research question
How do measured phishing detection performance and false-positive trade-offs change when dataset duplication, domain overlap, imbalance and distribution shift are controlled?

## Hypotheses (not results)
- Random-split estimates may be optimistic relative to source-disjoint estimates.
- Training-only class weighting may improve minority class recall at the cost of higher false positives.
- Effects may vary across data sources and model families.

## Experimental design
1. Review the original paper, its 2025 follow-up and related data-bias research. Identify a defensible research gap before making novelty claims.
2. Choose licensed public pre-extracted numeric feature datasets. Record versions, citation, collection periods, provenance and label mappings. Review leakage risks (including domain-specific or label-derived features).
3. Deduplicate exact records and near-duplicate groups when feasible; keep equivalent domains out of both train and test. Preserve natural test prevalence.
4. Run baseline and class-weighted models with fixed seeds and fixed model settings on identical splits. Include random reference splits only as a comparator. Use group/source and time-aware splits when metadata supports them.
5. Extend to five repeated seed runs or grouped cross-validation; tune hyperparameters using train/validation partitions only. Reserve an independently sourced final test set.
6. Report mean/uncertainty, sample counts, F1, average precision, ROC-AUC, recall and false positive rate. Also compare at a fixed acceptable false-positive target using validation-selected thresholds.
7. Discuss generalization, calibration, feature importance, limitations and false positives. Report negative results honestly.

## Deliverables
- Reproducible source code and environment specification.
- Dataset documentation and ethically managed pre-extracted data.
- Experiment configuration, result tables and plots.
- Two-page research proposal and a technical report.
- Demonstration dashboard.

## Ethical boundary
Use public/authorized labeled measurements or non-deployable synthetic feature records. Do not host lookalike pages, collect credentials, contact victims, or access active phishing URLs for this study. This work evaluates defenses, not phishing deployment.

## Related literature and novelty check
- Kulkarni et al. (2024), https://arxiv.org/abs/2401.08363
- Kulkarni et al. (2025), https://doi.org/10.1145/3737295
- Yuan et al. (2024), https://doi.org/10.1145/3638253
- PhreshPhish (2025), https://arxiv.org/abs/2507.10854
- Auditing Cross-Dataset Generalization (2026), https://ieeexplore.ieee.org/abstract/document/11746849

Duplicate-aware evaluation and dataset leakage auditing are established research topics; no novelty claim is made. Next implement disjoint connected components based on exact feature vectors and domain groups; compare protocols on a common holdout where feasible and report limitations.

## Phase 3 milestone — completed
The duplicate-aware engine forms connected components using both exact normalized domain groups and label-independent numeric feature fingerprints. Across 235,370 cleaned records, the resulting 184,939 components produce a 176,881-row training split and 58,489-row test split, with zero exact-domain overlap and zero matching feature fingerprints between partitions. Four classifiers were evaluated; near-perfect scores persist, motivating independent dataset validation and feature-provenance audits. Different test partitions mean this is not a causal estimate of score inflation. Registrable-domain grouping, near-duplicate detection, and time/source validation remain pending.

## Phase 4 milestone — cross-dataset evaluation
Use PhiUSIIL and the uploaded URL-Phish file that matches V2 (116,600 raw rows, DOI 10.17632/65z9twcx3r.2). Recompute a common, deterministic numeric URL schema offline, normalize opposite labels, and remove repeated or conflicting raw URL records. Evaluate both directions with a fixed threshold, no target-label tuning. Compare exact-URL/host-excluded and stricter exact-fingerprint-excluded protocols on the same cleaned target.

The strict run found extreme class-distribution changes after exclusion: the retained PhiUSIIL training partition is 95.863% phishing, whereas URL-Phish is only 14.397% phishing. Equal coarse feature vectors do not prove duplicate websites. Distinguish overlap from true leakage, and interpret results as a protocol sensitivity analysis rather than a causal estimate of overlap-related score inflation. Additional registrable-domain separation, repeated seeds, and independent prospective tests remain necessary.
