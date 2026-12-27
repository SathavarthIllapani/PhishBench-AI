# Research plan — PhishBench AI
Working title: **Evaluating dataset imbalance and source generalization in machine-learning-based phishing detection**

## Research question
How do training-only class reweighting and source-disjoint evaluation affect the recall/false-positive trade-off compared with a naive baseline?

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
