# Phase 16 — frozen third-collection evaluation protocol

## Status and research question

This protocol is written before examining the third dataset's records or model results. It is a local, versioned plan, not a publicly timestamped preregistration or a prospective deployment trial.

Question: how well do fixed URL-only classifiers trained on PhiUSIIL and URL-Phish V2 generalize to a separately released labeled collection, and how does measured performance change when potentially shared domains and detected lexical links are excluded from the target?

## Dataset and fixed evaluation design

Target: Tandin Wangchuk (2026), *Phishing URL dataset*, Mendeley Data V1, DOI [10.17632/3jddhy2f6s.1](https://doi.org/10.17632/3jddhy2f6s.1). The publisher reports 149,726 URLs (94,919 legitimate; 54,807 phishing), collected from Common Crawl CC-MAIN-2024-33 and PhishTank. The public repository metadata identifies dataset2.csv and SHA-256 fccce1a99282b3cd8a1fe08fa83350fe44f7afc4c8889a6d0a94ef9c4d7897e3. Target selection uses published metadata and manageable file size only. The third collection is separate but shares possible upstream feeds with earlier collections; independence at the event or campaign level is not established.

- Inputs: previous two source versions, verified by prior input SHA-256 values; pinned target file verified by the publisher's SHA-256. Use the ten recomputed lexical measurements from Phase 4 only. No precomputed features, source ID, label, raw URL, or target covariates are model inputs.
- Cleaning: retain deterministic first exact-URL row for equivalent labels, discard conflicting-label URL groups, reject malformed/blank records as in Phase 4. For pooled sources, remove cross-source conflicting raw-URL groups and deduplicate exact URL, taking PhiUSIIL first for equal labels. Target cleaning is fixed and does not choose examples by predictive outcomes.
- Train three source regimes: PhiUSIIL alone, URL-Phish alone, pooled cleaned sources. Fit the same four historical baseline/weighted logistic regression/random forest configurations, seed 42, probability threshold 0.5. No hyperparameter search, calibration, threshold optimization, or target-informed training. All source-only model fits complete before target is read by the evaluator.
- Evaluate all 12 configurations on the same full cleaned target (primary). Also report common target subsets: registrable-domain-disjoint, registrable-domain + detected near-link-disjoint, and strict + ten-feature-fingerprint-disjoint. Build target masks using all source records (including removed pooled conflicts) and target inputs only, using the existing Phase 15 bounded screen and transitive components. In each subset, retain only target components not containing any source row. No refitting when the target mask changes. The full target can contain overlap, but the subsets isolate selected detectable forms of overlap without mixing different fits.
- Report coverage, class counts, F1, balanced accuracy, precision/recall, FPR, AP, ROC-AUC, Brier score; primary comparisons are descriptive, all configurations reported. If a subset lacks either class, report counts and unavailable metrics instead of calculating misleading scores. Report 1,000 registrable-domain cluster bootstrap percentile intervals for F1, BA and FPR, conditional on each fixed fitted model and observed target; report missing denominators explicitly. Use seed 2027. No claim of independent hosted domains or temporal robustness.
- No raw URLs, HTML, sample-level predictions, model weights, or external site visits. Only aggregate reports. Operational phishing detection is out of scope.

## Interpretation rules

Full-target and disjoint-subset metrics use different target subsets: differences are not causal leakage estimates. Exact-host or registrable-domain separation is not necessarily campaign separation. The narrow near-duplicate rule has limited coverage and can miss examples; strict numeric equality may remove many unrelated websites and shift class prevalence. A result is evidence about this released collection under this fixed protocol, not a deployable model, leaderboard selection, or proof of novelty.
