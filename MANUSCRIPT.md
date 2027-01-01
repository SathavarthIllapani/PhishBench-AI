# PhishBench: A Leakage-Aware and Bias-Aware Benchmarking Framework for Evaluating the Generalization of Machine Learning-Based Phishing Detection Systems

Sathavarth Illapani · B.Tech Computer Science and Engineering, Andhra University
January 2027 · Working research manuscript, not peer reviewed

## Abstract

High scores on a phishing dataset do not necessarily imply that a classifier will work on a different collection of websites. PhishBench is an offline research framework that audits exact-host and feature-vector overlap, compares classifiers across datasets, tests possible feature shortcuts, measures uncertainty and examines calibration and weighting. On 235,370 cleaned PhiUSIIL records, a regular host-separated split left 10,538 of 59,780 test records (17.6%) with identical measurements in training. A connected-component split eliminated both audited overlap types, yet the random forest achieved 99.974% F1. In contrast, bidirectional tests using ten independently recomputed URL measurements on PhiUSIIL and URL-Phish produced best F1 scores ranging from 26.442% to 68.958% under host-only exclusion. Source-only calibration and component-class weighting did not consistently improve transfer. These results motivate independent external evaluation, transparent leakage audits and uncertainty reporting rather than treating one high score as evidence of operational readiness.

**Keywords:** phishing detection; dataset leakage; domain shift; generalization; calibration; reproducible evaluation.

## 1. Motivation and related work

A classifier learns from examples. If a student recognizes exam questions from their study material, a high grade may not reflect understanding. The same problem arises if training and testing share website measurements. Even clean separation within one collection cannot guarantee that a model recognizes phishing in a different collection.

Kulkarni et al. [1] investigate bias in machine-learning phishing webpage detection. PhishBench follows a complementary, offline evaluation direction. Haque et al. [2] investigate cross-dataset generalization, leakage and feature encoding using different data and a different common feature representation. Our experiments use PhiUSIIL [3] and URL-Phish V2 [4], exact-host/fingerprint overlap rules and transfer audits; their reported scores are not directly comparable.

We ask four questions: (RQ1) Does host-based separation prevent identical measurement overlap? (RQ2) Does performance transfer across datasets? (RQ3) Do features and confidence behave consistently under shift? (RQ4) Does training reweighting reliably help? This work integrates established evaluation methods; neither methodological novelty nor superiority over published methods is claimed.

<!-- pagebreak -->
## 2. Data and evaluation design

| Collection | Clean records | Phishing records | Representation |
|---|---:|---:|---|
| PhiUSIIL | 235,370 | 100,520 | 47 original numeric features; 10 recomputed URL features for transfer |
| URL-Phish V2 | 115,231 | 16,590 | Same 10 recomputed URL features for transfer |

Repeated addresses are removed and label direction is normalized. In the within-PhiUSIIL study, three columns of uncertain provenance (URLSimilarityIndex, TLDLegitimateProb, URLCharProb) are excluded. The transfer study independently computes the same ten lexical URL measurements from stored URL strings for both datasets, avoiding incompatible precomputed measurements. URLs are never visited.

**Within-collection:** exact hosts define the initial group split. The stricter split uses connected components: two rows are linked if they share an exact host or an identical numeric feature vector; transitive links join the whole component. No labels define those components. Components never cross the train/test boundary.

**Transfer:** each collection serves as source and target in turn. Host-only exclusion removes source records sharing a normalized URL or exact host with target records. Strict exclusion also removes source records sharing a ten-feature fingerprint with target records. Target records remain fixed between protocols. This is a target-covariate-informed audit, not a blind prospective evaluation; target labels are not used for fitting, calibration or model selection. Strict removal changes source class balance and feature coverage, so the protocols do not isolate the causal effect of leakage.

## 3. Models, statistics and diagnostics

Baseline and class-weighted logistic regression and random forest are compared, later extended to XGBoost and approximate RBF SVM using a Nyström approximation. Fixed seeds and thresholds avoid test-set tuning. F1 balances precision and recall; balanced accuracy averages recall for phishing and legitimate records. False-positive rate measures the proportion of legitimate records flagged incorrectly.

Ten seeds (42–51) assess variation across four model configurations and four transfer scenarios. Host-cluster bootstrap intervals (2,000 draws for the reliability audit) describe test-set sampling uncertainty conditional on a fitted model. The paired statistical audit uses 9,999 host-level randomization swaps, 5,000 paired bootstrap draws and Holm adjustment across 112 comparisons.

Further diagnostics include feature-group removal and joint permutation, five-fold connected-component validation, class-conditional distributions, exact finite-background interventional Shapley values over 1,024 coalitions, source-only sigmoid calibration, and four source-only weighting schemes (uniform, class, component-class, combined). Calibration holds out one source component-disjoint fold; raw and calibrated outputs from the same fit are compared on the target.

<!-- pagebreak -->
## 4. Results: overlap and feature shortcuts

| Within-PhiUSIIL evaluation | Finding |
|---|---|
| Exact-host separated split | 10,538/59,780 test rows have a matching training feature vector (17.6%) |
| Component-separated split | Zero shared exact hosts or identical feature vectors |
| Stricter test set | 58,489 rows: 24,724 phishing; 33,765 legitimate |
| Random forest, stricter split | F1 99.974%; 10 missed phishing and 3 false positives |

Source: results/phiusiil_duplicate_aware.json. The two test sets differ; these are not paired estimates of the effect of removing overlap.

The very high F1 survives the stricter split, suggesting that additional characteristics of the dataset may make this task easy. A feature-removal study on the same stricter test set found 13 errors with all 47 measurements, 66 after removing eight page-richness features, and 176 with 19 URL-only features. This association motivates a shortcut hypothesis; it does not prove any feature is spurious.

Across five group-disjoint folds, the random forest falsely flagged 15 of 133,778 legitimate examples whose reduced feature pattern was familiar (0.011%) versus 98 of 1,072 with unfamiliar patterns (9.142%). The unfamiliar legitimate subset is much smaller and differs systematically. This is an association, not evidence that familiarity causes the error.

## 5. Results: external generalization

| Source → Target | Exclusion | Best F1 | Model producing best F1 |
|---|---|---:|---|
| PhiUSIIL → URL-Phish | Host-only | 26.442% | Weighted logistic regression |
| URL-Phish → PhiUSIIL | Host-only | 68.958% | Weighted XGBoost |
| PhiUSIIL → URL-Phish | Strict | 28.485% | Logistic regression |
| URL-Phish → PhiUSIIL | Strict | 56.634% | Random forest |

Source: results/advanced_models.json, eight configurations per direction/protocol. Best values are descriptive retrospective summaries, not a selection rule or a validated winning classifier.

The asymmetry is substantial. Strict removal retains only 42,132 PhiUSIIL source rows (95.86% phishing), versus 226,364 with host-only exclusion. The reverse retains 28,580 versus 103,478. Identical ten-dimensional fingerprints can denote distinct websites: strict exclusion may remove common legitimate patterns as well as overlap. The 47-feature internal benchmark and ten-feature transfer benchmark answer different questions, and their scores cannot isolate the effect of external shift.

<!-- pagebreak -->
## 6. Results: distribution, explanations and uncertainty

The raw HTTPS-indicator feature has label-association AUC 0.243 in PhiUSIIL and 0.782 in URL-Phish. AUC here is a descriptive measure of feature association, not a classifier's external performance. Differences may reflect collection practices, class composition or temporal changes. The exact finite-background Shapley audit further finds that feature-importance rankings vary between collections; attributions describe model behavior on selected panels and do not establish causal effects.

The paired statistical audit rejects the specified exchangeability null in 95 of 112 comparisons after Holm correction. For weighted XGBoost versus weighted random forest in URL-Phish → PhiUSIIL, balanced accuracy improves by 1.017 percentage points with host-only exclusion but decreases by 4.529 points with strict exclusion (adjusted p=0.0112 for each). The comparison is conditional on fitted models, test records and an exchangeability assumption across exact hosts; statistical significance does not establish universal superiority.

## 7. Results: confidence and mitigation

| Diagnostic | Result |
|---|---|
| Target Brier score after source calibration | Improved in 9 of 24 paired probability comparisons; worsened in 15 |
| Weighted XGBoost high-confidence errors, raw | 92,314 / 114,990 (80.28%) |
| Same setup, source-calibrated | 92,323 / 115,032 (80.26%) |
| Component-class weighting effect | Balanced accuracy improved in 6 of 24 matched comparisons; worsened in 18 |
| Largest observed improvement | +4.268 percentage points (weighted logistic regression, PhiUSIIL → URL-Phish, host-only) |
| Largest observed reduction | −17.754 percentage points (class-balanced random forest, URL-Phish → PhiUSIIL, host-only) |

Sources: results/calibration.json and results/mitigation.json. High confidence means predicted class probability at least 0.90; errors are the proportion of high-confidence predictions that were wrong, not all predictions. The example is the host-only PhiUSIIL → URL-Phish setting. Calibration uses a reduced source training partition, so compare raw with calibrated results within this experiment rather than earlier reports. The uncalibrated SVM margin is not itself a probability.

The component-class weighting strategy gives each nonempty source component-class cell equal total weight within a class. Combined weighting also equalizes class weight. This can reduce the effective sample size and amplify rare/noisy patterns. Because 18 of 24 effects are negative, the current weighting method should not be recommended as a universal mitigation.

<!-- pagebreak -->
## 8. Discussion, limitations and future work

PhishBench demonstrates a practical audit workflow: removing exact duplicates is necessary for the specified separation rule, but not sufficient to establish generalization. Strong transfer asymmetry, familiarity-associated false alarms and high-confidence errors illustrate why a single accuracy score is not a sufficient evaluation. Negative mitigation results are informative; the framework can help reject an unsafe or unreliable model rather than merely rank models.

**Strengths:** transparent protocols; two transfer directions; fixed target rows within paired protocol comparisons; explicit overlap and class-balance counts; multiple models and uncertainty diagnostics; reproducible aggregate reports; offline operation.

**Limitations:** only two historical datasets are used repeatedly, so findings are exploratory. Exact hosts are not registrable domains, and exact fingerprints do not capture near-duplicates. Time-aware splits, a fresh independent target and operational testing are absent. The stricter audit uses target covariates and alters source composition. Exact-host statistical assumptions may not capture larger campaign-level dependencies. Calibration and mitigation have limited training-seed coverage. No demographic fairness claim is made: bias here means collection-specific patterns, class imbalance and shortcuts.

**Proposed follow-up:** preregister an untouched third dataset and time-aware protocol; group by registrable domains and near-duplicates without target labels; compare capped component weights, ordinary class weighting and uniform training using source-only tuning; report balanced accuracy, false positives, calibration and grouped uncertainty on the untouched target. Seek faculty guidance on evaluation design and novelty before a submission.

## 9. Reproducibility and research integrity

Code and aggregate reports: https://github.com/SathavarthIllapani/PhishBench-AI. See DEMO_GUIDE.md and the per-phase research notes for commands. Source data are obtained separately from the original repositories; do not redistribute raw phishing URLs. The browser dashboard uses synthetic demonstration records, not live security decisions. No deployment, peer review, endorsement or affiliation with IIT Dharwad is claimed.

This project was developed with AI assistance for implementation, analysis and drafting. The student has run the reported automated test suite and pushed previous phases; the interpretations and reproducibility should be independently checked by the student and prospective supervisor before submission.

## References

[1] A. Kulkarni, V. Balachandran, D. M. Divakaran and T. Das, “Mitigating Bias in Machine Learning Models for Phishing Webpage Detection,” COMSNETS, 2024. https://arxiv.org/abs/2401.08363

[2] T. Ul Haque, Shreyas P and J. Selvarani A, “Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection: Correcting Data Leakage and Feature Encoding,” ICOSICS, 2026. https://doi.org/10.1109/ICOSICS70095.2026.11746849

[3] Prasad and Chandra, “PhiUSIIL,” Computers & Security 136, 2024. https://doi.org/10.1016/j.cose.2023.103545

[4] Dam Minh, Linh and Tran Cong, Hung, “URL-Phish: A Feature-Engineered Dataset for Phishing Detection,” Mendeley Data, V2, 2026. https://doi.org/10.17632/65z9twcx3r.2
