# What influences a model's predictions?

Phase 8 showed that datasets can contain very different feature relationships. Phase 9 asks which measurements have the most influence on the fitted models' probability predictions. This is an exploratory explanation audit of the two baseline classifiers in both transfer directions and under both overlap rules.

## Explainable AI in simple terms

Suppose ten clues are available to a classifier. Shapley attribution asks how much each clue changes the predicted probability when added to every possible subset of the other clues. For each subset, unspecified values come from the same reference row; we average predictions over the background rows. We then weight marginal changes by their Shapley weights. The base is the mean prediction on the reference rows. Adding all ten attributions to this base gives the prediction on the explained record. We use all 1,024 subsets for the ten common features. This is exact interventional Shapley attribution for the chosen finite background, implemented in NumPy; it does not require the SHAP library.

For each of two sampling seeds (42 and 43), we choose 16 probe rows and eight background rows from each cleaned collection without replacement inside that panel. These give 32 probes and 16 reference rows. Selection does not use labels. All eight fitted models use the same two panels. Shared panels control the reference and explained inputs across the models, although some rows may occur in training. Their purpose is retrospective explanation, not additional held-out evaluation. The original target metrics use the same full test collections as before.

## Three most influential measurements on each panel

Values are average absolute Shapley attribution on the probability scale (0 to 1). They describe how much the model's output varied around its reference prediction on that panel. They do not show how to determine whether a particular website is phishing.

| Overlap rule | Training source | Model | Panel seed | Top three features (mean absolute attribution) |
|---|---|---|---:|---|
| host-only | PhiUSIIL | Logistic regression · baseline | 42 | has_https (0.1767), host_length (0.1556), letter_count (0.0875) |
| host-only | PhiUSIIL | Logistic regression · baseline | 43 | has_https (0.1557), host_length (0.1506), letter_count (0.1008) |
| host-only | PhiUSIIL | Random forest · baseline | 42 | path_length (0.1693), has_https (0.1078), host_dot_count (0.0362) |
| host-only | PhiUSIIL | Random forest · baseline | 43 | path_length (0.2473), has_https (0.1112), host_dot_count (0.0601) |
| host-only | URL-Phish | Logistic regression · baseline | 42 | digit_count (0.1216), has_https (0.1152), host_length (0.1090) |
| host-only | URL-Phish | Logistic regression · baseline | 43 | digit_count (0.1766), has_https (0.1080), host_length (0.0708) |
| host-only | URL-Phish | Random forest · baseline | 42 | digit_count (0.1408), has_https (0.0810), url_length (0.0631) |
| host-only | URL-Phish | Random forest · baseline | 43 | digit_count (0.1506), has_https (0.0835), url_length (0.0510) |
| strict | PhiUSIIL | Logistic regression · baseline | 42 | has_https (0.2058), other_char_count (0.0946), digit_count (0.0455) |
| strict | PhiUSIIL | Logistic regression · baseline | 43 | has_https (0.1965), other_char_count (0.0978), path_length (0.0670) |
| strict | PhiUSIIL | Random forest · baseline | 42 | path_length (0.1368), has_https (0.1005), host_dot_count (0.0321) |
| strict | PhiUSIIL | Random forest · baseline | 43 | path_length (0.2010), has_https (0.1058), host_dot_count (0.0510) |
| strict | URL-Phish | Logistic regression · baseline | 42 | has_https (0.1529), host_length (0.1105), host_dot_count (0.0983) |
| strict | URL-Phish | Logistic regression · baseline | 43 | has_https (0.1542), digit_count (0.1358), host_dot_count (0.0855) |
| strict | URL-Phish | Random forest · baseline | 42 | digit_count (0.1386), has_https (0.0941), host_length (0.0676) |
| strict | URL-Phish | Random forest · baseline | 43 | digit_count (0.1454), has_https (0.1017), host_length (0.0498) |

## Does importance agree across the two training collections?

For each fixed model type, overlap rule and common panel, Spearman correlation compares the ranks of the ten mean absolute attributions. A value of +1 indicates identical rankings, and -1 indicates opposite rankings. We also count shared top-three names. These numbers are descriptive and have no significance tests.

| Rule | Model | Panel seed | Rank correlation | Shared top three |
|---|---|---:|---:|---:|
| host-only | Logistic regression · baseline | 42 | 0.600 | 2/3 |
| host-only | Logistic regression · baseline | 43 | 0.430 | 2/3 |
| host-only | Random forest · baseline | 42 | 0.588 | 1/3 |
| host-only | Random forest · baseline | 43 | 0.661 | 1/3 |
| strict | Logistic regression · baseline | 42 | 0.479 | 1/3 |
| strict | Logistic regression · baseline | 43 | 0.406 | 1/3 |
| strict | Random forest · baseline | 42 | 0.539 | 1/3 |
| strict | Random forest · baseline | 43 | 0.455 | 1/3 |

The random forest cross-training rank correlations on the two panels were 0.588 and 0.661 for host-only and 0.539 and 0.455 for strict. The two panels show how the results can vary with the choice of background and probe rows.

### Within-model panel sensitivity

| Rule | Training source | Model | Rank correlation between panels | Shared top three |
|---|---|---|---:|---:|
| host-only | PhiUSIIL | Logistic regression · baseline | 0.915 | 3/3 |
| host-only | PhiUSIIL | Random forest · baseline | 0.976 | 3/3 |
| host-only | URL-Phish | Logistic regression · baseline | 0.952 | 3/3 |
| host-only | URL-Phish | Random forest · baseline | 0.915 | 3/3 |
| strict | PhiUSIIL | Logistic regression · baseline | 0.879 | 2/3 |
| strict | PhiUSIIL | Random forest · baseline | 0.976 | 3/3 |
| strict | URL-Phish | Logistic regression · baseline | 0.939 | 2/3 |
| strict | URL-Phish | Random forest · baseline | 0.952 | 3/3 |

## Verification and limitations

- All eight baseline target confusion matrices matched the original Phase 4 results at model seed 42. All split audits and input hashes matched.
- For every explanation, we verified the additive identity, direct prediction and background mean. The maximum observed absolute numerical discrepancy across all checks was 1.22e-15.
- These are exact values relative to small finite background samples, not a precise estimate of population importance. Two panels are only a sensitivity check. We did not estimate uncertainty or test statistical significance.
- The shared panels may include training rows; no performance conclusion is drawn from them. Sampling is balanced by collection, not class.
- The method combines features from different records, which can create implausible hybrid measurements where features are correlated. An attribution is a description of the fitted model and chosen reference, not a causal explanation of phishing.
- Strict filtering changes the training composition. Differences between explanations may reflect the resulting populations as well as collection differences.

Related work: Haque, Shreyas and Selvarani, [Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection](https://doi.org/10.1109/ICOSICS70095.2026.11746849), ICOSICS 2026, Section V-F, compares SHAP rankings across datasets. Here we use different datasets, shared probe/reference panels, and exact enumeration on the probability scale.

## Reproduce

```bash
python explanations.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" --urlphish "data/Dataset.csv" --output results/explanations_local.json
```

Default settings use two draws with 32 probe and 16 background records each. The runtime grows exponentially with feature count and linearly with background/probe sample size. The [aggregate JSON](results/explanations.json) records attribution means, rank summaries and numerical verification errors. No original URLs, raw samples or per-record attributions are exported.
