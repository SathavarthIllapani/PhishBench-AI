# PhishBench: A Leakage-Aware and Bias-Aware Benchmarking Framework for Evaluating the Generalization of Machine Learning-Based Phishing Detection Systems

**Can we trust a phishing detector that scores 99.9%?**

PhishBench is a research tool that checks whether a machine-learning phishing detector is being *tested fairly*, not just whether it gets a high score.

## Try the offline Bias Lab

Download [PhishBench-Lab.html](demo/PhishBench-Lab.html) using GitHub’s **Download raw file** button and open it in a browser. No Python installation is needed for this demo. Compare the two observed false-alarm rates, then adjust the traffic mix to see an illustrative scenario. Run `python build_demo.py` to rebuild it from the Phase 6 report.

## The idea in 30 seconds

**Phishing** is when a fake website pretends to be a real one (a bank, a shop, your email) to steal your password or money. Computers can learn to spot these sites from thousands of examples.

But think of a student who sees the exam questions while studying. They score 100%, yet we learn nothing about what they understand.

A computer model can do the same. If nearly identical examples appear in both its **study material** (training data) and its **exam** (test data), the score may look better than it deserves. PhishBench finds this overlap, removes it, and tests again.

## What I found

On a public dataset of 235,370 websites (after removing repeated addresses):

| Question | Answer |
|---|---|
| Did a standard "no shared website domain" split keep the exam clean? | **No.** 10,538 of 59,780 test records (17.6%) had measurements identical to a training record. |
| Could that overlap be removed? | **Yes.** The stricter split has zero shared domains and zero identical measurements. |
| Did the scores collapse afterwards? | **No.** They stayed above 99.9%. |
| So is phishing detection solved? | **No.** Something else may be making this dataset easy. That is the next question. |

### Results on the stricter test

58,489 websites the models did not train on: 24,724 phishing and 33,765 legitimate.

| Model | Phishing sites missed | Real sites wrongly flagged | F1 score |
|---|---:|---:|---:|
| Logistic Regression | 25 | 15 | 99.919% |
| Logistic Regression (weighted) | 19 | 15 | 99.931% |
| Random Forest | 10 | 3 | 99.974% |
| Random Forest (weighted) | 9 | 7 | 99.968% |

**Why I don't treat this as a success story yet.** The Random Forest relies most on measurements such as lines of code, number of images and number of links. My hypothesis is that legitimate pages in this dataset are simply "richer" than phishing pages. A model could learn that shortcut and then fail against a carefully built fake page. Phase 6 below tests how much these measurements matter on PhiUSIIL. We have not tested the carefully built fake-page scenario.

The two splits also use different test sets, so their scores cannot be compared to measure how much the overlap inflated results.

## How it works

```mermaid
flowchart TD
    A["1. Public dataset of website measurements"] --> B["2. Clean: remove repeated addresses and doubtful columns"]
    B --> C["3. Group records that share a domain or identical measurements"]
    C --> D["4. Keep whole groups on one side: study OR exam"]
    D --> E["5. Train four model setups"]
    E --> F["6. Test and report mistakes"]
```

**A small example of step 3.** If records A and B share a domain, and B and C have identical measurements, then A, B and C form one group. All three go to the same side. In the code this uses a *union-find* (connected components) algorithm, and labels are never used to build the groups.

## Words you might not know

| Word | Plain meaning |
|---|---|
| Feature | Something measured about a website, such as the length of its address |
| Training / testing | Studying / taking the exam |
| Data leakage | The model gets information that makes the exam unfairly easy |
| Recall | Out of all phishing sites, how many were caught |
| Precision | Out of all sites flagged, how many were really phishing |
| False positive | A real site wrongly called fake |
| F1 score | One number that balances recall and precision |
| Class weighting | Telling the model to pay more attention to the rarer type |

## Try it yourself

You need **Python 3.10–3.12** and **Git**.

```bash
git clone https://github.com/SathavarthIllapani/PhishBench-AI.git
cd PhishBench-AI
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**, choose a split and click **Run benchmark**. Press `Ctrl+C` to stop.

> The dashboard demo uses 3,600 **artificial** examples. Its scores are deliberately unlike the real-data results above and say nothing about real phishing.

## Reproduce the real-data results

1. Download the [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) from UCI (not included here) and put the ZIP in `data/`.
2. Run:

```bash
# Standard domain-separated test
python prepare_phiusiil.py "data/phiusiil+phishing+url+dataset.zip"

# Stricter duplicate-aware test
python duplicate_aware.py "data/phiusiil+phishing+url+dataset.zip"
```

On Windows without an activated environment, use `.\.venv\Scripts\python.exe` in place of `python`.

Full outputs are in [`results/`](results/). Run the 76 automated tests with (two checks require the optional advanced dependencies):

```bash
python -m unittest discover -s tests -v
```

## Phase 4: Does the model work on a different dataset?

**Scores dropped when we switched datasets.** We also changed the measurements and the mix of training examples. We need further tests to understand how much each change mattered.

Like an exam from a different school, an unfamiliar dataset may use different examples, class proportions and collection rules. We now use a second published dataset to measure how the same model behaves outside the dataset it learned from.

Download [URL-Phish version 2](https://data.mendeley.com/datasets/65z9twcx3r/2) (DOI 10.17632/65z9twcx3r.2). The uploaded file matches V2 metadata: 116,600 raw records, 100,000 benign and 16,600 phishing. We found 1,369 repeated URL strings in the uploaded file. The archive and separate CSV supplied for this experiment were byte-identical after extraction. We have not independently matched their checksum against the publication repository.

```bash
python cross_dataset.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" --urlphish "data/Dataset.csv"
```

The script can read each original ZIP (one CSV member) or CSV directly. Adjust paths to match your downloaded files. Both raw datasets remain local and must not be committed.

A second, less aggressive overlap policy keeps distinct URL/host records even when their numerical measurements coincide:

```bash
python cross_dataset.py --phiusiil "data/phiusiil+phishing+url+dataset.zip" --urlphish "data/Dataset.csv" --protocol host-only --output results/cross_dataset_host_only.json
```

### Shared evaluation protocol

- Recompute the same 10 numeric measurements from locally stored URL strings using one deterministic extractor, without opening any addresses. This avoids depending on potentially incompatible precomputed feature conventions.
- Normalize both labels so 1 always means phishing internally.
- Train on one dataset and test on all cleaned records of the other dataset, and then reverse directions.
- Remove overlapping source-training records using exact URL and normalized exact host. The strict protocol also removes equal numeric feature fingerprints.
- Keep the full cleaned target unchanged and fit all model transformations and class weights on source training data only. Threshold is fixed at 0.5. No target-label tuning.
- Report the number of excluded records, remaining class distributions, F1, recall, false-positive rate, balanced accuracy, ROC-AUC and confusion matrix.

### Initial strict-protocol findings

| Model | PhiUSIIL → URL-Phish F1 | URL-Phish → PhiUSIIL F1 |
|---|---:|---:|
| Logistic Regression | 28.485% | 49.566% |
| Weighted Logistic Regression | 23.983% | 41.426% |
| Random Forest | 26.160% | 56.634% |
| Weighted Random Forest | 26.108% | 51.852% |

**A key qualification:** strict matching on a coarse feature schema excluded 193,238 of 235,370 PhiUSIIL records (82.10%) when URL-Phish was the target, leaving 42,132 source training rows. The remaining training set was 95.863% phishing, but the target was 14.397% phishing. In the reverse direction it excluded 86,651 of 115,231 source records. An identical numerical vector is not proof that records are the same website. This is a conservative sensitivity protocol, not proof that eliminated records were contaminated.

### Host-disjoint sensitivity results

| Model | PhiUSIIL → URL-Phish F1 | URL-Phish → PhiUSIIL F1 |
|---|---:|---:|
| Logistic Regression | 26.431% | 51.506% |
| Weighted Logistic Regression | 26.442% | 53.463% |
| Random Forest | 26.157% | 60.231% |
| Weighted Random Forest | 26.161% | 67.050% |

The host-only protocol retained 226,364 and 103,478 source training records, respectively. Both directions retain zero exact URL and normalized exact host overlap. Equal numeric measurements may remain (reported explicitly). These are initial exploratory results, and different retained source samples and class proportions confound direct comparisons.

See [strict report](results/cross_dataset.json) and [host-only report](results/cross_dataset_host_only.json). All 16 Phase 4 checks passed in the development environment.

Cross-dataset results are much lower than the previous single-dataset F1 scores. However, the shared 10-feature representation and changed training distributions differ from Phase 3's 47 features, so this cannot isolate the effect of distribution shift or leakage. The new results are initial single-seed experiments, not proof of production performance.

## Phase 5 — Can we trust a single run?

We repeated the cross-dataset experiment ten times, changing only the random seed. Then we took the original models and sampled the test websites again 2,000 times, keeping pages from the same host together.

**The answer depended on the model and test dataset.** Logistic regression made the same predictions across all ten seeds. When trained on URL-Phish and tested on PhiUSIIL under the strict rule, the weighted random forest changed up to 36,098 of 235,370 predictions compared with the first run. Some changes corrected mistakes and others introduced them.

See the [results and reproduction guide](RELIABILITY.md) for F1 ranges, paired comparisons and what the confidence intervals can tell us. The [aggregate report](results/reliability.json) includes the exact counts for every run.

## Phase 6 — Is the detector just counting pictures and links?

The median legitimate training page had 25 images and 1,103 lines of code. The median phishing page had no images and 11 lines of code. Could that difference explain the high score?

We gave the baseline random forest the same 58,489 test records each time. With all 47 measurements it made **13 mistakes**. After we removed eight measurements covering images, links, page size, CSS and JavaScript and retrained it, it made **66 mistakes**. Using only 19 address measurements, it made **176 mistakes**.

There is a catch. In the address-only test, 46,945 test records had the same measurements as a training record, even though the domains were different. On the 11,544 remaining records, the address-only forest scored 99.644% F1. But only 302 of those records were legitimate, and the model flagged 26 of them. That is an **8.61% false-alarm rate** despite the high F1. The small number of legitimate examples and the different class mixes make this an exploratory finding.

See the [full comparison and explanation](SHORTCUTS.md) and [saved results](results/shortcuts.json). These tests investigate one dataset. They cannot tell us how well a detector will handle future sites.

## Phase 7 — Does the false-alarm pattern repeat?

We divided PhiUSIIL into five group-separated folds so every record is tested exactly once per protocol. The two baseline address-only models were evaluated with full-feature grouping and stricter address-feature grouping.

With full-feature grouping, the random forest falsely flagged **15 of 133,778** familiar legitimate records (0.011%) and **98 of 1,072** unfamiliar legitimate records (9.142%). The direction of the difference held in 5 of five folds. This expands the earlier exploratory result, but the subsets have different class mixes and are from the same dataset.

See the [five-fold validation report](GROUP_VALIDATION.md) and [aggregate results](results/group_validation.json) for the stricter grouping experiment and caveats.

## Phase 8 — Do the datasets teach different lessons?

We compared the ten common URL measurements in both cleaned datasets, separately for phishing and legitimate records. The explicit HTTPS scheme indicator had opposite relationships with the labels (raw-feature AUC 0.243 in PhiUSIIL and 0.782 in URL-Phish). The path-length distributions also differed markedly. These measurements can reflect dataset collection and address formatting, not just website characteristics.

Strict feature-pattern exclusion changed the class proportions in the training collections. For example, the PhiUSIIL source changed from 42.71% to 95.86% phishing. This helps frame the cross-dataset results, but does not establish which mechanism caused their performance differences.

See the [feature-distribution audit](DOMAIN_SHIFT.md) and [saved results](results/domain_shift.json).

## Phase 9 — Which clues influence a detector?

We computed exact interventional Shapley attributions for the ten shared URL measurements. A clue receives credit according to how much it changes a model's predicted probability across all subsets of clues, using sampled reference rows. Eight baseline models were fitted and explained on identical probe/reference panels from both datasets.

The random forest's feature-ranking correlations across the two training collections were 0.588 and 0.661 under host-only exclusion and 0.539 and 0.455 under strict exclusion. These are descriptive comparisons on two small common panels. The attribution calculation was verified against the model probabilities and all eight target confusion matrices reproduced the earlier results.

See the [explainability audit](EXPLAINABILITY.md) and [aggregate output](results/explanations.json). This implementation enumerates all 1,024 coalitions without requiring the SHAP package.

## Phase 10 — Can stronger algorithms overcome dataset shift?

We added XGBoost and a scalable approximate RBF support-vector machine, each with and without class weighting. The four new configurations use the same ten URL measurements, seed 42, and retained training and held-out test sets as Phase 4, giving a comparison of eight model setups.

Weighted XGBoost raised the best host-only F1 from 67.050% to 68.958% when trained on URL-Phish and tested on PhiUSIIL. In the reverse direction, the strongest F1 remained 26.442% (weighted logistic regression). Neither new algorithm improved the best F1 under strict exclusion in either direction. These are single-seed results, not claims of statistical superiority.

See the [advanced-model comparison](ADVANCED_MODELS.md) and [saved results](results/advanced_models.json). The SVM uses a Nyström approximation rather than an exact RBF kernel. The comparison is exploratory, with fixed configurations and no target-set tuning.

## Phase 11 — Are the differences statistically meaningful?

All eight model configurations are compared in pairs on identical target records. We use balanced accuracy as the primary statistic, whole-exact-host swaps for a paired randomization test, and joint host bootstrap intervals to describe effect sizes. Holm correction adjusts all 112 comparisons together.

95 of 112 comparisons reject the specified exchangeability null after correction. Weighted XGBoost improved balanced accuracy over weighted Random Forest by 1.017 percentage points on host-only URL-Phish → PhiUSIIL (Holm p=0.0112), but reduced it by 4.529 points under strict exclusion in that direction (Holm p=0.0112). The reverse host-only difference was not significant after correction. The findings are exploratory and conditional on the stated assumptions.

See the [statistical comparison](SIGNIFICANCE.md) and [aggregate report](results/significance.json). These tests condition on fixed fitted models and assume independent exchangeability across exact hosts; they do not establish performance on future websites or remove uncertainty from training randomness.

## Phase 12 — Can we trust the detector's confidence?

We held back one source-only fold using exact-host and identical-feature connected components. Each of eight classifier setups was trained on the other four folds, then a sigmoid calibration map was fitted on the held-back source labels. Raw probabilities and calibrated probabilities are evaluated on the same external target records, without tuning on target labels.

Source calibration decreased target Brier score in only 9 of 24 probability-producing comparisons and increased it in 15. For weighted XGBoost trained on PhiUSIIL and tested on URL-Phish under host-only exclusion, 92,314 of 114,990 raw high-confidence predictions were wrong (80.28%). Calibrating on source labels did not resolve this. These are descriptive single-seed estimates, not deployment probabilities.

See the [calibration report](CALIBRATION.md), [aggregate results](results/calibration.json), and [reliability diagram](results/calibration_reliability.svg). Source-side calibration may not transfer to a different collection, and the SVM margin is not a probability before calibration.

## Phase 13 — Can balancing repeated patterns improve generalization?

We tested a fixed source-only component-class weighting strategy. Connected components are grouped by exact host or identical feature fingerprints; within each label class we assign equal total weight to each nonempty component-class cell. We compare four weighting schemes (uniform, class-balanced, component-balanced, combined) using logistic regression, random forest and XGBoost in all four external evaluations.

Across 24 matched comparisons, component weighting improved balanced accuracy in only six and reduced it in 18. The largest observed improvement was 4.268 percentage points for class-balanced logistic regression in host-only PhiUSIIL → URL-Phish, while the biggest reduction was 17.754 points for class-balanced random forest in the reverse direction. Equalizing components can overweight rare or noisy patterns; we do not recommend it as a universally effective solution.

See the [mitigation report](MITIGATION.md) and [aggregate results](results/mitigation.json). The method is an exploratory combination of established weighting ideas. It does not use target labels for training or selection, and improvement is not guaranteed.

## Phase 14 — Research manuscript and professor demonstration

The main finding is not that phishing detection is solved. It is that a model can score extremely well inside one collection while performing poorly or confidently making mistakes on another. The completed studies and negative mitigation findings are summarized in the [working manuscript](MANUSCRIPT.md). The [demo and reproduction guide](DEMO_GUIDE.md) explains the project from scratch, and the [proposed supervised research extension](RESEARCH_PROPOSAL.md) outlines a fresh third-dataset study. These are working research materials, not a peer-reviewed publication or a claim of affiliation with any professor.

## Phase 15 — Registrable-domain and near-duplicate overlap

The [new overlap audit](DOMAIN_OVERLAP.md) groups related subdomains using an offline Public Suffix List and adds a bounded one-edit URL path/query screen. On 350,601 cleaned records, registrable-domain grouping removes another 15,007 PhiUSIIL source rows beyond exact-host exclusion; detected near links remove another 1,828. Combining these rules transitively with exact ten-feature fingerprints creates a giant component covering 89.45% of the combined data. The stricter protocol changes class balance substantially and is not automatically better. Only 5.35% of rows meet the narrow near-duplicate screen, so zero detected overlap does not imply zero near-duplicates. See the [aggregate report](results/domain_overlap.json).

## Phase 16 — Frozen third-dataset validation (completed)

The [frozen protocol](EXTERNAL_VALIDATION_PROTOCOL.md) was unchanged when the student supplied Wangchuk's verified 2026 dataset. Twelve source-only fits and 48 evaluations completed on 129,774 cleaned target records. Of these, 70,000 shared registrable-domain keys with historical sources. Only 5,018 (3.87%) survived the strict disjoint mask. The best full-target F1 was 60.036%, with 79.917% false-positive rate; strict-subset F1 reached 83.560% but all legitimate rows were wrongly flagged. An always-phishing reference would score 83.614% F1 on that strict subset. See [findings and reproduction](EXTERNAL_VALIDATION.md) and [aggregate results](results/external_validation.json). Subset changes are descriptive, not causal leakage effects.

## Design choices

- **Three columns removed** (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`) because it is unclear how they were calculated, so they might leak the answer. 47 numeric features remain for the first two real-data experiments.
- **Fixed settings:** seed 42 for the original reports, seeds 42–51 for Phase 5 and a 0.5 probability threshold (zero margin for the Phase 10 SVM), with no tuning on the test set.
- **Safe by design:** it works only on stored data. It never visits the listed websites or collects anyone's information.

## Limitations

- Tested on three released collections (the first two in repeated exploration; the third in Phase 16 frozen validation). The cross-dataset experiment uses 10 URL measurements, while the original benchmark uses 47 features.
- Earlier exact-host splits may share related domains and near-duplicates. Phase 15 audits registrable domains and detected near links, but has limited lexical coverage and no semantic duplicate guarantee.
- No testing over time or against attackers. Phase 5 intervals cover resampling exact test hosts for one fitted model at a time.
- Bias mitigation uses class and component-class weighting and remains exploratory; no claim of general bias removal.
- This is a research prototype, **not** a security product, and it does not claim a new method.

## Roadmap

- [x] Dashboard and offline benchmark
- [x] Dataset audit
- [x] Duplicate-aware, domain-separated testing
- [x] Five-fold group validation of false alarms
- [x] Class-conditional feature distribution and label-association audit
- [x] Exact finite-background Shapley explanation comparison
- [x] XGBoost and approximate RBF SVM cross-dataset comparison
- [x] Paired host-cluster statistics and multiple-testing correction
- [x] Source-only confidence calibration and reliability audit
- [x] Source-only component-class weighting mitigation comparison
- [x] Test potential shortcuts by removing and shuffling feature groups
- [x] Audit registrable domains and bounded lexical near-duplicates
- [x] Implement a frozen third-collection evaluation and source-pooling audit
- [x] Run the frozen third-collection benchmark
- [ ] Validate broader near-duplicate coverage and evaluate mitigations on a fresh untouched target
- [x] Test on a second dataset in both directions
- [ ] Test on newer data collected independently
- [x] Repeated cross-dataset runs and host-based uncertainty ranges

## Project layout

```text
phishbench/          core experiment engine
prepare_phiusiil.py  real dataset cleaning and benchmark
duplicate_aware.py   stricter grouping and benchmark
cross_dataset.py     bidirectional evaluation across datasets
reliability.py       repeat training and resample test hosts
RELIABILITY.md       Phase 5 results and reproduction guide
shortcuts.py         feature removal and shuffling experiments
SHORTCUTS.md         Phase 6 evidence and reproduction guide
group_validation.py five-fold address familiarity evaluation
GROUP_VALIDATION.md  Phase 7 findings and reproduction
domain_shift.py      feature distributions and label associations
DOMAIN_SHIFT.md      Phase 8 findings and reproduction
explanations.py      exact Shapley attribution audit
EXPLAINABILITY.md    Phase 9 explanation results
advanced_models.py   boosting and approximate nonlinear SVM
ADVANCED_MODELS.md   Phase 10 cross-dataset comparison
significance.py      paired host-level statistical tests
SIGNIFICANCE.md      Phase 11 interpretation and reproduction
calibration.py       source-only probability calibration audit
plot_calibration.py  optional aggregate reliability diagrams
CALIBRATION.md       Phase 12 findings and reproduction
external_validation.py  frozen third-collection evaluation
EXTERNAL_VALIDATION_PROTOCOL.md  fixed evaluation plan
EXTERNAL_VALIDATION.md  target acquisition and reproduction
domain_overlap.py    registrable-domain and bounded near-duplicate audit
DOMAIN_OVERLAP.md    Phase 15 findings and reproduction
mitigation.py        source-only component-class weighting
MITIGATION.md        Phase 13 findings and reproduction
app.py, static/      web dashboard (FastAPI + HTML/JS)
tests/               automated checks
results/             saved experiment reports
RESEARCH_PLAN.md     research goals
```

Built with Python, pandas, NumPy, scikit-learn and FastAPI.

## References

Independent project inspired by published research. No affiliation with IIT Dharwad or reproduction of the authors' tool is claimed.

- Kulkarni et al., *Mitigating Bias in Machine Learning Models for Phishing Webpage Detection*, COMSNETS 2024. [arXiv](https://arxiv.org/abs/2401.08363)
- Kulkarni et al., *From ML to LLM: Evaluating the Robustness of Phishing Web Page Detection Models against Adversarial Attacks*, ACM DTRAP 2025. [DOI](https://doi.org/10.1145/3737295)
- Prasad & Chandra, *PhiUSIIL*, Computers & Security 136, 2024. [DOI](https://doi.org/10.1016/j.cose.2023.103545)
- Yuan et al., *Multi-SpacePhish*, ACM DTRAP 2024. [DOI](https://doi.org/10.1145/3638253)
- Dam Minh, Linh and Tran Cong, Hung, *URL-Phish*, Mendeley Data V2 (2026). [Dataset](https://doi.org/10.17632/65z9twcx3r.2) · CC BY 4.0
- Dalton et al., *PhreshPhish*, 2025. [arXiv](https://arxiv.org/abs/2507.10854)
- *Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection*, 2026. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11746849)
