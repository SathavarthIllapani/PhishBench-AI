# PhishBench: A Leakage-Aware and Bias-Aware Benchmarking Framework for Evaluating the Generalization of Machine Learning-Based Phishing Detection Systems

**One simple goal: trust the test, not just the score.**

PhishBench is an offline research tool that helps us measure whether machine-learning systems can reliably recognize phishing websites they have not encountered before. It is designed for learners, researchers, and developers who want to understand why a very high test score can still be misleading.

## Imagine this situation

Someone receives a message that appears to come from their bank. They follow a link and land on a website asking for their account information. If the page is fraudulent, sharing that information could put their account at risk. This is called **phishing**.

A machine-learning detector learns from examples of legitimate and phishing websites. But imagine a student taking an exam with questions they have already memorized. Their score may be excellent, even if they cannot solve new questions.

An AI model can have the same problem if very similar website records appear in both its training examples and its final test. It can also develop a bias when its training data represents some types of websites much more often than others.

**Our main motive is to make the evaluation fairer, more transparent, and more realistic.** Instead of claiming success based only on a high number, we investigate what the model learned, how the dataset was prepared, and whether the model generalizes to unfamiliar records.

PhishBench is a defensive research prototype, **not** a browser protection product or a tool that creates phishing websites. It never visits website addresses from the dataset, executes webpage code, or collects credentials.

## How it works

```mermaid
flowchart TD
    A["Public labelled dataset: numeric website measurements"] --> B["Data quality and imbalance audit"]
    B --> C["Exclude identifiers and inspect potential leakage"]
    C --> D["Separate training and unseen test groups"]
    D --> E["Train baseline and class-weighted models"]
    E --> F["Evaluate on the held-out test data"]
    F --> G["Read dashboard or export reproducible JSON results"]
```

1. **Collect examples:** use a published dataset containing numerical measurements and labels saying whether a record is legitimate or phishing.
2. **Check data quality:** count missing values, duplicated records, and class imbalance. Remove exact repeated URL records and exclude fields with uncertain provenance in the initial PhiUSIIL experiment.
3. **Separate learning from testing:** keep an unseen portion aside while the models learn. Phase 3 groups exact normalized domains and identical numeric feature fingerprints together so neither can cross the train/test boundary.
4. **Train and compare:** use Logistic Regression and Random Forest, with and without training-only class weighting.
5. **Measure the results:** report how often the model catches phishing records and mistakenly flags legitimate ones.
6. **Audit and improve:** look for suspiciously high scores, repeat experiments under stricter evaluation conditions, and document what is still uncertain.

### What do these terms mean?

| Term | In simple words |
|---|---|
| Phishing | A scam that attempts to trick someone into sharing sensitive information. |
| Dataset | A collection of examples that a computer can learn from. |
| Feature | A measurable property represented as a number, such as a count or length. |
| Label | The known answer: legitimate or phishing. |
| Training | Teaching the model using labelled examples. |
| Testing | Checking its performance on examples set aside from training. |
| Bias | A systematic difference or skew in the data or model's behavior. |
| Data leakage | Information that should be unavailable during training nevertheless influences learning or evaluation, making scores potentially misleading. |
| Generalization | How well a model performs on new, unfamiliar examples. |
| False positive | A legitimate record incorrectly flagged as phishing. |

## Quick start: try it in 5 steps

You do not need to understand AI or cybersecurity to run the demonstration.

### 1. Requirements

- Python 3.10–3.12 (download from [python.org](https://www.python.org/downloads/) if needed).
- Git (download from [git-scm.com](https://git-scm.com/downloads/) if needed).
- A web browser.
- Internet access for installing dependencies initially. Experiments run offline.

Check Python using a terminal (macOS/Linux) or PowerShell (Windows):

```bash
python3 --version
git --version
```

On Windows, use `py --version` if `python3` is unavailable.

### 2. Download the project

```bash
git clone https://github.com/SathavarthIllapani/PhishBench-AI.git
cd PhishBench-AI
```

Alternatively, click **Code → Download ZIP** on GitHub, extract it, and open a terminal inside the extracted folder.

### 3. Install the required Python libraries

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

A virtual environment keeps project libraries separate from other applications on your computer. On Windows, for the later Python commands, use `.\.venv\Scripts\python.exe` instead of `python` if the environment is not activated.

### 4. Start PhishBench

**macOS / Linux** (with the virtual environment activated):

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

When the terminal displays `Uvicorn running on http://127.0.0.1:8000`, open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in a browser. Keep the terminal running. Press Ctrl+C in the terminal when finished.

### 5. Explore the dashboard

The dashboard starts with 3,600 artificial numeric examples. These are **synthetic demonstration data, not real websites**. Select a split, click **Run benchmark**, and read the model comparison and confusion matrix. Export JSON if you want to keep the results.

If the page does not load, make sure the server is still running, you are inside the project directory, and dependencies installed successfully. If port 8000 is in use, start the server with `--port 8001` and open that port instead.

## Work with a real dataset

We use the openly available [UCI PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset). The source archive is not included in the repository. Review its license and cite the dataset when using it.

1. Open the UCI page and download the ZIP file.
2. Place the downloaded archive in your local `data/` folder or provide its path in the commands below.
3. Run the initial exact-domain benchmark:

```bash
python prepare_phiusiil.py "data/phiusiil+phishing+url+dataset.zip"
```

The command also accepts the original CSV instead of ZIP. Replace the example path if your file name differs. Real data experiments may take several minutes or longer.

For a faster exploratory run on a fixed 30,000-row subset:

```bash
python prepare_phiusiil.py "data/phiusiil+phishing+url+dataset.zip" --max-rows 30000
```

A subset result must not be reported as a full-dataset result.

### Phase 3: stricter duplicate-aware experiment

```bash
python duplicate_aware.py "data/phiusiil+phishing+url+dataset.zip"
```

This groups exact normalized domains and equal numeric feature fingerprints, including groups connected indirectly, before splitting. Outputs are recorded in `results/phiusiil_duplicate_aware.json`. No actual website is visited.

To try a different dataset, import a locally prepared CSV through the dashboard. Use numeric feature columns, a binary label, and optional source/group/domain metadata. Supply the actual phishing label value explicitly. The dashboard accepts files up to 40 MB; use the command-line interface for larger files. See `python -m phishbench --help` for CLI settings.

## What the results mean

| Metric | Simple meaning |
|---|---|
| Recall | Of the phishing records in the test, how many did the model catch? |
| Precision | Of the records flagged as phishing, how many were actually phishing? |
| F1 score | A single measure balancing precision and recall. |
| False positive rate | Of the legitimate records, how many were wrongly flagged? |
| Confusion matrix | Counts of correct and incorrect classifications for each class. |

### Our initial real-data findings (Phase 2)

- 235,795 original records, 235,370 after removing 425 exact duplicate URL records.
- 47 numeric features retained; 175,590 training records and 59,780 test records.
- Exact normalized domain overlap was zero, but **10,538 test records (17.6%) shared identical numeric feature fingerprints with training records**.
- Random Forest and Logistic Regression both achieved over 99.9% F1 in this particular experiment. These numbers do **not** prove real-world detection effectiveness; identical measured features, dataset artifacts, collection bias and related sites may make the benchmark too easy.

See [the dataset audit](results/phiusiil_audit.json) and [initial benchmark JSON](results/phiusiil_group.json). Differences in library versions can lead to small differences in model results.

### Stricter duplicate-aware findings (Phase 3)

The full cleaned dataset was split using **184,939 connected groups**. The new holdout contains 58,489 test records and 176,881 training records. Both exact domain overlap and matching feature fingerprints between training and test were **zero**.

| Model | Phishing F1 | Recall | False positive rate |
|---|---:|---:|---:|
| Logistic Regression | 99.919% | 99.899% | 0.044% |
| Weighted Logistic Regression | 99.931% | 99.923% | 0.044% |
| Random Forest | 99.974% | 99.960% | 0.009% |
| Weighted Random Forest | 99.968% | 99.964% | 0.021% |

See [the Phase 3 benchmark JSON](results/phiusiil_duplicate_aware.json). All 12 automated checks passed in the development environment. The remaining near-perfect scores demand independent cross-dataset and feature-provenance evaluation, not a claim of real-world security.

## Phase 4: Does the model work on a different dataset?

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

See [strict report](results/cross_dataset.json) and [host-only report](results/cross_dataset_host_only.json). All 16 automated checks passed in the development environment.

Cross-dataset results are much lower than the previous single-dataset F1 scores. However, the shared 10-feature representation and changed training distributions differ from Phase 3's 47 features, so this cannot isolate the effect of distribution shift or leakage. The new results are initial single-seed experiments, not proof of production performance.

## What is completed and what comes next?

| Research milestone | Status |
|---|---|
| Local dashboard and offline ML benchmark | Implemented |
| Real UCI data preparation and initial audit | Implemented |
| Exact-domain and feature-fingerprint disjoint grouping | Implemented |
| Registrable-domain and near-duplicate separation | Planned |
| Bidirectional cross-dataset evaluation (initial experiments) | Implemented |
| Registrable-domain and time-based independent validation | Planned |
| Repeated experiments and uncertainty intervals | Planned |
| Publication-oriented literature review and research report | Ongoing |

The current prototype is not a validated security product, a published paper, or a claim that our method is novel. Exact-domain grouping is not the same as registrable-domain grouping. Equal feature fingerprints may represent distinct websites. Grouping avoids a specific overlap problem but does not establish the size of any score inflation or eliminate all leakage. The Phase 2 and Phase 3 held-out sets differ, so comparing them directly cannot establish a causal effect. We need further evaluation with independent data.

## Technology and project structure

- **Python, pandas, NumPy:** prepare and audit numerical data.
- **Scikit-learn:** train classifiers and calculate evaluation metrics.
- **FastAPI + Uvicorn:** serve the dashboard locally.
- **HTML, CSS, JavaScript:** display an interface for experiments.

```text
PhishBench-AI/
├── app.py                     Local web server
├── requirements.txt           Python dependencies
├── phishbench/                Core experiment engine
├── prepare_phiusiil.py         Real dataset preparation
├── duplicate_aware.py         Phase 3 grouping and benchmark
├── cross_dataset.py           Phase 4 shared-schema external evaluation
├── static/                    Browser dashboard
├── tests/                     Automated checks
├── results/                   Aggregate experiment reports
├── data/                      Local datasets (not tracked by Git)
└── RESEARCH_PLAN.md           Research goals and next steps
```

Run automated checks with:

```bash
python -m unittest discover -s tests -v
```

Please do not commit raw datasets, private credentials, local environments, or trained model archives. Only use authorized public datasets and pre-extracted numerical data. Report findings honestly, including negative results.

## Research inspiration and references

This is an independent defensive research project inspired by published research. No affiliation with IIT Dharwad, or reproduction of the authors' exact tool, is claimed.

- Kulkarni et al., *Mitigating Bias in Machine Learning Models for Phishing Webpage Detection*, COMSNETS 2024. [arXiv](https://arxiv.org/abs/2401.08363)
- Kulkarni et al., *From ML to LLM: Evaluating the Robustness of Phishing Web Page Detection Models against Adversarial Attacks*, ACM DTRAP 2025. [DOI](https://doi.org/10.1145/3737295)
- Prasad & Chandra, PhiUSIIL, *Computers & Security* 136 (2024). [DOI](https://doi.org/10.1016/j.cose.2023.103545) · [Dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset)
- Yuan et al., Multi-SpacePhish, ACM DTRAP 2024. [DOI](https://doi.org/10.1145/3638253)
- Dam Minh, Linh; Tran Cong, Hung, URL-Phish V2 (2026). [Dataset DOI](https://doi.org/10.17632/65z9twcx3r.2) (CC BY 4.0)
- Dalton et al., PhreshPhish (2025). [arXiv](https://arxiv.org/abs/2507.10854)
- *Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection* (2026). [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11746849)

The goal is to build a transparent experimental framework that helps researchers understand security models, not just report a large accuracy number.
