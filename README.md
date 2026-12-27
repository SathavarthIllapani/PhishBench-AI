# 🎣 PhishBench AI

**Can we trust a phishing detector that scores 99.9%?**

PhishBench is a research tool that checks whether a machine-learning phishing detector is being *tested fairly*, not just whether it gets a high score.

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

**Why I don't treat this as a success story yet.** The Random Forest relies most on measurements such as lines of code, number of images and number of links. My hypothesis is that legitimate pages in this dataset are simply "richer" than phishing pages. A model could learn that shortcut and then fail against a carefully built fake page. This has not been tested yet.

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

Full outputs are in [`results/`](results/). Run the 12 automated tests with:

```bash
python -m unittest discover -s tests -v
```

## Design choices

- **Three columns removed** (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`) because it is unclear how they were calculated, so they might leak the answer. 47 numeric features remain.
- **Fixed settings:** random seed 42 and a 0.5 decision threshold, with no tuning on the test set.
- **Safe by design:** it works only on stored data. It never visits the listed websites or collects anyone's information.

## Limitations

- Tested on **one dataset** only.
- Related domains (such as subdomains of one site) and *near*-duplicates can still cross the split.
- No testing over time, against attackers, or with repeated runs and confidence intervals.
- Bias handling is currently limited to class weighting and per-source reporting.
- This is a research prototype, **not** a security product, and it does not claim a new method.

## Roadmap

- [x] Dashboard and offline benchmark
- [x] Dataset audit
- [x] Duplicate-aware, domain-separated testing
- [ ] Test which features act as shortcuts
- [ ] Separate by registrable domain and near-duplicates
- [ ] Test on a second dataset and on newer data
- [ ] Repeated runs with uncertainty ranges

## Project layout

```text
phishbench/          core experiment engine
prepare_phiusiil.py  real dataset cleaning and benchmark
duplicate_aware.py   stricter grouping and benchmark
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
- Dalton et al., *PhreshPhish*, 2025. [arXiv](https://arxiv.org/abs/2507.10854)
- *Auditing Cross-Dataset Generalization in Explainable Phishing URL Detection*, 2026. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11746849)
