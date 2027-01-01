# Demonstrating and reproducing PhishBench

## Five-minute professor demonstration

1. Explain that a model is like a student and training/test data are its study material/exam. A perfect score does not automatically mean it understood phishing.
2. Open the interactive offline research lab: on macOS run `open demo/PhishBench-Lab.html`. On other systems open this file in a browser. It displays saved experiments; check each panel's data labels.
3. Show the within-dataset audit: 17.6% of the initial test rows had identical measurements in training, then zero under the strict grouping rule. The high F1 persists, so overlap alone does not explain it.
4. Show the cross-dataset results: using ten common lexical measurements, best host-only F1 is 26.442% in one direction and 68.958% in the other. These are descriptive retrospective results, not a comparison of identical representations to the 47-feature internal test.
5. Explain that confidence and weighting are not magical solutions. The calibration audit found 80.28% errors among high-confidence predictions in one setting; most component weighting comparisons worsened balanced accuracy.
6. Ask for guidance on a preregistered, independently collected third dataset, domain/near-duplicate grouping, and source-only mitigation. Do not claim deployment readiness, research novelty or publication.

## Local setup

Requires Git and Python 3.10–3.12. Run from the repository root. For macOS/Linux:

```bash
git clone https://github.com/SathavarthIllapani/PhishBench-AI.git
cd PhishBench-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-advanced.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and run a benchmark. This dashboard uses synthetic demonstration data by default. Press Ctrl+C to stop. No live URL is opened.

## Real-data reproduction

Download the [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) and [URL-Phish V2](https://doi.org/10.17632/65z9twcx3r.2). Use the V2 package, not V1, to reproduce these counts. Keep the files offline and outside the tracked repository. Set variables using their actual local filenames (the URL-Phish path should be the dataset file accepted by the phase scripts; see `ADVANCED_MODELS.md`).

```bash
PHI="$HOME/Downloads/phiusiil+phishing+url+dataset.zip"
URL="$HOME/Downloads/Dataset.csv"
python prepare_phiusiil.py "$PHI"
python duplicate_aware.py "$PHI"
python cross_dataset.py --phiusiil "$PHI" --urlphish "$URL" --protocol strict
python cross_dataset.py --phiusiil "$PHI" --urlphish "$URL" --protocol host-only --output results/cross_dataset_host_only.json
python reliability.py --phiusiil "$PHI" --urlphish "$URL"
python shortcuts.py "$PHI"
python group_validation.py "$PHI"
python domain_shift.py --phiusiil "$PHI" --urlphish "$URL"
python explanations.py --phiusiil "$PHI" --urlphish "$URL"
python advanced_models.py --phiusiil "$PHI" --urlphish "$URL"
python significance.py --phiusiil "$PHI" --urlphish "$URL"
python calibration.py --phiusiil "$PHI" --urlphish "$URL"
python mitigation.py --phiusiil "$PHI" --urlphish "$URL"
python domain_overlap.py --phiusiil "$PHI" --urlphish "$URL" --benchmark --output results/domain_overlap_local.json
```

Full runs can take substantial time and memory; execute individually and review outputs. Default arguments are documented via `--help` and the research notes. Re-running may replace saved aggregates; use `--output` for separate files when supported. Verify exact dataset versions, seed, package versions and split counts before comparing; small numerical differences across platforms may occur. Do not publish raw data or sensitive URL records.

## Where to find evidence

| Finding | Report |
|---|---|
| Internal data overlap | results/phiusiil_duplicate_aware.json |
| Feature shortcut and group familiarity | results/shortcuts.json; results/group_validation.json |
| Transfer model comparison | results/advanced_models.json |
| Repeatability and feature shift | results/reliability.json; results/domain_shift.json |
| Explanation and paired statistics | results/explanations.json; results/significance.json |
| Confidence and weighting | results/calibration.json; results/mitigation.json |
| Registrable-domain and bounded near-duplicate overlap | results/domain_overlap.json |
| Third-collection validation | EXTERNAL_VALIDATION.md; source audit JSON (real external results pending) |

## Explain the terminology

F1 balances detection and precision; balanced accuracy treats the two classes equally; a false positive is a real website incorrectly flagged; leakage is information crossing the study/exam boundary; calibration evaluates whether probabilities correspond to observed frequencies; domain shift means the training and evaluation collections differ. A high-confidence error is not a measure of all predictions.
