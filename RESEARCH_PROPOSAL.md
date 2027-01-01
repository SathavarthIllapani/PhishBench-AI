# Proposed supervised extension: reliable phishing detection under independent dataset shift

**Student:** Sathavarth Illapani, final-year B.Tech CSE, Andhra University
**Prospective supervisor:** Prof. Tamal Das, IIT Dharwad (guidance requested; no existing affiliation claimed)

## Motivation

Your research on dataset bias in machine-learning phishing webpage detection inspired my offline evaluation framework. PhishBench audits duplicate measurements and exact hosts, tests two public datasets in both directions, and studies calibration, model explanations and weighting. Strong within-dataset results contrast with weak and asymmetric external results. My aim is to understand this gap, not claim that I have solved phishing detection.

## Proposed research question

Can leakage-aware evaluation and bounded source-only reweighting improve balanced accuracy and false-positive reliability on a truly independent third collection, without tuning on target labels?

## Six-week proposed plan (subject to supervisor approval)

| Week | Activity | Deliverable |
|---|---|---|
| 1 | Review literature; identify independently collected data and licensing; agree protocol before seeing target labels | Preregistered evaluation plan |
| 2 | Build registrable-domain and near-duplicate grouping; audit splits | Overlap report and tests |
| 3 | Establish class-weighted and uniform baselines; run source-only validation | Reproducible model baselines |
| 4 | Compare bounded component weighting and source-only calibration | Ablation and failure analysis |
| 5 | Evaluate frozen models on untouched target; grouped uncertainty | External metrics and confidence intervals |
| 6 | Review limitations, clean reproducibility materials, prepare report | Research report, code and presentation |

Success means credible evidence, including a negative result if weighting fails. It does not require a higher F1 score. The work is offline: no live phishing site visits, credential collection or adversarial site generation. Exact timeline, dataset and evaluation details require supervisor approval.

## Draft outreach note (not sent)

Respected Professor Tamal Das,

I am Sathavarth Illapani, a final-year B.Tech CSE student at Andhra University. Inspired by your work on mitigating bias in phishing webpage detection, I have been developing PhishBench, an offline research framework for leakage and cross-dataset evaluation, with AI assistance.

On PhiUSIIL, exact duplicate-feature overlap was present even after host separation. After stricter grouping, internal scores remained high, but external experiments on a second dataset showed substantially weaker, asymmetric results. My current weighting and calibration experiments also indicate important limitations under dataset shift.

I would be grateful for your feedback and an opportunity to pursue a supervised research internship to investigate these questions further, especially a preregistered independent third-dataset evaluation. I am eager to learn the methodology and contribute under your guidance. I can share the code, working manuscript and experiment reports.

Repository: https://github.com/SathavarthIllapani/PhishBench-AI

Thank you for your time and consideration.

Sathavarth Illapani
