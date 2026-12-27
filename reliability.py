"""Repeat Phase 4 fits and estimate paired uncertainty on the fixed target."""
import argparse
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, clean, read_input, split_external
from phishbench.benchmark import models


def load_data(phiusiil, urlphish):
    datasets = {}
    audit = {}
    for name, path, column, positive in [
        ("PhiUSIIL", phiusiil, "URL", 0), ("URL-Phish", urlphish, "url", 1)
    ]:
        raw, digest = read_input(path, column)
        datasets[name], audit[name] = clean(raw, column, positive)
        audit[name]["input_sha256"] = digest
    return datasets, audit


def fit_runs(source, target, protocol, seeds):
    train, labels, test, truth, audit = split_external(source, target, protocol)
    for seed in seeds:
        predictions = {}
        for name, model in models(seed):
            model.fit(train, labels)
            predictions[name] = model.predict_proba(test)[:, 1] >= 0.5
        yield seed, predictions, audit


def host_counts(truth, hosts, predictions):
    """One row per host, with TN, FP, FN, TP for each model side by side."""
    codes, unique = pd.factorize(np.asarray(hosts))
    if len(unique) < 2 or (codes < 0).any():
        raise ValueError("Need at least two observed hosts")
    truth = np.asarray(truth, dtype=int)
    blocks = []
    for pred in predictions.values():
        cell = 4 * codes + 2 * truth + np.asarray(pred, dtype=int)
        blocks.append(np.bincount(cell, minlength=4 * len(unique)).reshape(-1, 4))
    return np.hstack(blocks)


def f1(counts):
    _, fp, fn, tp = np.moveaxis(np.asarray(counts), -1, 0)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)


def paired_bootstrap(counts, repeats, seed):
    # Identical joint count rows are interchangeable for resampling.
    patterns, freq = np.unique(counts, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, repeats, 64):
        weights = rng.multinomial(len(counts), freq / len(counts), size=min(64, repeats-offset))
        samples.append(f1((weights @ patterns).reshape(len(weights), -1, 4)))
    return np.vstack(samples)


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def summarize(target, runs, repeats, bootstrap_seed):
    scores = []
    records = []
    for seed, predictions, audit in runs:
        names = list(predictions)
        if not scores:
            reference = {k: np.asarray(v).copy() for k, v in predictions.items()}
            counts = host_counts(target.label, target.domain, predictions)
            draws = paired_bootstrap(counts, repeats, bootstrap_seed)
        totals = np.array([np.bincount(2 * target.label.to_numpy() + pred, minlength=4)
                           for pred in predictions.values()])
        scores.append(f1(totals))
        changed = [int(np.count_nonzero(reference[k] != predictions[k])) for k in names]
        records.append({"seed": seed, "confusion": totals.tolist(),
                        "changed_vs_reference": changed, "f1": scores[-1].tolist()})
    values = np.vstack(scores)
    summary = {}
    for i, name in enumerate(names):
        x = values[:, i]
        summary[name] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if np.ptp(x) else 0.,
                             max_changed=max(record["changed_vs_reference"][i] for record in records),
                             minimum=float(x.min()), maximum=float(x.max()),
                             reference_f1=float(x[0]), host_ci95=interval(draws[:, i]))
    paired = {}
    for i, name in enumerate(names):
        if name.endswith("baseline"):
            j = names.index(name.replace("baseline", "weighted"))
            paired[name.split(" · ")[0]] = dict(
                reference_delta=float(values[0, j] - values[0, i]),
                host_ci95=interval(draws[:, j] - draws[:, i]))
    return dict(split=audit, hosts=len(counts), model_order=names, runs=records,
                f1=summary, weighted_minus_baseline=paired)


def experiment(phiusiil, urlphish, seeds, repeats, runner=fit_runs):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or repeats < 100:
        raise ValueError("Use two or more distinct seeds and at least 100 resamples")
    data, audit = load_data(phiusiil, urlphish)
    report = dict(schema=SCHEMA_VERSION, features=list(FEATURE_NAMES), datasets=audit,
                  reference_seed=seeds[0], seeds=seeds,
                  resamples=repeats, threshold=0.5, confusion_order=["tn", "fp", "fn", "tp"],
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   pandas=pd.__version__, sklearn=sklearn.__version__),
                  method="F1 on fixed splits. Sample SD across seeds. Paired percentile 95% intervals resample exact target hosts only, conditional on the first seed and fixed training set.",
                  evaluations=[])
    for i, (source, target) in enumerate([tuple(data), tuple(reversed(data))]):
        for protocol in ["strict", "host-only"]:
            print(source, "to", target, protocol, flush=True)
            runs = runner(data[source], data[target], protocol, seeds)
            result = summarize(data[target], runs, repeats, 2026+i)
            result.update(source=source, target=target, bootstrap_seed=2026+i)
            report["evaluations"].append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phiusiil", required=True, type=Path)
    parser.add_argument("--urlphish", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("results/reliability.json"))
    args = parser.parse_args()
    report = experiment(args.phiusiil, args.urlphish, args.seeds, args.resamples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
