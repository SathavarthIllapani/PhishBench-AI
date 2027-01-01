"""Phase 11: paired host-cluster tests of cross-dataset classifier predictions."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.class_weight import compute_sample_weight

from advanced_models import advanced_models
from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from phishbench.benchmark import models
from reliability import f1, host_counts, load_data


def balanced_accuracy(counts):
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts), -1, 0)
    neg, pos = tn + fp, fn + tp
    return 0.5 * (np.divide(tn, neg, out=np.full_like(tn, np.nan, dtype=float), where=neg > 0)
                  + np.divide(tp, pos, out=np.full_like(tp, np.nan, dtype=float), where=pos > 0))


def holm_adjust(pvalues):
    """Holm step-down adjustment over the entire pre-specified test family."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out


def cluster_randomization(a, b, repeats, seed):
    """Two-sided paired sign-flip test of balanced accuracy, swapping whole hosts.

    Null: model identities are exchangeable independently within each exact host.
    Class denominators are fixed; integer numerator avoids floating-point ties.
    """
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 4 or repeats < 1:
        raise ValueError("Invalid host confusion blocks or repeat count")
    if (a < 0).any() or (b < 0).any():
        raise ValueError("Negative counts")
    if not (np.array_equal(a[:, :2].sum(1), b[:, :2].sum(1))
            and np.array_equal(a[:, 2:].sum(1), b[:, 2:].sum(1))):
        raise ValueError("Paired models must share host labels")
    n, p = a[:, :2].sum(), a[:, 2:].sum()
    if min(n, p) == 0:
        raise ValueError("Both classes required")
    signed = (b[:, 0] - a[:, 0]) * p + (b[:, 3] - a[:, 3]) * n
    observed = abs(int(signed.sum()))
    if observed == 0:
        return 1.
    magnitudes, frequency = np.unique(np.abs(signed[signed != 0]), return_counts=True)
    rng = np.random.default_rng(seed)
    extreme = 0
    for offset in range(0, repeats, 256):
        size = min(256, repeats - offset)
        flips = 2 * rng.binomial(frequency, .5, size=(size, len(frequency))) - frequency
        extreme += int(np.count_nonzero(np.abs(flips @ magnitudes) >= observed))
    return (extreme + 1) / (repeats + 1)


def paired_intervals(counts, repeats, seed):
    """Resample whole exact hosts jointly, preserving all model predictions."""
    patterns, freq = np.unique(counts, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    ba, fs = [], []
    for offset in range(0, repeats, 64):
        weights = rng.multinomial(len(counts), freq / len(counts), size=min(64, repeats - offset))
        totals = (weights @ patterns).reshape(len(weights), -1, 4)
        ba.append(balanced_accuracy(totals))
        fs.append(f1(totals))
    ba, fs = np.vstack(ba), np.vstack(fs)
    valid = np.isfinite(ba).all(axis=1)
    if not valid.any():
        raise ValueError("No bootstrap draws contained both classes")
    return ba[valid], fs[valid], int((~valid).sum())


def compare(truth, hosts, predictions, bootstraps=5000, permutations=9999, seed=2027):
    if bootstraps < 100 or permutations < 100:
        raise ValueError("At least 100 resamples of each kind required")
    y = np.asarray(truth)
    if set(np.unique(y)) != {0, 1} or len(hosts) != len(y) or len(predictions) < 2:
        raise ValueError("Both classes, aligned hosts and two models required")
    for pred in predictions.values():
        if np.shape(pred) != y.shape or not np.isin(pred, [0, 1]).all():
            raise ValueError("Predictions must be aligned and binary")
    counts = host_counts(y, hosts, predictions)
    blocks = counts.reshape(len(counts), -1, 4)
    totals = blocks.sum(axis=0)
    names = list(predictions)
    ba, fs = balanced_accuracy(totals), f1(totals)
    ba_draws, f1_draws, skipped = paired_intervals(counts, bootstraps, seed)
    def interval(x):
        return np.quantile(x, [.025, .975]).tolist()
    pairs = []
    for k, (i, j) in enumerate(itertools.combinations(range(len(names)), 2)):
        pairs.append(dict(a=names[i], b=names[j],
                          balanced_accuracy_delta=float(ba[j] - ba[i]),
                          balanced_accuracy_ci95=interval(ba_draws[:, j] - ba_draws[:, i]),
                          f1_delta=float(fs[j] - fs[i]),
                          f1_ci95=interval(f1_draws[:, j] - f1_draws[:, i]),
                          p_raw=cluster_randomization(blocks[:, i], blocks[:, j], permutations, seed+1+k)))
    return dict(hosts=len(counts), bootstrap_draws_excluded=skipped,
                models=[dict(name=name, confusion=dict(zip(["tn","fp","fn","tp"],map(int,totals[i]))),
                             balanced_accuracy=float(ba[i]), f1=float(fs[i])) for i,name in enumerate(names)],
                pairs=pairs)


def fit_predictions(train, labels, test, seed):
    predictions = {}
    for name, model in models(seed):
        model.fit(train, labels)
        predictions[name] = model.predict_proba(test)[:, 1] >= .5
        print("  fitted", name, flush=True)
    for name, model, score_type, sample_weight in advanced_models(seed, len(train)):
        kwargs = {"sample_weight": compute_sample_weight("balanced", labels)} if sample_weight else {}
        model.fit(train, labels, **kwargs)
        predictions[name] = (model.predict_proba(test)[:,1] >= .5 if score_type == "probability"
                             else model.decision_function(test) >= 0.)
        print("  fitted", name, flush=True)
    return predictions


def experiment(phiusiil, urlphish, bootstraps=5000, permutations=9999, seed=42, runner=fit_predictions):
    import xgboost
    data, audit = load_data(phiusiil, urlphish)
    report = dict(schema=SCHEMA_VERSION, features=list(FEATURE_NAMES), datasets=audit,
                  seed=seed, bootstraps=bootstraps, permutations=permutations,
                  alpha=.05, primary_metric="balanced_accuracy", adjustment="Holm across all pairs and evaluations",
                  versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__),
                  method="Paired two-sided exact-host sign-flip Monte Carlo test; joint exact-host bootstrap percentile intervals are descriptive, unadjusted, conditional on fixed fits. Holm across all 112 tests with eight models. Null assumes independent exchangeability of model identities across normalized exact hosts.",
                  evaluations=[])
    for i, (protocol, source, target) in enumerate(itertools.product(
            ("host-only","strict"), data, data)):
        if source == target:
            continue
        print(protocol, source, "to", target, flush=True)
        train, labels, test, truth, split = split_external(data[source], data[target], protocol)
        preds = runner(train, labels, test, seed)
        result = compare(truth, data[target].domain, preds, bootstraps, permutations, 2027+100*i)
        result.update(protocol=protocol, source=source, target=target, split=split, resampling_seed=2027+100*i)
        report["evaluations"].append(result)
        print("  paired comparisons complete", flush=True)
    all_pairs = [p for e in report["evaluations"] for p in e["pairs"]]
    for pair, q in zip(all_pairs, holm_adjust([p["p_raw"] for p in all_pairs])):
        pair.update(p_holm=float(q), reject_at_05=bool(q <= .05))
    report["family_size"] = len(all_pairs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phiusiil", type=Path, required=True)
    parser.add_argument("--urlphish", type=Path, required=True)
    parser.add_argument("--bootstraps", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/significance.json"))
    args = parser.parse_args()
    if args.bootstraps < 100 or args.permutations < 100:
        parser.error("Use at least 100 draws of each kind")
    report = experiment(args.phiusiil,args.urlphish,args.bootstraps,args.permutations,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
