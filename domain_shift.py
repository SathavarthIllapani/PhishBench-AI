"""Phase 8: offline feature distributions, class associations and overlap sensitivity."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from reliability import load_data


def ks_distance(a, b):
    """Maximum absolute difference of empirical CDFs, including tied values."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need two non-empty finite samples")
    grid = np.union1d(a, b)
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                               - np.searchsorted(b, grid, side="right") / len(b))))


def describe(a):
    a = np.asarray(a, float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Need a non-empty finite sample")
    q = np.quantile(a, [.25, .5, .75])
    return {"rows": len(a), "mean": float(a.mean()), "q25": float(q[0]),
            "median": float(q[1]), "q75": float(q[2]), "zero_share": float((a == 0).mean())}


def profile(X, y):
    labels = np.asarray(y)
    if len(labels) != len(X) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected aligned binary labels with both classes")
    out = {"rows": len(X), "phishing": int(labels.sum()),
           "legitimate": int((labels == 0).sum()), "phishing_share": float(labels.mean()),
           "features": {}}
    for name in FEATURE_NAMES:
        x = X[name].to_numpy(dtype=float)
        out["features"][name] = {
            "overall": describe(x), "legitimate": describe(x[labels == 0]),
            "phishing": describe(x[labels == 1]),
            "raw_auc": float(roc_auc_score(labels, x))}
    return out


def compare(Xa, ya, Xb, yb, pa, pb):
    """Describe differences without training on target labels or selecting a model."""
    a, b = np.asarray(ya), np.asarray(yb)
    rows = []
    for name in FEATURE_NAMES:
        x, z = Xa[name].to_numpy(), Xb[name].to_numpy()
        auc_a = pa["features"][name]["raw_auc"]
        auc_b = pb["features"][name]["raw_auc"]
        delta_a, delta_b = auc_a - .5, auc_b - .5
        row = {"feature": name, "ks_overall": ks_distance(x, z),
               "ks_legitimate": ks_distance(x[a == 0], z[b == 0]),
               "ks_phishing": ks_distance(x[a == 1], z[b == 1]),
               "auc_a": auc_a, "auc_b": auc_b,
               "auc_b_minus_a": auc_b - auc_a,
               "direction_reversal": bool(delta_a * delta_b < 0),
               "reversal_both_at_least_005_from_chance": bool(
                   delta_a * delta_b < 0 and abs(delta_a) >= .05 and abs(delta_b) >= .05)}
        rows.append(row)
    return rows


def scheme_profile(data):
    """Separate explicit scheme strings from addresses without a scheme delimiter."""
    out = {}
    for label, name in [(0, "legitimate"), (1, "phishing")]:
        counts = dict(https=0, http=0, other_explicit=0, no_scheme_delimiter=0)
        for raw in data.loc[data.label.eq(label), "url"]:
            if "://" not in raw:
                counts["no_scheme_delimiter"] += 1
            else:
                scheme = urlsplit(raw).scheme.lower()
                counts[scheme if scheme in ("http", "https") else "other_explicit"] += 1
        out[name] = counts
    return out


def experiment(phiusiil, urlphish):
    datasets, audit = load_data(phiusiil, urlphish)
    A, B = datasets.values()
    xa, ya = A[list(FEATURE_NAMES)], A.label
    xb, yb = B[list(FEATURE_NAMES)], B.label
    pa, pb = profile(xa, ya), profile(xb, yb)
    report = {"schema": SCHEMA_VERSION, "datasets": audit,
              "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
              "scheme_encoding": {"PhiUSIIL": scheme_profile(A), "URL-Phish": scheme_profile(B)},
              "original": {"PhiUSIIL": pa, "URL-Phish": pb,
                           "comparison": compare(xa, ya, xb, yb, pa, pb)},
              "directions": [],
              "limitations": ["Descriptive empirical distances; no significance tests or causal claims.",
                              "Univariate raw-feature AUC measures ranking direction, not trained classifier performance.",
                              "AUC below 0.5 indicates inverse ordering, not necessarily an uninformative feature.",
                              "Feature shift can reflect collection, class proportions or preprocessing, and comparisons condition on available labels.",
                              "Overlap rules select different source populations; differences are not controlled causal effects.",
                              "Target labels used only for retrospective audit, never to select a target-tuned model."]}
    for source, target, sn, tn in [(A, B, "PhiUSIIL", "URL-Phish"), (B, A, "URL-Phish", "PhiUSIIL")]:
        orig_x, orig_y = source[list(FEATURE_NAMES)], source.label
        orig_p = report["original"][sn]
        target_p = report["original"][tn]
        for protocol in ("host-only", "strict"):
            train, ytr, test, yte, split = split_external(source, target, protocol)
            retained = profile(train, ytr)
            report["directions"].append({"source": sn, "target": tn, "protocol": protocol,
                                         "split": split, "retained_source": retained,
                                         "source_before_vs_after": compare(orig_x, orig_y, train, ytr, orig_p, retained),
                                         "retained_source_vs_target": compare(train, ytr, test, yte, retained, target_p)})
            print(sn, "to", tn, protocol, len(train), "training rows", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil", required=True, type=Path)
    p.add_argument("--urlphish", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("results/domain_shift.json"))
    args = p.parse_args()
    report = experiment(args.phiusiil, args.urlphish)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
