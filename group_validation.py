"""Five-fold, offline validation of measurement familiarity and false alarms."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

from duplicate_aware import connected_components, hash_features
from phishbench.benchmark import metrics, models, prepare
from prepare_phiusiil import prepare_phiusiil
from shortcuts import URL, variants


def split_plan(X, domains, folds, protocol):
    if protocol not in ("full", "address"):
        raise ValueError("Unknown grouping protocol")
    if folds < 2:
        raise ValueError("At least two folds required")
    representation = X if protocol == "full" else X[URL]
    groups = connected_components(domains, hash_features(representation))
    if groups.nunique() < folds:
        raise ValueError("Not enough independent groups")
    return groups, list(GroupKFold(n_splits=folds).split(X, groups=groups))


def summarize(y, pred, prob, mask):
    out = {}
    for name, select in [("all", np.ones(len(y), bool)), ("familiar", mask), ("unfamiliar", ~mask)]:
        truth = y[select]
        if len(truth) == 0:
            out[name] = {"rows": 0, "phishing": 0, "legitimate": 0, "metrics": None, "false_alarm_rate": None}
            continue
        m = metrics(truth, pred[select], prob[select])
        c = m["confusion"]
        n = c["tn"] + c["fp"]
        out[name] = {"rows": len(truth), "phishing": int(truth.sum()), "legitimate": n,
                     "metrics": m, "false_alarm_rate": c["fp"]/n if n else None}
    return out


def evaluate(X, y, domains, folds=5, seed=42, model_factory=models):
    variants(X.columns)
    url_hash = hash_features(X[URL])
    full_hash = hash_features(X)
    output = {}
    for protocol in ["full", "address"]:
        groups, plan = split_plan(X, domains, folds, protocol)
        names = [name for name, _ in model_factory(seed) if name.endswith("baseline")]
        probabilities = {name: np.full(len(y), np.nan) for name in names}
        mask_all = np.zeros(len(y), bool)
        seen = np.zeros(len(y), int)
        reports = []
        for i, (tr, te) in enumerate(plan, 1):
            mask = url_hash.iloc[te].isin(url_hash.iloc[tr]).to_numpy()
            domain_overlap = len(set(domains.iloc[tr]) & set(domains.iloc[te]))
            full_overlap = int(full_hash.iloc[te].isin(full_hash.iloc[tr]).sum())
            if domain_overlap or full_overlap or (protocol == "address" and mask.any()):
                raise RuntimeError("Train/test separation failed")
            if y.iloc[tr].nunique() != 2:
                raise ValueError("Training fold lacks a class")
            seen[te] += 1
            mask_all[te] = mask
            entry = {"fold": i, "train_rows": len(tr), "test_rows": len(te),
                     "train_phishing": int(y.iloc[tr].sum()), "test_phishing": int(y.iloc[te].sum()),
                     "domain_overlap": domain_overlap, "full_overlap_rows": full_overlap,
                     "address_overlap_rows": int(mask.sum()), "models": {}}
            for name, model in model_factory(seed):
                if name not in probabilities:
                    continue
                model.fit(X.iloc[tr][URL], y.iloc[tr])
                p = model.predict_proba(X.iloc[te][URL])[:, 1]
                probabilities[name][te] = p
                entry["models"][name] = summarize(y.iloc[te].to_numpy(), p >= .5, p, mask)
            reports.append(entry)
            print(protocol, i, "test", len(te), "familiar", int(mask.sum()),
                  {name: round(v["unfamiliar"]["false_alarm_rate"], 5) if v["unfamiliar"]["false_alarm_rate"] is not None else None
                   for name,v in entry["models"].items()}, flush=True)
        if not np.all(seen == 1) or any(not np.isfinite(p).all() for p in probabilities.values()):
            raise RuntimeError("Each row must receive exactly one held-out prediction")
        output[protocol] = {"groups": int(groups.nunique()), "largest_group": int(groups.value_counts().max()),
                            "folds": reports, "pooled": {name: summarize(y.to_numpy(), p >= .5, p, mask_all)
                                                         for name,p in probabilities.items()}}
    return output


def experiment(path, folds=5, seed=42):
    raw, prep = prepare_phiusiil(path)
    X, y, meta, _ = prepare(raw, phishing_value="0")
    result = evaluate(X, y, meta.group, folds, seed)
    return {"preparation": prep, "folds": folds, "model_seed": seed, "threshold": .5,
            "splitter": "GroupKFold (deterministic, size-balanced, not class-stratified)",
            "features": URL, "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
            "protocols": result,
            "limitations": ["Previously inspected dataset; exploratory validation, not an independent new dataset.",
                            "Exact numeric equality does not prove duplicate websites; protocol comparisons change training and test partitions.",
                            "Groups use exact domains, not registrable domains, near-duplicates or chronological separation.",
                            "Pooled out-of-fold predictions come from different fitted models; folds are descriptive, not independent confidence intervals."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/group_validation.json"))
    args = parser.parse_args()
    report = experiment(args.dataset, args.folds, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
