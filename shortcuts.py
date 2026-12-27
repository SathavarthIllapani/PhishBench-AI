"""Phase 6. Fixed-split feature ablation and grouped test-set permutation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from duplicate_aware import hash_features, prepare_components
from prepare_phiusiil import prepare_phiusiil
from phishbench.benchmark import metrics, models, prepare, split_data

URL = """URLLength DomainLength IsDomainIP CharContinuationRate TLDLength
NoOfSubDomain HasObfuscation NoOfObfuscatedChar ObfuscationRatio NoOfLettersInURL
LetterRatioInURL NoOfDegitsInURL DegitRatioInURL NoOfEqualsInURL NoOfQMarkInURL
NoOfAmpersandInURL NoOfOtherSpecialCharsInURL SpacialCharRatioInURL IsHTTPS""".split()
GROUPS = {
    "images": ["NoOfImage"],
    "links": ["NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef"],
    "size": ["LineOfCode", "LargestLineLength"],
    "resources": ["NoOfCSS", "NoOfJS"],
}
GROUPS["combined"] = sum(GROUPS.values(), [])


OTHER = """HasTitle DomainTitleMatchScore URLTitleMatchScore HasFavicon Robots
IsResponsive NoOfURLRedirect NoOfSelfRedirect HasDescription NoOfPopup NoOfiFrame
HasExternalFormSubmit HasSocialNet HasSubmitButton HasHiddenFields HasPasswordField
Bank Pay Crypto HasCopyrightInfo""".split()


def variants(columns):
    columns = list(columns)
    if len(columns) != 47 or set(columns) != set(URL + GROUPS["combined"] + OTHER):
        raise ValueError("Expected the Phase 3 PhiUSIIL feature schema")
    return {"full": columns, "url_only": URL,
            **{"without_" + name: [c for c in columns if c not in group]
               for name, group in GROUPS.items()}}


def score(y, pred):
    truth = np.asarray(y, dtype=bool)
    tp = int(np.count_nonzero(truth & pred))
    denom = int(truth.sum() + pred.sum())
    return 2 * tp / denom if denom else 0.


def shuffle_group(test, group, order):
    shuffled = test.copy()
    shuffled[group] = test[group].to_numpy()[order]
    return shuffled


def permutation(model, test, truth, baseline, seed, repeats):
    result = {}
    for name, group in GROUPS.items():
        rng = np.random.default_rng(seed)
        drops = []
        for _ in range(repeats):
            shuffled = shuffle_group(test, group, rng.permutation(len(test)))
            pred = model.predict_proba(shuffled)[:, 1] >= .5
            drops.append(100 * (baseline - score(truth, pred)))
        result[name] = {"drops_pp": drops, "mean_drop_pp": float(np.mean(drops))}
    return result


def training_profile(X, y):
    """Class medians for the eight candidate measurements on training rows only."""
    profile = {}
    for label, name in [(0, "legitimate"), (1, "phishing")]:
        part = X.loc[y.eq(label), GROUPS["combined"]]
        profile[name] = {
            col: {"observed": int(part[col].count()),
                  "median": float(part[col].median()) if part[col].notna().any() else None}
            for col in part
        }
    return profile


def by_match(truth, pred, prob, matches):
    result = {}
    for key, mask in (("matched", matches), ("unmatched", ~matches)):
        rows = int(mask.sum())
        if rows:
            result[key] = dict(rows=rows, phishing=int(truth.iloc[mask].sum()),
                               **metrics(truth.iloc[mask], pred[mask], prob[mask]))
    return result


def experiment(path, seed=42, repeats=5):
    if repeats < 1:
        raise ValueError("At least one permutation required")
    raw, prep = prepare_phiusiil(path)
    data, audit = prepare_components(raw, seed)
    X, y, meta, _ = prepare(data, phishing_value="0")
    tr, te, _, _ = split_data(X, y, meta, mode="group", seed=seed)
    if set(raw.group.iloc[tr]) & set(raw.group.iloc[te]):
        raise RuntimeError("Domain overlap")
    report = dict(seed=seed, threshold=.5, repeats=repeats, preparation=prep,
                  split=audit, permutation_groups=GROUPS, experiments={},
                  versions=dict(sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__))
    report["training_profile"] = training_profile(X.iloc[tr], y.iloc[tr])
    baseline = {}
    for case, columns in variants(X.columns).items():
        train, test = X.iloc[tr][columns], X.iloc[te][columns]
        truth = y.iloc[te]
        mask = hash_features(test).isin(hash_features(train)).to_numpy()
        matches = int(mask.sum())
        if case == "full" and matches:
            raise RuntimeError("Full feature fingerprints overlap")
        block = dict(columns=columns, test_rows_matching_training_features=matches, models={})
        for name, model in models(seed):
            model.fit(train, y.iloc[tr])
            prob = model.predict_proba(test)[:, 1]
            pred = prob >= .5
            entry = metrics(truth, pred, prob)
            if case == "url_only":
                entry["by_feature_match"] = by_match(truth, pred, prob, mask)
            value = score(truth, pred)
            if case == "full":
                baseline[name] = value
                entry["permutation"] = permutation(model, test, truth, value, seed, repeats)
            entry["f1_drop_pp"] = 100 * (baseline[name] - value)
            block["models"][name] = entry
            print(case, name, entry["f1"], matches, flush=True)
        report["experiments"][case] = block
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/shortcuts.json"))
    args = parser.parse_args()
    report = experiment(args.dataset, args.seed, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
