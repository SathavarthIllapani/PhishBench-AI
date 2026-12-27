"""Offline PhiUSIIL dataset audit and benchmark; never accesses the websites."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib, json
import pandas as pd
from phishbench.benchmark import run, prepare, split_data

EXCLUDED_SCORES = ["URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb"]

def prepare_phiusiil(path):
    df = pd.read_csv(path, compression="infer", low_memory=False)
    required = {"URL","Domain","label",*EXCLUDED_SCORES}
    if not required.issubset(df.columns):
        raise ValueError("Input is not in the expected PhiUSIIL CSV format.")
    if set(df.label.unique()) != {0,1} or df[["URL","Domain","label"]].isna().any().any():
        raise ValueError("Unexpected labels or missing essential fields.")
    before = len(df)
    original_counts = {str(k):int(v) for k,v in df.label.value_counts().items()}
    conflicts = df.groupby("URL",sort=False).label.nunique()
    conflict_count = int((conflicts>1).sum())
    if conflict_count:
        raise ValueError("Conflicting labels for duplicate URLs; review manually.")
    df = df.drop_duplicates("URL",keep="first").reset_index(drop=True)
    domains = df.Domain.astype(str).str.strip().str.lower().str.rstrip(".")
    if domains.eq("").any():
        raise ValueError("Empty domain metadata.")
    # Stable pseudonymous identifiers for exact normalized domain groups;
    # never visit domains. This is not a registrable-domain (PSL) split.
    group = pd.factorize(domains,sort=True)[0]
    numeric = df.select_dtypes(include="number").drop(columns=["label",*EXCLUDED_SCORES])
    prepared = numeric.copy()
    prepared["label"] = df.label.astype(int)
    prepared["group"] = ["g"+str(x) for x in group]
    audit = {
        "input_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "raw_rows": before,
        "original_label_counts": original_counts,
        "label_semantics":{"0":"phishing","1":"legitimate"},
        "removed_exact_url_duplicates": before-len(df),
        "conflicting_duplicate_url_labels": conflict_count,
        "remaining_rows": len(df),
        "remaining_label_counts":{str(k):int(v) for k,v in df.label.value_counts().items()},
        "distinct_normalized_exact_domains": int(domains.nunique()),
        "numeric_features_kept": list(numeric.columns),
        "excluded_probability_and_similarity_fields": EXCLUDED_SCORES,
        "excluded_non_numeric_columns": list(df.select_dtypes(exclude="number").columns),
        "group_definition": "Normalized exact domain field; not a registrable-domain or temporal split.",
        "note": "Exclusions are conservative safeguards, not proof that other columns are leakage-free."
    }
    return prepared,audit

def feature_overlap(df):
    X,y,meta,_=prepare(df,phishing_value="0")
    tr,te,_,_=split_data(X,y,meta,mode="group",seed=42)
    h=pd.util.hash_pandas_object(X,index=False)
    overlap=h.iloc[te].isin(h.iloc[tr])
    return {"test_rows_matching_train_feature_hash":int(overlap.sum()),
            "test_rows":len(te),
            "test_match_fraction":round(float(overlap.mean()),6),
            "exact_group_overlap":int(len(set(meta.iloc[tr].group)&set(meta.iloc[te].group))),
            "note":"Hash-based exact numeric-feature overlap, independent of labels; possible tiny collision risk."}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path,help="Official ZIP or extracted CSV")
    parser.add_argument("--output",type=Path,default=Path("results/phiusiil_group.json"))
    parser.add_argument("--audit",type=Path,default=Path("results/phiusiil_audit.json"))
    parser.add_argument("--prepared",type=Path,help="Optional export of numeric features, labels and pseudonymous groups")
    parser.add_argument("--max-rows",type=int,help="Optional deterministic stratified subset for quicker runs")
    args=parser.parse_args()
    df,audit=prepare_phiusiil(args.dataset)
    if args.max_rows is not None:
        if args.max_rows<100 or args.max_rows>len(df):
            raise ValueError("max-rows must be within 100 and the cleaned dataset size")
        from sklearn.model_selection import train_test_split
        df,_=train_test_split(df,train_size=args.max_rows,stratify=df.label,random_state=42)
        df=df.reset_index(drop=True)
    audit["benchmark_rows"]=len(df)
    audit["subset_seed"]=42 if args.max_rows else None
    audit["feature_overlap"]=feature_overlap(df)
    args.audit.parent.mkdir(parents=True,exist_ok=True)
    args.audit.write_text(json.dumps(audit,indent=2,allow_nan=False))
    if args.prepared:
        args.prepared.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(args.prepared,index=False)
    print(f"Prepared {len(df):,} rows, {len(audit['numeric_features_kept'])} numeric features.",flush=True)
    print("Training four model configurations; please wait.",flush=True)
    report=run(df,phishing_value="0",mode="group",seed=42,dataset_name="UCI PhiUSIIL (deduplicated exact URLs)",synthetic=False)
    report["preparation"]=audit
    report["warnings"].append("Exact feature-vector overlap across train/test may inflate results; see preparation audit.")
    report["warnings"].append("Only exact normalized domain groups are disjoint. Related subdomains and temporal overlap may remain.")
    report["warnings"].append("Probability and similarity fields with uncertain training provenance excluded; remaining features require leakage audit.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for m in report["models"]:
        print(f"{m['name']:<36} F1={m['f1']:.4f} recall={m['recall']:.4f} FPR={m['false_positive_rate']:.4f}",flush=True)
    print(f"Saved {args.output}",flush=True)

if __name__=="__main__": main()
