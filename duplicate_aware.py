"""Phase 3: offline duplicate-aware and exact-domain-disjoint evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_phiusiil import prepare_phiusiil
from phishbench.benchmark import prepare, split_data, run

def hash_features(X):
    # Treat negative and positive zero as identical. Hash collisions conservatively
    # merge groups; labels are never used to construct these groups.
    return pd.util.hash_pandas_object(X.mask(X.eq(0),0.0),index=False)

def connected_components(groups, hashes):
    """Union exact-domain groups sharing a feature fingerprint, transitively."""
    g,_=pd.factorize(groups,sort=False)
    if (g<0).any():
        raise ValueError("Every row requires a domain group.")
    n=int(g.max())+1
    parent=list(range(n)); size=[1]*n
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a==b:return
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
    first={}
    for d,h in zip(g,hashes):
        d=int(d);h=int(h)
        if h in first:union(d,first[h])
        else:first[h]=d
    roots=np.array([find(i) for i in range(n)])
    codes,_=pd.factorize(roots[g],sort=False)
    return pd.Series(["c"+str(i) for i in codes],index=groups.index)

def prepare_components(data, seed=42):
    X,y,meta,_=prepare(data,phishing_value="0")
    if "group" not in meta:raise ValueError("Missing original domain groups.")
    h=hash_features(X)
    out=data.copy()
    out["group"]=connected_components(meta.group,h)
    _,y2,merged,_=prepare(out,phishing_value="0")
    tr,te,_,_=split_data(X,y2,merged,mode="group",seed=seed)
    # The same deterministic split is used by run(), checked in this audit.
    group_overlap=len(set(meta.group.iloc[tr])&set(meta.group.iloc[te]))
    feature_overlap=int(h.iloc[te].isin(h.iloc[tr]).sum())
    if group_overlap or feature_overlap:
        raise RuntimeError("Split invariant failed.")
    counts=out.group.value_counts()
    conflicts=int((pd.DataFrame({"hash":h,"label":y}).groupby("hash").label.nunique()>1).sum())
    audit={"rows":len(out),"component_count":int(len(counts)),
           "largest_component_rows":int(counts.max()),
           "original_exact_domain_groups":int(meta.group.nunique()),
           "distinct_feature_fingerprints":int(h.nunique()),
           "feature_fingerprints_with_conflicting_labels":conflicts,
           "train_rows":len(tr),"test_rows":len(te),
           "train_phishing":int(y.iloc[tr].sum()),"test_phishing":int(y.iloc[te].sum()),
           "exact_domain_overlap":group_overlap,"test_feature_hashes_matching_train_rows":feature_overlap,
           "strategy":"Connected components over normalized exact-domain identifiers and exact numeric feature fingerprints; label-independent grouping.",
           "limitations":"Hash-based equality; possible tiny collision risk. Related domains, near duplicates, feature provenance and temporal/source shift are not resolved."}
    return out,audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path,help="Original UCI ZIP or CSV")
    p.add_argument("--output",type=Path,default=Path("results/phiusiil_duplicate_aware.json"))
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    data,prep=prepare_phiusiil(args.dataset)
    data,audit=prepare_components(data,args.seed)
    print(json.dumps(audit,indent=2),flush=True)
    print("Training on the duplicate-aware split...",flush=True)
    report=run(data,phishing_value="0",mode="group",seed=args.seed,dataset_name="PhiUSIIL: duplicate-aware exact-domain components")
    assert report["train"]["rows"]==audit["train_rows"]
    assert report["test"]["rows"]==audit["test_rows"]
    report["preparation"]=prep
    report["duplicate_aware_audit"]=audit
    report["warnings"]+=["Connected-group test set differs from Phase 2; raw metric differences are not a causal estimate of overlap inflation.",
                         "Exact-domain and fingerprint disjointness do not establish registrable-domain, near-duplicate, source or time disjointness."]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for m in report["models"]:
        print(f"{m['name']:<36} F1={m['f1']:.5f} recall={m['recall']:.5f} FPR={m['false_positive_rate']:.5f}",flush=True)
    print("Saved",args.output,flush=True)

if __name__=="__main__":main()
