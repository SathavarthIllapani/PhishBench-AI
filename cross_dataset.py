"""Phase 4: offline, bidirectional evaluation with a shared URL measurement schema."""
from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from phishbench.benchmark import models, metrics
from duplicate_aware import hash_features

FEATURE_NAMES = ("url_length","host_length","letter_count","digit_count",
                 "other_char_count","path_length","query_length",
                 "fragment_length","has_https","host_dot_count")
SCHEMA_VERSION = "offline-lexical-v1"

def measure(raw):
    """Compute common numeric measurements from a string; no DNS, HTTP or execution."""
    s=str(raw).strip()
    if not s: raise ValueError("empty record")
    try:
        p=urlsplit(s if "://" in s else "//"+s)
        host=p.hostname
        if not host:raise ValueError("missing host")
        host=host.rstrip(".").lower().encode("idna").decode("ascii")
        if not host:raise ValueError("missing host")
    except (ValueError,UnicodeError) as e:
        raise ValueError("invalid URL record") from e
    letters=sum(c.isalpha() for c in s)
    digits=sum(c.isdigit() for c in s)
    vals=(len(s),len(host),letters,digits,len(s)-letters-digits,len(p.path),
          len(p.query),len(p.fragment),int(p.scheme.lower()=="https"),host.count("."))
    # Raw identifiers stay in memory solely for overlap checks, never in reports.
    return host,vals

def read_input(path, url_col):
    path=Path(path)
    if path.suffix.lower()==".zip":
        with zipfile.ZipFile(path) as z:
            members=[m for m in z.namelist() if m.lower().endswith(".csv") and not m.endswith("/")]
            if len(members)!=1:raise ValueError("Expected one CSV in ZIP archive.")
            with z.open(members[0]) as f:
                df=pd.read_csv(f,usecols=[url_col,"label"],low_memory=False)
    else:
        df=pd.read_csv(path,usecols=[url_col,"label"],low_memory=False)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return df,digest

def clean(df,url_col,phishing_value):
    if df.label.isna().any() or set(df.label.unique())!={0,1}:
        raise ValueError("Expected complete binary 0/1 labels.")
    initial=len(df)
    raw_counts={str(k):int(v) for k,v in df.label.value_counts().items()}
    data=df[[url_col,"label"]].dropna(subset=[url_col]).copy()
    data[url_col]=data[url_col].astype(str).str.strip()
    data=data[data[url_col].ne("")]
    missing=initial-len(data)
    conflict=data.groupby(url_col,sort=False).label.transform("nunique")>1
    conflict_records=int(conflict.sum())
    data=data.loc[~conflict]
    prior=len(data);data=data.drop_duplicates(url_col,keep="first")
    duplicates=prior-len(data)
    records=[]; bad=0
    for s,label in data.itertuples(index=False,name=None):
        try: host,vals=measure(s)
        except ValueError:
            bad+=1;continue
        records.append((s,host,int(label==phishing_value),*vals))
    out=pd.DataFrame.from_records(records,columns=["url","domain","label",*FEATURE_NAMES])
    if out.label.nunique()!=2:raise ValueError("Both classes required.")
    info={"raw_rows":initial,"raw_label_counts":raw_counts,
          "original_phishing_label":phishing_value,"blank_records_removed":missing,
          "conflicting_url_records_removed":conflict_records,"exact_url_duplicates_removed":duplicates,
          "invalid_records_removed":bad,"clean_rows":len(out),"phishing_rows":int(out.label.sum()),
          "legitimate_rows":int((1-out.label).sum()),"distinct_exact_hosts":int(out.domain.nunique())}
    return out,info

def split_external(source,target,protocol="strict"):
    if protocol not in {"strict","host-only"}:raise ValueError("Invalid overlap protocol.")
    Xs=source[list(FEATURE_NAMES)].astype(float);Xt=target[list(FEATURE_NAMES)].astype(float)
    hs=hash_features(Xs);ht=hash_features(Xt)
    url_overlap=source.url.isin(set(target.url))
    domain_overlap=source.domain.isin(set(target.domain))
    feature_overlap=hs.isin(set(ht))
    excluded=url_overlap|domain_overlap
    if protocol=="strict":excluded=excluded|feature_overlap
    keep=~excluded
    audit_out={"protocol":protocol,"source_original_rows":len(source),"target_rows":len(target),
         "source_exact_url_overlapping_rows":int(url_overlap.sum()),
         "source_exact_host_overlapping_rows":int(domain_overlap.sum()),
         "source_feature_fingerprint_overlapping_rows":int(feature_overlap.sum()),
         "source_union_overlapping_rows_removed":int(excluded.sum()),
         "source_training_rows":int(keep.sum()),
         "source_training_phishing":int(source.loc[keep,"label"].sum()),
         "source_training_legitimate":int((1-source.loc[keep,"label"]).sum()),
         "remaining_exact_url_overlap":int(source.loc[keep,"url"].isin(set(target.url)).sum()),
         "remaining_exact_host_overlap":int(source.loc[keep,"domain"].isin(set(target.domain)).sum()),
         "remaining_feature_fingerprint_overlap":int(hs[keep].isin(set(ht)).sum())}
    assert audit_out["remaining_exact_url_overlap"]==0 and audit_out["remaining_exact_host_overlap"]==0
    if protocol=="strict":assert audit_out["remaining_feature_fingerprint_overlap"]==0
    if source.loc[keep,"label"].nunique()!=2:raise ValueError("Overlap purge leaves only one source class.")
    return Xs.loc[keep],source.loc[keep,"label"],Xt,target.label,audit_out

def evaluate(source,target,source_name,target_name,seed,protocol):
    Xtr,ytr,Xte,yte,split=split_external(source,target,protocol)
    out={"direction":source_name+" → "+target_name,"split":split,
         "train":{"rows":len(ytr),"phishing":int(ytr.sum()),"legitimate":int((1-ytr).sum()),"phishing_rate":round(float(ytr.mean()),6)},
         "test":{"rows":len(yte),"phishing":int(yte.sum()),"legitimate":int((1-yte).sum()),"phishing_rate":round(float(yte.mean()),6)},
         "models":[]}
    print(f"{out['direction']}: {len(ytr):,} source training rows, {len(yte):,} untouched target test rows",flush=True)
    for name,model in models(seed):
        model.fit(Xtr,ytr)
        prob=model.predict_proba(Xte)[:,1]
        pred=(prob>=.5).astype(int)
        entry={"name":name,**metrics(yte,pred,prob)}
        c=entry["confusion"];entry["accuracy"]=round((c["tn"]+c["tp"])/len(yte),5)
        out["models"].append(entry)
        print(f"  {name}: F1={entry['f1']:.5f}, balanced accuracy={entry['balanced_accuracy']:.5f}, ROC-AUC={entry['roc_auc']:.5f}",flush=True)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--output",type=Path,default=Path("results/cross_dataset.json"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--protocol",choices=["strict","host-only"],default="strict")
    args=p.parse_args()
    a,ha=read_input(args.phiusiil,"URL");b,hb=read_input(args.urlphish,"url")
    A,aa=clean(a,"URL",0);B,bb=clean(b,"url",1)
    print(f"Cleaned PhiUSIIL {len(A):,} / URL-Phish {len(B):,} rows",flush=True)
    report={"schema_version":SCHEMA_VERSION,"seed":args.seed,"overlap_protocol":args.protocol,"features":list(FEATURE_NAMES),
            "datasets":{"phiusiil":{**aa,"input_sha256":ha,"source":"UCI PhiUSIIL (official dataset, DOI 10.1016/j.cose.2023.103545)"},
                        "urlphish":{**bb,"input_sha256":hb,
                        "source":"URL-Phish V2 (matches uploaded count 116600; DOI 10.17632/65z9twcx3r.2)"
                        if bb["raw_rows"]==116600 and bb["raw_label_counts"].get("1")==16600 else "URL-Phish (verify version independently)"}},
            "protocol":"Recompute a common label-independent numeric URL measurement schema offline; discard training-source rows with exact URL or normalized exact-host matches in target. Strict protocol additionally excludes exact feature-fingerprint matches. Never tune on target; fixed 0.5 threshold. Full cleaned target retained.",
            "warnings":["Source collection and target collection can differ in class prevalence and data collection methods.",
                        "Exact hosts are separated; strict mode also separates feature fingerprints. Registrable-domain, near-duplicate, and temporal overlaps may remain.",
                        "Equal coarse feature vectors need not indicate identical websites. Strict purging can remove many valid records and shift the training class distribution.",
                        "Using target input fingerprints to define disjoint partitions is a dataset audit, not target-label model fitting; this is not a blind prospective test.",
                        "The shared feature schema differs from the 47-feature Phase 3 benchmark; cross-dataset scores cannot be directly attributed to a single factor.",
                        "Single seed initial result, not a validated measure of deployment performance."],
            "directions":[]}
    for source,target,sn,tn in [(A,B,"PhiUSIIL","URL-Phish"),(B,A,"URL-Phish","PhiUSIIL")]:
        report["directions"].append(evaluate(source,target,sn,tn,args.seed,args.protocol))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Saved",args.output,flush=True)

if __name__=="__main__":main()
