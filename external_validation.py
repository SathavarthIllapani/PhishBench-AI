"""Phase 16: frozen, offline third-collection evaluation. No URL visits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, clean, read_input
from domain_overlap import grouping, load_psl
from phishbench.benchmark import metrics, models

SEED, THRESHOLD, REPEATS, BOOTSTRAP_SEED = 42, .5, 1000, 2027
SOURCE_HASHES = {
    "PhiUSIIL": "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a",
    "URL-Phish": "d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1",
}
TARGET_HASH = "fccce1a99282b3cd8a1fe08fa83350fe44f7afc4c8889a6d0a94ef9c4d7897e3"
TARGET_EXPECTED = {0: 94919, 1: 54807}
TARGET_DOI = "10.17632/3jddhy2f6s.1"
PROTOCOL_PATH = Path(__file__).with_name("EXTERNAL_VALIDATION_PROTOCOL.md")
SUBSETS = ("full", "registrable", "registrable-near", "registrable-near-feature")


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    actual = file_hash(path)
    if actual != expected:
        raise ValueError("Dataset SHA-256 does not match the frozen release.")
    return actual


def select_column(df, explicit, aliases):
    if explicit is not None:
        if explicit not in df.columns:
            raise ValueError("Specified column missing.")
        return explicit
    matches = [c for c in df.columns if str(c).strip().lower() in aliases]
    if len(matches) != 1:
        raise ValueError("Ambiguous or missing column; specify the documented column name.")
    return matches[0]


def normalize_target(df, url_column=None, label_column=None, expected=TARGET_EXPECTED):
    """Map labels by explicit semantics or distinct publisher-reported counts."""
    u = select_column(df, url_column, {"url", "urls", "link", "website"})
    l = select_column(df, label_column, {"label", "class", "type", "target", "status", "result"})
    if u == l or df[l].isna().any():
        raise ValueError("Separate URL column and complete binary labels required.")
    labels = df[l].astype(str).str.strip().str.lower()
    if labels.nunique() != 2:
        raise ValueError("Expected exactly two original labels.")
    known = {"benign": 0, "legitimate": 0, "legit": 0, "phishing": 1, "phish": 1}
    if set(labels.unique()) <= known.keys():
        mapping = {label: known[label] for label in sorted(labels.unique())}
        if set(mapping.values()) != {0, 1}:
            raise ValueError("Both classes are required.")
        method = "explicit semantic label names"
    else:
        if expected is None or len(set(expected.values())) != 2:
            raise ValueError("Cannot infer numeric label semantics without distinct published counts.")
        counts = labels.value_counts().to_dict()
        if sorted(counts.values()) != sorted(expected.values()):
            raise ValueError("Label counts disagree with the frozen publisher's counts; do not guess.")
        mapping = {name: next(k for k,v in expected.items() if v == count)
                   for name,count in counts.items()}
        method = "binary label mapping by distinct published class counts"
    binary = labels.map(mapping).astype(int)
    observed = {int(k):int(v) for k,v in binary.value_counts().items()}
    if expected is not None and observed != expected:
        raise ValueError("Raw class counts differ from published release.")
    data, audit = clean(pd.DataFrame({"url":df[u],"label":binary}), "url", 1)
    # Don't serialize arbitrary label strings from a user-controlled file.
    return data, {**audit, "mapping_method":method, "published_class_counts":expected}


def load_sources(phiusiil, urlphish):
    data, audits = {}, {}
    for name,path,column,positive in [
        ("PhiUSIIL",phiusiil,"URL",0), ("URL-Phish",urlphish,"url",1)
    ]:
        raw,digest = read_input(path,column)
        if digest != SOURCE_HASHES[name]:
            raise ValueError("Source SHA-256 differs from the frozen Phase 15 release.")
        data[name],audits[name] = clean(raw,column,positive)
        audits[name]["input_sha256"] = digest
    return data,audits


def pool_sources(A,B):
    data = pd.concat([A,B],ignore_index=True)
    conflicts = data.groupby("url",sort=False).label.transform("nunique") > 1
    clean_rows = data.loc[~conflicts].drop_duplicates("url",keep="first").reset_index(drop=True)
    return clean_rows, {"input_rows":len(data), "conflicting_url_rows_removed":int(conflicts.sum()),
                        "equivalent_url_rows_removed":int((~conflicts).sum())-len(clean_rows),
                        "rows":len(clean_rows), "phishing":int(clean_rows.label.sum()),
                        "legitimate":int((1-clean_rows.label).sum())}


def fit_sources(data, model_factory=models):
    pool,pool_audit = pool_sources(data["PhiUSIIL"],data["URL-Phish"])
    fitted = {}
    for regime,source in [*data.items(),("Pooled",pool)]:
        X = source[list(FEATURE_NAMES)].astype(float)
        y = source.label.to_numpy()
        if set(y) != {0,1}:
            raise ValueError("A training regime lacks both classes.")
        fitted[regime] = {}
        for name,model in model_factory(SEED):
            model.fit(X,y)
            fitted[regime][name] = model
            print("Fitted",regime,name,flush=True)
    return fitted,pool_audit


def target_masks(A,B,T,psl):
    """All masks common to all models; grouping uses covariates only."""
    source = pd.concat([A,B],ignore_index=True)
    all_data = pd.concat([source,T],ignore_index=True)
    codes,keys,edges,hashes,audit = grouping(all_data,psl)
    n = len(source)
    masks = {"full":np.ones(len(T),dtype=bool)}
    for key in SUBSETS[1:]:
        group = codes[key]
        masks[key] = ~np.isin(group[n:], group[:n])
        if set(group[:n]) & set(group[n:][masks[key]]):
            raise RuntimeError("Frozen subset overlap invariant failed.")
    for left,right in zip(SUBSETS,SUBSETS[1:]):
        if np.any(masks[right] & ~masks[left]):
            raise RuntimeError("Expected nested disjoint subsets.")
    # Audit overlap against ALL historical source rows, not just pooled retained rows.
    s_domains=set(keys[:n]); s_hosts=set(source.domain); s_urls=set(source.url)
    s_hashes=set(hashes[:n])
    diagnostics={}
    target_y=T.label.to_numpy()
    target_hosts=T.domain.to_numpy()
    target_urls=T.url.to_numpy()
    k=np.asarray(keys[n:],dtype=object)
    for name,mask in masks.items():
        mark=np.zeros(len(all_data),dtype=np.int8)
        mark[:n]=1; mark[n:][mask]=2
        diagnostics[name] = {"rows":int(mask.sum()),"coverage":float(mask.mean()),
             "phishing":int(target_y[mask].sum()),"legitimate":int((1-target_y[mask]).sum()),
             "exact_url_overlapping_rows":sum(x in s_urls for x in target_urls[mask]),
             "exact_host_overlapping_rows":sum(x in s_hosts for x in target_hosts[mask]),
             "registrable_key_overlapping_rows":sum(x in s_domains for x in k[mask]),
             "feature_overlapping_rows":sum(x in s_hashes for x in hashes[n:][mask]),
             "detected_links_crossing_source_subset":int(sum(mark[a]*mark[b]==2 for a,b in edges)),
             "unique_cluster_keys":len(set(k[mask]))}
        d=diagnostics[name]
        if name!="full" and (d["exact_host_overlapping_rows"] or d["registrable_key_overlapping_rows"]):
            raise RuntimeError("Domain disjointness failed.")
        if name in SUBSETS[2:] and d["detected_links_crossing_source_subset"]:
            raise RuntimeError("Near-link disjointness failed.")
        if name == SUBSETS[3] and d["feature_overlapping_rows"]:
            raise RuntimeError("Fingerprint disjointness failed.")
    return masks,k,diagnostics,audit


def ratio(n,d):
    return np.divide(n,d,out=np.full_like(n,np.nan,dtype=float),where=d!=0)


def cluster_intervals(y,pred,keys,repeats=REPEATS):
    """Resample registrable-domain keys, fixed fitted model; no raw keys saved."""
    codes,unique=pd.factorize(keys)
    if len(unique)<2:
        return {"clusters":len(unique),"metrics":None}
    matrix=np.bincount(4*codes+2*y+pred.astype(int),minlength=4*len(unique)).reshape(-1,4)
    patterns,freq=np.unique(matrix,axis=0,return_counts=True)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    chunks=[]
    for start in range(0,repeats,64):
        weights=rng.multinomial(len(unique),freq/len(unique),size=min(64,repeats-start))
        tn,fp,fn,tp=(weights@patterns).T
        chunks.append(np.column_stack([ratio(2*tp,2*tp+fp+fn),
            .5*(ratio(tp,tp+fn)+ratio(tn,tn+fp)),ratio(fp,fp+tn)]))
    draws=np.vstack(chunks)
    out={}
    for i,m in enumerate(("f1","balanced_accuracy","false_positive_rate")):
        good=draws[:,i][np.isfinite(draws[:,i])]
        out[m]={"valid_draws":len(good),"ci95":np.quantile(good,[.025,.975]).tolist() if len(good) else None}
    return {"clusters":len(unique),"metrics":out}


def score(y,prob,keys,repeats=REPEATS):
    if len(np.unique(y))!=2:
        return {"status":"unavailable: subset lacks both classes","metrics":None,"cluster_intervals":None}
    pred=prob>=THRESHOLD
    out=metrics(y,pred,prob)
    out["brier_score"]=float(np.mean((prob-y)**2))
    return {"status":"evaluated","metrics":out,"cluster_intervals":cluster_intervals(y,pred,keys,repeats)}


def evaluate(data,T,fitted,psl,repeats=REPEATS):
    masks,keys,diagnostics,near=target_masks(data["PhiUSIIL"],data["URL-Phish"],T,psl)
    X=T[list(FEATURE_NAMES)].astype(float)
    y=T.label.to_numpy()
    output={}
    for regime,configs in fitted.items():
        output[regime]={}
        for name,model in configs.items():
            prob=model.predict_proba(X)[:,1]
            output[regime][name]={key:score(y[mask],prob[mask],keys[mask],repeats)
                                  for key,mask in masks.items()}
            print("Evaluated",regime,name,flush=True)
    return {"subsets":diagnostics,"near_audit":near,"models":output}


def experiment(phiusiil,urlphish,target,url_column=None,label_column=None):
    target_digest=verify(target,TARGET_HASH)
    sources,source_audit=load_sources(phiusiil,urlphish)
    # All models are fitted exclusively from historical sources, before target parsing.
    fitted,pool_audit=fit_sources(sources)
    raw=pd.read_csv(target,low_memory=False)
    third,target_audit=normalize_target(raw,url_column,label_column)
    psl,psl_audit=load_psl()
    result=evaluate(sources,third,fitted,psl)
    return {"status":"completed","schema_version":"frozen-external-v1",
            "protocol_sha256":file_hash(PROTOCOL_PATH),"source_audits":source_audit,
            "target":{"doi":TARGET_DOI,"input_sha256":target_digest,**target_audit},
            "pool_audit":pool_audit,"psl":psl_audit,"feature_schema":SCHEMA_VERSION,
            "features":list(FEATURE_NAMES),"seed":SEED,"threshold":THRESHOLD,
            "bootstrap_draws":REPEATS,"bootstrap_seed":BOOTSTRAP_SEED,
            "versions":{"python":platform.python_version(),"numpy":np.__version__,
                        "pandas":pd.__version__,"sklearn":sklearn.__version__},
            "limitations":["Separate released collection; possible upstream feed dependence.",
              "Target masks use covariates, not target labels, but the full target and subsets differ in composition.",
              "Detected near links have bounded coverage; zero detected overlap is not zero semantic duplication.",
              "Cluster intervals are conditional on fixed fits and observed registrable keys, not independent campaign or future performance guarantees."],
            **result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--target",type=Path,help="Official, unmodified Wangchuk dataset2.csv")
    p.add_argument("--target-url-column")
    p.add_argument("--target-label-column")
    p.add_argument("--source-audit",action="store_true",help="Audit real historical sources without a target or model fitting")
    p.add_argument("--output",type=Path,default=Path("results/external_validation_local.json"))
    args=p.parse_args()
    if args.source_audit:
        data,audit=load_sources(args.phiusiil,args.urlphish)
        _,pool=pool_sources(data["PhiUSIIL"],data["URL-Phish"])
        report={"status":"source audit only; external evaluation pending","source_audits":audit,
               "pool_audit":pool,"target_doi":TARGET_DOI,"target_expected_sha256":TARGET_HASH,
               "protocol_sha256":file_hash(PROTOCOL_PATH)}
    else:
        if args.target is None:
            p.error("--target is required unless --source-audit is selected")
        report=experiment(args.phiusiil,args.urlphish,args.target,args.target_url_column,args.target_label_column)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",args.output,flush=True)


if __name__=="__main__":
    main()
