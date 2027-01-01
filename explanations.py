"""Phase 9: exact finite-background interventional Shapley attribution.

Uses all 2^10 coalitions of the shared lexical features. No optional SHAP
package required. Results explain model probability outputs, not real causality.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from phishbench.benchmark import models, metrics
from reliability import load_data


def coalition_plan(n):
    if not 1 <= n <= 10:
        raise ValueError("Exact enumeration requires 1–10 features")
    ids = np.arange(1 << n, dtype=np.int64)
    bits = (ids[:, None] & (1 << np.arange(n))) != 0
    sizes = bits.sum(axis=1)
    weights = np.zeros((len(ids), n))
    for j in range(n):
        missing = ids[~bits[:, j]]
        w = np.array([1 / (n * math.comb(n-1, int(sizes[k]))) for k in missing])
        weights[missing, j] = -w
        weights[missing | (1 << j), j] = w
    return bits, weights


def exact_values(predict, X, background, batch=4):
    """v(S) = mean prediction with x on S and a background row elsewhere."""
    X, bg = np.asarray(X, float), np.asarray(background, float)
    if X.ndim != 2 or bg.ndim != 2 or X.shape[1] != bg.shape[1] or not len(X) or not len(bg):
        raise ValueError("Non-empty matrices with the same columns required")
    if not np.isfinite(X).all() or not np.isfinite(bg).all() or batch < 1:
        raise ValueError("Finite matrices and positive batch required")
    bits, weights = coalition_plan(X.shape[1])
    vals, bases, ends = [], [], []
    for start in range(0, len(X), batch):
        probe = X[start:start+batch]
        # Dimensions: probe, coalition, background row, feature.
        hybrid = np.where(bits[None,:,None,:], probe[:,None,None,:], bg[None,None,:,:])
        p = np.asarray(predict(hybrid.reshape(-1,X.shape[1])), float)
        if p.shape != (hybrid.shape[0]*hybrid.shape[1]*hybrid.shape[2],) or not np.isfinite(p).all():
            raise ValueError("Predict must return one finite score per row")
        v = p.reshape(len(probe),len(bits),len(bg)).mean(axis=2)
        vals.append(v @ weights)
        bases.append(v[:,0])
        ends.append(v[:,-1])
    return np.vstack(vals), np.concatenate(bases), np.concatenate(ends)


def panels(datasets, probe_per_dataset=16, bg_per_dataset=8, seeds=(42,43)):
    result=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        probes, references=[], []
        for data in datasets.values():
            if len(data) < probe_per_dataset+bg_per_dataset:
                raise ValueError("Too few rows for disjoint probe/background draws")
            ids=rng.choice(len(data), probe_per_dataset+bg_per_dataset, replace=False)
            arr=data[list(FEATURE_NAMES)].to_numpy(dtype=float)
            probes.append(arr[ids[:probe_per_dataset]])
            references.append(arr[ids[probe_per_dataset:]])
        result.append((seed,np.vstack(probes),np.vstack(references)))
    return result


def explain_panel(model, X, background):
    def predict(a):
        return model.predict_proba(pd.DataFrame(a,columns=FEATURE_NAMES))[:,1]
    values, bases, ends = exact_values(predict, X, background)
    error=float(np.max(np.abs(bases+values.sum(axis=1)-ends)))
    direct_error=float(np.max(np.abs(ends-predict(X))))
    base_error=float(np.max(np.abs(bases-predict(background).mean())))
    if max(error,direct_error,base_error)>1e-8:
        raise RuntimeError("Shapley efficiency/prediction verification failed")
    return {"probe_rows":len(X), "background_rows":len(background),
            "base_probability":float(bases.mean()), "mean_probe_probability":float(ends.mean()),
            "max_additivity_error":error,"max_direct_prediction_error":direct_error,"max_base_error":base_error,
            "features":{name:{"mean_abs":float(np.abs(values[:,i]).mean()),
                             "mean_signed":float(values[:,i].mean())}
                        for i,name in enumerate(FEATURE_NAMES)}}


def compare_rank(a,b):
    x=pd.Series({k:v["mean_abs"] for k,v in a["features"].items()})
    y=pd.Series({k:v["mean_abs"] for k,v in b["features"].items()})
    rx,ry=x.rank(),y.rank()
    corr=None if rx.nunique()==1 or ry.nunique()==1 else float(rx.corr(ry))
    top_a=x.sort_values(ascending=False,kind="stable").index[:3].tolist()
    top_b=y.sort_values(ascending=False,kind="stable").index[:3].tolist()
    return {"spearman_descriptive":corr,"top3_a":top_a,"top3_b":top_b,
            "top3_shared":len(set(top_a)&set(top_b))}


def experiment(phiusiil,urlphish,seed=42,probe_per_dataset=16,bg_per_dataset=8):
    data,audit=load_data(phiusiil,urlphish)
    draws=panels(data,probe_per_dataset,bg_per_dataset)
    A,B=data.values()
    report={"schema":SCHEMA_VERSION,"feature_names":list(FEATURE_NAMES),"model_seed":seed,
            "datasets":audit,"probe_per_dataset":probe_per_dataset,"background_per_dataset":bg_per_dataset,
            "panel_seeds":[s for s,_,_ in draws],"versions":{"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},
            "method":"Exact interventional Shapley values for positive-class probability under each finite empirical background, all 1024 coalitions. Common balanced-by-collection unlabeled probe and reference panels, disjoint within each panel. No SHAP library used.",
            "limitations":["Shared probe/background records may be in either training population; explanations are retrospective diagnostics, not held-out performance.",
                           "Panels are small and two draws only assess sensitivity. Results are exact for the chosen finite reference and probe rows, not population values.",
                           "Hybrid feature combinations may be unrealistic because correlated features are intervened on independently.",
                           "Importance does not establish causation. The target labels are not used in fitting or explanation sampling."],
            "directions":[],"rank_comparison":[]}
    for protocol in ("host-only","strict"):
        pair=[]
        for source,target,sn,tn in [(A,B,"PhiUSIIL","URL-Phish"),(B,A,"URL-Phish","PhiUSIIL")]:
            train,ytr,test,yte,split=split_external(source,target,protocol)
            row={"source":sn,"target":tn,"protocol":protocol,"split":split,"models":{}}
            for name, model in models(seed):
                if not name.endswith("baseline"):
                    continue
                model.fit(train,ytr)
                p=model.predict_proba(test)[:,1]
                entry={"target_metrics":metrics(yte,p>=.5,p),"panels":[]}
                for panel_seed,X,bg in draws:
                    attribution=explain_panel(model,X,bg)
                    attribution["panel_seed"]=panel_seed
                    entry["panels"].append(attribution)
                entry["panel_rank_sensitivity"]=compare_rank(*entry["panels"])
                row["models"][name]=entry
                print(protocol,sn,name,"F1",entry["target_metrics"]["f1"],flush=True)
            pair.append(row)
            report["directions"].append(row)
        for name in pair[0]["models"]:
            for a,b in zip(pair[0]["models"][name]["panels"],pair[1]["models"][name]["panels"]):
                report["rank_comparison"].append({"protocol":protocol,"model":name,"panel_seed":a["panel_seed"],**compare_rank(a,b)})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--probe-per-dataset",type=int,default=16)
    p.add_argument("--bg-per-dataset",type=int,default=8)
    p.add_argument("--output",type=Path,default=Path("results/explanations.json"))
    args=p.parse_args()
    if min(args.probe_per_dataset,args.bg_per_dataset)<1:
        p.error("Sample sizes must be positive")
    r=experiment(args.phiusiil,args.urlphish,args.seed,args.probe_per_dataset,args.bg_per_dataset)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
