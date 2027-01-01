"""Phase 13: source-only component-class reweighting, factorial comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss

from advanced_models import advanced_models
from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from duplicate_aware import connected_components, hash_features
from phishbench.benchmark import models, metrics
from reliability import host_counts, load_data
from significance import paired_intervals

SCHEMES=("uniform","class-balanced","component-balanced","component+class-balanced")


def sample_weights(labels, components, scheme):
    """Preserve source class prevalence unless class-balanced; equalize each
    nonempty component-class cell within a class when component-balanced.
    Weights are positive, training-only, and normalized to mean one.
    """
    y=np.asarray(labels)
    g=np.asarray(components)
    if scheme not in SCHEMES or y.ndim!=1 or y.shape!=g.shape or set(np.unique(y))!={0,1}:
        raise ValueError("Invalid scheme, alignment or binary labels")
    if pd.isna(g).any():
        raise ValueError("Missing component")
    n=len(y)
    w=np.ones(n,dtype=float)
    for c in (0,1):
        mask=y==c
        count=int(mask.sum())
        mass=n/2 if scheme in ("class-balanced","component+class-balanced") else count
        if scheme in ("component-balanced","component+class-balanced"):
            _,inv,freq=np.unique(g[mask],return_inverse=True,return_counts=True)
            w[mask]=mass/(len(freq)*freq[inv])
        else:
            w[mask]=mass/count
    return w


def weight_audit(labels, components, w):
    y=np.asarray(labels)
    g=np.asarray(components)
    w=np.asarray(w,float)
    codes,unique=pd.factorize(g)
    if y.shape!=g.shape or y.shape!=w.shape or (codes<0).any() or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Invalid weights")
    group_mass=np.bincount(codes,weights=w,minlength=len(unique))
    return dict(weight_sum=float(w.sum()),phishing_weight_share=float(w[y==1].sum()/w.sum()),
                effective_sample_size=float(w.sum()**2/np.dot(w,w)),
                min_weight=float(w.min()),max_weight=float(w.max()),
                largest_component_weight_share=float(group_mass.max()/w.sum()),
                components_with_phishing=int(len(np.unique(g[y==1]))),
                components_with_legitimate=int(len(np.unique(g[y==0]))))


def base_models(seed,n):
    for name,model in models(seed):
        if name.endswith("baseline"):
            yield name.split(" · ")[0],model
    for name,model,_,_ in advanced_models(seed,n):
        if name=="XGBoost · baseline":
            yield "XGBoost",model


def fit_model(model,x,y,weights):
    if weights is None:
        return model.fit(x,y)
    # Keep scaling and imputation identical across schemes; weight only estimator.
    kwargs={model.steps[-1][0]+"__sample_weight":weights} if isinstance(model,Pipeline) else {"sample_weight":weights}
    return model.fit(x,y,**kwargs)


def evaluate(x,y,source_hosts,test,truth,target_hosts,seed=42,bootstraps=2000,factory=base_models):
    if not (x.index.equals(y.index) and x.index.equals(source_hosts.index)
            and test.index.equals(truth.index) and test.index.equals(target_hosts.index)):
        raise ValueError("Unaligned inputs")
    groups=connected_components(source_hosts,hash_features(x))
    weights={s:sample_weights(y,groups,s) for s in SCHEMES}
    audits={s:weight_audit(y,groups,w) for s,w in weights.items()}
    from sklearn.base import clone
    configurations=list(factory(seed,len(x)))
    if not configurations:
        raise ValueError("No models")
    results=[]
    preds={}
    for family,estimator in configurations:
        for scheme in SCHEMES:
            model=clone(estimator)
            fit_model(model,x,y,None if scheme=="uniform" else weights[scheme])
            prob=model.predict_proba(test)[:,1]
            pred=prob>=.5
            name=family+" · "+scheme
            preds[name]=pred
            result=dict(name=name,family=family,scheme=scheme,
                        brier=float(brier_score_loss(truth,prob)),**metrics(truth,pred,prob))
            results.append(result)
            print(name,"F1",result["f1"],"BA",result["balanced_accuracy"],flush=True)
    counts=host_counts(truth,target_hosts,preds)
    ba,fs,skipped=paired_intervals(counts,bootstraps,seed+1313)
    names=list(preds)
    indexed={m["name"]:m for m in results}
    pairs=[]
    for family,_ in configurations:
        for base,intervention in (("uniform","component-balanced"),("class-balanced","component+class-balanced")):
            a,b=family+" · "+base,family+" · "+intervention
            i,j=names.index(a),names.index(b)
            row=dict(family=family,baseline=base,mitigation=intervention)
            # Exact deltas from aggregate counts rather than rounded display metrics.
            from significance import balanced_accuracy
            from reliability import f1
            totals=counts.sum(0).reshape(len(names),4)
            row.update(balanced_accuracy_delta=float(balanced_accuracy(totals[j])-balanced_accuracy(totals[i])),
                       balanced_accuracy_ci95=np.quantile(ba[:,j]-ba[:,i],[.025,.975]).tolist(),
                       f1_delta=float(f1(totals[j])-f1(totals[i])),
                       f1_ci95=np.quantile(fs[:,j]-fs[:,i],[.025,.975]).tolist(),
                       false_positive_rate_delta=indexed[b]["false_positive_rate"]-indexed[a]["false_positive_rate"])
            pairs.append(row)
    return dict(source_components=int(groups.nunique()),largest_component_rows=int(groups.value_counts().max()),
                weighting=audits,models=results,paired_component_effects=pairs,bootstrap_draws_excluded=skipped,
                target_hosts=len(counts))


def experiment(phiusiil,urlphish,seed=42,bootstraps=2000):
    import xgboost
    data,audit=load_data(phiusiil,urlphish)
    report=dict(schema=SCHEMA_VERSION,features=list(FEATURE_NAMES),datasets=audit,seed=seed,
                bootstraps=bootstraps,versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__),
                method="Fixed 2×2 factorial source training weights: class prevalence empirical or equal, and within-class component mass empirical or equal. Components formed from exact normalized hosts and feature fingerprints using source rows only. Normalize weights to mean one; only estimator weighted. Fixed thresholds and hyperparameters; target covariates used for external overlap audit but no target labels used for model/weight selection.",
                limitations=["Exploratory method combination; not established as novel or a universally effective mitigation.",
                             "Component-class weights equalize within each class; components may span both classes. Sparse components can receive high weights and reduce weight-based effective sample size.",
                             "Intervals are unadjusted paired host-bootstrap estimates conditional on fixed fitted models, not simultaneous bounds or evidence of causal bias reduction.",
                             "Both historical datasets already informed prior exploration; no independently collected future test set."],evaluations=[])
    for protocol in ("host-only","strict"):
        for source,target in (tuple(data),tuple(reversed(data))):
            print(protocol,source,"to",target,flush=True)
            x,y,test,truth,split=split_external(data[source],data[target],protocol)
            out=evaluate(x,y,data[source].loc[x.index,"domain"],test,truth,data[target].domain,seed,bootstraps)
            out.update(protocol=protocol,source=source,target=target,external_split=split)
            report["evaluations"].append(out)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bootstraps",type=int,default=2000)
    p.add_argument("--output",type=Path,default=Path("results/mitigation.json"))
    a=p.parse_args()
    if a.bootstraps<100:p.error("At least 100 bootstrap draws required")
    r=experiment(a.phiusiil,a.urlphish,a.seed,a.bootstraps)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
