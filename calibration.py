"""Phase 12: audit source-only probability calibration under dataset shift."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from advanced_models import advanced_models
from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from duplicate_aware import connected_components, hash_features
from phishbench.benchmark import models, metrics
from reliability import load_data

EPS = 1e-6


def calibration_split(x, y, hosts, seed=42):
    """First of five source-only stratified component folds, no target labels."""
    if not (x.index.equals(y.index) and x.index.equals(hosts.index)):
        raise ValueError("Unaligned source data")
    hashes = hash_features(x)
    groups = connected_components(hosts, hashes)
    if groups.nunique() < 5:
        raise ValueError("Need at least five source components")
    tr, ca = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(x, y, groups))
    if y.iloc[tr].nunique() != 2 or y.iloc[ca].nunique() != 2:
        raise ValueError("Both classes required in the fixed source folds")
    host_overlap = int(hosts.iloc[ca].isin(hosts.iloc[tr]).sum())
    hash_overlap = int(hashes.iloc[ca].isin(hashes.iloc[tr]).sum())
    if host_overlap or hash_overlap:
        raise RuntimeError("Source calibration overlap")
    def counts(indices):
        return dict(rows=len(indices), phishing=int(y.iloc[indices].sum()),
                    legitimate=int((1-y.iloc[indices]).sum()))
    return tr, ca, dict(fit=counts(tr), calibration=counts(ca),
                       components=int(groups.nunique()), largest_component_rows=int(groups.value_counts().max()),
                       shared_host_rows=host_overlap, shared_feature_rows=hash_overlap)


def score_input(scores, score_type):
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Expected finite one-dimensional scores")
    if score_type == "margin":
        return s.reshape(-1, 1)
    if score_type != "probability" or ((s < 0) | (s > 1)).any():
        raise ValueError("Invalid probability scores")
    p = np.clip(s, EPS, 1-EPS)
    return np.log(p/(1-p)).reshape(-1,1)


def fit_sigmoid(scores, labels, score_type):
    """Fit a nearly unregularized sigmoid from source calibration labels only."""
    x = score_input(scores, score_type)
    y = np.asarray(labels)
    if y.shape != (len(x),) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Calibration labels must be aligned and include both classes")
    return LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs").fit(x, y)


def probability_audit(labels, probabilities, bins=10):
    """Fixed equal-width event-probability bins; aggregates only."""
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if (y.ndim != 1 or y.shape != p.shape or len(y) == 0
            or not np.isin(y,[0,1]).all() or not np.isfinite(p).all()
            or ((p<0)|(p>1)).any() or bins<2):
        raise ValueError("Invalid labels/probabilities or bins")
    ix = np.minimum((p*bins).astype(int),bins-1)
    rows=[]
    ece=0.
    for j in range(bins):
        keep=ix==j
        n=int(keep.sum())
        avg=float(p[keep].mean()) if n else None
        obs=float(y[keep].mean()) if n else None
        if n:
            ece += n/len(y)*abs(avg-obs)
        rows.append(dict(lower=j/bins,upper=(j+1)/bins,rows=n,
                         mean_probability=avg,observed_phishing_rate=obs))
    pred=p>=.5
    confidence=np.maximum(p,1-p)
    high=confidence>=.9
    n=int(high.sum())
    errors=int(np.count_nonzero(pred[high]!=y[high]))
    return dict(brier=float(brier_score_loss(y,p)), log_loss=float(log_loss(y,p,labels=[0,1])),
                ece=float(ece), mean_probability=float(p.mean()), observed_rate=float(y.mean()),
                mean_probability_minus_observed=float(p.mean()-y.mean()),
                high_confidence=dict(threshold=.9,rows=n,coverage=n/len(y),errors=errors,
                                     error_rate=errors/n if n else None),
                reliability_bins=rows,classification=metrics(y,pred,p))


def configurations(seed, n):
    for name,model in models(seed):
        yield name,model,"probability",False
    yield from advanced_models(seed,n)


def evaluate(x,y,hosts,test,truth,seed=42,factory=configurations):
    tr,ca,split=calibration_split(x,y,hosts,seed)
    fit_x,fit_y=x.iloc[tr],y.iloc[tr]
    cal_x,cal_y=x.iloc[ca],y.iloc[ca]
    results=[]
    for name,model,kind,weight in factory(seed,len(tr)):
        kwargs={"sample_weight":compute_sample_weight("balanced",fit_y)} if weight else {}
        model.fit(fit_x,fit_y,**kwargs)
        def scores(z):
            return model.predict_proba(z)[:,1] if kind=="probability" else model.decision_function(z)
        cal_scores=scores(cal_x)
        sigmoid=fit_sigmoid(cal_scores,cal_y,kind)
        test_scores=scores(test)
        probability=sigmoid.predict_proba(score_input(test_scores,kind))[:,1]
        outcome=dict(name=name,raw_score_type=kind,
                     sigmoid=dict(slope=float(sigmoid.coef_[0,0]),intercept=float(sigmoid.intercept_[0])),
                     calibrated=probability_audit(truth,probability))
        if kind=="probability":
            outcome["raw"]=probability_audit(truth,test_scores)
            outcome["calibrated_minus_raw"]={k:outcome["calibrated"][k]-outcome["raw"][k]
                                              for k in ("brier","log_loss","ece")}
        else:
            outcome["raw"]=None
            outcome["raw_margin_classification"]=metrics(truth,test_scores>=0.,test_scores)
        results.append(outcome)
        print(name,"raw Brier",outcome["raw"]["brier"] if outcome["raw"] else "N/A",
              "calibrated Brier",outcome["calibrated"]["brier"],flush=True)
    return dict(source_partition=split,models=results)


def experiment(phiusiil,urlphish,seed=42):
    import xgboost
    data,audit=load_data(phiusiil,urlphish)
    report=dict(schema=SCHEMA_VERSION,features=list(FEATURE_NAMES),datasets=audit,seed=seed,
                versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__),
                method="First source-only stratified 5-fold exact-host/fingerprint connected-component split; base model fits other four folds; sigmoid fits held-out source fold only. Raw probability scores transformed by clipped logit, SVM margins directly. External target labels used only for metrics; overlap purge uses target covariates. Equal-width ten-bin ECE, high confidence >= .9, probability threshold .5.",
                limitations=["Calibration models are not fitted or selected on target labels. Calibration does not guarantee target risk estimates under shift.",
                             "Source calibration split reduces base-model training rows relative to previous phases; compare raw and calibrated only within the same fitted model.",
                             "Exact host and feature grouping do not remove all correlations, and fixed-bin ECE is sensitive to sample and bin choice.",
                             "Raw SVM margins are not probabilities; no raw Brier/ECE/log loss is computed for SVM."],evaluations=[])
    for protocol in ("host-only","strict"):
        for source,target in (tuple(data),tuple(reversed(data))):
            x,y,test,truth,split=split_external(data[source],data[target],protocol)
            print(protocol,source,"to",target,flush=True)
            out=evaluate(x,y,data[source].loc[x.index,"domain"],test,truth,seed)
            out.update(protocol=protocol,source=source,target=target,external_split=split)
            report["evaluations"].append(out)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phiusiil",required=True,type=Path)
    parser.add_argument("--urlphish",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output",type=Path,default=Path("results/calibration.json"))
    args=parser.parse_args()
    report=experiment(args.phiusiil,args.urlphish,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
