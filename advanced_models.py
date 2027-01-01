"""Phase 10: CPU XGBoost and scalable approximate RBF SVM comparisons."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from cross_dataset import FEATURE_NAMES, SCHEMA_VERSION, split_external
from phishbench.benchmark import metrics
from reliability import load_data


def advanced_models(seed, train_rows, components=128):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError("Install requirements-advanced.txt for XGBoost") from exc
    if train_rows < 2 or components < 1:
        raise ValueError("Need at least two training rows and positive components")
    for weighted in (False,True):
        suffix = "weighted" if weighted else "baseline"
        yield f"XGBoost · {suffix}", XGBClassifier(
            n_estimators=100,max_depth=6,learning_rate=.1,tree_method="hist",
            objective="binary:logistic",eval_metric="logloss",n_jobs=2,random_state=seed
        ), "probability", weighted
        yield f"Approximate RBF SVM · {suffix}", make_pipeline(
            SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
            Nystroem(kernel="rbf",gamma=1/len(FEATURE_NAMES),
                     n_components=min(train_rows,components),random_state=seed,n_jobs=2),
            LinearSVC(C=1,dual=False,class_weight="balanced" if weighted else None,
                      random_state=seed,max_iter=5000)
        ), "margin", False


def evaluate(train,ytr,test,yte,seed,components=128, factory=advanced_models):
    results=[]
    for name,model,score_type,sample_weight in factory(seed,len(train),components):
        start=time.perf_counter()
        if sample_weight:
            model.fit(train,ytr,sample_weight=compute_sample_weight("balanced",ytr))
        else:
            model.fit(train,ytr)
        seconds=time.perf_counter()-start
        if score_type=="probability":
            scores=model.predict_proba(test)[:,1]
            threshold=.5
        elif score_type=="margin":
            scores=model.decision_function(test)
            threshold=0.
        else:
            raise ValueError("Unknown model score type")
        # Positive-class ranking scores, not necessarily probabilities.
        pred=(scores>=threshold).astype(int)
        result={"name":name,"score_type":score_type,"threshold":threshold,
                "fit_seconds":round(seconds,3),**metrics(yte,pred,scores)}
        result["accuracy"]=round((result["confusion"]["tn"]+result["confusion"]["tp"])/len(test),5)
        results.append(result)
        print(name,"F1",result["f1"],"BA",result["balanced_accuracy"],"AUC",result["roc_auc"],flush=True)
    return results


def experiment(phiusiil,urlphish,seed=42,components=128):
    import xgboost
    d,audit=load_data(phiusiil,urlphish)
    A,B=d.values()
    report={"schema":SCHEMA_VERSION,"features":list(FEATURE_NAMES),"seed":seed,
            "datasets":audit,"versions":{"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,"xgboost":xgboost.__version__},
            "parameters":{"XGBoost":{"n_estimators":100,"max_depth":6,"learning_rate":.1,"tree_method":"hist","n_jobs":2},
                          "approximate_RBF_SVM":{"components_cap":components,"gamma":1/len(FEATURE_NAMES),"C":1,"max_iter":5000}},
            "method":"Full retained source training and full cleaned target test in each direction, using Phase 4 features and overlap rules. XGBoost weighted uses training-only balanced sample weights; approximate RBF SVM weighted uses training-only balanced class weights. Preprocessing and Nyström basis fit on training rows only. Fixed thresholds; AUC and AP use probabilities or margins as appropriate.",
            "limitations":["Nyström approximation to an RBF kernel SVM, not the exact quadratic-kernel solver from the paper.",
                           "Fixed settings, one seed, no tuning or threshold selection on target. Different score scales and fixed default thresholds can affect comparisons.",
                           "Neither SVM margins nor the reported tree probabilities are calibrated deployment risk estimates.",
                           "Source selection effects, class proportions and dataset collection differences limit causal conclusions."],
            "directions":[]}
    for protocol in ("host-only","strict"):
        for source,target,sn,tn in [(A,B,"PhiUSIIL","URL-Phish"),(B,A,"URL-Phish","PhiUSIIL")]:
            train,ytr,test,yte,split=split_external(source,target,protocol)
            print(protocol,sn,"to",tn,flush=True)
            report["directions"].append({"source":sn,"target":tn,"protocol":protocol,"split":split,
                                         "models":evaluate(train,ytr,test,yte,seed,components)})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--components",type=int,default=128)
    p.add_argument("--output",type=Path,default=Path("results/advanced_models.json"))
    args=p.parse_args()
    if args.components<1:
        p.error("--components must be positive")
    try:
        import xgboost
    except ImportError:
        p.error("Install dependencies with python -m pip install -r requirements-advanced.txt")
    report=experiment(args.phiusiil,args.urlphish,args.seed,args.components)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
