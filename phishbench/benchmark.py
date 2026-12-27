"""Reproducible offline binary-classification benchmark. No URL fetching."""
from __future__ import annotations
import hashlib
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MAX_ROWS = 300_000
MAX_FEATURES = 120
META = {"label", "result", "target", "class", "url", "domain", "hostname", "host",
        "source", "group", "id", "row_id", "filename", "timestamp", "date", "time", "index", "title"}

def demo_data(n=3600, seed=SEED):
    """Artificial abstract measurements; not derived from or usable as webpages."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["Collection A", "Collection B", "Collection C"], n, p=[.48,.34,.18])
    group = np.array([f"{s[-1]}-{g:03}" for s,g in zip(source, rng.integers(0,120,n))])
    prevalence = np.where(source=="Collection A", .10, np.where(source=="Collection B", .24, .40))
    y = rng.binomial(1,prevalence)
    signal = rng.normal(.9*y, 1, n)
    drift = np.where(source=="Collection C", .65, 0)
    return pd.DataFrame({
        "label":y, "source":source, "group":group,
        "measurement_1":signal+drift,
        "measurement_2":rng.normal(.65*y,1,n),
        "measurement_3":rng.normal(-.7*y,.9,n)+drift,
        "measurement_4":rng.normal(.35*y,1.15,n),
        "measurement_5":rng.normal(0,1,n),
        "measurement_6":rng.normal(.5*y,1,n),
        "measurement_7":rng.normal(0,1,n)+np.where(source=="Collection A", y, -y)*.55,
        "measurement_8":rng.normal(0,1,n),
    })

def read_csv(text):
    if len(text.encode("utf-8")) > 40_000_000:
        raise ValueError("CSV exceeds 40 MB; prepare a reproducible subset locally.")
    return pd.read_csv(io.StringIO(text), low_memory=False)

def prepare(df, label_column="label", phishing_value="1"):
    if not 20 <= len(df) <= MAX_ROWS:
        raise ValueError(f"Provide 20–{MAX_ROWS:,} rows.")
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' was not found.")
    if df[label_column].isna().any():
        raise ValueError("Labels must not be missing.")
    # Normalize numeric encodings, without silently guessing meaning.
    values = df[label_column].astype(str).str.strip().str.replace(r"^(-?\d+)\.0+$",r"\1",regex=True)
    positive = str(phishing_value).strip()
    if values.nunique()!=2 or positive not in set(values):
        raise ValueError("Exactly two distinct labels are required, including the specified phishing value.")
    y = (values==positive).astype(int)
    columns = [c for c in df.select_dtypes(include=[np.number, "bool"]).columns
               if c != label_column and str(c).lower().strip() not in META
               and not str(c).lower().startswith("unnamed")]
    if not columns or len(columns)>MAX_FEATURES:
        raise ValueError(f"Provide 1–{MAX_FEATURES} numeric feature columns (not identifiers).")
    X = df[columns].astype(float).replace([np.inf,-np.inf],np.nan)
    all_empty = list(X.columns[X.isna().all()])
    X = X.drop(columns=all_empty)
    if X.empty:
        raise ValueError("All features are missing.")
    meta = pd.DataFrame(index=df.index)
    for col in ("source","group","domain"):
        matches = [c for c in df if str(c).lower()==col]
        if matches:
            meta[col] = df[matches[0]].fillna("").astype(str).str.strip()
    # Raw identifiers are never included in the feature matrix or reports.
    return X.reset_index(drop=True), y.reset_index(drop=True), meta.reset_index(drop=True), all_empty

def split_data(X,y,meta,mode="auto",holdout=None,seed=SEED):
    indices=np.arange(len(y))
    if mode=="auto":
        mode="group" if any(c in meta and meta[c].nunique()>1 and meta[c].ne("").all() for c in ("group","domain")) else "random"
    if mode=="source":
        if "source" not in meta or meta.source.nunique()<2 or meta.source.eq("").any():
            raise ValueError("Source split requires a complete source column with at least two sources.")
        if holdout is None or str(holdout).strip()=="":
            holdout=meta.source.value_counts().index[-1]
        test=indices[meta.source.eq(str(holdout))]
        train=indices[~meta.source.eq(str(holdout))]
        # Prevent identical known groups or domains from crossing a source boundary.
        for col in ("group","domain"):
            if col in meta:
                blocked=set(meta.iloc[test][col])-{""}
                train=train[~meta.iloc[train][col].isin(blocked).to_numpy()]
        detail=f"Source held out: {holdout}"
    elif mode=="group":
        key=next((c for c in ("group","domain") if c in meta and meta[c].ne("").all() and meta[c].nunique()>1),None)
        if key is None:
            raise ValueError("Group split requires complete group or domain metadata.")
        train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(X,y,meta[key]))
        for col in ("group","domain"):
            if col in meta and col!=key:
                blocked=set(meta.iloc[test][col])-{""}
                train=train[~meta.iloc[train][col].isin(blocked).to_numpy()]
        detail=f"Disjoint {key} holdout"
    elif mode=="random":
        try:
            train,test=train_test_split(indices,test_size=.25,random_state=seed,stratify=y)
        except ValueError as exc:
            raise ValueError("Not enough records per class for a stratified split.") from exc
        detail="Stratified random holdout; may overestimate real-world generalization"
    else:
        raise ValueError("Choose auto, source, group or random.")
    if len(train)<10 or len(test)<10 or y.iloc[train].nunique()!=2 or y.iloc[test].nunique()!=2:
        raise ValueError("Train and test sets must contain both classes and at least ten records each.")
    return train,test,mode,detail

def metrics(y,pred,prob):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    def rnd(x): return round(float(x),5)
    both=len(np.unique(y))==2
    return {"f1":rnd(f1_score(y,pred,zero_division=0)),
        "precision":rnd(precision_score(y,pred,zero_division=0)),
        "recall":rnd(recall_score(y,pred,zero_division=0)) if tp+fn else None,
        "false_positive_rate":rnd(fp/(fp+tn)) if fp+tn else None,
        "balanced_accuracy":rnd(balanced_accuracy_score(y,pred)) if both else None,
        "pr_auc":rnd(average_precision_score(y,prob)) if both else None,
        "roc_auc":rnd(roc_auc_score(y,prob)) if both else None,
        "confusion":{"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}}

def models(seed):
    for weighted in (False,True):
        weight="balanced" if weighted else None
        suffix="weighted" if weighted else "baseline"
        yield f"Logistic regression · {suffix}", make_pipeline(
            SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
            LogisticRegression(class_weight=weight,max_iter=700,random_state=seed))
        yield f"Random forest · {suffix}", make_pipeline(
            SimpleImputer(strategy="median",keep_empty_features=True),
            RandomForestClassifier(n_estimators=60,max_depth=14,min_samples_leaf=3,
                                   class_weight=weight,random_state=seed,n_jobs=2))

def audit(y,meta):
    def counts(v): return {"rows":int(len(v)),"phishing":int(v.sum()),"legitimate":int((1-v).sum()),"phishing_rate":round(float(v.mean()),5)}
    out=counts(y)
    out["by_source"]={str(s):counts(y.iloc[idx]) for s,idx in meta.groupby("source",dropna=False).indices.items()} if "source" in meta else {}
    return out

def run(df, *, label_column="label", phishing_value="1", mode="auto",
        holdout=None, seed=SEED, dataset_name="Imported CSV", synthetic=False):
    X,y,meta,dropped=prepare(df,label_column,phishing_value)
    train,test,mode,detail=split_data(X,y,meta,mode,holdout,seed)
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(pd.concat([X,y.rename("binary_label"),meta],axis=1),index=False).to_numpy().tobytes()).hexdigest()
    report={"dataset":dataset_name,"synthetic":synthetic,"seed":seed,
            "fingerprint":fingerprint,"split":mode,"split_detail":detail,
            "features":len(X.columns),"dropped_empty_features":dropped,
            "audit":audit(y,meta),"train":audit(y.iloc[train].reset_index(drop=True),meta.iloc[train].reset_index(drop=True)),
            "test":audit(y.iloc[test].reset_index(drop=True),meta.iloc[test].reset_index(drop=True)),
            "discarded_rows":int(len(y)-len(train)-len(test)),
            "duplicate_feature_rows":int(X.duplicated().sum()),
            "warnings":["Results use a fixed 0.5 decision threshold; no tuning on held-out data.",
                "Review numeric columns for provenance, identifiers and label leakage before research use."],
            "models":[]}
    if synthetic: report["warnings"].append("Artificial demo only; measured scores are not real phishing detection evidence.")
    if mode=="random": report["warnings"].append("Random split does not prevent domain, source or temporal leakage.")
    if report["duplicate_feature_rows"]: report["warnings"].append("Repeated feature rows detected; inspect duplicates and possible train/test leakage.")
    for name,model in models(seed):
        model.fit(X.iloc[train],y.iloc[train])
        prob=model.predict_proba(X.iloc[test])[:,1]
        pred=(prob>=.5).astype(int)
        entry={"name":name,**metrics(y.iloc[test],pred,prob)}
        if "source" in meta:
            entry["source_metrics"]={}
            for s,idx in meta.iloc[test].reset_index(drop=True).groupby("source").indices.items():
                entry["source_metrics"][str(s)]={"rows":len(idx),**metrics(y.iloc[test].to_numpy()[idx],pred[idx],prob[idx])}
        estimator=model.steps[-1][1]
        vals=np.abs(estimator.coef_[0]) if hasattr(estimator,"coef_") else estimator.feature_importances_
        top=np.argsort(vals)[::-1][:8]
        entry["importance"]=[{"feature":str(X.columns[i]),"weight":round(float(vals[i]),5)} for i in top]
        entry["importance_type"]="Absolute standardized coefficient" if hasattr(estimator,"coef_") else "Impurity-based importance"
        report["models"].append(entry)
    return report
