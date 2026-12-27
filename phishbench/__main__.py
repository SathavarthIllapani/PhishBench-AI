import argparse,json
from pathlib import Path
import pandas as pd
from .benchmark import run,demo_data,SEED

def main():
    parser=argparse.ArgumentParser(description="Offline model comparison for defensive research.")
    parser.add_argument("--csv",type=Path,help="Local labelled numeric-feature CSV. Omit for synthetic demo.")
    parser.add_argument("--label",default="label")
    parser.add_argument("--phishing-value",default="1")
    parser.add_argument("--split",choices=["auto","random","group","source"],default=None)
    parser.add_argument("--holdout")
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--output",type=Path,default=Path("results/experiment.json"))
    args=parser.parse_args()
    synthetic=args.csv is None
    df=demo_data(seed=args.seed) if synthetic else pd.read_csv(args.csv,low_memory=False)
    report=run(df,label_column=args.label,phishing_value=args.phishing_value,
               mode=args.split or ("source" if synthetic else "auto"),holdout=args.holdout,
               seed=args.seed,dataset_name="Synthetic demonstration" if synthetic else args.csv.name,synthetic=synthetic)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["split_detail"])
    print(f"{report['train']['rows']} train / {report['test']['rows']} test")
    for m in report["models"]:
        print(f"{m['name']:<38} F1 {m['f1']:.3f} | recall {m['recall']:.3f} | FPR {m['false_positive_rate']:.3f}")
    print(f"Saved {args.output}")

if __name__=="__main__":
    main()
