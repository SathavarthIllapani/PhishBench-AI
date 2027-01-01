"""Optional, offline reliability diagrams from the saved aggregate report."""
import argparse
import json
from pathlib import Path


def plot(report, output, model_name="XGBoost · weighted"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype":"none","font.family":"DejaVu Sans"})
    fig, axes=plt.subplots(2,2,figsize=(10.8,9),sharex=True,sharey=True)
    for ax, evaluation in zip(axes.flat,report["evaluations"]):
        model=next(m for m in evaluation["models"] if m["name"]==model_name)
        ax.plot([0,1],[0,1],linestyle="--",color="#778397",linewidth=1.1,label="Perfect calibration")
        for key,color,marker,label in (("raw","#2454a6","o","Raw"),("calibrated","#b74724","s","Source-calibrated")):
            if model[key] is None:
                continue
            bins=[b for b in model[key]["reliability_bins"] if b["rows"]]
            total=sum(b["rows"] for b in bins)
            ax.scatter([b["mean_probability"] for b in bins],
                       [b["observed_phishing_rate"] for b in bins],
                       s=[18+120*b["rows"]/total for b in bins],
                       marker=marker,facecolors="none",edgecolors=color,linewidths=1.8,label=label)
        ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],
               title=f'{evaluation["source"]} → {evaluation["target"]}\n{evaluation["protocol"]}')
        ax.set_aspect("equal")
        ax.grid(alpha=.18)
    fig.subplots_adjust(top=.85,bottom=.14,left=.10,right=.96,wspace=.20,hspace=.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5,.015), ncols=3, frameon=False, fontsize=10)
    fig.supxlabel("Mean predicted phishing probability in bin",y=.062)
    fig.supylabel("Observed phishing fraction in bin",x=.025)
    fig.suptitle(f"Cross-dataset reliability · {model_name}\nLarger marks represent bins containing more target records",fontsize=14,fontweight="semibold")
    fig.savefig(output)
    plt.close(fig)
    if Path(output).suffix.lower() == ".svg":
        path=Path(output)
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=Path("results/calibration.json"))
    p.add_argument("--output",type=Path,default=Path("results/calibration_reliability.svg"))
    p.add_argument("--model",default="XGBoost · weighted")
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    plot(report,a.output,a.model)


if __name__=="__main__":
    main()
