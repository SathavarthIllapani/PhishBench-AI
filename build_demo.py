"""Build a self-contained report using aggregate Phase 6 counts only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def extract(report):
    models = report["experiments"]["url_only"]["models"]
    rows = {}
    for name, entry in models.items():
        if name not in [f"{model} · {group}" for model in ("Random forest", "Logistic regression")
                        for group in ("baseline", "weighted")]:
            raise ValueError("Unexpected model name")
        groups = {}
        for key in ("matched", "unmatched"):
            item = entry["by_feature_match"][key]
            c = {k: item["confusion"][k] for k in ("tp", "fn", "fp", "tn")}
            if not all(type(v) is int and v >= 0 for v in c.values()):
                raise ValueError("Invalid counts")
            if sum(c.values()) != item["rows"] or c["tp"] + c["fn"] != item["phishing"]:
                raise ValueError("Inconsistent denominators")
            if not 0 < item["phishing"] < item["rows"]:
                raise ValueError("Both classes required")
            groups[key] = c
        if any(sum(g[k] for g in groups.values()) != v for k,v in entry["confusion"].items()):
            raise ValueError("Groups do not reproduce the complete test set")
        rows[name] = groups
    if len(rows) != 4:
        raise ValueError("Four configurations required")
    return rows


def main():
    report = json.loads((ROOT/"results/shortcuts.json").read_text())
    rows = extract(report)
    template = (ROOT/"demo/template.html").read_text()
    html = template.replace("__COUNTS__", json.dumps(rows)).replace("__SEED__", str(int(report["seed"])))
    (ROOT/"demo/PhishBench-Lab.html").write_text(html)


if __name__ == "__main__":
    main()
