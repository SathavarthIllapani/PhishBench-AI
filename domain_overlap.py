"""Phase 15: offline registrable-domain and bounded lexical near-duplicate audit."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from functools import lru_cache
import gzip
import hashlib
import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit
from cross_dataset import FEATURE_NAMES, clean, read_input
from duplicate_aware import hash_features
from phishbench.benchmark import metrics, models

PSL_PATH = Path(__file__).parent / "phishbench/resources/public_suffix_list.dat.gz"
MIN_LENGTH, MAX_LENGTH, ANCHOR, MAX_BUCKET = 32, 256, 16, 128
PROTOCOLS = ("exact-host", "registrable", "registrable-near", "registrable-near-feature")


def ascii_host(host):
    return str(host).rstrip(".").lower().encode("idna").decode("ascii")


class SuffixList:
    """PSL longest matching exact/wildcard rule; exceptions take priority."""
    def __init__(self, lines):
        self.exact, self.wild, self.exceptions = set(), set(), set()
        for line in lines:
            rule = line.split("//", 1)[0].strip()
            if not rule:
                continue
            if rule.startswith("!"):
                self.exceptions.add(ascii_host(rule[1:]))
            elif rule.startswith("*."):
                self.wild.add(ascii_host(rule[2:]))
            else:
                self.exact.add(ascii_host(rule))

    @lru_cache(maxsize=500_000)
    def key(self, host):
        host = ascii_host(host)
        try:
            return "ip:" + ipaddress.ip_address(host).compressed, "ip"
        except ValueError:
            pass
        labels = host.split(".")
        if not all(labels):
            return "host:" + host, "unknown"
        best = 0
        for i in range(len(labels)):
            suffix = ".".join(labels[i:])
            if suffix in self.exceptions:
                best = len(labels) - i - 1
                break
            if suffix in self.exact:
                best = max(best, len(labels) - i)
            if i > 0 and suffix in self.wild:
                best = max(best, len(labels) - i + 1)
        # Unknown suffixes, single-label hosts and public suffixes themselves
        # stay exact instead of being assigned to a guessed registrable domain.
        if best == 0:
            return "host:" + host, "unknown"
        if len(labels) <= best:
            return "host:" + host, "suffix-only"
        return "domain:" + ".".join(labels[-best-1:]), "registrable"


def load_psl(path=PSL_PATH):
    raw = Path(path).read_bytes()
    psl = SuffixList(gzip.decompress(raw).decode("utf-8").splitlines())
    return psl, {"compressed_sha256": hashlib.sha256(raw).hexdigest(),
                 "exact_rules": len(psl.exact), "wildcard_rules": len(psl.wild),
                 "exception_rules": len(psl.exceptions),
                 "private_rules_included": True,
                 "source": "Bundled offline PSL snapshot; original publication date unknown."}


class UnionFind:
    def __init__(self, size):
        self.parent = np.arange(size, dtype=np.int64)
        self.size = np.ones(size, dtype=np.int64)

    def find(self, a):
        a = int(a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = int(self.parent[a])
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]

    def group_keys(self, keys):
        first = {}
        for i, key in enumerate(keys):
            if key in first:
                self.union(i, first[key])
            else:
                first[key] = i

    def codes(self):
        roots = np.fromiter((self.find(i) for i in range(len(self.parent))), dtype=np.int64)
        return pd.factorize(roots, sort=False)[0]


def payload(raw):
    """Host-independent path/query, case-sensitive, no fragment or decoding."""
    try:
        url = str(raw)
        p = urlsplit(url if "://" in url else "//" + url)
        v = p.path + ("?" + p.query if p.query else "")
    except ValueError:
        return None
    # Narrow screen: excludes homepages and short generic paths.
    if MIN_LENGTH <= len(v) <= MAX_LENGTH and sum(c.isalnum() for c in v) >= 12:
        return v
    return None


def one_edit(a, b):
    """True for Levenshtein distance at most one (insertion/deletion/substitution)."""
    if abs(len(a)-len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i+1:]


def near_edges(urls, max_bucket=MAX_BUCKET):
    """Exact eligible payload groups plus distance-one pairs in unsaturated anchors.

    Each distinct eligible string is represented by its first row. If two strings
    differ by one edit, their first or last 16 characters agree (length >=32).
    Oversized buckets are skipped for one-edit comparisons, never for exact
    payload matches. Counts expose incomplete coverage. No labels are consulted.
    """
    if max_bucket < 2:
        raise ValueError("max_bucket must be >= 2")
    first, exact, multiplicity = {}, [], Counter()
    eligible = 0
    for i, raw in enumerate(urls):
        v = payload(raw)
        if v is None:
            continue
        eligible += 1
        multiplicity[v] += 1
        if v in first:
            exact.append((i, first[v]))
        else:
            first[v] = i
    buckets = defaultdict(list)
    for v in first:
        buckets[(0, v[:ANCHOR])].append(v)
        buckets[(1, v[-ANCHOR:])].append(v)
    approximate = set()
    saturated = set()
    skipped_buckets, checked = 0, 0
    for bucket in buckets.values():
        if len(bucket) > max_bucket:
            skipped_buckets += 1
            saturated.update(bucket)
            continue
        # Avoid testing unrelated lengths; pairs may be checked in both anchors.
        by_length = defaultdict(list)
        for v in bucket:
            by_length[len(v)].append(v)
        for n, same in by_length.items():
            for i, a in enumerate(same):
                for b in same[i+1:] + by_length.get(n+1, []):
                    checked += 1
                    if one_edit(a, b):
                        approximate.add(tuple(sorted((first[a], first[b]))))
    edges = exact + sorted(approximate)
    return edges, {
        "eligible_rows": eligible, "ineligible_rows": len(urls)-eligible,
        "distinct_eligible_payloads": len(first), "exact_payload_links": len(exact),
        "one_edit_links": len(approximate), "anchor_buckets": len(buckets),
        "skipped_oversized_buckets": skipped_buckets,
        "distinct_payloads_touching_skipped_bucket": len(saturated),
        "rows_touching_skipped_bucket": sum(multiplicity[v] for v in saturated),
        "candidate_checks_including_repeated_anchors": checked,
        "minimum_payload_length": MIN_LENGTH, "maximum_payload_length": MAX_LENGTH,
        "anchor_characters": ANCHOR, "max_distinct_payloads_per_bucket": max_bucket,
    }


def grouping(data, psl, max_bucket=MAX_BUCKET):
    hosts = data.domain.tolist()
    keys_status = [psl.key(h) for h in hosts]
    keys = [k for k, _ in keys_status]
    statuses = Counter(s for _, s in keys_status)
    edges, audit = near_edges(data.url.tolist(), max_bucket)
    uf = UnionFind(len(data))
    uf.group_keys(hosts)
    codes = {"exact-host": uf.codes()}
    uf.group_keys(keys)
    codes["registrable"] = uf.codes()
    for a, b in edges:
        uf.union(a, b)
    codes["registrable-near"] = uf.codes()
    hashes = hash_features(data[list(FEATURE_NAMES)].astype(float)).to_numpy()
    uf.group_keys(hashes)
    codes["registrable-near-feature"] = uf.codes()
    return codes, keys, edges, hashes, {"domain_status_rows": dict(statuses), **audit}


def partition_summary(labels, groups, train, test, hosts, keys, hashes, edges):
    train, test = np.asarray(train), np.asarray(test)
    mark = np.zeros(len(labels), dtype=np.int8)
    mark[train], mark[test] = 1, 2
    shared = set(groups[train]) & set(groups[test])
    if shared:
        raise RuntimeError("Component overlap invariant failed")
    return {
        "train_rows": len(train), "test_rows": len(test),
        "train_phishing": int(labels[train].sum()), "test_phishing": int(labels[test].sum()),
        "train_legitimate": int((1-labels[train]).sum()), "test_legitimate": int((1-labels[test]).sum()),
        "shared_exact_hosts": len(set(hosts[i] for i in train) & set(hosts[i] for i in test)),
        "shared_registrable_keys": len(set(keys[i] for i in train) & set(keys[i] for i in test)),
        "test_rows_matching_train_feature_fingerprint": int(np.isin(hashes[test], hashes[train]).sum()),
        "cross_partition_detected_near_links": int(sum(mark[a]*mark[b] == 2 for a,b in edges)),
        "shared_components": len(shared),
    }


def run_audit(A, B, psl, seed=42, max_bucket=MAX_BUCKET, benchmark=False):
    data = pd.concat([A, B], ignore_index=True)
    labels = data.label.to_numpy()
    hosts = data.domain.tolist()
    codes, keys, edges, hashes, near = grouping(data, psl, max_bucket)
    X = data[list(FEATURE_NAMES)].astype(float)
    left, right = np.arange(len(A)), np.arange(len(A),len(data))
    near["detected_links_between_original_collections"] = sum((a<len(A)) != (b<len(A)) for a,b in edges)
    protocols = {}
    for name in PROTOCOLS:
        g = codes[name]
        sizes = np.bincount(g)
        result = {"components": len(sizes), "largest_component_rows": int(sizes.max()),
                  "directions": [], "within_combined": None}
        # Illustrative within-combined grouped split; not comparable to Phase 3.
        if len(sizes) >= 2:
            tr, te = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(X, groups=g))
            result["within_combined"] = partition_summary(labels,g,tr,te,hosts,keys,hashes,edges)
        for source,target,direction in [(left,right,"PhiUSIIL → URL-Phish"),(right,left,"URL-Phish → PhiUSIIL")]:
            train = source[~np.isin(g[source],g[target])]
            summary = partition_summary(labels,g,train,target,hosts,keys,hashes,edges)
            summary.update({"direction": direction, "original_source_rows":len(source),
                            "source_rows_removed":len(source)-len(train), "models": []})
            if summary["shared_exact_hosts"] or (name != "exact-host" and summary["shared_registrable_keys"]):
                raise RuntimeError("Domain separation invariant failed")
            if name in PROTOCOLS[2:] and summary["cross_partition_detected_near_links"]:
                raise RuntimeError("Near-link separation invariant failed")
            if name == PROTOCOLS[3] and summary["test_rows_matching_train_feature_fingerprint"]:
                raise RuntimeError("Feature separation invariant failed")
            if len(np.unique(labels[train])) != 2:
                summary["fit_status"] = "infeasible: retained source lacks both classes"
            elif benchmark and name in PROTOCOLS[1:]:
                summary["fit_status"] = "two fixed baseline models"
                for model_name, model in models(seed):
                    if not model_name.endswith("baseline"):
                        continue
                    model.fit(X.iloc[train],labels[train])
                    prob = model.predict_proba(X.iloc[target])[:,1]
                    summary["models"].append({"name":model_name,**metrics(labels[target],prob>=.5,prob)})
                    print(" ",model_name,"F1",summary["models"][-1]["f1"],flush=True)
            else:
                summary["fit_status"] = "audit only"
            result["directions"].append(summary)
            print(name,direction,"retained",len(train),"near links",summary["cross_partition_detected_near_links"],flush=True)
        protocols[name] = result
    return {"near_duplicate_audit":near,"protocols":protocols}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phiusiil",required=True,type=Path)
    p.add_argument("--urlphish",required=True,type=Path)
    p.add_argument("--output",type=Path,default=Path("results/domain_overlap.json"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-bucket",type=int,default=MAX_BUCKET)
    p.add_argument("--benchmark",action="store_true",help="Optional: fit LR/RF baseline in new protocols")
    args=p.parse_args()
    a,ha=read_input(args.phiusiil,"URL"); b,hb=read_input(args.urlphish,"url")
    A,aa=clean(a,"URL",0); B,bb=clean(b,"url",1)
    psl,meta=load_psl()
    result=run_audit(A,B,psl,args.seed,args.max_bucket,args.benchmark)
    report={"schema_version":"domain-overlap-v1","seed":args.seed,"psl":meta,
            "features":list(FEATURE_NAMES),"versions":{"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},"datasets":{"phiusiil":{**aa,"input_sha256":ha},
            "urlphish":{**bb,"input_sha256":hb}},"benchmark_requested":args.benchmark,
            "limitations":["PSL snapshot includes private suffixes but may be stale; unclassified hosts remain exact.",
            "Near links are defined only for eligible host-independent path/query strings, including exact payload equality and edit distance at most one; this is not page-content similarity or a phishing-campaign identifier.",
            "Oversized candidate buckets are skipped for approximate matching; zero crossing means zero detected links only.",
            "Transitive grouping may merge unrelated records; exact coarse numeric fingerprints are not website identity. Shared domain/feature evidence within either collection can connect source rows indirectly to target components.",
            "Near-link counts count representative graph edges, not all possible pairs; changing the split changes these counts. The combined split is illustrative and not class- or row-stratified.",
            "Target covariates influence component construction; target labels are used only for reporting and evaluation; these are previously inspected datasets."],
            **result}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Saved",args.output,flush=True)


if __name__ == "__main__":
    main()
