# Phase 15 — Related-domain and near-duplicate overlap audit

## Plain-language idea

Imagine the exam contains questions from the same family as the study material, even when their names differ. Earlier PhishBench rules separate exact hosts, but two subdomains can belong to the same registrable domain. Different URLs may also have very similar paths. This phase tests what happens when we separate these connections together. The goal is an honest evaluation, not necessarily a higher score.

## Protocol

- Use the same cleaned PhiUSIIL (235,370 records) and URL-Phish V2 (115,231 records) and ten recomputed URL measurements as Phase 4. All processing is offline.
- Bundle a fixed Public Suffix List snapshot (ICANN and PRIVATE entries, with wildcard and exception rules). E.g., two subdomains of `example.co.uk` share a registrable domain, while independent tenants under a listed private suffix such as `github.io` stay separate. The snapshot is not refreshed at runtime; IP addresses and unknown or suffix-only hosts remain exact.
- Define a deliberately narrow near-duplicate rule: extract the case-sensitive host-independent raw path and query (no fragment or decoding); only consider lengths 32–256 with at least 12 alphanumeric characters. Link exact eligible payloads and payloads with Levenshtein distance at most one. These links do not establish that two pages are the same.
- Compare candidates sharing a first or last 16-character anchor; with the minimum length, a distance-one pair has at least one unchanged anchor. Exact payload groups are always linked. Skip approximate comparisons in buckets with over 128 distinct payloads, reporting coverage. The graph stores representative edges rather than every pair.
- Build nested connected-component groups across both datasets, without labels: exact host; add registrable domain; add detected near links; add exact ten-feature fingerprints. If a source component contains any target record, exclude the entire source component. Keep all cleaned target records fixed. This is a target-covariate-informed audit, not a blind prospective test.
- Also report an illustrative group-shuffle split of the combined data, with test size 25% of **groups**, not necessarily rows. Compare overlap diagnostics, not predictive metrics across different test sets.
- Optional benchmark: fit fixed baseline logistic regression and random forest in the three new external protocols. No target labels are used for fitting or threshold selection; seed 42 and threshold 0.5. If an exclusion leaves fewer than two source classes, record the infeasibility rather than fit.

## Audit findings

All rows are from the two historical datasets; both directions retain their full target collections.

| Protocol | PhiUSIIL source retained | URL-Phish source retained | Largest component (combined rows) |
|---|---:|---:|---:|
| Exact host | 226,364 | 103,478 | 1,817 |
| Registrable domain | 211,357 | 93,244 | 3,192 |
| Registrable + detected near links | 209,529 | 93,034 | 3,851 |
| Registrable + near + fingerprints | 19,819 | 8,998 | 313,620 |

The Phase 4 host-only counts are reproduced. Compared with exact-host exclusion, registrable grouping removes an additional 15,007 and 10,234 source rows, respectively. Adding detected near links removes a further 1,828 and 210 source rows. There were zero detected representative near links directly between the original collections under this narrow rule; the additional reduction is indirect, through links within either collection combined with shared registrable domains.

Only 18,761 of 350,601 rows (5.35%) have eligible path/query strings. There are 2,819 representative exact-payload links and 733 distinct one-edit links. Nine saturated buckets were skipped for approximate comparisons; 2,461 eligible rows touch at least one of them. Zero detected near links cross the near-aware splits, but the restricted coverage prevents a claim of zero near-duplicates overall.

In the illustrative exact-host combined split, 3,187 registrable keys and 968 detected near links crossed the boundary despite zero exact-host overlap. In the registrable + near split, neither registrable keys nor detected near links crossed. The fingerprint protocol additionally eliminated exact numeric-feature overlap. These held-out sets differ, so overlap counts are descriptive.

The strictest protocol creates a giant component of 313,620 rows (89.45% of the combined data). Its illustrative 25%-of-groups split holds out only 8,958 rows, about 2.55% of all records. PhiUSIIL retains only 673 legitimate training records versus 19,146 phishing; URL-Phish retains 6,166 legitimate and 2,832 phishing. This is strong evidence that transitive equality of coarse feature vectors can severely alter training support and class balance. It does not prove actual duplicate websites or that the strictest protocol is the best deployment simulation.

## External baseline experiments

All 12 fits completed. Values below are percentages; FPR is the proportion of legitimate target rows falsely flagged. The best F1 is chosen retrospectively from the two baseline models only, not a source-selected champion.

| Source → target | Protocol | LR F1 | RF F1 | Best F1 model FPR |
|---|---|---:|---:|---:|
| PhiUSIIL → URL-Phish | Registrable | 26.431 | 26.161 | 92.010 |
| PhiUSIIL → URL-Phish | Registrable + near | 26.427 | 26.161 | 92.010 |
| PhiUSIIL → URL-Phish | Registrable + near + feature | 28.658 | 26.147 | 81.239 |
| URL-Phish → PhiUSIIL | Registrable | 44.110 | 57.045 | 0.100 |
| URL-Phish → PhiUSIIL | Registrable + near | 44.136 | 57.263 | 0.125 |
| URL-Phish → PhiUSIIL | Registrable + near + feature | 51.990 | 56.820 | 0.371 |

These results reinforce the asymmetry: in the forward direction, even the best-F1 model falsely flags most legitimate websites; in reverse, the baseline random forest misses approximately 60% of phishing websites. The source changes sharply between protocols, so differences are descriptive, not effects of removing leakage alone. No new independent target was used.

## Interpretation and limitations

- **Pros:** label-independent grouping, explicit private/public suffix rules, reproducible snapshot and bounded near-duplicate screening; fixed external targets; aggregate-only report; no DNS, network visits, or raw URLs written.
- **Cons:** the lexical rule covers a small fraction of all records, may group unrelated sites with common paths, misses semantic/page-content and many lexical similarities; old PSL snapshot and unknown suffixes limit domain separation; saturated buckets are incompletely screened. Component transitivity may chain unrelated records. Strict fingerprints make the sample very selective.
- **Next:** preregister a protocol before evaluating an independent third dataset. Compare a broader, validated candidate method and disjoint domain groups; avoid picking a grouping rule or model from target scores. Do not claim the new grouping is a proven method for all phishing campaigns.

## Reproduce

From the repository root, with existing dependencies installed:

```bash
python domain_overlap.py \
  --phiusiil "$HOME/Downloads/phiusiil+phishing+url+dataset.zip" \
  --urlphish "$HOME/Downloads/Dataset.csv" \
  --benchmark --output results/domain_overlap_local.json

python -m unittest discover -s tests -v
```

Omit `--benchmark` for a faster aggregate-only audit. The optional benchmark trains twelve fits across the three new protocols and two directions when feasible. See `--help` for options. The report records input hashes, snapshot digest, feature schema, coverage, partition counts, and software versions. Use URL-Phish V2; do not commit the raw dataset. See [aggregate report](results/domain_overlap.json).
