# GNN follow-up on SpecQA v2

Five difficulty-stratified folds on 200 queries, with 2,387 text-bearing clauses (12,581 chunks) and 4,427 directed references. R-GCN uses forward and reverse references as separate relations. Both models use question-only BGE-small and BM25 features. The MLP also receives the degree feature wherever the corresponding full R-GCN does.

Tables report macro means on a 0–100 scale. Coverage@10 requires every gold clause in the top ten. Paired differences are in points. The 95% percentile intervals use 2,000 paired query resamples after averaging model seeds and, for the pooled rewired condition, graph seeds. These intervals describe variation across the benchmark queries conditional on the fitted models and folds. Related queries can share gold clauses.

## Unseen clauses

For each test fold, the held-out set is the union of its gold clauses. The induced training and validation graph excludes those clauses and their incident edges. Candidate sets, BM25 indexes, degree and query features for training and early stopping are computed on the retained corpus. Training and validation queries with any held-out gold clause are dropped. At inference all clauses and their real references are restored, and the test queries are ranked over the full corpus. Each test query requires only held-out gold clauses. The text encoder is frozen.

| Model | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| MLP | 54.33 | 64.39 | 74.22 | 63.56 |
| R-GCN | 57.67 | 66.83 | 76.17 | 63.94 |

| Paired difference | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| R-GCN − MLP | +3.33 [-0.33, +6.83] | +2.44 [+0.31, +4.61] | +1.94 [-0.31, +4.28] | +0.38 [-1.32, +2.03] |

### Original benchmark slice (49 queries)

| Model | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| MLP | 67.35 | 74.49 | 84.47 | 73.29 |
| R-GCN | 67.35 | 72.56 | 84.24 | 72.48 |

| Paired difference | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| R-GCN − MLP | -0.00 [-8.16, +8.84] | -1.93 [-5.44, +1.02] | -0.23 [-4.42, +4.20] | -0.81 [-4.17, +2.35] |

### Added v2 queries (151 queries)

| Model | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| MLP | 50.11 | 61.11 | 70.90 | 60.40 |
| R-GCN | 54.53 | 64.97 | 73.55 | 61.17 |

| Paired difference | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| R-GCN − MLP | +4.42 [+0.66, +8.39] | +3.86 [+1.25, +6.59] | +2.65 [+0.11, +5.52] | +0.77 [-1.33, +2.72] |

| Fold | Held-out clauses | Retained train clauses | Train queries | Validation queries | Test queries |
|---:|---:|---:|---:|---:|---:|
| 0 | 61 | 2326 | 84/120 | 29/40 | 40 |
| 1 | 64 | 2323 | 82/120 | 24/40 | 40 |
| 2 | 57 | 2330 | 86/120 | 27/40 | 40 |
| 3 | 70 | 2317 | 77/120 | 29/40 | 40 |
| 4 | 65 | 2322 | 82/120 | 26/40 | 40 |

## Degree and topology ablations

These fits use the same query folds with the full corpus throughout. The no-degree model omits the standardized log-degree input column and uses the real graph. Each rewired model is trained, validated and tested on its own randomized graph. Swaps preserve every clause's incoming, outgoing and unique-neighbor counts, giving all rewired models exactly the real graph's degree input. The graph randomization swaps one-way links and mutually linked pairs in separate passes.

| Model | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| MLP | 54.00 | 64.89 | 74.72 | 64.33 |
| R-GCN | 58.83 | 67.19 | 77.33 | 65.05 |
| R-GCN without degree | 55.50 | 65.11 | 75.25 | 62.54 |
| Mean rewired R-GCN | 55.73 | 65.32 | 74.81 | 64.18 |
| Rewired R-GCN (graph 101) | 56.50 | 65.53 | 75.00 | 64.73 |
| Rewired R-GCN (graph 102) | 55.50 | 65.64 | 74.61 | 64.01 |
| Rewired R-GCN (graph 103) | 56.00 | 64.97 | 75.03 | 64.22 |
| Rewired R-GCN (graph 104) | 55.33 | 65.06 | 74.75 | 63.83 |
| Rewired R-GCN (graph 105) | 55.33 | 65.39 | 74.64 | 64.09 |

| Paired difference | Coverage@10 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| R-GCN − MLP | +4.83 [+1.16, +8.67] | +2.31 [+0.25, +4.47] | +2.61 [+0.67, +4.69] | +0.72 [-0.95, +2.43] |
| R-GCN − R-GCN without degree | +3.33 [+0.33, +6.67] | +2.08 [+0.14, +4.14] | +2.08 [+0.17, +4.08] | +2.51 [+0.92, +4.20] |
| R-GCN − Mean rewired R-GCN | +3.10 [-0.00, +6.13] | +1.88 [+0.09, +3.81] | +2.53 [+0.79, +4.41] | +0.88 [-0.63, +2.43] |

| Graph seed | Directed references retained | Unique neighbor pairs retained |
|---:|---:|---:|
| 101 | 103/4,427 (2.3%) | 108/4,154 (2.6%) |
| 102 | 105/4,427 (2.4%) | 115/4,154 (2.8%) |
| 103 | 99/4,427 (2.2%) | 118/4,154 (2.8%) |
| 104 | 122/4,427 (2.8%) | 122/4,154 (2.9%) |
| 105 | 122/4,427 (2.8%) | 119/4,154 (2.9%) |

Degree inputs and graph degree sequences are checked for exact equality before training.

See run_config.json for split membership, seeds, input hashes and graph audits. See per_query.csv for metrics and top-ten rankings for every query and model seed.
