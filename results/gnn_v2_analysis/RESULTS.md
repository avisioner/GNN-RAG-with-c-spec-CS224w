# SpecQA v2: baselines, architectures and where the graph helps

Generated 2026-12-08 04:45 UTC by `graph/specgraph_gnn/run_v2_analysis.py`.

200 queries, 2,387 text-bearing clauses (12,581 chunks), 4,427 directed references, 8,767 sibling pairs. Question-only input. Every method ranks all clauses; ties break by clause ID. Tables are macro means on a 0–100 scale. Coverage@10 requires every gold clause in the top ten.

- Trained rows use the full-corpus protocol of the published v2 run: the same five difficulty-stratified folds, model seeds [0, 1, 2], default `TrainConfig`, early stopping on the validation fold. Cells are means over seeds; ± is the standard deviation across seeds.
- Baselines use no training. Dense + GraphExp keeps the milestone defaults (seed_k=5, hops=1, lam=0.5).
- **Clause-popularity prior** ranks clauses by how often they are gold in the other four folds, ignoring the question.
- Sibling edges join text-bearing clauses that share a parent section. `+ sibling` models also get the degree feature computed over references and siblings; `MLP (sibling degree)` is their no-graph control.
- GraphSAGE and GAT ignore edge types and see the union of the listed relations.
- Intervals are 95% percentile bootstraps over queries (2,000 paired resamples, seed-averaged values).
- **Gold adjacency.** For each gold clause, take the undirected reference distance to the nearest other gold clause; the query's group is the largest such distance. *Gold adjacent* means every gold clause cites or is cited by another gold clause. The 151 added queries were written from one- and two-edge reference paths, so this group is large by construction.

## Main table

| Method | Cov@10 | R@5 | R@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 38.5 | 45.7 | 57.2 | 46.0 |
| Dense | 44.0 | 56.2 | 65.2 | 55.9 |
| Hybrid RRF 1:1 | 48.0 | 55.3 | 65.6 | 54.2 |
| Hybrid RRF 2:1 | 49.0 | 55.7 | 68.2 | 56.5 |
| Dense + GraphExp | 50.0 | 56.7 | 68.8 | 50.6 |
| Dense + GraphExp (+ sibling) | 47.0 | 55.1 | 66.6 | 54.2 |
| Clause-popularity prior | 20.0 | 15.8 | 22.7 | 15.7 |
| MLP | 53.8 ± 0.6 | 64.8 | 74.6 | 64.3 |
| R-GCN | 60.0 ± 1.5 | 67.7 | 77.8 | 65.5 |
| GraphSAGE | 59.0 ± 1.6 | 66.5 | 77.1 | 66.0 |
| GAT | 62.0 ± 0.4 | 67.2 | 78.0 | 66.7 |
| MLP (sibling degree) | 53.0 ± 1.1 | 63.7 | 73.5 | 63.4 |
| R-GCN + sibling | 62.3 ± 2.5 | 68.8 | 78.9 | 67.3 |
| GraphSAGE + sibling | 56.8 ± 0.2 | 65.3 | 75.6 | 65.9 |
| GAT + sibling | 59.2 ± 0.9 | 66.1 | 76.2 | 66.5 |
| R-GCN, 1 layer | 57.7 ± 1.3 | 67.6 | 76.3 | 65.7 |
| R-GCN, 3 layers | 59.3 ± 1.0 | 66.6 | 78.3 | 65.6 |

## Coverage@10 by benchmark slice and gold adjacency

| Method | All (n=200) | original 49 (n=49) | new core 70 (n=70) | library 81 (n=81) | single gold (n=38) | gold adjacent (n=95) | gold 2 hops apart (n=35) | gold farther apart (n=32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 38.5 | 38.8 | 55.7 | 23.5 | 89.5 | 30.5 | 22.9 | 18.8 |
| Dense | 44.0 | 61.2 | 50.0 | 28.4 | 97.4 | 38.9 | 20.0 | 21.9 |
| Hybrid RRF 1:1 | 48.0 | 59.2 | 58.6 | 32.1 | 97.4 | 42.1 | 31.4 | 25.0 |
| Hybrid RRF 2:1 | 49.0 | 59.2 | 58.6 | 34.6 | 97.4 | 44.2 | 28.6 | 28.1 |
| Dense + GraphExp | 50.0 | 63.3 | 55.7 | 37.0 | 97.4 | 50.5 | 25.7 | 18.8 |
| Dense + GraphExp (+ sibling) | 47.0 | 57.1 | 54.3 | 34.6 | 94.7 | 43.2 | 25.7 | 25.0 |
| Clause-popularity prior | 20.0 | 81.6 | 0.0 | 0.0 | 28.9 | 16.8 | 25.7 | 12.5 |
| MLP | 53.8 | 67.3 | 61.4 | 39.1 | 97.4 | 48.8 | 44.8 | 27.1 |
| R-GCN | 60.0 | 72.8 | 63.3 | 49.4 | 97.4 | 60.7 | 42.9 | 32.3 |
| GraphSAGE | 59.0 | 74.1 | 62.9 | 46.5 | 97.4 | 56.5 | 49.5 | 31.2 |
| GAT | 62.0 | 76.2 | 61.4 | 53.9 | 95.6 | 66.0 | 47.6 | 26.0 |
| MLP (sibling degree) | 53.0 | 64.6 | 57.6 | 42.0 | 95.6 | 46.7 | 35.2 | 40.6 |
| R-GCN + sibling | 62.3 | 81.6 | 60.5 | 52.3 | 94.7 | 62.1 | 47.6 | 40.6 |
| GraphSAGE + sibling | 56.8 | 72.8 | 60.0 | 44.4 | 94.7 | 51.2 | 46.7 | 39.6 |
| GAT + sibling | 59.2 | 72.8 | 58.6 | 51.4 | 94.7 | 56.5 | 45.7 | 39.6 |
| R-GCN, 1 layer | 57.7 | 72.8 | 60.5 | 46.1 | 94.7 | 57.2 | 41.9 | 32.3 |
| R-GCN, 3 layers | 59.3 | 72.1 | 62.9 | 48.6 | 96.5 | 61.4 | 40.0 | 30.2 |

## Paired differences

| Difference | Cov@10, all | R@10, all | Cov@10, gold adjacent (n=95) | Cov@10, other multi-gold (n=67) |
|---|---:|---:|---:|---:|
| Dense − BM25 | +5.5 [-1.0, +11.5] | +8.0 [+2.8, +12.7] | +8.4 [-1.1, +18.9] | +0.0 [-10.4, +10.4] |
| Dense + GraphExp − Dense | +6.0 [+2.5, +10.0] | +3.6 [+1.4, +5.8] | +11.6 [+5.3, +18.9] | +1.5 [-4.5, +7.5] |
| Dense + GraphExp (+ sibling) − Dense | +3.0 [-0.5, +6.5] | +1.3 [-1.0, +3.4] | +4.2 [+0.0, +9.5] | +4.5 [-3.0, +11.9] |
| MLP − Dense | +9.8 [+4.8, +14.8] | +9.4 [+6.0, +12.8] | +9.8 [+1.8, +17.5] | +15.4 [+5.0, +25.9] |
| R-GCN − Dense | +16.0 [+10.7, +21.7] | +12.5 [+8.9, +16.2] | +21.8 [+13.0, +30.2] | +16.9 [+6.5, +27.9] |
| R-GCN − Dense + GraphExp | +10.0 [+5.0, +15.2] | +8.9 [+5.7, +12.2] | +10.2 [+2.1, +18.2] | +15.4 [+7.0, +24.9] |
| R-GCN − Clause-popularity prior | +40.0 [+32.5, +47.5] | +55.1 [+48.8, +61.3] | +43.9 [+32.3, +54.7] | +18.4 [+5.5, +31.8] |
| R-GCN − MLP | +6.2 [+2.7, +9.7] | +3.1 [+1.2, +5.1] | +11.9 [+7.0, +17.2] | +1.5 [-6.0, +8.5] |
| GraphSAGE − MLP | +5.2 [+2.3, +8.0] | +2.4 [+0.8, +4.1] | +7.7 [+3.5, +12.6] | +4.5 [-1.0, +10.4] |
| GAT − MLP | +8.2 [+4.2, +12.2] | +3.3 [+1.0, +5.7] | +17.2 [+10.5, +24.2] | +1.0 [-5.5, +8.0] |
| R-GCN − GraphSAGE | +1.0 [-1.8, +3.7] | +0.7 [-0.7, +2.2] | +4.2 [+0.4, +8.8] | -3.0 [-9.0, +3.0] |
| R-GCN − GAT | -2.0 [-5.8, +1.8] | -0.2 [-2.3, +2.0] | -5.3 [-11.9, +1.1] | +0.5 [-6.5, +7.5] |
| MLP (sibling degree) − MLP | -0.8 [-4.2, +2.2] | -1.1 [-2.9, +0.4] | -2.1 [-6.3, +1.4] | +1.5 [-6.0, +9.0] |
| R-GCN + sibling − R-GCN | +2.3 [-0.5, +5.3] | +1.1 [-0.8, +2.9] | +1.4 [-3.2, +6.0] | +6.5 [+1.0, +12.4] |
| GraphSAGE + sibling − GraphSAGE | -2.2 [-5.7, +1.2] | -1.5 [-3.5, +0.3] | -5.3 [-10.5, -0.4] | +2.5 [-3.5, +9.0] |
| GAT + sibling − GAT | -2.8 [-6.8, +1.0] | -1.7 [-3.9, +0.3] | -9.5 [-16.1, -3.2] | +5.5 [-1.0, +12.4] |
| R-GCN + sibling − MLP (sibling degree) | +9.3 [+5.3, +13.5] | +5.4 [+3.2, +7.7] | +15.4 [+9.5, +21.4] | +6.5 [-2.0, +14.4] |
| GraphSAGE + sibling − MLP (sibling degree) | +3.8 [+1.3, +6.7] | +2.1 [+0.6, +3.8] | +4.6 [+0.7, +9.1] | +5.5 [+0.0, +11.4] |
| GAT + sibling − MLP (sibling degree) | +6.2 [+2.7, +10.3] | +2.7 [+0.6, +4.9] | +9.8 [+4.9, +15.4] | +5.0 [-2.5, +12.9] |
| R-GCN, 1 layer − R-GCN | -2.3 [-4.3, -0.5] | -1.4 [-3.2, -0.1] | -3.5 [-6.3, -1.1] | -0.5 [-4.0, +2.5] |
| R-GCN, 3 layers − R-GCN | -0.7 [-2.5, +1.2] | +0.5 [-0.6, +1.6] | +0.7 [-1.8, +3.5] | -2.5 [-6.0, +1.0] |
| R-GCN, 1 layer − MLP | +3.8 [+0.5, +7.3] | +1.7 [-0.6, +3.8] | +8.4 [+4.2, +13.3] | +1.0 [-6.5, +8.0] |
| R-GCN, 3 layers − MLP | +5.5 [+1.5, +9.5] | +3.6 [+1.4, +5.9] | +12.6 [+7.0, +18.6] | -1.0 [-9.5, +7.0] |

## Coverage@10 differences by slice

| Difference | original 49 (n=49) | new core 70 (n=70) | library 81 (n=81) |
|---|---:|---:|---:|
| Dense − BM25 | +22.4 [+10.2, +36.7] | -5.7 [-15.7, +4.3] | +4.9 [-3.7, +13.6] |
| Dense + GraphExp − Dense | +2.0 [+0.0, +6.1] | +5.7 [+1.4, +11.4] | +8.6 [+1.2, +16.0] |
| Dense + GraphExp (+ sibling) − Dense | -4.1 [-10.2, +0.0] | +4.3 [-1.4, +10.0] | +6.2 [+0.0, +12.3] |
| MLP − Dense | +6.1 [-4.8, +17.7] | +11.4 [+5.2, +18.6] | +10.7 [+1.6, +19.8] |
| R-GCN − Dense | +11.6 [-0.0, +23.1] | +13.3 [+5.7, +21.4] | +21.0 [+11.1, +30.9] |
| R-GCN − Dense + GraphExp | +9.5 [-1.4, +21.1] | +7.6 [+0.5, +14.8] | +12.3 [+4.1, +21.4] |
| R-GCN − Clause-popularity prior | -8.8 [-23.8, +6.8] | +63.3 [+51.9, +73.8] | +49.4 [+38.7, +58.8] |
| R-GCN − MLP | +5.4 [-3.4, +15.0] | +1.9 [-2.9, +6.7] | +10.3 [+5.3, +15.2] |
| GraphSAGE − MLP | +6.8 [-0.0, +14.3] | +1.4 [-1.9, +5.2] | +7.4 [+2.9, +12.3] |
| GAT − MLP | +8.8 [+0.7, +18.4] | -0.0 [-5.2, +5.7] | +14.8 [+7.8, +22.6] |
| R-GCN − GraphSAGE | -1.4 [-8.2, +4.8] | +0.5 [-3.3, +4.3] | +2.9 [-1.6, +7.8] |
| R-GCN − GAT | -3.4 [-12.9, +6.1] | +1.9 [-3.8, +7.6] | -4.5 [-11.1, +1.6] |
| MLP (sibling degree) − MLP | -2.7 [-10.2, +4.8] | -3.8 [-7.6, -1.0] | +2.9 [-2.9, +8.6] |
| R-GCN + sibling − R-GCN | +8.8 [+2.0, +16.3] | -2.9 [-7.6, +2.4] | +2.9 [-0.8, +6.6] |
| GraphSAGE + sibling − GraphSAGE | -1.4 [-9.5, +7.5] | -2.9 [-7.1, +0.5] | -2.1 [-7.4, +3.7] |
| GAT + sibling − GAT | -3.4 [-12.9, +5.4] | -2.9 [-8.1, +1.4] | -2.5 [-9.5, +4.1] |
| R-GCN + sibling − MLP (sibling degree) | +17.0 [+8.2, +25.9] | +2.9 [-2.4, +8.6] | +10.3 [+3.7, +17.3] |
| GraphSAGE + sibling − MLP (sibling degree) | +8.2 [+0.7, +16.3] | +2.4 [-1.0, +6.2] | +2.5 [-0.8, +6.2] |
| GAT + sibling − MLP (sibling degree) | +8.2 [+2.0, +15.6] | +1.0 [-3.8, +5.7] | +9.5 [+2.9, +16.9] |
| R-GCN, 1 layer − R-GCN | +0.0 [-4.1, +3.4] | -2.9 [-6.7, +0.5] | -3.3 [-6.2, -0.8] |
| R-GCN, 3 layers − R-GCN | -0.7 [-5.4, +4.1] | -0.5 [-2.4, +1.4] | -0.8 [-3.3, +1.6] |
| R-GCN, 1 layer − MLP | +5.4 [-2.7, +14.3] | -1.0 [-7.1, +4.8] | +7.0 [+3.3, +11.1] |
| R-GCN, 3 layers − MLP | +4.8 [-5.5, +15.6] | +1.4 [-4.3, +7.1] | +9.5 [+4.1, +15.2] |

## Published holdout and rewiring runs, split by slice and gold adjacency

Coverage@10 differences recomputed from `results/gnn_v2_holdout_ablations/per_query.csv` (seed-averaged, rewired graphs pooled). No new fits.

| Queries | n | Clause holdout: R-GCN − MLP | Full corpus: R-GCN − MLP | Full corpus: R-GCN − rewired R-GCN | Full corpus: R-GCN − R-GCN without degree |
|---|---:|---:|---:|---:|---:|
| All | 200 | +3.3 [-0.3, +6.8] | +4.8 [+1.2, +8.7] | +3.1 [-0.0, +6.1] | +3.3 [+0.3, +6.7] |
| original 49 | 49 | -0.0 [-8.2, +8.8] | +3.4 [-5.4, +12.9] | -1.2 [-8.0, +4.9] | +6.1 [-0.7, +13.6] |
| new core 70 | 70 | -1.0 [-5.7, +3.8] | +2.4 [-3.8, +8.1] | +3.2 [-1.3, +8.4] | +3.8 [-0.0, +8.6] |
| library 81 | 81 | +9.1 [+3.7, +14.8] | +7.8 [+3.3, +12.8] | +5.6 [+1.2, +10.3] | +1.2 [-4.1, +7.0] |
| single gold | 38 | -1.8 [-4.4, +0.0] | +0.0 [+0.0, +0.0] | +0.2 [+0.0, +0.5] | +0.0 [+0.0, +0.0] |
| gold adjacent | 95 | +9.1 [+4.2, +14.7] | +10.2 [+4.9, +15.8] | +8.3 [+3.6, +13.9] | +6.7 [+0.7, +13.0] |
| gold 2 hops apart | 35 | -2.9 [-13.3, +6.7] | -4.8 [-18.1, +6.7] | -4.0 [-13.5, +4.0] | +4.8 [+0.0, +12.4] |
| gold farther apart | 32 | -1.0 [-12.5, +10.4] | +5.2 [-2.1, +14.6] | -1.0 [-5.8, +4.2] | -4.2 [-10.4, +1.0] |

## Reproduction of the published full-corpus runs

| Model | Published Cov@10 | This run Cov@10 |
|---|---:|---:|
| MLP | 54.00 | 53.83 |
| R-GCN | 58.83 | 60.00 |

## Early stopping and cost

| Model | Validation R@5 at best epoch | Best epoch (mean, range) | Seconds per fit (mean) |
|---|---:|---:|---:|
| MLP | 66.6 | 13 (7–31) | 7 |
| R-GCN | 70.3 | 17 (5–47) | 19 |
| GraphSAGE | 68.6 | 14 (2–27) | 8 |
| GAT | 70.9 | 26 (10–63) | 95 |
| MLP (sibling degree) | 66.1 | 17 (7–38) | 9 |
| R-GCN + sibling | 72.1 | 24 (5–45) | 29 |
| GraphSAGE + sibling | 68.6 | 18 (2–40) | 16 |
| GAT + sibling | 69.3 | 20 (10–46) | 152 |
| R-GCN, 1 layer | 69.6 | 16 (6–29) | 11 |
| R-GCN, 3 layers | 69.5 | 14 (4–29) | 27 |

## Graph and query groups

- `refs+sibling`: relations ['references (fwd)', 'references (rev)', 'sibling (both)']; 26,388 directed edges.
- `refs only`: relations ['references (fwd)', 'references (rev)']; 8,854 directed edges.

| Slice | single gold | gold adjacent | gold 2 hops apart | gold farther apart |
|---|---:|---:|---:|---:|
| original 49 | 15 | 17 | 10 | 7 |
| new core 70 | 18 | 31 | 14 | 7 |
| library 81 | 5 | 47 | 11 | 18 |

See run_config.json for inputs, versions and per-fit early stopping. See per_query.csv for metrics and top-ten rankings for every query, method and model seed.
