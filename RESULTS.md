# Final results on SpecQA

The evaluation covers 200 queries and 2,387 C++23 N4950 clauses represented by
12,581 chunks. The text baselines and graph models use the same benchmark and
corpus. Metrics are macro averages on a 0–100 scale. Coverage@10 is the share
of queries with every gold clause in the top ten.

| Evaluation | Model | Recall@5 | Recall@10 | Coverage@10 | nDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Text retrieval, question only | BM25 | 45.67 | 57.25 | 38.50 | 46.02 |
| Text retrieval, question only | BGE-small Dense | 56.17 | 65.25 | 44.00 | 55.93 |
| Text retrieval, question only | Hybrid RRF (Dense:BM25 3:1) | 57.00 | 69.33 | 51.00 | 56.94 |
| Text retrieval, question + code | Hybrid RRF (1:1) + MiniLM | 54.50 | 66.75 | 43.50 | 53.85 |
| Text retrieval, question + code + operator glossary | Hybrid RRF (2:1) | 54.25 | 67.75 | 44.50 | 54.00 |
| Unseen clauses | MLP | 64.39 | 74.22 | 54.33 | 63.56 |
| Unseen clauses | R-GCN | 66.83 | 76.17 | 57.67 | 63.94 |
| Graph expansion, question only | Dense + GraphExp | 56.7 | 68.8 | 50.0 | 50.6 |
| Full corpus | MLP | 64.8 | 74.6 | 53.8 | 64.3 |
| Full corpus | R-GCN | 67.7 | 77.8 | 60.0 | 65.5 |
| Full corpus | GraphSAGE | 66.5 | 77.1 | 59.0 | 66.0 |
| Full corpus | GAT | 67.2 | 78.0 | 62.0 | 66.7 |
| Full corpus | **R-GCN + sibling edges** | **68.8** | **78.9** | **62.3** | **67.3** |

MLP and R-GCN use question-only retrieval features and five query folds. In the
unseen-clause setting, each fold excludes its test queries' gold clauses from
training and validation, then restores the full corpus at inference.

The full-corpus rows use the latest architecture evaluation averaged across
three seeds. On unseen clauses, R-GCN improves Recall@10 over MLP by 1.94
percentage points (95% paired bootstrap interval [−0.31, 4.28]).

See the [results index](results/README.md) for saved rankings, run configurations
and reproduction commands.
