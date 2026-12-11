# Text retrieval baselines on SpecQA

This run evaluates all 200 queries from the benchmark updated in commit
02de045 against 12,581 N4950 chunks spanning 2,387 text-bearing clauses.
The benchmark has 38 single-clause, 143 two-clause, and 19 multi-hop queries.
The benchmark, corpus, and graph hashes match the [GNN experiments](../gnn_holdout_ablations/RESULTS.md).

Metrics are macro averages on a 0–100 scale over distinct clauses. Coverage
requires retrieving every gold clause. Hybrid RRF uses 50 candidates per
branch and a rank constant of 60. Ratios are Dense:BM25. BM25 uses content
preprocessing except in the raw BM25 row.

| Input | Method | Recall@5 | Recall@10 | Coverage@10 | nDCG@10 | Recall@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Question only | BM25 | 45.67 | 57.25 | 38.50 | 46.02 | 74.92 |
| Question only | BGE-small Dense | 56.17 | 65.25 | 44.00 | 55.93 | 81.08 |
| Question only | Hybrid RRF 1:1 | 55.33 | 65.58 | 48.00 | 54.21 | 84.92 |
| Question only | Hybrid RRF 2:1 | 55.67 | 68.17 | 49.00 | 56.49 | 81.08 |
| Question only | Hybrid RRF 3:1 | 57.00 | 69.33 | 51.00 | 56.94 | 81.08 |
| Question + code | Raw BM25 | 30.42 | 37.58 | 23.50 | 28.00 | 53.92 |
| Question + code | BM25 | 37.58 | 44.50 | 28.00 | 36.19 | 66.33 |
| Question + code | BGE-small Dense | 56.25 | 65.00 | 44.00 | 54.87 | 82.33 |
| Question + code | Hybrid RRF 1:1 | 51.92 | 65.42 | 42.00 | 51.71 | 83.25 |
| Question + code | Hybrid RRF 2:1 | 53.58 | 66.67 | 43.50 | 52.93 | 82.33 |
| Question + code | Hybrid RRF 3:1 | 55.83 | 67.00 | 45.00 | 53.92 | 82.33 |
| Question + code | Hybrid 1:1 + MiniLM cross-encoder | 54.50 | 66.75 | 43.50 | 53.85 | 83.25 |
| Question + code + operator glossary | BM25 | 37.33 | 45.33 | 27.50 | 36.16 | 66.67 |
| Question + code + operator glossary | BGE-small Dense | 56.83 | 66.75 | 46.50 | 55.36 | 82.58 |
| Question + code + operator glossary | Hybrid RRF 2:1 | 54.25 | 67.75 | 44.50 | 54.00 | 82.58 |

- Highest Recall@10 was **69.33%** (Question only, Hybrid RRF 3:1).
- Highest complete coverage@10 was **51.00%** (Question only, Hybrid RRF 3:1).
- Adding the operator glossary to Hybrid 2:1 moved Recall@10 from 66.67% to 67.75% and coverage@10 from 43.50% to 44.50%.
- On question + code, the MiniLM cross-encoder moved Recall@10 from 65.42% to 66.75% on the same Hybrid 1:1 candidates.

## Run artifacts

| Input | Metrics and breakdowns | Rankings and evidence | Configuration |
| --- | --- | --- | --- |
| Question only | [Metrics](question_only/metrics.json) | [Top 50](question_only/ranked_results.jsonl) | [Config](question_only/run_config.json) |
| Question + code | [Metrics](query_code/metrics.json) | [Top 50](query_code/ranked_results.jsonl) | [Config](query_code/run_config.json) |
| Question + code + operator glossary | [Metrics](operator_gloss/metrics.json) | [Top 50](operator_gloss/ranked_results.jsonl) | [Config](operator_gloss/run_config.json) |
| Question + code, raw BM25 | [Metrics](bm25_raw/metrics.json) | [Top 50](bm25_raw/ranked_results.jsonl) | [Config](bm25_raw/run_config.json) |

The [question-only grid](fusion_question_only/metrics.json) and
[question + code grid](fusion_query_code/metrics.json) replay the three
fusion weights from the saved BM25 and Dense candidate lists. Replay uses
the strongest branch contribution to pick evidence for fused clauses.

Dense uses the pinned BGE-small revision in the configs and the original BGE
query instruction. MiniLM uses cached revision
233902d25c440f23af6f7d6e94d2946bac0bee0a.
BGE's 512-token limit truncates 479 of 12,581 documents.
Truncated queries by input were question only 0, question + code 0, question + code + operator glossary 0.
Each direct run includes exact query inputs, a corpus manifest, a data audit,
and source snapshots. The saved rankings were checked for all 200 query IDs,
input hashes, distinct clauses, evidence mappings, and aggregate metrics.

The [pilot baseline results](../../experiments/pilot/results/baseline/RESULTS.md) used a 49-query benchmark and a
smaller corpus. Comparisons across releases include changes to both inputs.
