# SpecQA corpus and benchmark

SpecQA uses N4950, the C++23 working draft. The
[corpus](../../data/processed/chunks.jsonl) contains 12,581 chunks from 2,387
text-bearing clauses. Chunks preserve clause and paragraph IDs, titles and
cross-references. The [reference graph](../../data/graph/spec_graph.json) also
contains heading-only sections. The GNN graph retains 4,427 directed references
between text-bearing clauses.

The [final benchmark](../../data/benchmark/spec_benchmark.jsonl) contains 200
queries and 251 distinct gold clauses across all queries. It includes the
original 49 query IDs, 70 added core-language questions and 81 library
questions. The difficulty labels are distributed as follows.

| Difficulty | Questions |
| --- | ---: |
| Single clause | 38 |
| Two clauses | 143 |
| Multi-hop | 19 |

Each line is a JSON object. `query_id` identifies a row. `query` and `code` are
the retrieval inputs, and `gold_clause_ids` supplies the clause-level labels
for evaluation. `gold_evidence` records supporting chunks. `difficulty`
stratifies the query folds. `expected_property`, `source` and `validation`
document the C++ behavior, source example and authoring checks.

Some added questions were constructed from citation-linked clause paths. This
is relevant when interpreting the connectivity analysis. See the
[review guide](QUERY_REVIEW_GUIDE.md) for annotation criteria and the
[pilot archive](../../experiments/pilot/README.md) for the original benchmark.
