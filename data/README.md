# SpecQA inputs

| File | Contents |
| --- | --- |
| [benchmark/spec_benchmark.jsonl](benchmark/spec_benchmark.jsonl) | Final benchmark with 200 questions and 251 distinct gold clauses |
| [processed/chunks.jsonl](processed/chunks.jsonl) | 12,581 text chunks from 2,387 C++23 N4950 clauses |
| [graph/spec_graph.json](graph/spec_graph.json) | Draft hierarchy and directed clause references |
| [benchmark/pilot.jsonl](benchmark/pilot.jsonl) | Frozen 49-question pilot used by the archived experiments |

The final benchmark already includes the original 49 query IDs and 151 added
queries. Use the final file directly for the report experiments.

A chunk has a `chunk_id` and a `clause_id`. A query's `gold_clause_ids` match
clause IDs, while raw graph edges use node IDs. The GNN loader maps endpoints
to clause IDs and keeps references between text-bearing clauses. Sorted clause
IDs align features, edges, gold masks and model scores.

See the [benchmark notes](../docs/dataset/query_gen.md) for the schema and
[annotation guide](../docs/dataset/QUERY_REVIEW_GUIDE.md) for evidence review.
