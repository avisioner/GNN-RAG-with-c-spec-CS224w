# Final SpecQA results

All runs here use the 200-question SpecQA benchmark and the full N4950 corpus
at inference. See the [combined comparison](../RESULTS.md) for the report metrics.

| Evaluation | Saved report and outputs | Reproduce |
| --- | --- | --- |
| Text retrieval | [Metrics, configurations and ranked results](baseline/RESULTS.md) | [Text baseline commands](../baseline/specgraph_baselines/README.md) |
| Unseen clauses, degree and rewiring | [Report](gnn_holdout_ablations/RESULTS.md), [per-query rankings](gnn_holdout_ablations/per_query.csv), [configuration](gnn_holdout_ablations/run_config.json) | [Holdout runner](../graph/specgraph_gnn/README.md) |
| Architectures, sibling edges, depth and connectivity | [Report](gnn_architectures/RESULTS.md), [per-query rankings](gnn_architectures/per_query.csv), [configuration](gnn_architectures/run_config.json) | [Architecture runner](../graph/specgraph_gnn/README.md) |

Saved configurations and snapshots record the original execution paths. Use
the reproduction guides for current commands and input paths.

The [downstream C++23 test generation experiment](../experiments/test_generation/README.md)
has its own saved compiler pass/fail results.
