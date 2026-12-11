# 49-query pilot

The pilot established why the benchmark needed broader clause coverage. The
49 questions cover only 11 distinct gold clauses, and the clause-popularity
prior reached 91.8% Complete Coverage@10.

| Saved material | Location |
| --- | --- |
| Inputs | [Pilot questions](../../data/benchmark/pilot.jsonl), [pinned corpus](artifacts/corpus_v1/chunks.jsonl) |
| Text retrieval and glossary | [Text runs](results/baseline/RESULTS.md), [glossary comparison](results/baseline/operator_gloss/RESULTS.md) |
| Graph expansion and GNN | [Graph expansion](results/graph_expansion/RESULTS.md), [GNN milestone](results/gnn/RESULTS.md) |
| Milestone notes | [Drafts and progress logs](notes/), [benchmark development notes](notes/benchmark_development.md) |

The [PyG environment setup](../../graph/specgraph_gnn/README.md) also supports
the pilot. To rerun its GNN evaluation, run from the repository root:

```sh
python experiments/pilot/run_gnn.py --output-dir experiments/reproductions/pilot_gnn
```

The pilot text wrapper is [run_preliminary.ps1](run_preliminary.ps1). It
passes the archived corpus and pilot questions explicitly.
[summarize_preliminary.py](summarize_preliminary.py) compares saved pilot text
runs. [run_milestone.py](run_milestone.py) reruns the original graph-expansion
study using its saved clause scores.
