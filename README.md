# SpecGraph-RAG

SpecGraph-RAG retrieves evidence clauses from the C++23 draft N4950 for
questions about language and library behavior. SpecQA contains 200 labeled
queries over 2,387 text-bearing clauses. Each clause can have multiple text
chunks, but evaluation ranks distinct clause IDs against the annotated evidence.

## Start here

| Goal | Entry point |
| --- | --- |
| Read the final comparison | [SpecQA results](RESULTS.md) |
| Understand or reproduce the PyG experiments | [GNN implementation and commands](graph/specgraph_gnn/README.md) |
| Inspect final configurations and saved rankings | [Results index](results/README.md) |
| Review the benchmark and annotation process | [Project documentation](docs/README.md) |

## How retrieval uses the graph

1. BM25 and BGE-small score text chunks. Their scores are pooled by clause.
2. The GNN receives query-specific score and rank features for every clause.
   R-GCN passes messages over citations with separate weights for each
   direction. The full-corpus study also compares GraphSAGE, GAT and sibling
   edges between clauses in the same section.
3. A listwise objective trains the model to rank the query's evidence clauses
   higher. An edge-free MLP provides a control with the same input features and
   scoring head.

The unseen-clause study removes each test fold's gold clauses from the graph and
scoring corpus used for training and validation, then restores the full graph
for inference. The full-corpus study keeps every clause available and holds
out queries. Both report clause-level recall, complete coverage and nDCG.

## Quick start

Run commands from the repository root. With Python 3.12 and no model
downloads, check the final inputs and the repository's saved artifacts:

```sh
python baseline/specgraph_baselines/retrieval_baselines.py --query-mode question --dry-run
python scripts/check_repository.py
```

For GNN training, follow the [environment setup and reproduction steps](graph/specgraph_gnn/README.md).
For lexical retrieval or dense baselines, see the [text retrieval guide](baseline/specgraph_baselines/README.md).

## Repository map

| Path | Contents |
| --- | --- |
| [graph/specgraph_gnn/](graph/specgraph_gnn/README.md) | Node features, PyG models, training and experiment runners |
| [graph/specgraph_graph/](graph/specgraph_graph/README.md) | Shared clause-graph and GraphExp implementation |
| [baseline/specgraph_baselines/](baseline/specgraph_baselines/README.md) | BM25, Dense, weighted RRF and optional cross-encoder reranking |
| [experiments/](experiments/README.md) | Archived experiments and local reproductions |
| [data/](data/README.md) | Final corpus, reference graph and benchmark inputs |
| [results/](results/README.md) | Reports, configurations, metrics and rankings |
| [scripts/](scripts/README.md) | C++ draft parsing, graph construction and repository checks |

The final benchmark is `data/benchmark/spec_benchmark.jsonl`. New runs write
to `experiments/reproductions/` by default.
