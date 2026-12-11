# PyG clause reranker

## Reproduce the report experiments

Set up the [baseline Python environment](../../baseline/specgraph_baselines/README.md)
with Python 3.12. Activate it from the repository root and install PyG and the
test runner.

```sh
python -m pip install torch-geometric==2.8.1 pytest
python -m pytest graph/specgraph_gnn/tests graph/specgraph_graph/tests -q
```

Activation is `baseline/.venv/Scripts/Activate.ps1` in PowerShell or
`source baseline/.venv/bin/activate` in Bash. The tests use local inputs and
require no downloaded models.

```sh
python graph/specgraph_gnn/run_holdout.py
python graph/specgraph_gnn/run_architectures.py --holdout-rankings experiments/reproductions/gnn_holdout_ablations/per_query.csv
```

Both commands default to separate output directories under
`experiments/reproductions/`. The architecture runner reads the saved holdout
rankings if `--holdout-rankings` is omitted.

The first run encodes the corpus with a pinned BGE-small revision. The default
model cache is `baseline/.cache/huggingface/hub`. Set `HF_HUB_OFFLINE=1`
if the revision is already cached. Runners write `RESULTS.md`,
`per_query.csv` and `run_config.json`. Reusing the same output directory
reuses cached features and predictions in its `.cache/` directory.

| Entry point | Protocol | Saved report |
| --- | --- | --- |
| [run_holdout.py](run_holdout.py) | Unseen-clause holdout, explicit degree ablation and degree-preserving rewiring | [Holdout and ablations](../../results/gnn_holdout_ablations/RESULTS.md) |
| [run_architectures.py](run_architectures.py) | Full-corpus comparison of architecture, sibling edges, R-GCN depth and graph expansion | [Architecture analysis](../../results/gnn_architectures/RESULTS.md) |

## From inputs to ranked clauses

1. [followup_data.py](followup_data.py) loads the [SpecQA corpus, graph and benchmark](../../data/README.md).
   [splits.py](splits.py) assigns five difficulty-stratified query folds and
   defines three model seeds. For test fold `f`, fold `(f + 1) % 5` selects
   the early-stopping checkpoint and the other three folds train the model.
2. [scoring.py](scoring.py) encodes the questions and pools per-chunk dense
   similarity and BM25 into clause score matrices. [features.py](features.py)
   converts these matrices into `float32[queries, clauses, features]`. The seven
   columns are normalized dense max, dense mean and BM25 max, dense and BM25
   reciprocal ranks, a dense top-five flag, and standardized log degree.
3. [features.py](features.py) also builds PyG `edge_index[2, E]` and
   `edge_type[E]`. R-GCN distinguishes forward and reverse citations, plus
   bidirectional sibling edges in the sibling condition. GraphSAGE and GAT
   use the edge list without relation IDs.
4. [models.py](models.py) projects node features and applies the selected
   propagation layers. Its head sees the original features and every hidden
   representation, producing one logit per clause. The MLP applies the same
   head after node-wise linear layers. Listwise softmax averages the negative
   log probability of the gold clauses for each query.
5. [train.py](train.py) picks the checkpoint by validation Recall@5. For
   R-GCN batches, a receiver-normalized sparse matrix per relation is reused
   across queries. GraphSAGE and GAT use a disjoint union with offset node IDs,
   so each query can pass messages only within its own graph. The runners
   sort logits into rankings and save per-query metrics.

## What the protocols hold out

In the unseen-clause experiment, every gold clause required by a test query is
removed from the fit graph and the BM25 fitting corpus. Training and validation
queries with any gold clause in that set are dropped. The test fold uses full
corpus features and the full reference graph. The model can score the restored
nodes because its weights operate on features and relations shared across clauses.

The full-corpus experiments keep all clauses available in every fold.
The degree ablation drops the final feature column.
[rewire.py](rewire.py) generates five comparison graphs that preserve each
clause's in-degree, out-degree and unique-neighbor count, changing which
clauses exchange messages while keeping the degree feature fixed.
