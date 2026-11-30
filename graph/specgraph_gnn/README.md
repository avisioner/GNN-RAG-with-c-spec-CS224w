# GNN reranking experiments

The SpecQA v2 experiments evaluate held-out clauses and ablate the explicit
degree feature and citation topology. The runner loads the benchmark, corpus
and reference graph from `data/` and ranks all 2,387 text-bearing clauses.
[SpecQA v2 results](../../results/gnn_v2_holdout_ablations/RESULTS.md)

The original milestone uses its saved v1 inputs and runs through `run_gnn.py`.
[GNN milestone results](../../results/gnn_milestone/RESULTS.md)

Use the [baseline Python environment](../../baseline/specgraph_baselines/README.md)
with PyTorch Geometric 2.8.1 installed. Run from the repository root with the
environment activated.

```shell
python -m pip install torch-geometric==2.8.1
python graph/specgraph_gnn/run_followup.py --workers 6
python -m pytest graph/specgraph_gnn/tests graph/specgraph_graph/tests -q
```

The first run encodes the corpus with the pinned BGE-small revision. Set
`HF_HUB_OFFLINE=1` if the snapshot is cached. The default model cache is
`baseline/.cache/huggingface/hub`. The runner saves results, split membership and
per-query top-ten rankings under `results/gnn_v2_holdout_ablations/`. Use
`--output-dir` to save a reproduction in another directory. Reusable features
and model predictions are cached locally in `.cache/` inside the output directory.

Both protocols use five difficulty-stratified query folds and three model seeds.
The holdout model fits on an induced graph after removing every clause required
by the fold's test queries. It uses the full reference graph at inference. The
ablation models use the full corpus and include five independently rewired
graphs that preserve every clause's incoming, outgoing and unique-neighbor
counts.
