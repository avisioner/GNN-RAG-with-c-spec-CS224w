# Clause graphs and graph expansion

`clause_graph.py` defines clause ordering and adjacency. `graph_expand.py`
implements the fixed score propagation used for Dense + GraphExp.
`evaluate.py` contains the shared clause metrics and paired bootstrap.
Use the [final architecture runner](../specgraph_gnn/README.md) to reproduce
the graph-expansion baseline reported on SpecQA.

## Pilot utilities

[The pilot runner](../../experiments/pilot/run_milestone.py) reruns the earlier graph-expansion study with the archived
82-clause corpus, score cache and text rankings. Its outputs belong to the
[pilot archive](../../experiments/pilot/README.md).

```sh
python -m pytest graph/specgraph_graph/tests -q
```
