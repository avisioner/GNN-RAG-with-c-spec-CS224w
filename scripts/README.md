# Repository utilities

Run commands from the repository root.

| Script | Purpose |
| --- | --- |
| [check_repository.py](check_repository.py) | Verify documentation links, saved rankings and input hashes without downloading models |
| [parse_core_spec.py](parse_core_spec.py) | Parse C++ draft HTML into clauses and paragraph chunks |
| [build_graph.py](build_graph.py) | Build references and parent edges from a chunk file |

Final retrieval experiments use the checked-in [SpecQA inputs](../data/README.md).
For a local graph rebuild, write to a separate output path:

```sh
python scripts/build_graph.py --input data/processed/chunks.jsonl --output experiments/reproductions/spec_graph.json
python scripts/check_repository.py
```

The parser's `--help` lists the available parsing and corpus refresh commands.
