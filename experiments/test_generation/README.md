# Downstream C++23 test generation

This exploratory experiment compares compiler pass/fail outcomes of generated
tests for different retrieval methods on SpecQA. The primary repository
evaluation is [clause retrieval](../../results/README.md).

The generator receives the natural-language question and retrieved excerpts.
The benchmark code and expected property stay out of the prompt. It predicts
whether the construct should compile and generates a minimal C++23 snippet.
Clang checks the snippet with `-std=c++23 -fsyntax-only -pedantic-errors
-Werror=macro-redefined`. Strict pass/fail accuracy requires both the prediction
and compilation outcome to match the benchmark's expected compile result.
This metric measures compile outcomes. Runtime behavior and test semantics
are outside this experiment's scoring protocol.

## Inputs and outputs

- [SpecQA questions](../../data/benchmark/spec_benchmark.jsonl) and
  [N4950 chunks](../../data/processed/chunks.jsonl)
- [Saved unseen-clause rankings](../../results/gnn_holdout_ablations/per_query.csv)
  for R-GCN and MLP, and [question-only text rankings](../../results/baseline/question_only/ranked_results.jsonl)
  for BM25, Dense and Hybrid RRF 2:1
- [Saved 35-query run](results/RESULTS.md), with
  [generations](results/generations.jsonl), [per-query comparison](results/per_query_comparison.csv)
  and [summary](results/summary.json)

## Rerun the saved configuration

Install Python 3.12, Clang with C++23 support and Ollama. Make sure
`clang++` is on PATH or pass its path via `--compilers`.
Start Ollama and pull `qwen2.5-coder:3b`. Run from the repository root:

```sh
ollama pull qwen2.5-coder:3b
python experiments/test_generation/run_pipeline.py --backend ollama --model qwen2.5-coder:3b --experiment holdout --seed 0 --methods R-GCN,MLP,hybrid_rrf --top-k 5 --subset disagree --max-clause-chars 800
```

The saved run used Apple Clang 17. Other Clang and local model builds can
produce different outcomes. Fresh outputs default to
`experiments/reproductions/test_generation/`. The same directory can resume
a run using the prompt cache. Use `--output-dir` for independent runs.

## Verify without an LLM

```sh
python -m unittest experiments/test_generation/test_run_pipeline.py -v
```

Compiler-dependent tests use deterministic mock generations and require
`clang++`. The other tests run without a compiler or an LLM. Use `--help`
for alternative backends, subsets and optional controls.

## Code layout

| Module | Responsibility |
| --- | --- |
| [run_pipeline.py](run_pipeline.py) | CLI, input selection, prompt construction and resumable execution |
| [generation_backends.py](generation_backends.py) | Response schema, model calls and output parsing |
| [compiler_evaluation.py](compiler_evaluation.py) | Syntax-only compilation, metrics and paired reports |
