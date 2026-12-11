# Compiler Pass/Fail Evaluation via Spec-Grounded Test Generation

This pipeline compares downstream C++23 test generation and compiler pass/fail
outcomes across retrieval methods (`R-GCN`, `MLP`, `hybrid_rrf`, `dense`, `bm25`,
plus optional `oracle` and `no_rag` controls) using the saved SpecQA v2 rankings in
[results/gnn_v2_holdout_ablations/per_query.csv](../../results/gnn_v2_holdout_ablations/per_query.csv)
(and optional `ranked_results.jsonl` from `retrieval_baselines.py` via `--baseline-rankings`),
clause texts in [data/processed/chunks.jsonl](../../data/processed/chunks.jsonl),
and ground-truth benchmark items in
[data/benchmark/spec_benchmark_v2.jsonl](../../data/benchmark/spec_benchmark_v2.jsonl).

## Protocol

For each query and retrieval method:

1. The benchmark's ground-truth `code` and `expected_property` are withheld.
2. The LLM receives only the natural-language `query` and the `Top-k` retrieved
   N4950 specification excerpts.
3. The LLM outputs:
   - `expected_compile_result` (`pass` or `fail`),
   - a minimal self-contained C++23 test snippet (`code`) exercising the query.
4. The pipeline compiles `code` with `/usr/bin/clang++ -std=c++23 -fsyntax-only -pedantic-errors -Werror=macro-redefined`.
5. Each method is scored on:
   - **Compile match rate:** generated snippet's compiler `pass`/`fail` matches ground truth.
   - **Pred match rate:** LLM's predicted `pass`/`fail` matches ground truth.
   - **Self-consistency:** generated snippet's compiler result matches the LLM's own prediction.
   - **Strict pass/fail accuracy:** both the LLM prediction and the compiled test match ground truth.

## Quick Start

Verify the pipeline offline (using the deterministic `mock` backend + real `clang++` compilation):

```shell
python3 -m unittest experiments/test_generation/test_run_pipeline.py -v
```

### Reproducible Open-Weights Run (No Credentials Required)

Default `--backend ollama` uses open-weights `qwen2.5-coder:7b` locally with `temperature=0` and `seed=0`.

1. **Install Ollama:**
   - macOS (Homebrew): `brew install ollama` (or download the app from <https://ollama.com/download>)
   - Linux: `curl -fsSL https://ollama.com/install.sh | sh`
2. **Start the local server** (if the desktop app / systemd service isn't already running):
   ```shell
   ollama serve
   ```
3. **Pull the pinned open-weights model** (~4.7 GB; or use `qwen2.5-coder:3b` on lighter machines) **and run the pipeline** in another terminal:

```shell
ollama pull qwen2.5-coder:7b
python3 experiments/test_generation/run_pipeline.py \
  --backend ollama \
  --model qwen2.5-coder:7b \
  --experiment holdout \
  --seed 0 \
  --methods R-GCN,MLP,hybrid_rrf \
  --top-k 5 \
  --subset disagree
```

By default `--baseline-rankings` loads `results/baseline_v2/question_only/ranked_results.jsonl` if present, and falls back to [results/gnn_v2_analysis/per_query.csv](../../results/gnn_v2_analysis/per_query.csv) (`bm25`, `dense`, and `hybrid_rrf` from `Hybrid RRF 2:1`). Set `OLLAMA_HOST` if Ollama is running on a non-default port or host (defaults to `http://localhost:11434`).

### Speed & Parallelization Tips
- **Prompt deduplication:** Identical `(query_id, top_k)` prompts shared across methods are evaluated once and reused automatically.
- **Parallel workers (`--workers`):** Use `--workers 4` or `8` for API backends (`claude-cli`, `openai`, `anthropic`), or with `OLLAMA_NUM_PARALLEL=2` / `4` on Ollama (especially on multi-GPU servers).
- **Smaller / faster runs:** Use `--subset disagree` (19 queries for `R-GCN,MLP`; 35 for `R-GCN,MLP,hybrid_rrf` at `top_k=5`), `--max-clause-chars 1200` (halves prompt prefill time), or `--model qwen2.5-coder:3b`.

### Alternative Backends (`claude-cli`, `openai`, `anthropic`)

```shell
python3 experiments/test_generation/run_pipeline.py --backend claude-cli --model sonnet --subset disagree
OPENAI_API_KEY=... python3 experiments/test_generation/run_pipeline.py --backend openai --model gpt-4.1-mini --subset disagree
ANTHROPIC_API_KEY=... python3 experiments/test_generation/run_pipeline.py --backend anthropic --model claude-sonnet-4-5 --subset disagree
```

Outputs are written incrementally (with prompt-hash caching for safe resume) to
`results/test_generation/` (or `--output-dir`): `generations.jsonl`,
`per_query_comparison.csv`, `summary.json`, and `RESULTS.md`.
Saved results from the 35-query `qwen2.5-coder:3b` disagreement run are in
[results/test_generation/RESULTS.md](../../results/test_generation/RESULTS.md).
