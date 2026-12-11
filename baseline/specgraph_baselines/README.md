# Text retrieval baselines

BM25, BGE-small Dense retrieval, clause-level weighted reciprocal rank fusion
(RRF), and optional MiniLM cross-encoder reranking. See the
[saved text results](../../results/baseline/RESULTS.md).

## Setup

Run from the repository root with Python 3.12.

```powershell
python -m venv baseline/.venv
& baseline/.venv/Scripts/Activate.ps1
python -m pip install -r baseline/specgraph_baselines/requirements-preliminary-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

In Bash, activate with `source baseline/.venv/bin/activate`. Reuse an existing
environment if available. BM25-only runs need only the Python standard library.

## Reproduce the final SpecQA text runs

The CLI defaults to the 200-question SpecQA benchmark and full corpus.
The following Bash commands run from the repository root. The shared arguments
pin the BGE revision, export graph node mappings and report metrics at k = 5,
10 and 50. The code condition additionally pins MiniLM for the cross-encoder.

```bash
base=baseline/specgraph_baselines
out=experiments/reproductions/baseline
export HF_HOME=baseline/.cache/huggingface
common=(--graph data/graph/spec_graph.json --top-k 5 10 50 --candidate-k 50)
dense=(--lexical-mode content --embedding-revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

python "$base/retrieval_baselines.py" "${common[@]}" "${dense[@]}" --query-mode question --dense-weight 2 --output-dir "$out/question_only"
python "$base/retrieval_baselines.py" "${common[@]}" "${dense[@]}" --query-mode query_code --rerank --reranker-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --output-dir "$out/query_code"
python "$base/retrieval_baselines.py" "${common[@]}" "${dense[@]}" --query-mode query_code --query-transform operator_gloss --dense-weight 2 --output-dir "$out/operator_gloss"
python "$base/retrieval_baselines.py" "${common[@]}" --methods bm25 --query-mode query_code --lexical-mode raw --output-dir "$out/bm25_raw"
python "$base/replay_fusion.py" --source "$out/question_only" --output-dir "$out/fusion_question_only"
python "$base/replay_fusion.py" --source "$out/query_code" --output-dir "$out/fusion_query_code"
```

The replay commands combine the saved BM25 and Dense clause rankings at
Dense:BM25 weights of 1:1, 2:1 and 3:1. The report's 51.0% complete coverage
comes from question-only Hybrid RRF at 3:1. Each run saves the configuration,
rankings with representative evidence chunks, and aggregate metrics.

For a quick check with no model downloads, run question-only BM25:

```sh
python baseline/specgraph_baselines/retrieval_baselines.py --methods bm25 --query-mode question --lexical-mode content --top-k 5 10 50 --output-dir experiments/reproductions/bm25
```

See the [pilot archive](../../experiments/pilot/README.md) for the separate
49-query runs.
