"""BM25 and dense clause scores for arbitrary query text, with Erica's functions.

Same settings as graph/specgraph_graph/clause_scores.py (which produced the saved
benchmark scores): `document_text` for chunks, `lexical_tokens(·, "content")`
for BM25, BGE-small with the BGE query prefix, normalized embeddings. This adds
the mean-over-chunks dense score, which needs the per-chunk matrix.

`benchmark_scores()` re-scores the 49 benchmark questions this way
and requires an exact match with experiments/pilot/artifacts/scores/question_scores.json.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from gnn_common import CACHE_DIR, GRAPH_MODULE_DIR, config_hash, corpus_clauses, erica, load_benchmark, load_corpus_v1

import clause_scores  # noqa: E402  (Aaron's Oct 30 module, on sys.path via gnn_common)

LEXICAL_MODE = clause_scores.LEXICAL_MODE
MODEL_NAME = erica.DEFAULT_EMBEDDING
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


class Scorer:
    """Holds the BM25 index and chunk embeddings; scores lists of query strings."""

    def __init__(self, threads: int = 4, *, chunks: list[dict[str, Any]] | None = None,
                 revision: str | None = None) -> None:
        """Prepare normalized chunk embeddings and lexical tokens in clause order."""
        self.chunks = load_corpus_v1() if chunks is None else chunks
        self.clauses = corpus_clauses(self.chunks)
        self.chunk_clause = np.array([c["clause_id"] for c in self.chunks])
        texts = [erica.document_text(c) for c in self.chunks]
        self.tokens = [erica.lexical_tokens(t, LEXICAL_MODE) for t in texts]

        os.environ.setdefault("HF_HOME", str(GRAPH_MODULE_DIR.parents[1] / "baseline" / ".cache" / "huggingface"))
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch
        torch.set_num_threads(threads)
        from sentence_transformers import SentenceTransformer
        hub_dir = os.environ.get("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
        self.model = SentenceTransformer(MODEL_NAME, revision=revision, cache_folder=hub_dir)
        self.doc_vecs = self.model.encode_document(texts, normalize_embeddings=True, show_progress_bar=False)
        order = np.argsort(self.chunk_clause, kind="stable")
        self.chunk_clause = self.chunk_clause[order]
        self.doc_vecs = self.doc_vecs[order]
        self.tokens = [self.tokens[i] for i in order]

    def encode_queries(self, qtexts: list[str]) -> np.ndarray:
        """Encode question text with the retrieval prompt and unit-length vectors."""
        return self.model.encode_query(qtexts, prompt=BGE_PREFIX, normalize_embeddings=True, show_progress_bar=False)

    def score(self, qtexts: list[str], *, exclude_clauses: set[str] | None = None,
              query_vecs: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Score the retained clauses in sorted order, fitting BM25 on their chunks only."""
        kept = np.flatnonzero(~np.isin(self.chunk_clause, sorted(exclude_clauses or ())))
        if not len(kept):
            raise ValueError("Scoring requires at least one retained clause")
        clauses = self.chunk_clause[kept]
        starts = np.r_[0, np.flatnonzero(clauses[1:] != clauses[:-1]) + 1]
        counts = np.diff(np.r_[starts, len(kept)])
        if query_vecs is None:
            query_vecs = self.encode_queries(qtexts)
        chunk_dense = query_vecs @ self.doc_vecs[kept].T
        dense_max = np.maximum.reduceat(chunk_dense, starts, axis=1)
        dense_mean = np.add.reduceat(chunk_dense.astype(np.float64), starts, axis=1) / counts
        bm25 = erica.BM25([self.tokens[i] for i in kept])
        bm25_max = np.stack([np.maximum.reduceat(bm25.get_scores(erica.lexical_tokens(t, LEXICAL_MODE)), starts)
                             for t in qtexts])
        return {"dense_max": dense_max, "dense_mean": dense_mean, "bm25_max": bm25_max}


_SCORER: Scorer | None = None


def get_scorer() -> Scorer:
    """Initialize the v1 scorer on first use and reuse it in this process."""
    global _SCORER
    if _SCORER is None:
        _SCORER = Scorer()
    return _SCORER


def cached_scores(qtexts: list[str], tag: str) -> dict[str, np.ndarray]:
    """Score `qtexts`, caching the arrays under experiments/pilot/results/gnn/cache/."""
    key = config_hash({"tag": tag, "texts": qtexts, "model": MODEL_NAME, "lexical": LEXICAL_MODE,
                       "prefix": BGE_PREFIX, "v": 1})
    path = CACHE_DIR / f"scores_{tag}_{key}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    out = get_scorer().score(qtexts)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def benchmark_scores() -> dict[str, Any]:
    """Question-only scores for the 49 benchmark queries, checked against the saved file."""
    queries = load_benchmark()
    texts = [erica.query_text(q, clause_scores.QUERY_MODE) for q in queries]
    out = cached_scores(texts, "benchmark")
    saved = clause_scores.load_scores()
    if saved["query_ids"] != [q["query_id"] for q in queries]:
        raise ValueError("Saved question_scores.json is in a different query order")
    # Saved file is rounded to 7 (dense) / 6 (bm25) decimals.
    if not (np.abs(out["dense_max"] - saved["dense"]).max() < 1e-6
            and np.abs(out["bm25_max"] - saved["bm25"]).max() < 1e-5):
        raise ValueError("Re-scored benchmark does not match experiments/pilot/artifacts/scores/question_scores.json")
    return out


if __name__ == "__main__":
    s = benchmark_scores()
    print("benchmark re-scoring matches question_scores.json:", {k: v.shape for k, v in s.items()})
