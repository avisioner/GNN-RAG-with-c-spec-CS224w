"""Inputs and clause-disjoint splits for the SpecQA GNN experiments."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gnn_common import PROJECT_ROOT, config_hash, corpus_clauses, erica, graph_common, load_benchmark, load_chunks, sha256
from splits import N_FOLDS, stratified_folds, val_fold
from scoring import BGE_PREFIX, LEXICAL_MODE, MODEL_NAME, Scorer

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark" / "spec_benchmark.jsonl"
OUT_DIR = PROJECT_ROOT / "experiments" / "reproductions" / "gnn_holdout_ablations"
EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_MODE = "question"


@dataclass(frozen=True)
class Fold:
    """Query row indices, held-out clause IDs and eligible fit/validation rows for one fold."""
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    held_out: frozenset[str]
    clean_train: np.ndarray
    clean_val: np.ndarray


def make_folds(queries: list[dict[str, Any]]) -> list[Fold]:
    """Build query splits and filter fit/validation rows that cite any test gold clause."""
    assignment = stratified_folds(queries)
    labels = np.array([assignment[q["query_id"]] for q in queries])
    folds = []
    for f in range(N_FOLDS):
        test = np.flatnonzero(labels == f)
        val = np.flatnonzero(labels == val_fold(f))
        train = np.flatnonzero((labels != f) & (labels != val_fold(f)))
        held_out = frozenset(g for i in test for g in queries[i]["gold"])
        eligible = np.array([held_out.isdisjoint(q["gold"]) for q in queries], dtype=bool)
        if not (len(test) and held_out and eligible[train].any() and eligible[val].any()):
            raise ValueError(f"Fold {f} has an empty test, retained training, or retained validation set")
        folds.append(Fold(train, val, test, held_out, train[eligible[train]], val[eligible[val]]))
    return folds


def load_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load v2 inputs and validate the clause IDs shared by the benchmark, corpus and graph."""
    chunks = [erica.normalize_chunk(c) for c in load_chunks()]
    queries = load_benchmark(BENCHMARK_PATH)
    ids = set(corpus_clauses(chunks))
    if len({q["query_id"] for q in queries}) != len(queries):
        raise ValueError("Benchmark query IDs must be unique")
    for q in queries:
        if not q["gold"] or not ids.issuperset(q["gold"]):
            raise ValueError(f"Missing or out-of-corpus gold clauses for {q['query_id']}")

    source = graph_common.load_spec_graph()
    nodes = sorted((n for n in source["nodes"] if n["node_type"] == "clause"), key=lambda n: n["clause_id"])
    if {n["clause_id"] for n in nodes} != ids or len(nodes) != len(ids):
        raise ValueError("V2 corpus and graph disagree on text-bearing clauses")
    ids_by_node = {n["node_id"]: n["clause_id"] for n in nodes}
    pairs = {(ids_by_node[e["source"]], ids_by_node[e["target"]]) for e in source["edges"]
             if e["edge_type"] == "references" and e["source"] in ids_by_node and e["target"] in ids_by_node
             and e["source"] != e["target"]}
    return chunks, queries, reference_graph(nodes, pairs)


def reference_graph(nodes: list[dict[str, Any]], pairs: set[tuple[str, str]]) -> dict[str, Any]:
    """Serialize directed citation pairs in stable order against the supplied nodes."""
    return {"nodes": nodes, "edges": [{"source": s, "target": t, "edge_type": "references"}
                                      for s, t in sorted(pairs)]}


def score_inputs(chunks: list[dict[str, Any]], queries: list[dict[str, Any]], folds: list[Fold], cache_dir: Path,
                 threads: int) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]]]:
    """Load or compute full and fold-restricted clause score matrices.

    Restricted rows are ordered as clean training followed by clean validation.
    Their columns are the sorted clause IDs after removing the fold's held-out IDs.
    """
    key = config_hash({"corpus": sha256(graph_common.CHUNKS_PATH), "benchmark": sha256(BENCHMARK_PATH),
                       "splits": [(sorted(f.held_out), f.clean_train.tolist(), f.clean_val.tolist()) for f in folds],
                       "mode": QUERY_MODE, "lexical": LEXICAL_MODE, "model": MODEL_NAME,
                       "revision": EMBEDDING_REVISION, "prefix": BGE_PREFIX, "version": 1})
    path = cache_dir / f"text_scores_{key}.npz"
    if not path.is_file():
        print(f"Encoding {len(chunks):,} chunks and {len(queries)} questions with {MODEL_NAME}", flush=True)
        scorer = Scorer(threads, chunks=chunks, revision=EMBEDDING_REVISION)
        texts = [erica.query_text(q, QUERY_MODE) for q in queries]
        vectors = scorer.encode_queries(texts)
        scopes = {"full": scorer.score(texts, query_vecs=vectors)}
        for i, fold in enumerate(folds):
            seen = np.r_[fold.clean_train, fold.clean_val]
            scopes[str(i)] = scorer.score([texts[j] for j in seen], exclude_clauses=set(fold.held_out),
                                          query_vecs=vectors[seen])
            print(f"Scored fold {i + 1}/{len(folds)} against its restricted corpus", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(temp, **{f"{scope}_{metric}": a for scope, scores in scopes.items()
                                    for metric, a in scores.items()})
        temp.replace(path)
    keys = ("dense_max", "dense_mean", "bm25_max")
    with np.load(path) as saved:
        full = {k: saved[f"full_{k}"] for k in keys}
        restricted = [{k: saved[f"{i}_{k}"] for k in keys} for i in range(len(folds))]
    return full, restricted
