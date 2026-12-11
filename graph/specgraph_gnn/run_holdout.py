"""Run the SpecQA clause holdout and degree/topology ablations."""
from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from features import RELATION_SETS, build_features, build_relations, degree_feature_for, node_ids
from followup_data import BENCHMARK_PATH, EMBEDDING_REVISION, OUT_DIR, QUERY_MODE, load_inputs, make_folds, \
    reference_graph, score_inputs
from gnn_common import PROJECT_ROOT, graph_common, sha256, write_json
from rewire import SWAPS_PER_EDGE, swap_edges, undirected
from splits import FOLD_SEED, SEEDS
from scoring import BGE_PREFIX, LEXICAL_MODE, MODEL_NAME
from train import TrainConfig, gold_mask, train_and_predict

from evaluate import per_query_metrics
from followup_report import write_results

RELATION_NAME = "refs only"
RELATIONS = RELATION_SETS[RELATION_NAME]
REWIRE_SEEDS = (101, 102, 103, 104, 105)
MLP = "MLP"
RGCN = "R-GCN"
NO_DEGREE = "R-GCN without degree"
EMPTY_EDGES = np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.int64)


def run_job(args):
    """Fit and score one experiment configuration in a worker process."""
    return train_and_predict(*args)


def main() -> None:
    """Prepare the holdout and ablation jobs, then evaluate and save their rankings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--score-threads", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.workers < 1 or args.score_threads < 1:
        parser.error("Worker and scoring thread counts must be positive")

    out = args.output_dir.resolve()
    cache = out / ".cache"
    chunks, queries, graph = load_inputs()
    folds = make_folds(queries)
    ids = np.array(node_ids(graph))
    index = {c: i for i, c in enumerate(ids)}
    gold = gold_mask([[index[c] for c in q["gold"]] for q in queries], len(ids))
    qids = np.array([q["query_id"] for q in queries])
    pairs = {(e["source"], e["target"]) for e in graph["edges"]}
    edge_index, edge_type, relation_labels = build_relations(graph, RELATIONS)
    real_edges = edge_index, edge_type
    degree = degree_feature_for(graph, RELATIONS)
    scores, strict_scores = score_inputs(chunks, queries, folds, cache, args.score_threads)
    x = build_features(scores, degree)

    rewired_graphs, rewire_audits = {}, []
    unique_pairs = len({undirected(a, b) for a, b in pairs})
    for seed in REWIRE_SEEDS:
        rewired, audit = swap_edges(pairs, seed)
        new_graph = reference_graph(graph["nodes"], rewired)
        np.testing.assert_array_equal(degree_feature_for(new_graph, RELATIONS), degree)
        rewired_graphs[seed] = build_relations(new_graph, RELATIONS)[:2]
        rewire_audits.append(audit)
    if len({edges[0].tobytes() for edges in rewired_graphs.values()}) != len(REWIRE_SEEDS):
        raise RuntimeError("Rewire seeds did not produce distinct graphs")

    cfgs = {name: TrainConfig(kind, RELATION_NAME) for name, kind in ((MLP, "mlp"), (RGCN, "rgcn"))}
    jobs, fold_details = {}, []

    def add(experiment, method, fold_no, graph_seed, cfg, xtr, gtr, xva, gva, xte, edges, eval_edges=None):
        """Queue one fit per model seed for this fold and graph variant."""
        for seed in SEEDS:
            key = (experiment, method, fold_no, graph_seed, seed)
            tag = "|".join(map(str, key))
            jobs[key] = (cfg, seed, xtr, gtr, xva, gva, xte, *edges, len(relation_labels), tag, eval_edges,
                         cache, True)

    for i, fold in enumerate(folds):
        kept = ~np.isin(ids, sorted(fold.held_out))
        restricted_graph = reference_graph([n for n, use in zip(graph["nodes"], kept) if use],
                                           {(a, b) for a, b in pairs if a not in fold.held_out
                                            and b not in fold.held_out})
        strict_edges = build_relations(restricted_graph, RELATIONS)[:2]
        strict_degree = degree_feature_for(restricted_graph, RELATIONS)
        xs = build_features(strict_scores[i], strict_degree)
        n_train = len(fold.clean_train)
        gt = gold[fold.clean_train][:, kept]
        gv = gold[fold.clean_val][:, kept]
        if not (np.array_equal(gt.sum(axis=1), gold[fold.clean_train].sum(axis=1)) and
                np.array_equal(gv.sum(axis=1), gold[fold.clean_val].sum(axis=1)) and
                not gold[fold.test][:, kept].any()):
            raise RuntimeError(f"Unexpected clause overlap in fold {i}")
        xtr, xva, xte = x[fold.train], x[fold.val], x[fold.test]
        gtr, gva = gold[fold.train], gold[fold.val]
        strict_arrays = xs[:n_train], gt, xs[n_train:], gv, xte
        ablation_arrays = xtr, gtr, xva, gva, xte
        add("holdout", MLP, i, None, cfgs[MLP], *strict_arrays, EMPTY_EDGES, EMPTY_EDGES)
        add("holdout", RGCN, i, None, cfgs[RGCN], *strict_arrays, strict_edges, real_edges)
        add("ablation", MLP, i, None, cfgs[MLP], *ablation_arrays, EMPTY_EDGES)
        add("ablation", RGCN, i, None, cfgs[RGCN], *ablation_arrays, real_edges)
        add("ablation", NO_DEGREE, i, None, cfgs[RGCN], xtr[..., :-1], gtr, xva[..., :-1], gva, xte[..., :-1],
            real_edges)
        for graph_seed, edges in rewired_graphs.items():
            add("ablation", "R-GCN rewired", i, graph_seed, cfgs[RGCN], *ablation_arrays, edges)
        fold_details.append({
            "fold": i, "held_out_clauses": sorted(fold.held_out), "train_clauses": int(kept.sum()),
            "train_references": len(restricted_graph["edges"]),
            "train_queries": qids[fold.train].tolist(), "validation_queries": qids[fold.val].tolist(),
            "test_queries": qids[fold.test].tolist(),
            "holdout_train_queries": qids[fold.clean_train].tolist(),
            "holdout_validation_queries": qids[fold.clean_val].tolist(),
        })

    predictions, runs = {}, {}
    print(f"Running {len(jobs)} model fits across {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_job, v): k for k, v in jobs.items()}
        for done, future in enumerate(as_completed(pending), 1):
            key = pending[future]
            rec = future.result()
            predictions[key] = rec.pop("eval_scores")
            runs[key] = {k: rec[k] for k in ("best_epoch", "epochs_run", "val_recall@5")}
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} fits complete", flush=True)

    rows = []
    for key, logits in sorted(predictions.items()):
        experiment, method, fold_no, graph_seed, seed = key
        # Candidate IDs are already in ascending order, the second ranking key.
        top = np.argsort(-logits, axis=1, kind="stable")[:, :10]
        for i, ranked in zip(folds[fold_no].test, ids[top], strict=True):
            q = queries[i]
            if experiment == "holdout" and not set(q["gold"]) <= folds[fold_no].held_out:
                raise RuntimeError(f"Ineligible query in holdout evaluation: {q['query_id']}")
            rows.append({
                "experiment": experiment, "method": method, "fold": fold_no, "model_seed": seed,
                "graph_seed": graph_seed, "query_id": q["query_id"], "difficulty": q["difficulty_norm"],
                "gold": ";".join(q["gold"]), "top_10": ";".join(ranked),
                **per_query_metrics(ranked, q["gold"], (5, 10)),
            })
    out.mkdir(parents=True, exist_ok=True)
    write_results(out, rows, fold_details, rewire_audits, len(ids), len(chunks), len(pairs), unique_pairs)
    git = lambda *cmd: subprocess.check_output(["git", *cmd], cwd=PROJECT_ROOT, text=True).strip()
    write_json(out / "run_config.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"), "implementation_sha256": {
            p.name: sha256(p) for p in map(Path, [
                __file__, *[Path(__file__).with_name(f"{n}.py") for n in
                            ("followup_data", "followup_report", "rewire", "scoring", "features", "models", "train")],
            ])},
        "data": {str(p.relative_to(PROJECT_ROOT).as_posix()): sha256(p)
                 for p in (BENCHMARK_PATH, graph_common.CHUNKS_PATH, graph_common.SPEC_GRAPH_PATH)},
        "versions": {p: version(p) for p in ("numpy", "torch", "torch-geometric", "sentence-transformers")},
        "query_mode": QUERY_MODE, "lexical_mode": LEXICAL_MODE, "dense_model": MODEL_NAME,
        "dense_revision": EMBEDDING_REVISION, "dense_prefix": BGE_PREFIX,
        "n_chunks": len(chunks), "n_clauses": len(ids), "n_queries": len(queries),
        "n_references": len(pairs), "n_neighbor_pairs": unique_pairs, "relations": relation_labels,
        "fold_seed": FOLD_SEED, "model_seeds": list(SEEDS), "rewire_seeds": list(REWIRE_SEEDS),
        "rewire_target_swaps_per_edge": SWAPS_PER_EDGE, "rewire_audits": rewire_audits,
        "shared_graph_rgcn": True, "train_configs": {name: asdict(cfg) for name, cfg in cfgs.items()},
        "folds": fold_details,
        "runs": [dict(zip(("experiment", "method", "fold", "graph_seed", "model_seed"), k), **runs[k])
                 for k in sorted(runs)],
    })
    print(f"Saved experiment results in {out}", flush=True)


if __name__ == "__main__":
    # Set BLAS defaults before spawning workers on Windows.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    main()
