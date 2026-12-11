"""Non-learned baselines, gold-adjacency breakdowns and model ablations on SpecQA.

    baseline/.venv/bin/python graph/specgraph_gnn/run_architectures.py [--workers 6] [--tiled-workers 3]

Everything uses the full-corpus protocol of run_holdout.py's "ablation" experiment:
200 queries, 2,387 text-bearing clauses, the same five difficulty-stratified folds,
model seeds and TrainConfig defaults. Nothing is tuned on these results.

Adds to the published results:
  * BM25, Dense, Hybrid RRF, Dense + GraphExp and the clause-popularity prior on SpecQA.
  * GraphSAGE and GAT next to R-GCN and the MLP control.
  * Sibling edges (clauses sharing a parent section) as an extra relation.
  * R-GCN depth 1 and 3 against the default 2.
  * Every comparison split by benchmark slice and by how far apart a query's gold
    clauses are in the reference graph.

Fits are cached under <output>/.cache/, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from features import RELATION_SETS, build_features, build_relations, degree_feature_for, node_ids
from followup_data import BENCHMARK_PATH, EMBEDDING_REVISION, QUERY_MODE, load_inputs, make_folds, score_inputs
from gnn_common import PROJECT_ROOT, graph_common, sha256, write_json
from splits import FOLD_SEED, SEEDS
from scoring import BGE_PREFIX, LEXICAL_MODE, MODEL_NAME
from train import TrainConfig, gold_mask, train_and_predict

from clause_graph import adjacency  # noqa: E402
from evaluate import boot_ci, per_query_metrics  # noqa: E402
from graph_expand import GRAPHEXP_DEFAULTS, graph_expand, normalized_adjacency, rank, rrf_scores  # noqa: E402

OUT_DIR = PROJECT_ROOT / "experiments" / "reproductions" / "gnn_architectures"
PUBLISHED = PROJECT_ROOT / "results" / "gnn_holdout_ablations" / "per_query.csv"
EMPTY_EDGES = np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.int64)

# Display name -> (layer kind, relation set, layers). MLP rows see no edge; their relation
# set only selects which degree feature they receive, so each GNN has a matched control.
MODELS: dict[str, tuple[str, str, int]] = {
    "MLP": ("mlp", "refs only", 2),
    "R-GCN": ("rgcn", "refs only", 2),
    "GraphSAGE": ("sage", "refs only", 2),
    "GAT": ("gat", "refs only", 2),
    "MLP (sibling degree)": ("mlp", "refs+sibling", 2),
    "R-GCN + sibling": ("rgcn", "refs+sibling", 2),
    "GraphSAGE + sibling": ("sage", "refs+sibling", 2),
    "GAT + sibling": ("gat", "refs+sibling", 2),
    "R-GCN, 1 layer": ("rgcn", "refs only", 1),
    "R-GCN, 3 layers": ("rgcn", "refs only", 3),
}
TILED_KINDS = ("sage", "gat")        # no shared-adjacency forward: the graph is copied per query
PRIOR = "Clause-popularity prior"
GRAPHEXP = "Dense + GraphExp"
GRAPHEXP_SIB = "Dense + GraphExp (+ sibling)"
BASELINES = ("BM25", "Dense", "Hybrid RRF 1:1", "Hybrid RRF 2:1", GRAPHEXP, GRAPHEXP_SIB, PRIOR)

METRICS = {"complete_coverage@10": "Cov@10", "recall@5": "R@5", "recall@10": "R@10", "ndcg@10": "nDCG@10"}
COV, R10 = 0, 2                      # column positions in METRICS
SLICES = ("original 49", "new core 70", "library 81")
LINKS = ("single gold", "gold adjacent", "gold 2 hops apart", "gold farther apart")
# (a, b): report a - b.
PAIRS = (
    ("Dense", "BM25"), (GRAPHEXP, "Dense"), (GRAPHEXP_SIB, "Dense"), ("MLP", "Dense"), ("R-GCN", "Dense"),
    ("R-GCN", GRAPHEXP), ("R-GCN", PRIOR),
    ("R-GCN", "MLP"), ("GraphSAGE", "MLP"), ("GAT", "MLP"), ("R-GCN", "GraphSAGE"), ("R-GCN", "GAT"),
    ("MLP (sibling degree)", "MLP"), ("R-GCN + sibling", "R-GCN"), ("GraphSAGE + sibling", "GraphSAGE"),
    ("GAT + sibling", "GAT"), ("R-GCN + sibling", "MLP (sibling degree)"),
    ("GraphSAGE + sibling", "MLP (sibling degree)"), ("GAT + sibling", "MLP (sibling degree)"),
    ("R-GCN, 1 layer", "R-GCN"), ("R-GCN, 3 layers", "R-GCN"), ("R-GCN, 1 layer", "MLP"),
    ("R-GCN, 3 layers", "MLP"),
)


def slice_of(query_id: str) -> str:
    """Map the benchmark query number to its original, core or library slice."""
    n = int(query_id.rsplit("-", 1)[1])
    return SLICES[0] if n <= 49 else SLICES[1] if n <= 119 else SLICES[2]


def sibling_pairs(clause_ids: set[str]) -> set[tuple[str, str]]:
    """Unordered pairs of text-bearing clauses that share a parent in spec_graph.json."""
    source = graph_common.load_spec_graph()
    clause = {n["node_id"]: n["clause_id"] for n in source["nodes"]}
    children: dict[str, list[str]] = defaultdict(list)
    for e in source["edges"]:
        if e["edge_type"] == "parent" and clause[e["source"]] in clause_ids:
            children[e["target"]].append(clause[e["source"]])
    return {pair for group in children.values() for pair in combinations(sorted(set(group)), 2)}


def link_groups(queries: list[dict[str, Any]], graph: dict[str, Any]) -> dict[str, str]:
    """Group each query by the reference-graph distance between its gold clauses.

    For every gold clause take the undirected distance to the nearest other gold clause,
    then the maximum over the query: 1 = every gold clause cites or is cited by another one.
    """
    neighbors: dict[str, set[str]] = defaultdict(set)
    for e in graph["edges"]:
        if e["edge_type"] == "references":
            neighbors[e["source"]].add(e["target"])
            neighbors[e["target"]].add(e["source"])

    def nearest(start: str, targets: set[str]) -> int:
        seen, frontier = {start}, [start]
        for depth in (1, 2):
            frontier = [v for u in frontier for v in neighbors[u] if v not in seen and not seen.add(v)]
            if targets.intersection(frontier):
                return depth
        return 3

    out = {}
    for q in queries:
        gold = set(q["gold"])
        out[q["query_id"]] = LINKS[0] if len(gold) == 1 else LINKS[max(nearest(c, gold - {c}) for c in gold)]
    return out


def prepare(cache: Path, threads: int) -> dict[str, Any]:
    """Assemble full-corpus features and labels for both edge sets."""
    chunks, queries, graph = load_inputs()
    ids = node_ids(graph)
    siblings = sibling_pairs(set(ids))
    graphs = {"refs only": graph,
              "refs+sibling": {"nodes": graph["nodes"], "edges": graph["edges"] + [
                  {"source": a, "target": b, "edge_type": "sibling"} for a, b in sorted(siblings)]}}
    folds = make_folds(queries)
    scores, _ = score_inputs(chunks, queries, folds, cache, threads)
    index = {c: i for i, c in enumerate(ids)}
    relations = {}
    for name, relation_set in RELATION_SETS.items():
        edge_index, edge_type, labels = build_relations(graphs[name], relation_set)
        x = build_features(scores, degree_feature_for(graphs[name], relation_set))
        relations[name] = {"x": x, "edges": (edge_index, edge_type), "labels": labels}
    return {"chunks": chunks, "queries": queries, "graphs": graphs, "ids": ids, "folds": folds, "scores": scores,
            "gold": gold_mask([[index[c] for c in q["gold"]] for q in queries], len(ids)),
            "relations": relations, "n_sibling_pairs": len(siblings)}


def fit_args(ctx: dict[str, Any], name: str, fold_no: int, seed: int, cache: Path,
             splits: dict[tuple[str, int], tuple]) -> tuple:
    """Build one fit specification, reusing fold arrays across model seeds."""
    kind, relation_name, layers = MODELS[name]
    rel = ctx["relations"][relation_name]
    key = (relation_name, fold_no)
    if key not in splits:                       # one copy per (relation set, fold), shared by every job
        fold, x, gold = ctx["folds"][fold_no], rel["x"], ctx["gold"]
        splits[key] = (x[fold.train], gold[fold.train], x[fold.val], gold[fold.val], x[fold.test])
    edges = EMPTY_EDGES if kind == "mlp" else rel["edges"]
    cfg = TrainConfig(kind, relation_name, layers=layers)
    return (cfg, seed, *splits[key], *edges, len(rel["labels"]), f"{name}|{fold_no}|{seed}", None, cache, True)


def run_job(args: tuple) -> dict[str, Any]:
    """Fit and score one architecture comparison job in a worker process."""
    return train_and_predict(*args)


def baseline_rankings(ctx: dict[str, Any]) -> dict[str, list[list[str]]]:
    """Method -> one full clause ranking per query (ties by clause ID)."""
    ids, queries, folds = ctx["ids"], ctx["queries"], ctx["folds"]
    dense, bm25 = ctx["scores"]["dense_max"], ctx["scores"]["bm25_max"]
    n = len(queries)
    out = {"BM25": [rank(bm25[i], ids) for i in range(n)], "Dense": [rank(dense[i], ids) for i in range(n)]}
    for label, weight in (("Hybrid RRF 1:1", 1.0), ("Hybrid RRF 2:1", 2.0)):
        out[label] = [rank(rrf_scores(bm25[i], dense[i], ids, weight), ids) for i in range(n)]
    params = {k: v for k, v in GRAPHEXP_DEFAULTS.items() if k != "edge_types"}
    for label, graph_name, types in ((GRAPHEXP, "refs only", ("references",)),
                                     (GRAPHEXP_SIB, "refs+sibling", ("references", "sibling"))):
        a_norm = normalized_adjacency(adjacency(ctx["graphs"][graph_name], types))
        out[label] = [rank(graph_expand(dense[i], a_norm, **params), ids) for i in range(n)]
    # Gold frequency in the other four folds; ties by dense score, then clause ID.
    prior: list[list[str]] = [[] for _ in range(n)]
    for fold in folds:
        test = set(fold.test.tolist())
        counts = Counter(g for i, q in enumerate(queries) if i not in test for g in q["gold"])
        freq = np.array([counts[c] for c in ids], dtype=float)
        for i in fold.test:
            order = np.lexsort((np.arange(len(ids)), -dense[i], -freq))
            prior[i] = [ids[j] for j in order]
    out[PRIOR] = prior
    return out


def published_differences(link: dict[str, str], holdout_rankings: Path) -> list[str]:
    """Split the published holdout and rewiring comparisons by slice and gold adjacency."""
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    with holdout_rankings.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cells[r["experiment"], r["method"], r["query_id"]].append(float(r["complete_coverage@10"]))
    qids = sorted({k[2] for k in cells})
    mean = lambda exp, method: np.array([np.mean(cells[exp, method, q]) for q in qids])  # noqa: E731
    comparisons = (("Clause holdout: R-GCN − MLP", mean("holdout", "R-GCN") - mean("holdout", "MLP")),
                   ("Full corpus: R-GCN − MLP", mean("ablation", "R-GCN") - mean("ablation", "MLP")),
                   ("Full corpus: R-GCN − rewired R-GCN", mean("ablation", "R-GCN") - mean("ablation", "R-GCN rewired")),
                   ("Full corpus: R-GCN − R-GCN without degree",
                    mean("ablation", "R-GCN") - mean("ablation", "R-GCN without degree")))
    groups = [("All", np.ones(len(qids), dtype=bool))]
    groups += [(s, np.array([slice_of(q) == s for q in qids])) for s in SLICES]
    groups += [(g, np.array([link[q] == g for q in qids])) for g in LINKS]
    lines = ["## Published holdout and rewiring runs, split by slice and gold adjacency", "",
             f"Coverage@10 differences recomputed from `{holdout_rankings.as_posix()}` "
             "(seed-averaged, rewired graphs pooled). No new fits.", "",
             "| Queries | n | " + " | ".join(label for label, _ in comparisons) + " |",
             "|---|---:|" + "---:|" * len(comparisons)]
    for label, mask in groups:
        lines.append(f"| {label} | {int(mask.sum())} | " + " | ".join(diff_cell(d[mask]) for _, d in comparisons) + " |")
    return lines + [""]


def diff_cell(values: np.ndarray) -> str:
    m, lo, hi = boot_ci(values)
    return f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def write_report(out: Path, ctx: dict[str, Any], rows: list[dict[str, Any]], runs: dict[tuple, dict[str, Any]],
                 models: list[str], link: dict[str, str], holdout_rankings: Path) -> None:
    queries = ctx["queries"]
    qids = [q["query_id"] for q in queries]
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_seed: dict[str, dict[Any, dict[str, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_seed[r["method"]][r["model_seed"]][r["query_id"]] = np.array([r[m] for m in METRICS])
    methods = [m for m in (*BASELINES, *models) if m in by_seed]
    # [queries, metrics], averaged over model seeds.
    mat = {m: np.mean([[by_seed[m][s][q] for q in qids] for s in by_seed[m]], axis=0) for m in methods}
    seed_std = {m: float(np.std([np.mean([by_seed[m][s][q][COV] for q in qids]) for s in by_seed[m]]))
                for m in models}
    masks = {"All": np.ones(len(qids), dtype=bool)}
    masks.update({s: np.array([slice_of(q) == s for q in qids]) for s in SLICES})
    masks.update({g: np.array([link[q] == g for q in qids]) for g in LINKS})
    multi = ~masks[LINKS[0]]

    rel = ctx["relations"]
    n_refs = sum(e["edge_type"] == "references" for e in ctx["graphs"]["refs only"]["edges"])
    md = ["# SpecQA: baselines, architectures and where the graph helps", "",
          f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by "
          "`graph/specgraph_gnn/run_architectures.py`.", "",
          f"{len(qids)} queries, {len(ctx['ids']):,} text-bearing clauses ({len(ctx['chunks']):,} chunks), "
          f"{n_refs:,} directed references, {ctx['n_sibling_pairs']:,} sibling pairs. Question-only input. "
          "Every method ranks all clauses; ties break by clause ID. Tables are macro means on a 0–100 scale. "
          "Coverage@10 requires every gold clause in the top ten.", "",
          "- Trained rows use the full-corpus protocol of the published run: the same five "
          f"difficulty-stratified folds, model seeds {list(SEEDS)}, default `TrainConfig`, early stopping on the "
          "validation fold. Cells are means over seeds; ± is the standard deviation across seeds.",
          "- Baselines use no training. Dense + GraphExp keeps the milestone defaults "
          f"(seed_k={GRAPHEXP_DEFAULTS['seed_k']}, hops={GRAPHEXP_DEFAULTS['hops']}, lam={GRAPHEXP_DEFAULTS['lam']}).",
          f"- **{PRIOR}** ranks clauses by how often they are gold in the other four folds, ignoring the question.",
          "- Sibling edges join text-bearing clauses that share a parent section. `+ sibling` models also get the "
          "degree feature computed over references and siblings; `MLP (sibling degree)` is their no-graph control.",
          "- GraphSAGE and GAT ignore edge types and see the union of the listed relations.",
          "- Intervals are 95% percentile bootstraps over queries (2,000 paired resamples, seed-averaged values).",
          "- **Gold adjacency.** For each gold clause, take the undirected reference distance to the nearest other "
          "gold clause; the query's group is the largest such distance. *Gold adjacent* means every gold clause "
          "cites or is cited by another gold clause. The 151 added queries were written from one- and two-edge "
          "reference paths, so this group is large by construction.", ""]

    md += ["## Main table", "", "| Method | " + " | ".join(METRICS.values()) + " |", "|---|" + "---:|" * len(METRICS)]
    for m in methods:
        cells = [f"{100 * v:.1f}" for v in mat[m].mean(axis=0)]
        if m in seed_std:
            cells[COV] += f" ± {100 * seed_std[m]:.1f}"
        md.append(f"| {m} | " + " | ".join(cells) + " |")

    md += ["", "## Coverage@10 by benchmark slice and gold adjacency", "",
           "| Method | " + " | ".join(f"{k} (n={int(v.sum())})" for k, v in masks.items()) + " |",
           "|---|" + "---:|" * len(masks)]
    for m in methods:
        md.append(f"| {m} | " + " | ".join(f"{100 * mat[m][v, COV].mean():.1f}" for v in masks.values()) + " |")

    md += ["", "## Paired differences", "",
           f"| Difference | Cov@10, all | R@10, all | Cov@10, {LINKS[1]} (n={int(masks[LINKS[1]].sum())}) | "
           f"Cov@10, other multi-gold (n={int((multi & ~masks[LINKS[1]]).sum())}) |", "|---|---:|---:|---:|---:|"]
    for a, b in PAIRS:
        if a in mat and b in mat:
            d = mat[a] - mat[b]
            md.append(f"| {a} − {b} | {diff_cell(d[:, COV])} | {diff_cell(d[:, R10])} | "
                      f"{diff_cell(d[masks[LINKS[1]], COV])} | {diff_cell(d[multi & ~masks[LINKS[1]], COV])} |")

    md += ["", "## Coverage@10 differences by slice", "",
           "| Difference | " + " | ".join(f"{s} (n={int(masks[s].sum())})" for s in SLICES) + " |",
           "|---|" + "---:|" * len(SLICES)]
    for a, b in PAIRS:
        if a in mat and b in mat:
            d = mat[a][:, COV] - mat[b][:, COV]
            md.append(f"| {a} − {b} | " + " | ".join(diff_cell(d[masks[s]]) for s in SLICES) + " |")
    md.append("")
    md += published_differences(link, holdout_rankings)

    pub: dict[str, list[float]] = defaultdict(list)
    with holdout_rankings.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["experiment"] == "ablation" and r["method"] in ("MLP", "R-GCN"):
                pub[r["method"]].append(float(r["complete_coverage@10"]))
    md += ["## Reproduction of the published full-corpus runs", "",
           "| Model | Published Cov@10 | This run Cov@10 |", "|---|---:|---:|"]
    md += [f"| {m} | {100 * np.mean(pub[m]):.2f} | {100 * mat[m][:, COV].mean():.2f} |"
           for m in ("MLP", "R-GCN") if m in mat]
    md.append("")

    md += ["## Early stopping and cost", "",
           "| Model | Validation R@5 at best epoch | Best epoch (mean, range) | Seconds per fit (mean) |",
           "|---|---:|---:|---:|"]
    for m in models:
        rs = [v for k, v in runs.items() if k[0] == m]
        ep = [r["best_epoch"] for r in rs]
        md.append(f"| {m} | {100 * np.mean([r['val_recall@5'] for r in rs]):.1f} | {np.mean(ep):.0f} "
                  f"({min(ep)}–{max(ep)}) | {np.mean([r['seconds'] for r in rs]):.0f} |")

    md += ["", "## Graph and query groups", ""]
    for name, info in rel.items():
        md.append(f"- `{name}`: relations {info['labels']}; {info['edges'][0].shape[1]:,} directed edges.")
    md += ["", "| Slice | " + " | ".join(LINKS) + " |", "|---|" + "---:|" * len(LINKS)]
    for s in SLICES:
        md.append(f"| {s} | " + " | ".join(str(int((masks[s] & masks[g]).sum())) for g in LINKS) + " |")
    md += ["", "See run_config.json for inputs, versions and per-fit early stopping. See per_query.csv for "
           "metrics and top-ten rankings for every query, method and model seed.", ""]
    (out / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    """Run the SpecQA architecture comparison and evaluate the published rankings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6, help="processes for MLP and R-GCN fits")
    parser.add_argument("--tiled-workers", type=int, default=3, help="processes for GraphSAGE and GAT fits")
    parser.add_argument("--score-threads", type=int, default=8)
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--holdout-rankings", type=Path, default=PUBLISHED,
                        help="holdout per_query.csv for the connectivity analysis")
    args = parser.parse_args()
    if not args.holdout_rankings.is_file():
        parser.error(f"Holdout rankings not found: {args.holdout_rankings}")
    out = args.output_dir.resolve()
    cache = out / ".cache"
    ctx = prepare(cache, args.score_threads)
    queries, ids, folds = ctx["queries"], np.array(ctx["ids"]), ctx["folds"]
    link = link_groups(queries, ctx["graphs"]["refs only"])

    def row(method: str, fold_no: int, seed: Any, i: int, ranked: list[str]) -> dict[str, Any]:
        """Build one report record with metrics and the top-ranked clause IDs."""
        q = queries[i]
        return {"method": method, "fold": fold_no, "model_seed": seed, "query_id": q["query_id"],
                "slice": slice_of(q["query_id"]), "difficulty": q["difficulty_norm"], "gold_link": link[q["query_id"]],
                "gold": ";".join(q["gold"]), "top_10": ";".join(ranked[:10]),
                **per_query_metrics(ranked[:10], q["gold"], (5, 10))}

    fold_of = {int(i): f for f, fold in enumerate(folds) for i in fold.test}
    rows = [row(method, fold_of[i], "", i, ranked) for method, rankings in baseline_rankings(ctx).items()
            for i, ranked in enumerate(rankings)]

    splits: dict[tuple[str, int], tuple] = {}
    jobs = {(name, f, seed): fit_args(ctx, name, f, seed, cache, splits)
            for name in args.models for f in range(len(folds)) for seed in SEEDS}
    runs: dict[tuple, dict[str, Any]] = {}
    started = time.time()
    for label, workers, wanted in (("MLP/R-GCN", args.workers, False), ("GraphSAGE/GAT", args.tiled_workers, True)):
        batch = {k: v for k, v in jobs.items() if (MODELS[k[0]][0] in TILED_KINDS) == wanted}
        if not batch:
            continue
        print(f"Running {len(batch)} {label} fits across {workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(run_job, v): k for k, v in batch.items()}
            for done, future in enumerate(as_completed(pending), 1):
                name, fold_no, seed = key = pending[future]
                rec = future.result()
                top = np.argsort(-rec.pop("eval_scores"), axis=1, kind="stable")[:, :10]
                rows += [row(name, fold_no, seed, int(i), list(ranked))
                         for i, ranked in zip(folds[fold_no].test, ids[top], strict=True)]
                runs[key] = {k: rec[k] for k in ("best_epoch", "epochs_run", "val_recall@5", "seconds", "cached")}
                if done % 5 == 0 or done == len(batch):
                    print(f"{label}: {done}/{len(batch)} fits complete "
                          f"({(time.time() - started) / 60:.1f} min elapsed)", flush=True)

    order = {m: i for i, m in enumerate((*BASELINES, *MODELS))}
    rows.sort(key=lambda r: (order[r["method"]], str(r["model_seed"]), r["query_id"]))
    out.mkdir(parents=True, exist_ok=True)
    write_report(out, ctx, rows, runs, args.models, link, args.holdout_rankings)
    git = lambda *cmd: subprocess.check_output(["git", *cmd], cwd=PROJECT_ROOT, text=True).strip()  # noqa: E731
    write_json(out / "run_config.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain")),
        "data": {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p)
                 for p in (BENCHMARK_PATH, graph_common.CHUNKS_PATH, graph_common.SPEC_GRAPH_PATH)},
        "holdout_rankings": {"path": args.holdout_rankings.as_posix(),
                             "sha256": sha256(args.holdout_rankings)},
        "versions": {p: version(p) for p in ("numpy", "torch", "torch-geometric", "sentence-transformers")},
        "query_mode": QUERY_MODE, "lexical_mode": LEXICAL_MODE, "dense_model": MODEL_NAME,
        "dense_revision": EMBEDDING_REVISION, "dense_prefix": BGE_PREFIX,
        "n_chunks": len(ctx["chunks"]), "n_clauses": len(ids), "n_queries": len(queries),
        "n_sibling_pairs": ctx["n_sibling_pairs"],
        "relations": {k: {"labels": v["labels"], "directed_edges": int(v["edges"][0].shape[1])}
                      for k, v in ctx["relations"].items()},
        "fold_seed": FOLD_SEED, "model_seeds": list(SEEDS),
        "graphexp": {k: v for k, v in GRAPHEXP_DEFAULTS.items() if k != "edge_types"},
        "models": {m: dict(zip(("kind", "relation_set", "layers"), MODELS[m])) for m in args.models},
        "train_config_defaults": asdict(TrainConfig("<per model>", "<per model>")),
        "shared_graph_rgcn": True, "tiled_graph_kinds": list(TILED_KINDS),
        "gold_link_groups": dict(Counter(link.values())),
        "runs": [dict(zip(("method", "fold", "model_seed"), k), **runs[k]) for k in sorted(runs)],
    })
    print(f"Saved results in {out}", flush=True)


if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    main()
