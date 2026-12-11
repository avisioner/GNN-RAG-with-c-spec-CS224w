"""Per-query outputs and paired summaries for the SpecQA GNN experiments."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from gnn_common import graph_common  # noqa: F401
from evaluate import boot_ci

METRICS = {"complete_coverage@10": "Coverage@10", "recall@5": "Recall@5",
           "recall@10": "Recall@10", "ndcg@10": "nDCG@10"}


def write_results(out: Path, rows: list[dict], folds: list[dict], rewires: list[dict],
                  n_clauses: int, n_chunks: int, n_refs: int, n_pairs: int) -> None:
    """Write per-query metrics and summarize paired differences by protocol."""
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    values = defaultdict(list)
    for row in rows:
        exp, name, gs = row["experiment"], row["method"], row["graph_seed"]
        qid = row["query_id"]
        vals = np.array([row[k] for k in METRICS])
        values[exp, name, gs, qid].append(vals)

    qids = sorted({row["query_id"] for row in rows})
    n_queries = len(qids)
    added = [q for q in qids if int(q.rsplit("-", 1)[1]) > 49]
    old = [q for q in qids if q not in added]
    graphs = [g["seed"] for g in rewires]

    def matrix(exp: str, method: str, gs: int | None, queries: list[str]) -> np.ndarray:
        if method == "Mean rewired R-GCN":
            return np.mean([matrix(exp, "R-GCN rewired", g, queries) for g in graphs], axis=0)
        return np.stack([np.mean(values[exp, method, gs, q], axis=0) for q in queries])

    def table(lines, exp, methods, queries):
        lines.extend(["| Model | " + " | ".join(METRICS.values()) + " |", "|---|" + "---:|" * len(METRICS)])
        for label, method, graph_seed in methods:
            cols = [f"{100 * v:.2f}" for v in matrix(exp, method, graph_seed, queries).mean(axis=0)]
            lines.append(f"| {label} | " + " | ".join(cols) + " |")
        lines.append("")

    def comparisons(lines, exp, controls, queries):
        lines.extend(["| Paired difference | " + " | ".join(METRICS.values()) + " |",
                      "|---|" + "---:|" * len(METRICS)])
        ref = matrix(exp, "R-GCN", None, queries)
        for name in controls:
            diffs = ref - matrix(exp, name, None, queries)
            cols = []
            for col in diffs.T:
                m, lo, hi = boot_ci(col)
                cols.append(f"{100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
            lines.append(f"| R-GCN − {name} | " + " | ".join(cols) + " |")
        lines.append("")

    common = [("MLP", "MLP", None), ("R-GCN", "R-GCN", None)]
    lines = [
        "# GNN follow-up on SpecQA", "",
        f"Five difficulty-stratified folds on {n_queries} queries, with {n_clauses:,} text-bearing clauses "
        f"({n_chunks:,} chunks) and {n_refs:,} directed references. R-GCN uses forward and reverse references as "
        "separate relations. Both models use question-only BGE-small and BM25 features. The MLP also receives "
        "the degree feature wherever the corresponding full R-GCN does.", "",
        "Tables report macro means on a 0–100 scale. Coverage@10 requires every gold clause in the top ten. "
        "Paired differences are in points. The 95% percentile intervals use 2,000 paired query resamples after "
        "averaging model seeds and, for the pooled rewired condition, graph seeds. These intervals describe "
        "variation across the benchmark queries conditional on the fitted models and folds. Related queries "
        "can share gold clauses.", "",
        "## Unseen clauses", "",
        "For each test fold, the held-out set is the union of its gold clauses. The induced training and "
        "validation graph excludes those clauses and their incident edges. Candidate sets, BM25 indexes, "
        "degree and query features for training and early stopping are computed on the retained corpus. "
        "Training and validation queries with any held-out gold clause are dropped. At inference all clauses "
        "and their real references are restored, and the test queries are ranked over the full corpus. "
        "Each test query requires only held-out gold clauses. The text encoder is frozen.", "",
    ]
    table(lines, "holdout", common, qids)
    comparisons(lines, "holdout", ["MLP"], qids)
    if old and added:
        for subset, queries in (("Original benchmark slice", old), ("Added v2 queries", added)):
            lines += [f"### {subset} ({len(queries)} queries)", ""]
            table(lines, "holdout", common, queries)
            comparisons(lines, "holdout", ["MLP"], queries)
    lines += [
        "| Fold | Held-out clauses | Retained train clauses | Train queries | Validation queries | Test queries |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in folds:
        lines.append(f"| {fold['fold']} | {len(fold['held_out_clauses'])} | {fold['train_clauses']} | "
                     f"{len(fold['holdout_train_queries'])}/{len(fold['train_queries'])} | "
                     f"{len(fold['holdout_validation_queries'])}/{len(fold['validation_queries'])} | "
                     f"{len(fold['test_queries'])} |")

    lines += [
        "", "## Degree and topology ablations", "",
        "These fits use the same query folds with the full corpus throughout. The no-degree model omits the "
        "standardized log-degree input column and uses the real graph. Each rewired model is trained, validated "
        "and tested on its own randomized graph. Swaps preserve every clause's incoming, outgoing and "
        "unique-neighbor counts, giving all rewired models exactly the real graph's degree input. The graph "
        "randomization swaps one-way links and mutually linked pairs in separate passes.", "",
    ]
    variants = common + [("R-GCN without degree", "R-GCN without degree", None),
                         ("Mean rewired R-GCN", "Mean rewired R-GCN", None)]
    variants += [(f"Rewired R-GCN (graph {g})", "R-GCN rewired", g) for g in graphs]
    table(lines, "ablation", variants, qids)
    comparisons(lines, "ablation", ["MLP", "R-GCN without degree", "Mean rewired R-GCN"], qids)
    lines += ["| Graph seed | Directed references retained | Unique neighbor pairs retained |",
              "|---:|---:|---:|"]
    for rw in rewires:
        refs, pairs = rw["directed_edges_retained"], rw["neighbor_pairs_retained"]
        lines.append(f"| {rw['seed']} | {refs:,}/{n_refs:,} ({100 * refs / n_refs:.1f}%) | "
                     f"{pairs:,}/{n_pairs:,} ({100 * pairs / n_pairs:.1f}%) |")
    lines += ["", "Degree inputs and graph degree sequences are checked for exact equality before training.", "",
              "See run_config.json for split membership, seeds, input hashes and graph audits. "
              "See per_query.csv for metrics and top-ten rankings for every query and model seed.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
