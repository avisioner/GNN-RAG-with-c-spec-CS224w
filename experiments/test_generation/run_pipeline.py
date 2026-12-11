#!/usr/bin/env python3
"""Test generation & compiler pass/fail evaluation pipeline for SpecGraph-RAG.

Given a benchmark query and the Top-k specification clauses retrieved by each
method (e.g., R-GCN vs MLP from results/gnn_holdout_ablations/per_query.csv),
this pipeline:
1. Withholds the benchmark's ground-truth `code` and `expected_property`.
2. Prompts an LLM backend (`claude-cli`, `openai`, `anthropic`, or `mock`) to:
   - predict whether the construct is well-formed (`pass`) or ill-formed (`fail`), and
   - synthesize a minimal self-contained C++23 test snippet exercising the query.
3. Compiles each generated snippet with the system C++ compiler(s)
   (default: `clang++ -std=c++23 -fsyntax-only -pedantic-errors -Werror=macro-redefined`).
4. Compares compiler pass/fail alignment and strict pass/fail accuracy across
   retrieval methods (e.g. R-GCN vs MLP), outputting `generations.jsonl`,
   `per_query_comparison.csv`, `summary.json`, and `RESULTS.md`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import threading
from typing import Any

from compiler_evaluation import (
    DEFAULT_COMPILER, compile_cpp23, ground_truth_compile_result, summarize_and_write,
)
from generation_backends import (
    DEFAULT_OLLAMA_MODEL, RESPONSE_JSON_SCHEMA, SYSTEM_PROMPT, call_ollama_api, generate_test_case,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "benchmark" / "spec_benchmark.jsonl"
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_RANKINGS = PROJECT_ROOT / "results" / "gnn_holdout_ablations" / "per_query.csv"
DEFAULT_BASELINE_RANKINGS = PROJECT_ROOT / "results" / "baseline" / "question_only" / "ranked_results.jsonl"
DEFAULT_ANALYSIS_RANKINGS = PROJECT_ROOT / "results" / "gnn_architectures" / "per_query.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "reproductions" / "test_generation"

def load_json_records(path: Path) -> list[dict[str, Any]]:
    """Load either JSONL (one JSON object per line) or concatenated JSON objects."""
    raw = path.read_text(encoding="utf-8-sig")
    records: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    length = len(raw)
    while idx < length:
        while idx < length and raw[idx].isspace():
            idx += 1
        if idx >= length:
            break
        obj, next_idx = decoder.raw_decode(raw, idx)
        records.append(obj)
        idx = next_idx
    return records


def _paragraph_sort_key(chunk: dict[str, Any]) -> tuple[int, str]:
    para = str(chunk.get("paragraph") or "")
    m = re.match(r"^(\d+)(.*)$", para)
    if m:
        return (int(m.group(1)), m.group(2))
    return (10**9, para)


def build_clause_texts(
    chunks: list[dict[str, Any]],
    max_clause_chars: int = 2500,
) -> dict[str, str]:
    """Group chunks by clause_id into readable specification blocks."""
    by_clause: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        by_clause[c["clause_id"]].append(c)

    clause_texts: dict[str, str] = {}
    for cid, items in by_clause.items():
        items_sorted = sorted(items, key=_paragraph_sort_key)
        title = items_sorted[0].get("title") or cid
        section = items_sorted[0].get("section") or ""
        header = f"[{cid}] {title}" + (f" ({section})" if section else "")
        body_parts: list[str] = []
        for item in items_sorted:
            p = item.get("paragraph")
            prefix = f"(p{p}) " if p else ""
            body_parts.append(f"{prefix}{item.get('text', '').strip()}")
        full = header + "\n" + "\n".join(body_parts)
        if max_clause_chars > 0 and len(full) > max_clause_chars:
            full = full[: max_clause_chars - 24].rstrip() + "\n... [truncated]"
        clause_texts[cid] = full
    return clause_texts


def load_rankings(
    rankings_path: Path,
    experiment: str,
    seed: int,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load per-query rankings indexed by (method, query_id)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with rankings_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["experiment"] != experiment:
                continue
            if int(row["model_seed"]) != seed:
                continue
            if row["graph_seed"]:
                # Skip individual rewired graph seeds unless explicitly wired later.
                continue
            clauses = [c for c in row["top_10"].split(";") if c]
            out[(row["method"], row["query_id"])] = {
                "top_10": clauses,
                "fold": int(row["fold"]),
                "complete_coverage@10": float(row["complete_coverage@10"]),
                "recall@5": float(row["recall@5"]),
                "recall@10": float(row["recall@10"]),
            }
    return out


def load_baseline_rankings(
    baseline_path: Path,
    analysis_fallback_path: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load baseline rankings from `ranked_results.jsonl` or fallback `gnn_architectures/per_query.csv`."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if baseline_path.is_file():
        for line in baseline_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["query_id"]
            for method, ranking in row.get("results", {}).items():
                out[(method, qid)] = {"top_10": list(ranking)}
        return out
    if analysis_fallback_path is not None and analysis_fallback_path.is_file():
        mapping = {"BM25": "bm25", "Dense": "dense", "Hybrid RRF 2:1": "hybrid_rrf"}
        with analysis_fallback_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                alias = mapping.get(row.get("method", ""))
                if not alias:
                    continue
                clauses = [c for c in row["top_10"].split(";") if c]
                out[(alias, row["query_id"])] = {"top_10": clauses}
    return out


def get_retrieved_clauses(
    method: str,
    query_row: dict[str, Any],
    rankings: dict[tuple[str, str], dict[str, Any]],
    top_k: int,
) -> list[str]:
    if method == "oracle":
        return list(query_row["gold_clause_ids"])
    if method == "no_rag":
        return []
    key = (method, query_row["query_id"])
    if key not in rankings:
        raise KeyError(f"No ranking found for method={method!r}, query_id={query_row['query_id']!r}")
    return rankings[key]["top_10"][:top_k]


def build_user_prompt(
    query_text: str,
    retrieved_clauses: list[str],
    clause_texts: dict[str, str],
) -> str:
    if retrieved_clauses:
        excerpts = []
        for rank, cid in enumerate(retrieved_clauses, start=1):
            text = clause_texts.get(cid, f"[{cid}] (text unavailable)")
            excerpts.append(f"### Excerpt {rank}: {text}")
        context_block = "\n\n".join(excerpts)
    else:
        context_block = "(No specification excerpts provided.)"

    return (
        f"Question:\n{query_text}\n\n"
        f"Retrieved C++23 Specification Excerpts (Top {len(retrieved_clauses)}):\n"
        f"{context_block}\n\n"
        "Respond with a JSON object containing keys in this exact order: "
        "`cited_clauses` (list of clause IDs relied upon), "
        "`rationale` (step-by-step reasoning from the excerpts before deciding), "
        "`expected_property` (\"well_defined\", \"ill_formed\", \"undefined_behavior\", or \"indeterminately_sequenced\"), "
        "`expected_compile_result` (\"fail\" only if `ill_formed`, otherwise \"pass\"), and "
        "`code` (a self-contained C++23 snippet with all needed `#include`s at the top)."
    )


def select_queries(
    benchmark: list[dict[str, Any]],
    methods: list[str],
    rankings: dict[tuple[str, str], dict[str, Any]],
    top_k: int,
    subset: str,
    query_ids_arg: str | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    if query_ids_arg:
        wanted = {q.strip() for q in query_ids_arg.split(",") if q.strip()}
        selected = [q for q in benchmark if q["query_id"] in wanted]
    elif subset == "all":
        selected = list(benchmark)
    elif subset in {"ill_formed", "well_defined"}:
        selected = [q for q in benchmark if q["expected_property"] == subset]
    elif subset in {"disagree", "disagree_coverage", "disagree_topk"}:
        if len(methods) < 2:
            raise ValueError("--subset disagree requires at least 2 methods")
        selected = []
        for q in benchmark:
            sets = [set(get_retrieved_clauses(m, q, rankings, top_k)) for m in methods]
            gold = set(q["gold_clause_ids"])
            if subset == "disagree_topk":
                if any(s != sets[0] for s in sets[1:]):
                    selected.append(q)
            else:
                covs = [gold.issubset(s) for s in sets]
                if len(set(covs)) > 1:
                    selected.append(q)
    else:
        raise ValueError(f"Unknown subset: {subset}")

    if limit is not None and limit >= 0:
        selected = selected[:limit]
    return selected


def prompt_sha256(user_prompt: str, backend: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(f"{backend}|{model}|{SYSTEM_PROMPT}|{user_prompt}".encode("utf-8"))
    return h.hexdigest()[:16]


def load_cached_records(jsonl_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return cache
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cache[(rec["method"], rec["query_id"], rec["prompt_hash"])] = rec
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--rankings", type=Path, default=DEFAULT_RANKINGS)
    parser.add_argument(
        "--baseline-rankings",
        type=Path,
        default=DEFAULT_BASELINE_RANKINGS,
        help="Optional retrieval_baselines.py ranked_results.jsonl (exposes bm25, dense, hybrid_rrf)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--experiment", choices=["holdout", "ablation"], default="holdout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--methods",
        default="R-GCN,MLP",
        help="Comma-separated methods (supports R-GCN, MLP, hybrid_rrf, dense, bm25, oracle, no_rag)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--subset",
        choices=["all", "disagree", "disagree_coverage", "disagree_topk", "ill_formed", "well_defined"],
        default="disagree",
    )
    parser.add_argument("--query-ids", default=None, help="Optional comma-separated query_ids")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-clause-chars", type=int, default=2500)
    parser.add_argument("--backend", choices=["ollama", "claude-cli", "openai", "anthropic", "mock"], default="ollama")
    parser.add_argument("--model", default="")
    parser.add_argument("--compilers", default=DEFAULT_COMPILER, help="Comma-separated compiler binaries")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads for LLM + compiler calls")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--force", action="store_true", help="Ignore cached generations")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    compilers = [c.strip() for c in args.compilers.split(",") if c.strip()]
    if not compilers or any(shutil.which(compiler) is None for compiler in compilers):
        parser.error("Install Clang or pass a valid clang++ executable with --compilers.")
    if not args.baseline_rankings.is_file():
        parser.error(f"Text baseline rankings not found: {args.baseline_rankings}")
    effective_model = args.model or (DEFAULT_OLLAMA_MODEL if args.backend == "ollama" else "")
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark = load_json_records(args.benchmark)
    chunks = load_json_records(args.chunks)
    clause_texts = build_clause_texts(chunks, max_clause_chars=args.max_clause_chars)
    rankings = load_rankings(args.rankings, experiment=args.experiment, seed=args.seed)
    if args.baseline_rankings is not None:
        rankings.update(load_baseline_rankings(args.baseline_rankings, DEFAULT_ANALYSIS_RANKINGS))
    selected = select_queries(
        benchmark=benchmark,
        methods=methods,
        rankings=rankings,
        top_k=args.top_k,
        subset=args.subset,
        query_ids_arg=args.query_ids,
        limit=args.limit,
    )

    gen_path = out_dir / "generations.jsonl"
    cached = {} if args.force else load_cached_records(gen_path)
    cached_by_prompt: dict[tuple[str, str], dict[str, Any]] = {
        (rec["query_id"], rec["prompt_hash"]): rec for rec in cached.values()
    }
    records: list[dict[str, Any]] = []
    pending_groups: dict[tuple[str, str], dict[str, Any]] = {}
    write_lock = threading.Lock()

    def make_record(
        q: dict[str, Any],
        method: str,
        retrieved: list[str],
        phash: str,
        llm_out: dict[str, Any],
        compiler_runs: dict[str, Any],
    ) -> dict[str, Any]:
        gold = set(q["gold_clause_ids"])
        hits = len(gold & set(retrieved))
        return {
            "query_id": q["query_id"],
            "method": method,
            "experiment": args.experiment,
            "seed": args.seed,
            "top_k": args.top_k,
            "difficulty": q["difficulty"],
            "expected_property": q["expected_property"],
            "gt_compile_result": ground_truth_compile_result(q),
            "gold_clause_ids": q["gold_clause_ids"],
            "retrieved_clauses": retrieved,
            "retrieval_complete_coverage@k": gold.issubset(set(retrieved)),
            "retrieval_recall@k": hits / len(gold),
            "prompt_hash": phash,
            "backend": args.backend,
            "model": effective_model,
            "llm_expected_compile_result": llm_out["expected_compile_result"],
            "llm_expected_property": llm_out["expected_property"],
            "llm_cited_clauses": llm_out["cited_clauses"],
            "llm_rationale": llm_out["rationale"],
            "generated_code": llm_out["code"],
            "compiler_runs": compiler_runs,
        }

    with gen_path.open("a" if not args.force else "w", encoding="utf-8") as log_f:
        for idx, q in enumerate(selected, start=1):
            qid = q["query_id"]
            for method in methods:
                retrieved = get_retrieved_clauses(method, q, rankings, args.top_k)
                prompt = build_user_prompt(q["query"], retrieved, clause_texts)
                phash = prompt_sha256(prompt, args.backend, effective_model)
                cache_key = (method, qid, phash)
                if cache_key in cached:
                    rec = cached[cache_key]
                    updated = False
                    for comp in compilers:
                        if comp not in rec["compiler_runs"]:
                            rec["compiler_runs"][comp] = compile_cpp23(rec["generated_code"], compiler=comp)
                            updated = True
                    if updated:
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                    records.append(rec)
                    continue

                prompt_key = (qid, phash)
                if prompt_key in cached_by_prompt:
                    base = cached_by_prompt[prompt_key]
                    compiler_runs = dict(base["compiler_runs"])
                    for comp in compilers:
                        if comp not in compiler_runs:
                            compiler_runs[comp] = compile_cpp23(base["generated_code"], compiler=comp)
                    llm_out = {
                        "expected_compile_result": base["llm_expected_compile_result"],
                        "expected_property": base["llm_expected_property"],
                        "cited_clauses": base["llm_cited_clauses"],
                        "rationale": base["llm_rationale"],
                        "code": base["generated_code"],
                    }
                    rec = make_record(q, method, retrieved, phash, llm_out, compiler_runs)
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    cached[cache_key] = rec
                    records.append(rec)
                    continue

                group = pending_groups.get(prompt_key)
                if group is None:
                    group = {
                        "idx": idx,
                        "q": q,
                        "prompt": prompt,
                        "phash": phash,
                        "retrieved": retrieved,
                        "items": [],
                    }
                    pending_groups[prompt_key] = group
                group["items"].append((idx, method, retrieved))

        print(
            f"Evaluating {len(selected)} queries x {len(methods)} methods "
            f"(backend={args.backend}, model={effective_model or 'default'}, compiler={compilers[0]}, "
            f"top_k={args.top_k}, workers={args.workers}, uncached_unique_prompts={len(pending_groups)})",
            flush=True,
        )

        def run_group(group: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            q = group["q"]
            llm_out, _raw = generate_test_case(
                backend=args.backend,
                model=effective_model,
                user_prompt=group["prompt"],
                query_row=q,
                retrieved_clauses=group["retrieved"],
                clause_texts=clause_texts,
                timeout_s=args.timeout,
            )
            compiler_runs = {
                comp: compile_cpp23(llm_out["code"], compiler=comp)
                for comp in compilers
            }
            return group, llm_out, compiler_runs

        def record_group(group: dict[str, Any], llm_out: dict[str, Any], compiler_runs: dict[str, Any]) -> None:
            q = group["q"]
            qid = q["query_id"]
            phash = group["phash"]
            comp0 = compiler_runs[compilers[0]]["compile_result"]
            with write_lock:
                for idx, method, retrieved in group["items"]:
                    rec = make_record(q, method, retrieved, phash, llm_out, compiler_runs)
                    log_f.write(json.dumps(rec) + "\n")
                    cached[(method, qid, phash)] = rec
                    cached_by_prompt[(qid, phash)] = rec
                    records.append(rec)
                    print(
                        f"[{idx}/{len(selected)}] {qid} {method:10s} cov={int(rec['retrieval_complete_coverage@k'])} "
                        f"gt={rec['gt_compile_result']:4s} pred={rec['llm_expected_compile_result']:4s} clang={comp0:4s}",
                        flush=True,
                    )
                log_f.flush()

        if args.workers == 1 or len(pending_groups) <= 1:
            for group in pending_groups.values():
                g, llm_out, compiler_runs = run_group(group)
                record_group(g, llm_out, compiler_runs)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_group, group) for group in pending_groups.values()]
                for fut in as_completed(futures):
                    g, llm_out, compiler_runs = fut.result()
                    record_group(g, llm_out, compiler_runs)

    summary = summarize_and_write(
        records=records,
        methods=methods,
        selected_queries=selected,
        compilers=compilers,
        out_dir=out_dir,
        args_meta={
            "experiment": args.experiment,
            "seed": args.seed,
            "top_k": args.top_k,
            "subset": args.subset,
            "backend": args.backend,
            "model": effective_model,
            "methods": methods,
        },
    )
    print(json.dumps({m: v["overall"] for m, v in summary["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
