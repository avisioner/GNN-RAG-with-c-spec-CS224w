"""Check repository links, relocated run hashes and saved evaluation artifacts.

Uses the standard library only; does not load models or rewrite any results.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline/specgraph_baselines"))
import retrieval_baselines as baseline


def check_baseline_runs(results_path: str, queries_path: str, corpus_path: str) -> tuple[int, int, set[str]]:
    """Validate saved rankings, metrics and input hashes for one benchmark."""
    queries = baseline.read_records(ROOT / queries_path)
    gold = {q["query_id"]: q["gold_clause_ids"] for q in queries}
    chunks = {c["chunk_id"]: c for c in baseline.read_records(ROOT / corpus_path)}
    clause_ids = {c["clause_id"] for c in chunks.values()}
    input_hashes = {"chunks": baseline.file_sha(ROOT / corpus_path),
                    "queries": baseline.file_sha(ROOT / queries_path)}
    run_count = 0
    for directory in sorted((ROOT / results_path).iterdir()):
        if not directory.is_dir() or not (directory / "metrics.json").exists():
            continue
        config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        for key, expected in input_hashes.items():
            if config["input_sha256"][key] != expected:
                raise ValueError(f"Input mismatch: {directory.name}/{key}")
        rows = baseline.read_records(directory / "ranked_results.jsonl")
        if len(rows) != len(gold) or {r["query_id"] for r in rows} != set(gold):
            raise ValueError(f"Query IDs mismatch: {directory.name}")
        for row in rows:
            if row["gold_clause_ids"] != gold[row["query_id"]]:
                raise ValueError(f"Changed gold: {directory.name}/{row['query_id']}")
            for method, ranking in row["results"].items():
                evidence = row["evidence_chunk_ids"][method]
                if len(ranking) != 50 or len(set(ranking)) != 50 or len(evidence) != 50:
                    raise ValueError(f"Invalid candidates: {directory.name}/{method}")
                if not set(ranking) <= clause_ids:
                    raise ValueError(f"Unknown clause: {directory.name}/{method}")
                if any(chunks[e]["clause_id"] != cid for e, cid in zip(evidence, ranking)):
                    raise ValueError(f"Invalid evidence: {directory.name}/{method}")
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        first = next(iter(metrics["overall"].values()))
        ks = sorted(int(key.split("@")[1]) for key in first if key.startswith("recall@"))
        if baseline.aggregate(rows, config["methods"], ks) != metrics:
            raise ValueError(f"Metrics do not match rankings: {directory.name}")
        for key, filename in (("script", "retrieval_baselines.snapshot.py"),
                              ("query_transforms", "query_transforms.snapshot.py")):
            if (directory / filename).exists() and baseline.file_sha(directory / filename) != config["input_sha256"][key]:
                raise ValueError(f"Snapshot hash mismatch: {directory.name}/{filename}")
        run_count += 1
    return run_count, len(queries), clause_ids


def main() -> None:
    paths = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode("utf-8").split("\0")
    links = 0
    for name in sorted(set(paths)):
        path = ROOT / name
        if not name or not path.is_file() or path.suffix.lower() != ".md":
            continue
        for match in re.finditer(r"\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)", path.read_text(encoding="utf-8-sig")):
            target = match.group(1).strip("<>")
            if urlparse(target).scheme or target.startswith("#"):
                continue
            local = unquote(target.split("#", 1)[0])
            if not (path.parent / local).exists():
                raise ValueError(f"Broken link in {name}: {target}")
            links += 1

    manifest = json.loads((ROOT / "experiments/pilot/layout_manifest.json").read_text(encoding="utf-8-sig"))
    for row in manifest["preserved_files"]:
        if baseline.file_sha(ROOT / row["path"]) != row["sha256"]:
            raise ValueError(f"Relocated artifact changed: {row['path']}")
    for old in manifest["relocations"]:
        if (ROOT / old).exists():
            raise ValueError(f"Obsolete duplicate path remains: {old}")

    final_input_paths = {
        "data/benchmark/spec_benchmark_v2.jsonl": "data/benchmark/spec_benchmark.jsonl",
    }
    for run in ("gnn_holdout_ablations", "gnn_architectures"):
        config = json.loads((ROOT / "results" / run / "run_config.json").read_text(encoding="utf-8"))
        for original, expected in config["data"].items():
            path = ROOT / final_input_paths.get(original, original)
            if baseline.file_sha(path) != expected:
                raise ValueError(f"Input mismatch: {run}/{path.name}")

    final_runs, _, _ = check_baseline_runs(
        "results/baseline", "data/benchmark/spec_benchmark.jsonl", "data/processed/chunks.jsonl"
    )
    pilot_runs, pilot_queries, clause_ids = check_baseline_runs(
        "experiments/pilot/results/baseline", "data/benchmark/pilot.jsonl",
        "experiments/pilot/artifacts/corpus_v1/chunks.jsonl",
    )

    diagnostic = ROOT / "experiments/query_diagnostics/results"
    inputs = baseline.read_records(diagnostic / "query_inputs.jsonl")
    rankings = baseline.read_records(diagnostic / "ranked_results.jsonl")
    keys = {(r["query_id"], r["variant"]) for r in inputs}
    if len(inputs) != pilot_queries * 9 or len(keys) != len(inputs) or len(rankings) != len(inputs):
        raise ValueError("Missing or duplicate paired diagnostic inputs/rankings")
    if keys != {(r["query_id"], r["variant"]) for r in rankings}:
        raise ValueError("Diagnostic input/ranking IDs differ")
    for row in rankings:
        if len(row["results"]) != 4:
            raise ValueError("Missing diagnostic method")
        for ranking in row["results"].values():
            if len(ranking) != 50 or len(set(ranking)) != 50 or not set(ranking) <= clause_ids:
                raise ValueError("Invalid diagnostic clause ranking")
    print(f"PASS: {links} local links; {len(manifest['preserved_files'])} relocated artifact hashes; "
          f"{final_runs} final and {pilot_runs} pilot baseline runs with matching metrics/evidence; {len(inputs)} diagnostic inputs.")


if __name__ == "__main__":
    main()
