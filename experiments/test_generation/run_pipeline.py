#!/usr/bin/env python3
"""Test generation & compiler pass/fail evaluation pipeline for SpecGraph-RAG.

Given a benchmark query and the Top-k specification clauses retrieved by each
method (e.g., R-GCN vs MLP from results/gnn_v2_holdout_ablations/per_query.csv),
this pipeline:
1. Withholds the benchmark's ground-truth `code` and `expected_property`.
2. Prompts an LLM backend (`claude-cli`, `openai`, `anthropic`, or `mock`) to:
   - predict whether the construct is well-formed (`pass`) or ill-formed (`fail`), and
   - synthesize a minimal self-contained C++23 test snippet exercising the query.
3. Compiles each generated snippet with the system C++ compiler(s)
   (default: `/usr/bin/clang++ -std=c++23 -fsyntax-only -pedantic-errors -Werror=macro-redefined`).
4. Compares compiler pass/fail alignment and strict pass/fail accuracy across
   retrieval methods (e.g. R-GCN vs MLP), outputting `generations.jsonl`,
   `per_query_comparison.csv`, `summary.json`, and `RESULTS.md`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import threading
from typing import Any
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "benchmark" / "spec_benchmark_v2.jsonl"
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_RANKINGS = PROJECT_ROOT / "results" / "gnn_v2_holdout_ablations" / "per_query.csv"
DEFAULT_BASELINE_RANKINGS = PROJECT_ROOT / "results" / "baseline_v2" / "question_only" / "ranked_results.jsonl"
DEFAULT_ANALYSIS_RANKINGS = PROJECT_ROOT / "results" / "gnn_v2_analysis" / "per_query.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "test_generation"
DEFAULT_COMPILER = "/usr/bin/clang++"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
COMPILER_FLAGS = ["-std=c++23", "-fsyntax-only", "-pedantic-errors", "-Werror=macro-redefined"]

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cited_clauses": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
        "expected_property": {
            "type": "string",
            "enum": [
                "well_defined",
                "ill_formed",
                "undefined_behavior",
                "indeterminately_sequenced",
            ],
        },
        "expected_compile_result": {"type": "string", "enum": ["pass", "fail"]},
        "code": {"type": "string"},
    },
    "required": [
        "cited_clauses",
        "rationale",
        "expected_property",
        "expected_compile_result",
        "code",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a C++23 standard conformance test writer.
You will be given a question about C++23 rules and a set of retrieved C++23 specification clauses.
Follow these steps carefully:
1. Reason first (`cited_clauses`, `rationale`):
   - Cite the relevant retrieved clauses and determine whether the construct asked about is:
     * `well_defined` (valid C++23; e.g., sequenced constructs like comma `,`, `&&`, `||`, `?:`),
     * `undefined_behavior` or `indeterminately_sequenced` (syntactically valid C++23 with runtime UB/sequencing), or
     * `ill_formed` (violates a diagnosable rule / constraint).
   - Set `expected_compile_result` to `"fail"` ONLY if `expected_property` is `"ill_formed"`. For `well_defined`, `undefined_behavior`, and `indeterminately_sequenced`, a syntax-only compiler accepts the code, so set `expected_compile_result` to `"pass"`.
2. Write a minimal, self-contained C++23 test snippet (`code`) compiled under `-std=c++23 -fsyntax-only -pedantic-errors`:
   - ALWAYS add all required standard library `#include <...>` directives at the very top of `code` whenever using any `std::` symbol (e.g., `<memory>`, `<ranges>`, `<iterator>`, `<format>`, `<random>`, `<type_traits>`, `<vector>`, `<string>`). Never invent non-existent headers.
   - NEVER wrap code in `#if __cplusplus ...` guards (the compiler is already invoked with `-std=c++23`).
   - Place preprocessor directives (`#define`, `#undef`, `#if`, `#endif`, `#error`) on their own separate lines at file scope, NEVER inline inside `void test() { ... }`.
   - Keep `struct`/`enum`/`template`/`using` declarations at top-level (or cleanly formatted) and place executable statements/expressions inside `void test() { ... }`, NEVER at global/namespace scope.
   - NEVER emit `#error` unless the question explicitly asks about preprocessor `#if`/`#elif`/macro evaluation; for C++ language/library constraints, write the C++ code directly so the compiler itself accepts or rejects it.
   - For ill-formed questions, trigger the exact rule violation asked about (not an unrelated missing-header or syntax error). For well-defined questions, genuinely exercise the construct in the question.
3. Return ONLY valid JSON matching the requested schema (in order: `cited_clauses`, `rationale`, `expected_property`, `expected_compile_result`, `code`)."""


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
    """Load baseline rankings from `ranked_results.jsonl` or fallback `gnn_v2_analysis/per_query.csv`."""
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


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Could not locate JSON object in model output: {raw_text[:300]!r}")
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Model JSON output must be an object")
    for k in ("expected_compile_result", "code"):
        if k not in obj:
            raise ValueError(f"Missing required key {k!r} in model JSON: {obj}")
    res = str(obj["expected_compile_result"]).strip().lower()
    if res not in {"pass", "fail"}:
        raise ValueError(f"Invalid expected_compile_result: {res!r}")
    obj["expected_compile_result"] = res
    obj.setdefault(
        "expected_property",
        "ill_formed" if res == "fail" else "well_defined",
    )
    obj.setdefault("cited_clauses", [])
    obj.setdefault("rationale", "")
    return obj


def call_claude_cli(
    user_prompt: str,
    model: str,
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    cmd = [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(RESPONSE_JSON_SCHEMA),
        "--system-prompt",
        SYSTEM_PROMPT,
        "--tools",
        "",
        "--no-session-persistence",
    ]
    if model:
        cmd.extend(["--model", model])
    proc = subprocess.run(
        cmd,
        input=user_prompt,
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"claude CLI failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    outer = json.loads(proc.stdout)
    if isinstance(outer, dict) and isinstance(outer.get("structured_output"), dict):
        return parse_json_payload(json.dumps(outer["structured_output"])), proc.stdout
    if isinstance(outer, dict) and isinstance(outer.get("result"), str) and outer["result"].strip():
        return parse_json_payload(outer["result"]), proc.stdout
    return parse_json_payload(proc.stdout), proc.stdout


def call_openai_api(
    user_prompt: str,
    model: str,
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model or "gpt-4.1-mini",
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    content = data["choices"][0]["message"]["content"]
    return parse_json_payload(content), raw


def call_anthropic_api(
    user_prompt: str,
    model: str,
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    payload = {
        "model": model or "claude-sonnet-4-5",
        "max_tokens": 1024,
        "temperature": 0.0,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
    content = "\n".join(text_blocks)
    return parse_json_payload(content), raw


def _ollama_base_url() -> str:
    raw = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw


def call_ollama_api(
    user_prompt: str,
    model: str,
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    base_url = _ollama_base_url()
    chosen_model = model or DEFAULT_OLLAMA_MODEL
    payload = {
        "model": chosen_model,
        "stream": False,
        "format": RESPONSE_JSON_SCHEMA,
        "options": {"temperature": 0.0, "seed": 0, "num_predict": 768},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    def _post(body: dict[str, Any]) -> str:
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read().decode("utf-8")

    try:
        raw = _post(payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            # Older Ollama versions only support format="json" rather than a JSON schema object.
            payload["format"] = "json"
            raw = _post(payload)
        else:
            raise
    except (TimeoutError, socket.timeout):
        # Retry once without strict schema grammar if the sampler stalled.
        payload["format"] = "json"
        payload["options"] = {"temperature": 0.0, "seed": 0, "num_predict": 768, "repeat_penalty": 1.15}
        raw = _post(payload)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            payload["format"] = "json"
            payload["options"] = {"temperature": 0.0, "seed": 0, "num_predict": 768, "repeat_penalty": 1.15}
            raw = _post(payload)
        else:
            raise RuntimeError(
                f"Could not reach Ollama at {base_url}. Make sure Ollama is running (`ollama serve`) "
                f"and the model is pulled (`ollama pull {chosen_model}`)."
            ) from exc

    data = json.loads(raw)
    content = data["message"]["content"]
    try:
        return parse_json_payload(content), raw
    except ValueError:
        if payload["format"] != "json":
            payload["format"] = "json"
            payload["options"] = {"temperature": 0.0, "seed": 0, "num_predict": 768, "repeat_penalty": 1.15}
            raw = _post(payload)
            data = json.loads(raw)
            content = data["message"]["content"]
        return parse_json_payload(content), raw


def call_mock_backend(
    query_row: dict[str, Any],
    retrieved_clauses: list[str],
    clause_texts: dict[str, str],
) -> tuple[dict[str, Any], str]:
    """Deterministic offline backend for pipeline testing & dry runs.

    Simulates retrieval-sensitive generation: succeeds on a query when all gold
    clauses were retrieved, and emits a wrong/ill-formed snippet when coverage
    is incomplete. Does not inspect `query_row["code"]` or `expected_property`
    except to test realistic failure vs. success transitions in offline tests.
    """
    gold = set(query_row["gold_clause_ids"])
    full_hit = gold.issubset(set(retrieved_clauses))
    q_lower = query_row["query"].lower()
    if full_hit:
        if "bool" in q_lower and "++" in q_lower:
            code = "void test_bool_inc(bool b) { ++b; }"
            pred = "fail"
            prop = "ill_formed"
        elif "unscoped enumeration" in q_lower and "++" in q_lower:
            code = "enum E { E0 }; void test_enum_inc(E e) { e++; }"
            pred = "fail"
            prop = "ill_formed"
        elif "ill-formed" in q_lower or "shall not" in q_lower or "may a variable declared in the condition" in q_lower:
            code = "void test_ill_formed() { static_assert(false, \"mock ill-formed\"); }"
            pred = "fail"
            prop = "ill_formed"
        else:
            code = "int test_well_defined(int x) { return x + 1; }"
            pred = "pass"
            prop = "well_defined"
        rationale = f"Mock grounded in retrieved clauses: {sorted(gold)}"
    else:
        # Missing required clause(s): simulate a retrieval-induced error.
        if "ill-formed" in q_lower or "shall not" in q_lower or "may prefix ++" in q_lower:
            code = "int test_missed_constraint(int x) { return ++x; }"
            pred = "pass"
            prop = "well_defined"
        else:
            code = "void test_missed_rule() { static_assert(false, \"mock missing clause\"); }"
            pred = "fail"
            prop = "ill_formed"
        rationale = f"Mock missing gold clauses: {sorted(gold - set(retrieved_clauses))}"

    payload = {
        "expected_compile_result": pred,
        "expected_property": prop,
        "code": code,
        "cited_clauses": retrieved_clauses[:2],
        "rationale": rationale,
    }
    return payload, json.dumps(payload)


def generate_test_case(
    backend: str,
    model: str,
    user_prompt: str,
    query_row: dict[str, Any],
    retrieved_clauses: list[str],
    clause_texts: dict[str, str],
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    if backend == "claude-cli":
        return call_claude_cli(user_prompt, model=model, timeout_s=timeout_s)
    if backend == "ollama":
        return call_ollama_api(user_prompt, model=model, timeout_s=timeout_s)
    if backend == "openai":
        return call_openai_api(user_prompt, model=model, timeout_s=timeout_s)
    if backend == "anthropic":
        return call_anthropic_api(user_prompt, model=model, timeout_s=timeout_s)
    if backend == "mock":
        return call_mock_backend(query_row, retrieved_clauses, clause_texts)
    raise ValueError(f"Unsupported backend: {backend}")


def compile_cpp23(
    code: str,
    compiler: str = DEFAULT_COMPILER,
    flags: list[str] | None = None,
    timeout_s: int = 15,
) -> dict[str, Any]:
    use_flags = list(flags) if flags is not None else list(COMPILER_FLAGS)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".cpp",
        encoding="utf-8",
        delete=True,
    ) as tmp:
        tmp.write(code)
        tmp.flush()
        proc = subprocess.run(
            [compiler, *use_flags, tmp.name],
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    return {
        "compiler": compiler,
        "flags": use_flags,
        "compile_result": "pass" if proc.returncode == 0 else "fail",
        "returncode": proc.returncode,
        "stderr": proc.stderr.strip()[:2000],
    }


def compiler_version(compiler: str) -> str:
    proc = subprocess.run([compiler, "--version"], text=True, capture_output=True, timeout=10)
    return (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else "unknown"


def ground_truth_compile_result(query_row: dict[str, Any]) -> str:
    val = query_row.get("validation", {}).get("compile_result")
    if val in {"pass", "fail"}:
        return val
    return "fail" if query_row["expected_property"] == "ill_formed" else "pass"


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


def summarize_and_write(
    records: list[dict[str, Any]],
    methods: list[str],
    selected_queries: list[dict[str, Any]],
    compilers: list[str],
    out_dir: Path,
    args_meta: dict[str, Any],
) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_method_qid: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:
        by_method[rec["method"]].append(rec)
        by_method_qid[(rec["method"], rec["query_id"])] = rec

    primary_compiler = compilers[0]

    def calc_metrics(items: list[dict[str, Any]], comp_name: str) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        compile_match = 0
        pred_match = 0
        self_consistent = 0
        strict_acc = 0
        cov_k = 0
        recall_sum = 0.0
        tp = fp = tn = fn = 0
        for r in items:
            gt = r["gt_compile_result"]
            pred = r["llm_expected_compile_result"]
            actual = r["compiler_runs"][comp_name]["compile_result"]
            if actual == gt:
                compile_match += 1
            if pred == gt:
                pred_match += 1
            if actual == pred:
                self_consistent += 1
            if actual == gt and pred == gt:
                strict_acc += 1
            if r["retrieval_complete_coverage@k"]:
                cov_k += 1
            recall_sum += r["retrieval_recall@k"]
            # Positive class = "fail" (ill-formed caught by compiler)
            if gt == "fail" and actual == "fail":
                tp += 1
            elif gt == "pass" and actual == "fail":
                fp += 1
            elif gt == "pass" and actual == "pass":
                tn += 1
            elif gt == "fail" and actual == "pass":
                fn += 1
        return {
            "n": n,
            "retrieval_coverage@k": round(cov_k / n, 4),
            "retrieval_recall@k": round(recall_sum / n, 4),
            "compile_match_rate": round(compile_match / n, 4),
            "pred_match_rate": round(pred_match / n, 4),
            "self_consistency_rate": round(self_consistent / n, 4),
            "strict_pass_fail_accuracy": round(strict_acc / n, 4),
            "confusion_actual_vs_gt": {"tp_fail": tp, "fp_fail": fp, "tn_pass": tn, "fn_pass": fn},
        }

    method_summaries: dict[str, Any] = {}
    for m in methods:
        items = by_method[m]
        by_gt = {
            gt_val: calc_metrics([r for r in items if r["gt_compile_result"] == gt_val], primary_compiler)
            for gt_val in ("pass", "fail")
        }
        by_diff = {
            diff: calc_metrics([r for r in items if r["difficulty"] == diff], primary_compiler)
            for diff in sorted({r["difficulty"] for r in items})
        }
        by_cov = {
            "full_gold_covered": calc_metrics([r for r in items if r["retrieval_complete_coverage@k"]], primary_compiler),
            "missing_gold_clause": calc_metrics([r for r in items if not r["retrieval_complete_coverage@k"]], primary_compiler),
        }
        per_compiler = {c: calc_metrics(items, c) for c in compilers}
        method_summaries[m] = {
            "overall": per_compiler[primary_compiler],
            "by_compiler": per_compiler,
            "by_gt_compile_result": by_gt,
            "by_difficulty": by_diff,
            "by_retrieval_coverage": by_cov,
        }

    # Paired comparisons: first method (e.g. R-GCN) vs each remaining method
    paired: dict[str, Any] = {}
    if len(methods) >= 2:
        m_a = methods[0]
        for m_b in methods[1:]:
            for metric_key, fn in (
                (
                    "compile_match",
                    lambda r: r["compiler_runs"][primary_compiler]["compile_result"] == r["gt_compile_result"],
                ),
                (
                    "strict_pass_fail",
                    lambda r: (
                        r["compiler_runs"][primary_compiler]["compile_result"] == r["gt_compile_result"]
                        and r["llm_expected_compile_result"] == r["gt_compile_result"]
                    ),
                ),
            ):
                both_ok, a_only, b_only, both_bad = [], [], [], []
                for q in selected_queries:
                    qid = q["query_id"]
                    ra = by_method_qid.get((m_a, qid))
                    rb = by_method_qid.get((m_b, qid))
                    if not ra or not rb:
                        continue
                    ok_a, ok_b = fn(ra), fn(rb)
                    if ok_a and ok_b:
                        both_ok.append(qid)
                    elif ok_a and not ok_b:
                        a_only.append(qid)
                    elif not ok_a and ok_b:
                        b_only.append(qid)
                    else:
                        both_bad.append(qid)
                paired[f"{m_a}_vs_{m_b}__{metric_key}"] = {
                    "method_a": m_a,
                    "method_b": m_b,
                    "both_correct": len(both_ok),
                    f"{m_a}_only_correct": len(a_only),
                    f"{m_b}_only_correct": len(b_only),
                    "both_incorrect": len(both_bad),
                    f"{m_a}_wins_qids": a_only,
                    f"{m_b}_wins_qids": b_only,
                }

    # Write per_query_comparison.csv
    csv_path = out_dir / "per_query_comparison.csv"
    fieldnames = ["query_id", "expected_property", "difficulty", "gt_compile_result"]
    for m in methods:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", m).strip("_").lower()
        fieldnames.extend([
            f"{slug}_cov_at_k",
            f"{slug}_llm_pred",
            f"{slug}_actual_compile",
            f"{slug}_compile_match",
            f"{slug}_strict_match",
        ])
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q in selected_queries:
            qid = q["query_id"]
            row_out: dict[str, Any] = {
                "query_id": qid,
                "expected_property": q["expected_property"],
                "difficulty": q["difficulty"],
                "gt_compile_result": ground_truth_compile_result(q),
            }
            for m in methods:
                slug = re.sub(r"[^A-Za-z0-9]+", "_", m).strip("_").lower()
                rec = by_method_qid.get((m, qid))
                if rec:
                    actual = rec["compiler_runs"][primary_compiler]["compile_result"]
                    gt = rec["gt_compile_result"]
                    pred = rec["llm_expected_compile_result"]
                    row_out[f"{slug}_cov_at_k"] = int(rec["retrieval_complete_coverage@k"])
                    row_out[f"{slug}_llm_pred"] = pred
                    row_out[f"{slug}_actual_compile"] = actual
                    row_out[f"{slug}_compile_match"] = int(actual == gt)
                    row_out[f"{slug}_strict_match"] = int(actual == gt and pred == gt)
            writer.writerow(row_out)

    summary = {
        "config": args_meta,
        "compilers": {c: compiler_version(c) for c in compilers},
        "n_queries_evaluated": len(selected_queries),
        "methods": method_summaries,
        "paired_comparisons": paired,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write human-readable RESULTS.md
    lines = [
        "# Generated C++23 Test Compiler Evaluation",
        "",
        f"- **Queries evaluated:** {len(selected_queries)} (`subset={args_meta['subset']}`, `top_k={args_meta['top_k']}`, `experiment={args_meta['experiment']}`)",
        f"- **Backend:** `{args_meta['backend']}` (`model={args_meta['model'] or 'default'}`)",
        f"- **Primary compiler:** `{primary_compiler}` (`{summary['compilers'][primary_compiler]}`)",
        f"- **Flags:** `{' '.join(COMPILER_FLAGS)}`",
        "",
        "## Overall comparison",
        "",
        "| Method | Cov@k | Recall@k | Compile Match | Pred Match | Self-Consistent | Strict Pass/Fail Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in methods:
        ov = method_summaries[m]["overall"]
        if ov["n"] == 0:
            continue
        lines.append(
            f"| {m} | {ov['retrieval_coverage@k']*100:.1f}% | {ov['retrieval_recall@k']*100:.1f}% | "
            f"{ov['compile_match_rate']*100:.1f}% | {ov['pred_match_rate']*100:.1f}% | "
            f"{ov['self_consistency_rate']*100:.1f}% | {ov['strict_pass_fail_accuracy']*100:.1f}% |"
        )
    if paired:
        lines.extend(["", "## Paired comparison", ""])
        for label, p in paired.items():
            m_a, m_b = p["method_a"], p["method_b"]
            lines.append(f"### `{label}`")
            lines.append(
                f"- Both correct: **{p['both_correct']}**, "
                f"{m_a} only: **{p[f'{m_a}_only_correct']}**, "
                f"{m_b} only: **{p[f'{m_b}_only_correct']}**, "
                f"Both incorrect: **{p['both_incorrect']}**"
            )
            if p[f"{m_a}_wins_qids"]:
                lines.append(f"- {m_a} wins: `{', '.join(p[f'{m_a}_wins_qids'])}`")
            if p[f"{m_b}_wins_qids"]:
                lines.append(f"- {m_b} wins: `{', '.join(p[f'{m_b}_wins_qids'])}`")
            lines.append("")
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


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
