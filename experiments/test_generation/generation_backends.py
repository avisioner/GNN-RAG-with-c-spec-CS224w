"""Prompt schema, response parsing and model backends for C++23 generation."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from typing import Any
import urllib.error
import urllib.request

DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"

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
