#!/usr/bin/env python3
"""Tests for the test generation & compiler pass/fail evaluation pipeline."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pipeline as pipe  # noqa: E402


requires_clang = unittest.skipUnless(shutil.which(pipe.DEFAULT_COMPILER), "clang++ is required")


class TestGenerationPipeline(unittest.TestCase):
    def test_prompt_does_not_leak_gold_code_or_label(self) -> None:
        benchmark = pipe.load_json_records(pipe.DEFAULT_BENCHMARK)
        chunks = pipe.load_json_records(pipe.DEFAULT_CHUNKS)
        clause_texts = pipe.build_clause_texts(chunks, max_clause_chars=1000)
        rankings = pipe.load_rankings(pipe.DEFAULT_RANKINGS, experiment="holdout", seed=0)

        row = benchmark[0]
        retrieved = pipe.get_retrieved_clauses("R-GCN", row, rankings, top_k=5)
        prompt = pipe.build_user_prompt(row["query"], retrieved, clause_texts)

        self.assertIn(row["query"], prompt)
        self.assertNotIn(row["code"], prompt)
        self.assertNotIn("ill_formed", prompt.split("Respond with a JSON object")[0])
        schema_keys = list(pipe.RESPONSE_JSON_SCHEMA["properties"].keys())
        self.assertLess(schema_keys.index("rationale"), schema_keys.index("expected_compile_result"))

    @requires_clang
    def test_real_compiler_pass_and_fail(self) -> None:
        pass_res = pipe.compile_cpp23("int f(int x) { return x + 1; }")
        fail_res = pipe.compile_cpp23("void g() { bool b = true; ++b; }")
        self.assertEqual(pass_res["compile_result"], "pass")
        self.assertEqual(pass_res["returncode"], 0)
        self.assertEqual(fail_res["compile_result"], "fail")
        self.assertNotEqual(fail_res["returncode"], 0)

    def test_ollama_backend_payload_and_fallback(self) -> None:
        seen_bodies: list[dict[str, object]] = []
        seen_urls: list[str] = []

        class _FakeResp:
            def __init__(self, body: dict[str, object]) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def fake_urlopen(req, timeout=0):  # noqa: ANN001, ARG001
            seen_urls.append(req.full_url)
            body = json.loads(req.data.decode("utf-8"))
            seen_bodies.append(body)
            if isinstance(body.get("format"), dict):
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"")
                )
            return _FakeResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "expected_compile_result": "fail",
                                "expected_property": "ill_formed",
                                "code": "void g() { bool b = true; ++b; }",
                                "cited_clauses": ["expr.pre.incr"],
                                "rationale": "prefix ++ forbids bool",
                            }
                        )
                    }
                }
            )

        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434/v1"}):
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                parsed, _raw = pipe.call_ollama_api("test prompt", model="", timeout_s=30)

        self.assertEqual(seen_urls, ["http://127.0.0.1:11434/api/chat"] * 2)
        self.assertEqual(seen_bodies[0]["model"], pipe.DEFAULT_OLLAMA_MODEL)
        self.assertEqual(seen_bodies[0]["options"], {"temperature": 0.0, "seed": 0, "num_predict": 768})
        self.assertEqual(seen_bodies[1]["format"], "json")
        self.assertEqual(parsed["expected_compile_result"], "fail")

    @requires_clang
    def test_end_to_end_mock_disagree_subset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "run_pipeline.py"),
                "--backend",
                "mock",
                "--subset",
                "disagree",
                "--top-k",
                "5",
                "--output-dir",
                str(out_dir),
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
            self.assertIn("strict_pass_fail_accuracy", proc.stdout)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["n_queries_evaluated"], 19)
            self.assertGreater(
                summary["methods"]["R-GCN"]["overall"]["retrieval_coverage@k"],
                summary["methods"]["MLP"]["overall"]["retrieval_coverage@k"],
            )
            self.assertTrue((out_dir / "generations.jsonl").is_file())
            self.assertTrue((out_dir / "per_query_comparison.csv").is_file())
            self.assertTrue((out_dir / "RESULTS.md").is_file())

            # Re-running without --force should reuse cached generations cleanly.
            subprocess.run(cmd, text=True, capture_output=True, check=True)
            lines = (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 19 * 2)

    @requires_clang
    def test_baseline_ranked_results_loader_and_multi_method_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            baseline_file = tmp_path / "ranked_results.jsonl"
            benchmark = pipe.load_json_records(pipe.DEFAULT_BENCHMARK)[:4]
            with baseline_file.open("w", encoding="utf-8") as f:
                for row in benchmark:
                    f.write(
                        json.dumps(
                            {
                                "query_id": row["query_id"],
                                "results": {
                                    "bm25": ["expr.pre"],
                                    "dense": ["expr.pre.incr"],
                                    "hybrid_rrf": list(row["gold_clause_ids"]),
                                },
                            }
                        )
                        + "\n"
                    )

            out_dir = tmp_path / "out"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "run_pipeline.py"),
                "--backend",
                "mock",
                "--baseline-rankings",
                str(baseline_file),
                "--methods",
                "R-GCN,MLP,hybrid_rrf,bm25",
                "--subset",
                "all",
                "--limit",
                "4",
                "--top-k",
                "5",
                "--workers",
                "4",
                "--output-dir",
                str(out_dir),
            ]
            subprocess.run(cmd, text=True, capture_output=True, check=True)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary["methods"].keys()), {"R-GCN", "MLP", "hybrid_rrf", "bm25"})
            self.assertIn("R-GCN_vs_MLP__strict_pass_fail", summary["paired_comparisons"])
            self.assertIn("R-GCN_vs_hybrid_rrf__strict_pass_fail", summary["paired_comparisons"])
            self.assertIn("R-GCN_vs_bm25__strict_pass_fail", summary["paired_comparisons"])

    def test_saved_run_matches_current_inputs_and_rankings(self) -> None:
        saved = Path(__file__).resolve().parent / "results"
        records = pipe.load_json_records(saved / "generations.jsonl")
        benchmark = pipe.load_json_records(pipe.DEFAULT_BENCHMARK)
        chunks = pipe.load_json_records(pipe.DEFAULT_CHUNKS)
        clauses = pipe.build_clause_texts(chunks, max_clause_chars=800)
        rankings = pipe.load_rankings(pipe.DEFAULT_RANKINGS, experiment="holdout", seed=0)
        rankings.update(pipe.load_baseline_rankings(pipe.DEFAULT_BASELINE_RANKINGS))
        methods = ["R-GCN", "MLP", "hybrid_rrf"]
        selected = pipe.select_queries(benchmark, methods, rankings, 5, "disagree", None, None)
        queries = {row["query_id"]: row for row in selected}

        self.assertEqual(len(queries), 35)
        self.assertEqual(len(records), len(queries) * len(methods))
        self.assertEqual({(row["query_id"], row["method"]) for row in records},
                         {(query_id, method) for query_id in queries for method in methods})
        for row in records:
            query = queries[row["query_id"]]
            retrieved = pipe.get_retrieved_clauses(row["method"], query, rankings, top_k=5)
            prompt = pipe.build_user_prompt(query["query"], retrieved, clauses)
            with self.subTest(query_id=row["query_id"], method=row["method"]):
                self.assertEqual(retrieved, row["retrieved_clauses"])
                self.assertEqual(pipe.prompt_sha256(prompt, row["backend"], row["model"]), row["prompt_hash"])

    def test_baseline_fallback_to_architecture_csv(self) -> None:
        loaded = pipe.load_baseline_rankings(
            Path("/nonexistent/ranked_results.jsonl"),
            pipe.DEFAULT_ANALYSIS_RANKINGS,
        )
        self.assertIn(("hybrid_rrf", "specqa-001"), loaded)
        self.assertIn(("dense", "specqa-001"), loaded)
        self.assertIn(("bm25", "specqa-001"), loaded)
        self.assertGreaterEqual(len(loaded[("hybrid_rrf", "specqa-001")]["top_10"]), 5)


if __name__ == "__main__":
    unittest.main()
