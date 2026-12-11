"""Syntax-only compiler checks and paired pass/fail reports."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

DEFAULT_COMPILER = "clang++"
COMPILER_FLAGS = ["-std=c++23", "-fsyntax-only", "-pedantic-errors", "-Werror=macro-redefined"]


def compile_cpp23(
    code: str,
    compiler: str = DEFAULT_COMPILER,
    flags: list[str] | None = None,
    timeout_s: int = 15,
) -> dict[str, Any]:
    use_flags = list(flags) if flags is not None else list(COMPILER_FLAGS)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "snippet.cpp"
        source.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [compiler, *use_flags, str(source)],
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
