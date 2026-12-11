# Library question development notes

These historical notes describe candidate generation and query authoring. Command and file names refer to the development workspace.

## How the library rows were added

`specqa-001`..`specqa-119` stayed frozen. The 81 library rows were added in three stages: candidate chains, a prompt file, then authored benchmark rows. `scripts/benchmark_generation/build_and_verify_benchmark_v2.py --write` was not used. That path rebuilds the file from the core `cand-*` table and would replace the frozen rows.

### 1. Candidate subgraphs

`scripts/benchmark_generation/sample_candidate_subgraphs.py --library` reads `chunks.jsonl` and writes `data/benchmark/candidate_subgraphs_library.jsonl`. It does not touch `candidate_subgraphs_v2.jsonl`.

A candidate is a path of one or two `references` edges inside the 18 library chapters. A 2-edge path is preferred and is labeled `multi_hop`. One edge is `two_clause`. The path stops at two edges because a 2-layer R-GCN cannot see a third hop.

An edge is kept only when the citing sentence, after notes and examples are removed, actually imposes a requirement: a shall, an ill-formed, a models or meets, an only-if or unless, or a labeled Mandates, Preconditions, Constraints, Throws, Expects, or Ensures. The sentence must name the target as `[clause.id]` or as a concept token that contains `_` or `-`. A parenthetical definition, a glossary cite, and a hop into `intro.object`, `basic.types.general`, `basic.fundamental`, `expr.const`, or `conv.rank` are dropped. Synopsis clauses are not primaries. The second sentence of a 2-edge path has to share an identifier or a long content word with the first, so the two hops are about the same construct.

Targets that a syntax-only compile cannot decide were blocked: `res.on.data.races`, `concepts.equality`, `res.on.exception.handling`, and `fs.err.report`. Edges rejected in review are stored in `REJECTED_LIBRARY_EDGES` and are not proposed again.

The first rounds took one new chain per chapter (`--per-chapter 1`), appending after the locked rows so a primary clause and an edge are not reused. Those 28 chains (`lib-001`..`lib-028`) were reviewed. Three evidence chunks were corrected (`concept.booleantestable#p1`, `locale.facet#p1`, `swappable.requirements#p2`), one chain was shortened by dropping `concepts.equality`, and the rejected edges above were removed. Ids were then renumbered so they stay sequential. To reach 200 benchmark rows, later rounds used `--per-chapter 6` and one more `--per-chapter 1` pass. The file now holds `lib-001`..`lib-093`. A chapter may be the primary of at most 12 chains, and a clause id may appear in at most two chains once chains already copied into the benchmark are counted once.

Check the file before authoring:

```text
python3.13 scripts/benchmark_generation/build_and_verify_benchmark_v2.py --library --verify
```

That command checks the path, the citing sentence, the chunk ids, the clause cap, and the chapter cap. It prints `failures: []` when the manifest is usable. It does not write queries.

### 2. Prompt file

```text
python3.13 scripts/benchmark_generation/build_and_verify_benchmark_v2.py --library --export-prompts data/benchmark/library_stage2_prompts.jsonl
```

`data/benchmark/library_stage2_prompts.jsonl` is one JSON object per candidate, not a benchmark row. The export of the reviewed 28 chains is what is stored: `lib-001` through `lib-028`. Each object has `candidate_id`, `difficulty`, `gold_clause_ids`, `chapters`, `subgraph_pattern`, `citation_edges`, and `prompt`.

The prompt is the instruction for the next stage. It quotes the citing sentence of each hop and asks for `query`, `code`, `concept`, `expected_property`, and `source`. It says to look in `libcxx/test/std/` or `libstdc++-v3/testsuite/`, to skip `libcxx/test/libcxx/`, to keep a later clause even when no single test file covers the whole path, and to avoid clause ids and the words "this code" in the question. `Mandates` and `Constraints` are `ill_formed`. `Preconditions` are `undefined_behavior` unless the sentence says the program is ill-formed.

### 3. Append to the benchmark

Each prompt was filled by hand and compiled before the row was appended.

The program is a short complete snippet that includes the header the clause names. `ill_formed` must fail the clang++ command above, and the diagnostic must be the rule in the citing sentence. A missing header, a missing member, or a typo is a bad snippet, so that candidate stays in the candidate file and is not appended. Every other property must pass. A precondition that the compiler does not diagnose is `undefined_behavior` with `compile_result` `pass` when the snippet violates it, and `well_defined` when the snippet satisfies it. Runtime checks such as `format` of `%q` or `regex_match` with `match_not_bol` are syntax-only: the stored property is `well_defined` when the program is well-formed.

`query` names the construct and still makes sense with the code hidden. `gold_clause_ids` and `gold_evidence` are copied from the candidate, in order. `source` points at a real `libcxx/test/std` file. The commit is the local llvm-project tree that contains that file, `d0a9d2f12c154a5d32425dbc6c91ee799dc36737`, which is newer than the commit on `specqa-001`..`specqa-119`. `line_start` is a line in that test that mentions the API. `scripts/cpp23_benchmark_seed.json` was only a directory index for finding those tests.

Accepted objects were appended as single JSON lines, starting at `specqa-120`. Of the 93 candidates, 81 became rows. The 12 that did not are `lib-002`, `lib-009`, `lib-017`, `lib-030`, `lib-033`, `lib-055`, `lib-056`, `lib-061`, `lib-062`, `lib-072`, `lib-079`, and `lib-091`. This Apple clang has no `<stacktrace>`, `<generator>`, or `<spanstream>`, and this libc++ has no `views::zip_transform`, `views::join_with`, `views::slide`, `clock_cast`, `is_clock`, or `basic_const_iterator`. `common_iterator<int*, default_sentinel_t>` does not satisfy `sentinel_for` here. `contents` → `headers` and `support.signal` → `stmt.dcl` do not produce a diagnostic of that rule.
