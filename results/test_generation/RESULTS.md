# Generated C++23 Test Compiler Evaluation

- **Queries evaluated:** 35 (`subset=disagree`, `top_k=5`, `experiment=holdout`)
- **Backend:** `ollama` (`model=qwen2.5-coder:3b`)
- **Primary compiler:** `/usr/bin/clang++` (`Apple clang version 17.0.0 (clang-1700.6.3.2)`)
- **Flags:** `-std=c++23 -fsyntax-only -pedantic-errors -Werror=macro-redefined`

## Overall comparison

| Method | Cov@k | Recall@k | Compile Match | Pred Match | Self-Consistent | Strict Pass/Fail Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R-GCN | 71.4% | 81.9% | 51.4% | 85.7% | 48.6% | 42.9% |
| MLP | 62.9% | 81.4% | 65.7% | 85.7% | 57.1% | 54.3% |
| hybrid_rrf | 22.9% | 55.7% | 60.0% | 80.0% | 45.7% | 42.9% |

## Paired comparison

### `R-GCN_vs_MLP__compile_match`
- Both correct: **16**, R-GCN only: **2**, MLP only: **7**, Both incorrect: **10**
- R-GCN wins: `specqa-187, specqa-193`
- MLP wins: `specqa-032, specqa-034, specqa-051, specqa-054, specqa-084, specqa-192, specqa-196`

### `R-GCN_vs_MLP__strict_pass_fail`
- Both correct: **12**, R-GCN only: **3**, MLP only: **7**, Both incorrect: **13**
- R-GCN wins: `specqa-187, specqa-191, specqa-193`
- MLP wins: `specqa-032, specqa-034, specqa-051, specqa-084, specqa-112, specqa-192, specqa-196`

### `R-GCN_vs_hybrid_rrf__compile_match`
- Both correct: **15**, R-GCN only: **3**, hybrid_rrf only: **6**, Both incorrect: **11**
- R-GCN wins: `specqa-033, specqa-191, specqa-193`
- hybrid_rrf wins: `specqa-032, specqa-054, specqa-080, specqa-084, specqa-127, specqa-170`

### `R-GCN_vs_hybrid_rrf__strict_pass_fail`
- Both correct: **10**, R-GCN only: **5**, hybrid_rrf only: **5**, Both incorrect: **15**
- R-GCN wins: `specqa-009, specqa-033, specqa-152, specqa-191, specqa-193`
- hybrid_rrf wins: `specqa-032, specqa-054, specqa-080, specqa-084, specqa-170`

