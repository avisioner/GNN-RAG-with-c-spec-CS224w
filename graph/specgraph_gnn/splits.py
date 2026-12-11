"""Shared query-fold assignment and seeds for the GNN evaluations."""
from __future__ import annotations

import random
from typing import Any

from gnn_common import graph_common

SEEDS = (0, 1, 2)
N_FOLDS = 5
FOLD_SEED = 0
DIFFS = graph_common.DIFFICULTIES


def stratified_folds(queries: list[dict[str, Any]], k: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[str, int]:
    """Assign query IDs to balanced folds within normalized difficulty groups."""
    rng = random.Random(seed)
    fold: dict[str, int] = {}
    start = 0
    for d in DIFFS:
        qids = sorted(q["query_id"] for q in queries if q["difficulty_norm"] == d)
        rng.shuffle(qids)
        for i, qid in enumerate(qids):
            fold[qid] = (start + i) % k
        start += len(qids)          # continue the round-robin so fold sizes stay balanced
    return fold


def val_fold(test_fold: int) -> int:
    """Use the next fold for validation, wrapping after the final fold."""
    return (test_fold + 1) % N_FOLDS
