"""Degree-preserving null graphs for directed clause references."""
from __future__ import annotations

import random
from collections import Counter

Edge = tuple[str, str]
SWAPS_PER_EDGE = 10


def undirected(a: str, b: str) -> Edge:
    """Canonicalize an unordered pair of clause IDs."""
    return (a, b) if a < b else (b, a)


def degree_counts(edges: set[Edge]) -> tuple[Counter, Counter, Counter]:
    """Return outgoing, incoming and unique-neighbor degree counters."""
    neighbors = {undirected(a, b) for a, b in edges}
    return (Counter(a for a, _ in edges), Counter(b for _, b in edges),
            Counter(v for edge in neighbors for v in edge))


def swap_edges(edges: set[Edge], seed: int) -> tuple[set[Edge], dict[str, int]]:
    """Swap targets of one-way links and endpoints of mutual pairs separately.

    Retaining mutual degree as well as in/out degree preserves each clause's
    unique-neighbor degree, the feature used by the original reranker.
    """
    if any(a == b for a, b in edges):
        raise ValueError("Reference graph contains a self-loop")
    mutual = sorted((a, b) for a, b in edges if a < b and (b, a) in edges)
    one_way = sorted((a, b) for a, b in edges if (b, a) not in edges)
    occupied = {undirected(a, b) for a, b in edges}
    rng = random.Random(seed)

    def mix(pairs: list[Edge], reciprocal: bool) -> int:
        goals = SWAPS_PER_EDGE * len(pairs)
        accepted = 0
        if len(pairs) < 2:
            return 0
        for _ in range(10 * goals):
            i, j = rng.sample(range(len(pairs)), 2)
            a, b = pairs[i]
            c, d = pairs[j]
            if len({a, b, c, d}) < 4:
                continue
            if reciprocal and rng.getrandbits(1):
                c, d = d, c
            new_i, new_j = undirected(a, d), undirected(c, b)
            if new_i in occupied or new_j in occupied:
                continue
            occupied.remove(undirected(a, b))
            occupied.remove(undirected(c, d))
            occupied.update((new_i, new_j))
            pairs[i], pairs[j] = (new_i, new_j) if reciprocal else ((a, d), (c, b))
            accepted += 1
            if accepted == goals:
                break
        return accepted

    mutual_swaps = mix(mutual, reciprocal=True)
    one_way_swaps = mix(one_way, reciprocal=False)
    rewired = set(one_way) | set(mutual) | {(b, a) for a, b in mutual}
    if len(rewired) != len(edges) or degree_counts(rewired) != degree_counts(edges):
        raise RuntimeError(f"Rewired graph with seed {seed} changed clause degrees")
    return rewired, {
        "seed": seed, "one_way_swaps": one_way_swaps, "mutual_swaps": mutual_swaps,
        "directed_edges_retained": len(edges & rewired),
        "neighbor_pairs_retained": len({undirected(a, b) for a, b in edges} & occupied),
    }
