from __future__ import annotations

import math
import random
from itertools import combinations

from .model import Edge, Graph


def _weight(rng: random.Random, mode: str, u: int, v: int, points: list[tuple[float, float]] | None = None) -> int:
    if mode == "unit":
        return 1
    if mode == "ties":
        return rng.randint(1, 4)
    if mode == "heavy_tail":
        return max(1, min(1000, int(round(math.exp(rng.gauss(2.4, 1.0))))))
    if mode == "geometric" and points is not None:
        x1, y1 = points[u]
        x2, y2 = points[v]
        return max(1, int(round(1000 * math.hypot(x1 - x2, y1 - y2))))
    return rng.randint(1, 100)


def erdos_renyi_connected(n: int, p: float, seed: int, weight_mode: str = "uniform") -> Graph:
    rng = random.Random(seed)
    chosen: set[tuple[int, int]] = set()
    # A random recursive tree guarantees connectivity without biasing toward a path.
    for v in range(1, n):
        u = rng.randrange(v)
        chosen.add((u, v))
    for u, v in combinations(range(n), 2):
        if rng.random() < p:
            chosen.add((u, v))
    edges = [Edge(u, v, _weight(rng, weight_mode, u, v), f"e{idx}") for idx, (u, v) in enumerate(sorted(chosen))]
    return Graph(n, edges, name=f"er_n{n}_p{p:.2f}_s{seed}", metadata={"family": "erdos_renyi", "p": p, "seed": seed, "weight_mode": weight_mode})


def random_geometric_connected(n: int, radius: float, seed: int) -> Graph:
    rng = random.Random(seed)
    points = [(rng.random(), rng.random()) for _ in range(n)]
    chosen: set[tuple[int, int]] = set()
    # Euclidean MST-like nearest connection to previous vertices guarantees connectivity.
    for v in range(1, n):
        u = min(range(v), key=lambda x: math.dist(points[x], points[v]))
        chosen.add((min(u, v), max(u, v)))
    for u, v in combinations(range(n), 2):
        if math.dist(points[u], points[v]) <= radius:
            chosen.add((u, v))
    edges = [Edge(u, v, _weight(rng, "geometric", u, v, points), f"e{idx}") for idx, (u, v) in enumerate(sorted(chosen))]
    return Graph(n, edges, name=f"geo_n{n}_r{radius:.2f}_s{seed}", metadata={"family": "geometric", "radius": radius, "seed": seed, "points": points})


def grid_with_shortcuts(rows: int, cols: int, shortcuts: int, seed: int, weight_mode: str = "uniform") -> Graph:
    rng = random.Random(seed)
    n = rows * cols
    chosen: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if r + 1 < rows:
                chosen.add((u, (r + 1) * cols + c))
            if c + 1 < cols:
                chosen.add((u, r * cols + c + 1))
    candidates = [pair for pair in combinations(range(n), 2) if pair not in chosen]
    rng.shuffle(candidates)
    chosen.update(candidates[:shortcuts])
    edges = [Edge(u, v, _weight(rng, weight_mode, u, v), f"e{idx}") for idx, (u, v) in enumerate(sorted(chosen))]
    return Graph(n, edges, name=f"grid_{rows}x{cols}_q{shortcuts}_s{seed}", metadata={"family": "grid_shortcuts", "rows": rows, "cols": cols, "shortcuts": shortcuts, "seed": seed, "weight_mode": weight_mode})


def planted_tree_union(n: int, k: int, r: int, delta: int, extra_edges: int, seed: int, weight_mode: str = "uniform") -> Graph:
    """Generate a connected graph containing a known bounded-overlap tree family.

    Trees are sampled subject to the requested caps. If the exact shared count cannot be
    achieved quickly, the returned metadata records the actual planted count.
    """
    rng = random.Random(seed)
    complete = list(combinations(range(n), 2))
    usage: dict[tuple[int, int], int] = {}
    trees: list[list[tuple[int, int]]] = []
    for tree_idx in range(k):
        found: list[tuple[int, int]] | None = None
        for _ in range(5000):
            order = list(range(n))
            rng.shuffle(order)
            candidate: list[tuple[int, int]] = []
            for pos in range(1, n):
                v = order[pos]
                u = order[rng.randrange(pos)]
                pair = (min(u, v), max(u, v))
                candidate.append(pair)
            new_shared = sum(usage.get(e, 0) == 1 for e in candidate)
            existing_shared = sum(value >= 2 for value in usage.values())
            if all(usage.get(e, 0) < r for e in candidate) and existing_shared + new_shared <= delta:
                found = candidate
                break
        if found is None:
            raise RuntimeError(f"could not plant tree {tree_idx}; relax n, r, or delta")
        trees.append(found)
        for pair in found:
            usage[pair] = usage.get(pair, 0) + 1
    selected = set(usage)
    candidates = [pair for pair in complete if pair not in selected]
    rng.shuffle(candidates)
    selected.update(candidates[:extra_edges])
    sorted_edges = sorted(selected)
    index = {pair: idx for idx, pair in enumerate(sorted_edges)}
    edges = [Edge(u, v, _weight(rng, weight_mode, u, v), f"e{idx}") for idx, (u, v) in enumerate(sorted_edges)]
    planted = [[index[pair] for pair in tree] for tree in trees]
    actual_shared = sum(value >= 2 for value in usage.values())
    return Graph(
        n,
        edges,
        name=f"planted_n{n}_k{k}_r{r}_d{delta}_s{seed}",
        metadata={
            "family": "planted",
            "seed": seed,
            "k": k,
            "r": r,
            "requested_delta": delta,
            "planted_shared": actual_shared,
            "planted_trees": planted,
            "weight_mode": weight_mode,
        },
    )

