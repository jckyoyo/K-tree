from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations

from .model import Edge, Graph


@dataclass(slots=True)
class ExactCoverInstance:
    d: int
    q: int
    sets: list[tuple[int, ...]]
    planted_cover: list[int] | None = None

    @property
    def universe_size(self) -> int:
        return self.d * self.q


def has_exact_cover(instance: ExactCoverInstance) -> bool:
    full = (1 << instance.universe_size) - 1
    masks = []
    for subset in instance.sets:
        mask = 0
        for x in subset:
            mask |= 1 << x
        masks.append(mask)

    by_element: list[list[int]] = [[] for _ in range(instance.universe_size)]
    for idx, subset in enumerate(instance.sets):
        for x in subset:
            by_element[x].append(idx)

    def search(covered: int, chosen: int) -> bool:
        if covered == full:
            return chosen == instance.q
        if chosen >= instance.q:
            return False
        x = next(i for i in range(instance.universe_size) if not (covered >> i) & 1)
        for set_idx in by_element[x]:
            mask = masks[set_idx]
            if covered & mask == 0 and search(covered | mask, chosen + 1):
                return True
        return False

    return search(0, 0)


def random_xcd(d: int, q: int, extra_sets: int, seed: int, want_yes: bool = True) -> ExactCoverInstance:
    rng = random.Random(seed)
    universe = list(range(d * q))
    base = [tuple(universe[i * d : (i + 1) * d]) for i in range(q)]
    all_sets = list(combinations(universe, d))
    rng.shuffle(all_sets)
    if want_yes:
        selected = list(base)
        seen = set(selected)
        for subset in all_sets:
            if subset not in seen:
                selected.append(subset)
                seen.add(subset)
                if len(selected) >= q + extra_sets:
                    break
        return ExactCoverInstance(d, q, selected, planted_cover=list(range(q)))

    # Search deterministically for a small NO instance with the requested cardinality.
    target = max(q, q + extra_sets)
    for _ in range(2000):
        selected = rng.sample(all_sets, min(target, len(all_sets)))
        candidate = ExactCoverInstance(d, q, sorted(selected))
        if not has_exact_cover(candidate):
            return candidate
    raise RuntimeError("could not sample a NO exact-cover instance; reduce extra_sets")


def reduction_graph(xc: ExactCoverInstance, r0: int, k: int) -> Graph:
    if r0 < 4 or k <= r0:
        raise ValueError("the reduction requires r0 >= 4 and k > r0")
    d = r0 - 1
    if xc.d != d:
        raise ValueError("exact-cover block size must equal r0 - 1")
    g = k - d
    edges: list[Edge] = []
    labels: set[str] = set()

    def add(u: int, v: int, label: str) -> None:
        if label in labels:
            raise ValueError(f"duplicate edge label {label}")
        labels.add(label)
        edges.append(Edge(u, v, 1, label))

    next_vertex = 2 * k
    element_vertex: dict[int, int] = {}
    for x in range(xc.universe_size):
        element_vertex[x] = next_vertex
        next_vertex += 1
    set_vertex: dict[int, int] = {}
    private_vertex: dict[tuple[int, int], int] = {}
    for a_idx, subset in enumerate(xc.sets):
        set_vertex[a_idx] = next_vertex
        next_vertex += 1
        for x in subset:
            private_vertex[a_idx, x] = next_vertex
            next_vertex += 1

    for u, v in combinations(range(2 * k), 2):
        add(u, v, f"core_{u}_{v}")
    for x, ax in element_vertex.items():
        for j in range(k - 1):
            add(ax, j, f"element_anchor_{x}_{j}")
    for a_idx, subset in enumerate(xc.sets):
        va = set_vertex[a_idx]
        for t in range(g):
            add(va, k - 1 + t, f"gate_{a_idx}_{t}")
        for x in subset:
            p = private_vertex[a_idx, x]
            add(va, p, f"incidence_vp_{a_idx}_{x}")
            add(p, element_vertex[x], f"incidence_pa_{a_idx}_{x}")
            for j in range(k - 1):
                add(p, j, f"private_anchor_{a_idx}_{x}_{j}")

    expected_n = 2 * k + d * xc.q + (d + 1) * len(xc.sets)
    expected_m = k * (2 * k - 1) + (k - 1) * d * xc.q + g * len(xc.sets) + (k + 1) * d * len(xc.sets)
    if next_vertex != expected_n or len(edges) != expected_m:
        raise AssertionError("reduction graph count identity failed")
    graph = Graph(
        next_vertex,
        edges,
        name=f"xcd_reduction_d{d}_q{xc.q}_l{len(xc.sets)}_r{r0}_k{k}",
        metadata={
            "family": "exact_cover_reduction",
            "d": d,
            "q": xc.q,
            "ell": len(xc.sets),
            "r0": r0,
            "k": k,
            "has_exact_cover": has_exact_cover(xc),
            "sets": [list(s) for s in xc.sets],
            "expected_n": expected_n,
            "expected_m": expected_m,
        },
    )
    if k * (graph.n - 1) - graph.m != d * xc.q:
        raise AssertionError("global saturation identity failed")
    return graph

