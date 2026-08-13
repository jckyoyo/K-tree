from __future__ import annotations

from itertools import combinations, combinations_with_replacement
from time import perf_counter

from .model import Graph, Instance, Solution, is_spanning_tree


def enumerate_spanning_trees(graph: Graph, limit: int | None = None) -> list[tuple[int, ...]]:
    trees: list[tuple[int, ...]] = []
    for subset in combinations(range(graph.m), graph.n - 1):
        if is_spanning_tree(graph, subset):
            trees.append(subset)
            if limit is not None and len(trees) > limit:
                raise RuntimeError(f"spanning-tree enumeration exceeded limit={limit}")
    return trees


def solve_by_enumeration(instance: Instance, max_trees: int = 5000, max_families: int = 2_000_000) -> Solution:
    started = perf_counter()
    if not instance.capacity_screen():
        return Solution(status="infeasible", runtime_seconds=perf_counter() - started, message="capacity screen")
    trees = enumerate_spanning_trees(instance.graph, limit=max_trees)
    family_count = 0
    best_cost: int | None = None
    best_family: tuple[int, ...] | None = None
    edge_sets = [set(tree) for tree in trees]
    tree_costs = [sum(instance.graph.edges[e].weight for e in tree) for tree in trees]
    for family in combinations_with_replacement(range(len(trees)), instance.k):
        family_count += 1
        if family_count > max_families:
            return Solution(
                status="limit",
                runtime_seconds=perf_counter() - started,
                message=f"family enumeration exceeded {max_families}",
                raw={"spanning_trees": len(trees), "families_checked": family_count - 1},
            )
        cost = sum(tree_costs[idx] for idx in family)
        if best_cost is not None and cost >= best_cost:
            continue
        mu = [0] * instance.graph.m
        shared = 0
        feasible = True
        for tree_idx in family:
            for edge_idx in edge_sets[tree_idx]:
                mu[edge_idx] += 1
                if mu[edge_idx] == 2:
                    shared += 1
                if mu[edge_idx] > instance.r or shared > instance.delta:
                    feasible = False
                    break
            if not feasible:
                break
        if feasible:
            best_cost = cost
            best_family = family
    elapsed = perf_counter() - started
    if best_family is None:
        return Solution(
            status="infeasible",
            runtime_seconds=elapsed,
            raw={"spanning_trees": len(trees), "families_checked": family_count},
        )
    return Solution(
        status="optimal",
        trees=[list(trees[idx]) for idx in best_family],
        objective=float(best_cost),
        runtime_seconds=elapsed,
        raw={"spanning_trees": len(trees), "families_checked": family_count},
    )

