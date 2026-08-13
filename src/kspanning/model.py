from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Edge:
    u: int
    v: int
    weight: int = 1
    label: str = ""

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise ValueError("loops are not allowed")
        if self.weight < 0:
            raise ValueError("edge weights must be nonnegative")


@dataclass(slots=True)
class Graph:
    n: int
    edges: list[Edge]
    name: str = "graph"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n < 2:
            raise ValueError("a graph must have at least two vertices")
        for edge in self.edges:
            if not (0 <= edge.u < self.n and 0 <= edge.v < self.n):
                raise ValueError(f"edge endpoint outside [0,{self.n}): {edge}")

    @property
    def m(self) -> int:
        return len(self.edges)

    def adjacency(self) -> list[list[tuple[int, int]]]:
        adj: list[list[tuple[int, int]]] = [[] for _ in range(self.n)]
        for idx, edge in enumerate(self.edges):
            adj[edge.u].append((edge.v, idx))
            adj[edge.v].append((edge.u, idx))
        return adj

    def is_connected(self) -> bool:
        seen = {0}
        stack = [0]
        adj = self.adjacency()
        while stack:
            u = stack.pop()
            for v, _ in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == self.n

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "name": self.name,
            "metadata": self.metadata,
            "edges": [asdict(edge) for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Graph":
        raw_edges = data.get("edges", [])
        if not isinstance(raw_edges, list):
            raise ValueError("edges must be a list")
        return cls(
            n=int(data["n"]),
            name=str(data.get("name", "graph")),
            metadata=dict(data.get("metadata", {})),
            edges=[Edge(**edge) for edge in raw_edges],
        )


@dataclass(slots=True)
class Instance:
    graph: Graph
    k: int
    r: int
    delta: int
    name: str = "instance"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be positive")
        if self.r < 1:
            raise ValueError("r must be positive")
        self.delta = min(max(int(self.delta), 0), self.graph.m)

    @property
    def R(self) -> int:
        return self.k * (self.graph.n - 1)

    def capacity_screen(self) -> bool:
        return self.graph.is_connected() and self.R <= self.graph.m + (self.r - 1) * self.delta

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "k": self.k,
            "r": self.r,
            "delta": self.delta,
            "metadata": self.metadata,
            "graph": self.graph.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Instance":
        return cls(
            graph=Graph.from_dict(dict(data["graph"])),
            k=int(data["k"]),
            r=int(data["r"]),
            delta=int(data["delta"]),
            name=str(data.get("name", "instance")),
            metadata=dict(data.get("metadata", {})),
        )

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def read_json(cls, path: Path) -> "Instance":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass(slots=True)
class Solution:
    status: str
    trees: list[list[int]] = field(default_factory=list)
    objective: float | None = None
    runtime_seconds: float | None = None
    solver_nodes: float | None = None
    best_bound: float | None = None
    gap: float | None = None
    message: str = ""
    raw: dict[str, object] = field(default_factory=dict)

    def multiplicities(self, m: int) -> list[int]:
        mu = [0] * m
        for tree in self.trees:
            for edge_idx in tree:
                mu[edge_idx] += 1
        return mu

    def shared_edges(self, m: int) -> list[int]:
        return [idx for idx, value in enumerate(self.multiplicities(m)) if value >= 2]


class DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def is_spanning_tree(graph: Graph, edge_indices: Iterable[int]) -> bool:
    indices = list(edge_indices)
    if len(indices) != graph.n - 1 or len(set(indices)) != len(indices):
        return False
    dsu = DisjointSet(graph.n)
    for idx in indices:
        if not (0 <= idx < graph.m):
            return False
        edge = graph.edges[idx]
        if not dsu.union(edge.u, edge.v):
            return False
    root = dsu.find(0)
    return all(dsu.find(v) == root for v in range(graph.n))


def validate_solution(instance: Instance, solution: Solution, tol: float = 1e-6) -> list[str]:
    errors: list[str] = []
    if solution.status != "optimal":
        return errors
    if len(solution.trees) != instance.k:
        errors.append(f"expected {instance.k} trees, got {len(solution.trees)}")
        return errors
    for idx, tree in enumerate(solution.trees):
        if not is_spanning_tree(instance.graph, tree):
            errors.append(f"tree {idx} is not a spanning tree")
    mu = solution.multiplicities(instance.graph.m)
    if mu and max(mu) > instance.r:
        errors.append(f"maximum multiplicity {max(mu)} exceeds r={instance.r}")
    shared = sum(value >= 2 for value in mu)
    if shared > instance.delta:
        errors.append(f"shared support {shared} exceeds delta={instance.delta}")
    cost = sum(mu[idx] * edge.weight for idx, edge in enumerate(instance.graph.edges))
    if solution.objective is None or abs(cost - solution.objective) > tol:
        errors.append(f"reported objective {solution.objective} differs from recomputed cost {cost}")
    return errors

