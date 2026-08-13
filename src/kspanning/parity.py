from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import random
from time import perf_counter

from .finite_field import columns_rank, next_prime
from .model import Instance, Solution


@dataclass(frozen=True, slots=True)
class ParityLine:
    kind: str
    columns: tuple[int, int]
    cost: int
    tree: int | None = None
    edge: int | None = None
    copy: int | None = None


@dataclass(slots=True)
class ParityInstance:
    prime: int
    rank: int
    columns: list[list[int]]
    lines: list[ParityLine]
    R: int
    L: int
    h: int
    n: int
    m: int
    k: int
    delta: int

    @property
    def line_count(self) -> int:
        return len(self.lines)

    @property
    def column_count(self) -> int:
        return len(self.columns)


def _incidence_columns(instance: Instance, prime: int) -> list[list[int]]:
    graph = instance.graph
    rows = graph.n - 1
    result: list[list[int]] = []
    for edge in graph.edges:
        col = [0] * rows
        if edge.u < rows:
            col[edge.u] = 1
        if edge.v < rows:
            col[edge.v] = -1 % prime
        result.append(col)
    return result


def build_compressed_r3(instance: Instance, materialize: bool = True) -> ParityInstance:
    if instance.r != 3:
        raise ValueError("compressed parity construction requires r=3")
    if not instance.capacity_screen():
        raise ValueError("instance fails the capacity/connectivity screen")
    graph = instance.graph
    R = instance.R
    L = graph.m - instance.delta
    if R > graph.m + 2 * instance.delta:
        raise ValueError("instance fails the r=3 capacity screen")
    h = R + 2 * L
    rank = R + h
    prime = next_prime(3 * graph.m)
    incidence = _incidence_columns(instance, prime) if materialize else []
    vandermonde: list[list[int]] = []
    if materialize:
        for token in range(3 * graph.m):
            lam = token + 1
            vector = [1]
            for _ in range(1, h):
                vector.append((vector[-1] * lam) % prime)
            vandermonde.append(vector)
    columns: list[list[int]] = []
    lines: list[ParityLine] = []

    def append_line(a: list[int], b: list[int], **kwargs: object) -> None:
        first = len(columns)
        columns.extend((a, b))
        lines.append(ParityLine(columns=(first, first + 1), **kwargs))

    for tree in range(instance.k):
        for edge_idx, edge in enumerate(graph.edges):
            for copy in range(3):
                token = 3 * edge_idx + copy
                tree_col: list[int] = []
                cert_col: list[int] = []
                if materialize:
                    tree_col = [0] * rank
                    offset = tree * (graph.n - 1)
                    for row, value in enumerate(incidence[edge_idx]):
                        tree_col[offset + row] = value
                    cert_col = [0] * rank
                    cert_col[R:] = vandermonde[token]
                append_line(
                    tree_col,
                    cert_col,
                    kind="assignment",
                    cost=edge.weight,
                    tree=tree,
                    edge=edge_idx,
                    copy=copy,
                )
    for edge_idx in range(graph.m):
        pair: list[list[int]] = []
        for copy in (0, 1):
            cert_col: list[int] = []
            if materialize:
                cert_col = [0] * rank
                cert_col[R:] = vandermonde[3 * edge_idx + copy]
            pair.append(cert_col)
        append_line(pair[0], pair[1], kind="certification", cost=0, edge=edge_idx)
    return ParityInstance(prime, rank, columns, lines, R, L, h, graph.n, graph.m, instance.k, instance.delta)


def compression_metrics(instance: Instance) -> dict[str, int | float]:
    if instance.r != 3:
        raise ValueError("metrics require r=3")
    m, k, R, delta = instance.graph.m, instance.k, instance.R, instance.delta
    t = m + 2 * delta - R
    standard_rank = 4 * m + 2 * delta
    compressed_rank = 2 * R + 2 * (m - delta)
    standard_lines = 3 * k * m + m + (3 * m if t > 0 else 0)
    compressed_lines = 3 * k * m + m
    standard_columns = 2 * standard_lines
    compressed_columns = 2 * compressed_lines
    # Structural nonzeros: tree endpoint has at most 2, certificate endpoints are
    # dense Vandermonde vectors. This is more informative than dense row*column size.
    compressed_assignment_tree_nnz = 3 * k * m * 2
    compressed_certificate_nnz = 3 * k * m * (R + 2 * (m - delta)) + 2 * m * (R + 2 * (m - delta))
    return {
        "occurrence_target": R,
        "t": t,
        "h": R + 2 * (m - delta),
        "standard_rank": standard_rank,
        "compressed_rank": compressed_rank,
        "rank_saved": standard_rank - compressed_rank,
        "standard_lines": standard_lines,
        "compressed_lines": compressed_lines,
        "lines_saved": standard_lines - compressed_lines,
        "standard_columns": standard_columns,
        "compressed_columns": compressed_columns,
        "columns_saved": standard_columns - compressed_columns,
        "compressed_dense_entries": compressed_rank * compressed_columns,
        "compressed_structural_nnz_upper": compressed_assignment_tree_nnz + compressed_certificate_nnz,
    }


def enumerate_minimum_parity_basis(instance: Instance, max_candidates: int = 2_000_000) -> Solution:
    started = perf_counter()
    represented = build_compressed_r3(instance)
    candidates = 0
    best_cost: int | None = None
    best_lines: tuple[int, ...] | None = None
    assignment = sorted(
        (idx for idx, line in enumerate(represented.lines) if line.kind == "assignment"),
        key=lambda idx: represented.lines[idx].cost,
    )
    certification = [idx for idx, line in enumerate(represented.lines) if line.kind == "certification"]
    # Lemma 5.4 forces exactly R assignment and L certification lines. Enumerating
    # only those combinations is materially faster and also checks the theorem's
    # forced-count structure.
    for selected_assignment in combinations(assignment, represented.R):
        assignment_cost = sum(represented.lines[idx].cost for idx in selected_assignment)
        if best_cost is not None and assignment_cost >= best_cost:
            continue
        for selected_certification in combinations(certification, represented.L):
            candidates += 1
            if candidates > max_candidates:
                return Solution(
                    status="limit",
                    runtime_seconds=perf_counter() - started,
                    message=f"parity-basis enumeration exceeded {max_candidates}",
                    raw={"candidates_checked": candidates - 1},
                )
            selected = selected_assignment + selected_certification
            column_indices = [col for idx in selected for col in represented.lines[idx].columns]
            cols = [represented.columns[idx] for idx in column_indices]
            if columns_rank(cols, represented.prime) == represented.rank:
                best_cost = assignment_cost
                best_lines = selected
    if best_lines is None:
        return Solution(
            status="infeasible",
            runtime_seconds=perf_counter() - started,
            raw={"candidates_checked": candidates, "parity_lines": represented.line_count},
        )
    trees: list[list[int]] = [[] for _ in range(instance.k)]
    for idx in best_lines:
        line = represented.lines[idx]
        if line.kind == "assignment" and line.tree is not None and line.edge is not None:
            trees[line.tree].append(line.edge)
    return Solution(
        status="optimal",
        trees=trees,
        objective=float(best_cost),
        runtime_seconds=perf_counter() - started,
        raw={
            "candidates_checked": candidates,
            "selected_lines": list(best_lines),
            "parity_lines": represented.line_count,
            "matrix_rank": represented.rank,
            "prime": represented.prime,
        },
    )


def endpoint_potentials(represented: ParityInstance) -> list[int]:
    potentials = [0] * represented.column_count
    for line in represented.lines:
        if line.kind == "assignment":
            potentials[line.columns[0]] = line.cost
            potentials[line.columns[1]] = 0
    return potentials


def greedy_minimum_basis(represented: ParityInstance, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    potentials = endpoint_potentials(represented)
    buckets: dict[int, list[int]] = {}
    for idx, value in enumerate(potentials):
        buckets.setdefault(value, []).append(idx)
    order: list[int] = []
    for value in sorted(buckets):
        bucket = buckets[value]
        rng.shuffle(bucket)
        order.extend(bucket)
    basis: list[int] = []
    for idx in order:
        candidate = basis + [idx]
        if columns_rank([represented.columns[j] for j in candidate], represented.prime) == len(candidate):
            basis.append(idx)
            if len(basis) == represented.rank:
                break
    if len(basis) != represented.rank:
        raise AssertionError("represented matrix should have full row rank")
    return basis


def source_lines(represented: ParityInstance, basis: list[int]) -> int:
    selected = set(basis)
    return sum((line.columns[0] in selected) ^ (line.columns[1] in selected) for line in represented.lines)


def _rank_in_minimum_face(represented: ParityInstance, endpoints: list[int], potentials: list[int]) -> int:
    levels = sorted(set(potentials))
    prefix: list[int] = []
    total = 0
    endpoint_set = set(endpoints)
    for level in levels:
        current = [idx for idx, value in enumerate(potentials) if value == level]
        before_rank = columns_rank([represented.columns[idx] for idx in prefix], represented.prime)
        chosen = [idx for idx in current if idx in endpoint_set]
        after_rank = columns_rank([represented.columns[idx] for idx in prefix + chosen], represented.prime)
        total += after_rank - before_rank
        prefix.extend(current)
    return total


def exact_source_defect(represented: ParityInstance, max_nodes: int = 5_000_000) -> dict[str, int]:
    """Compute sigma_pi by exhaustive parity-set search in the minimum base face.

    Intended for tiny instances only. It implements the definition in Section 5.7,
    independently of the weighted parity algorithm.
    """
    potentials = endpoint_potentials(represented)
    order = sorted(range(represented.line_count), key=lambda idx: represented.lines[idx].cost)
    best = 0
    nodes = 0

    def dfs(pos: int, selected_endpoints: list[int], complete: int) -> None:
        nonlocal best, nodes
        nodes += 1
        if nodes > max_nodes:
            raise RuntimeError(f"source-defect search exceeded {max_nodes} nodes")
        remaining = represented.line_count - pos
        if complete + remaining <= best:
            return
        if pos == represented.line_count:
            best = max(best, complete)
            return
        line = represented.lines[order[pos]]
        endpoints = selected_endpoints + list(line.columns)
        if _rank_in_minimum_face(represented, endpoints, potentials) == len(endpoints):
            dfs(pos + 1, endpoints, complete + 1)
        dfs(pos + 1, selected_endpoints, complete)

    dfs(0, [], 0)
    return {"nu_pi": best, "sigma_pi": represented.rank - 2 * best, "search_nodes": nodes}
