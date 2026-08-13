from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import time

from .model import Instance, Solution


def _fmt(number: float | int) -> str:
    return str(int(number)) if float(number).is_integer() else repr(float(number))


def _sum(terms: list[str]) -> str:
    return " + ".join(terms) if terms else "0"


def _flow_name(i: int, e: int, direction: int) -> str:
    return f"f_{i}_{e}_{direction}"


def write_direct_lp(instance: Instance, path: Path) -> None:
    """Write the exact reference MILP using a single-commodity flow per tree."""
    graph = instance.graph
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Minimize"]
    objective = [f"{_fmt(edge.weight)} x_{i}_{e}" for i in range(instance.k) for e, edge in enumerate(graph.edges)]
    lines.append(" obj: " + _sum(objective))
    lines.append("Subject To")
    for i in range(instance.k):
        lines.append(f" tree_size_{i}: {_sum([f'x_{i}_{e}' for e in range(graph.m)])} = {graph.n - 1}")
        for v in range(graph.n):
            terms: list[str] = []
            for e, edge in enumerate(graph.edges):
                if edge.u == v:
                    terms.extend([f"+ {_flow_name(i,e,0)}", f"- {_flow_name(i,e,1)}"])
                elif edge.v == v:
                    terms.extend([f"- {_flow_name(i,e,0)}", f"+ {_flow_name(i,e,1)}"])
            rhs = graph.n - 1 if v == 0 else -1
            lines.append(f" flow_{i}_{v}: {' '.join(terms) if terms else '0'} = {rhs}")
        for e in range(graph.m):
            lines.append(f" cap_fwd_{i}_{e}: {_flow_name(i,e,0)} - {graph.n - 1} x_{i}_{e} <= 0")
            lines.append(f" cap_rev_{i}_{e}: {_flow_name(i,e,1)} - {graph.n - 1} x_{i}_{e} <= 0")
    for e in range(graph.m):
        uses = _sum([f"x_{i}_{e}" for i in range(instance.k)])
        lines.append(f" multiplicity_{e}: {uses} <= {instance.r}")
        lines.append(f" shared_link_{e}: {uses} - {max(1, instance.k - 1)} y_{e} <= 1")
    lines.append(" shared_budget: " + _sum([f"y_{e}" for e in range(graph.m)]) + f" <= {instance.delta}")
    lines.append("Bounds")
    for i in range(instance.k):
        for e in range(graph.m):
            lines.append(f" 0 <= {_flow_name(i,e,0)} <= {graph.n - 1}")
            lines.append(f" 0 <= {_flow_name(i,e,1)} <= {graph.n - 1}")
    lines.append("Binary")
    for i in range(instance.k):
        lines.extend(f" x_{i}_{e}" for e in range(graph.m))
    lines.extend(f" y_{e}" for e in range(graph.m))
    lines.append("End")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_r2_copy_lp(instance: Instance, path: Path) -> None:
    """Write an exact two-copy formulation mirroring the r=2 reduction.

    This validates the copy-model equivalence but is not Frank's weighted
    matroid-intersection algorithm.
    """
    if instance.r != 2:
        raise ValueError("the two-copy formulation requires r=2")
    graph = instance.graph
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Minimize"]
    objective = [
        f"{_fmt(edge.weight)} z_{i}_{e}_{c}"
        for i in range(instance.k)
        for e, edge in enumerate(graph.edges)
        for c in range(2)
    ]
    lines.append(" obj: " + _sum(objective))
    lines.append("Subject To")
    for i in range(instance.k):
        lines.append(
            f" tree_size_{i}: "
            + _sum([f"z_{i}_{e}_{c}" for e in range(graph.m) for c in range(2)])
            + f" = {graph.n - 1}"
        )
        for e in range(graph.m):
            lines.append(f" physical_once_{i}_{e}: z_{i}_{e}_0 + z_{i}_{e}_1 <= 1")
        for v in range(graph.n):
            terms: list[str] = []
            for e, edge in enumerate(graph.edges):
                if edge.u == v:
                    terms.extend([f"+ {_flow_name(i,e,0)}", f"- {_flow_name(i,e,1)}"])
                elif edge.v == v:
                    terms.extend([f"- {_flow_name(i,e,0)}", f"+ {_flow_name(i,e,1)}"])
            rhs = graph.n - 1 if v == 0 else -1
            lines.append(f" flow_{i}_{v}: {' '.join(terms) if terms else '0'} = {rhs}")
        for e in range(graph.m):
            lines.append(
                f" cap_fwd_{i}_{e}: {_flow_name(i,e,0)}"
                f" - {graph.n - 1} z_{i}_{e}_0 - {graph.n - 1} z_{i}_{e}_1 <= 0"
            )
            lines.append(
                f" cap_rev_{i}_{e}: {_flow_name(i,e,1)}"
                f" - {graph.n - 1} z_{i}_{e}_0 - {graph.n - 1} z_{i}_{e}_1 <= 0"
            )
    for e in range(graph.m):
        for c in range(2):
            lines.append(f" copy_once_{e}_{c}: {_sum([f'z_{i}_{e}_{c}' for i in range(instance.k)])} <= 1")
        selected = _sum([f"z_{i}_{e}_{c}" for i in range(instance.k) for c in range(2)])
        lines.append(f" complete_block_{e}: {selected} - y_{e} <= 1")
    lines.append(" shared_budget: " + _sum([f"y_{e}" for e in range(graph.m)]) + f" <= {instance.delta}")
    lines.append("Bounds")
    for i in range(instance.k):
        for e in range(graph.m):
            lines.append(f" 0 <= {_flow_name(i,e,0)} <= {graph.n - 1}")
            lines.append(f" 0 <= {_flow_name(i,e,1)} <= {graph.n - 1}")
    lines.append("Binary")
    for i in range(instance.k):
        for e in range(graph.m):
            lines.extend([f" z_{i}_{e}_0", f" z_{i}_{e}_1"])
    lines.extend(f" y_{e}" for e in range(graph.m))
    lines.append("End")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def parse_solution_file(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) >= 2:
            try:
                values[fields[0]] = float(fields[1])
            except ValueError:
                pass
    return values


def _parse_gurobi_log(log: str) -> tuple[str, dict[str, float | str]]:
    lower = log.lower()
    if "optimal solution found" in lower:
        status = "optimal"
    elif "model is infeasible" in lower or "infeasible model" in lower:
        status = "infeasible"
    elif "time limit reached" in lower:
        status = "time_limit"
    elif "error 10009" in lower or "license" in lower and "error" in lower:
        status = "solver_unavailable"
    else:
        status = "error"
    raw: dict[str, float | str] = {}
    node = re.search(r"Explored\s+([0-9.]+)\s+nodes", log)
    if node:
        raw["nodes"] = float(node.group(1))
    result = re.search(r"Best objective\s+([^,]+), best bound\s+([^,]+), gap\s+([^%]+)%", log)
    if result:
        raw["best_objective"] = float(result.group(1))
        raw["best_bound"] = float(result.group(2))
        raw["gap"] = float(result.group(3)) / 100.0
    return status, raw


def solve_lp(
    instance: Instance,
    workdir: Path,
    formulation: str = "direct_milp",
    time_limit: float = 60.0,
    threads: int = 1,
) -> Solution:
    gurobi = shutil.which("gurobi_cl")
    if not gurobi:
        return Solution(status="solver_unavailable", message="gurobi_cl not found")
    workdir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance.name)
    lp_path = workdir / f"{safe}_{formulation}.lp"
    sol_path = workdir / f"{safe}_{formulation}.sol"
    if formulation == "direct_milp":
        write_direct_lp(instance, lp_path)
    elif formulation == "r2_copy_milp":
        write_r2_copy_lp(instance, lp_path)
    else:
        raise ValueError(f"unknown formulation {formulation}")
    command = [
        gurobi,
        f"TimeLimit={time_limit}",
        f"Threads={threads}",
        "OutputFlag=1",
        f"ResultFile={sol_path}",
        str(lp_path),
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, text=True, capture_output=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    log = completed.stdout + "\n" + completed.stderr
    status, raw = _parse_gurobi_log(log)
    values = parse_solution_file(sol_path)
    trees: list[list[int]] = [[] for _ in range(instance.k)]
    if formulation == "direct_milp":
        for i in range(instance.k):
            trees[i] = [e for e in range(instance.graph.m) if values.get(f"x_{i}_{e}", 0.0) > 0.5]
    else:
        for i in range(instance.k):
            trees[i] = [
                e
                for e in range(instance.graph.m)
                if values.get(f"z_{i}_{e}_0", 0.0) + values.get(f"z_{i}_{e}_1", 0.0) > 0.5
            ]
    objective = values.get("obj")
    if objective is None and "best_objective" in raw:
        objective = float(raw["best_objective"])
    return Solution(
        status=status,
        trees=trees if values else [],
        objective=objective,
        runtime_seconds=elapsed,
        solver_nodes=float(raw["nodes"]) if "nodes" in raw else None,
        best_bound=float(raw["best_bound"]) if "best_bound" in raw else None,
        gap=float(raw["gap"]) if "gap" in raw else None,
        message=log[-4000:],
        raw={"formulation": formulation, "returncode": completed.returncode, "lp_path": str(lp_path), **raw},
    )
