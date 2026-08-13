from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import random
import shutil
import statistics
import time

from .enumeration import solve_by_enumeration
from .exact_cover import random_xcd, reduction_graph
from .generators import erdos_renyi_connected, grid_with_shortcuts, planted_tree_union, random_geometric_connected
from .lp import solve_lp
from .model import Graph, Instance, Solution, validate_solution
from .parity import (
    build_compressed_r3,
    compression_metrics,
    enumerate_minimum_parity_basis,
    exact_source_defect,
    greedy_minimum_basis,
    source_lines,
)
from .report import build_figures, build_html_report, write_records


def _solution_record(experiment: str, instance: Instance, method: str, solution: Solution) -> dict[str, object]:
    mu = solution.multiplicities(instance.graph.m) if solution.trees else []
    errors = validate_solution(instance, solution)
    return {
        "experiment": experiment,
        "instance": instance.name,
        "family": instance.graph.metadata.get("family", ""),
        "n": instance.graph.n,
        "m": instance.graph.m,
        "k": instance.k,
        "r": instance.r,
        "delta": instance.delta,
        "method": method,
        "status": solution.status,
        "objective": solution.objective if solution.objective is not None else "",
        "runtime_seconds": solution.runtime_seconds if solution.runtime_seconds is not None else "",
        "solver_nodes": solution.solver_nodes if solution.solver_nodes is not None else "",
        "best_bound": solution.best_bound if solution.best_bound is not None else "",
        "gap": solution.gap if solution.gap is not None else "",
        "shared_edges": sum(value >= 2 for value in mu) if mu else "",
        "max_multiplicity": max(mu) if mu else "",
        "validation_errors": "; ".join(errors),
    }


def _save_instance(instance: Instance, instance_dir: Path) -> None:
    instance.write_json(instance_dir / f"{instance.name}.json")


def _make_graph(family: str, n: int, seed: int, cfg: dict[str, object], k: int, r: int, delta: int) -> Graph:
    weight_mode = str(cfg.get("weight_mode", "uniform"))
    if family == "erdos_renyi":
        return erdos_renyi_connected(n, float(cfg.get("p", 0.5)), seed, weight_mode)
    if family == "geometric":
        return random_geometric_connected(n, float(cfg.get("radius", 0.45)), seed)
    if family == "grid":
        rows = max(2, int(n ** 0.5))
        cols = max(2, (n + rows - 1) // rows)
        return grid_with_shortcuts(rows, cols, int(cfg.get("shortcuts", max(1, n // 3))), seed, weight_mode)
    if family == "planted":
        return planted_tree_union(n, k, r, delta, int(cfg.get("extra_edges", max(1, n // 2))), seed, weight_mode)
    raise ValueError(f"unknown graph family {family}")


class ExperimentRunner:
    def __init__(self, config: dict[str, object], output_root: Path) -> None:
        self.config = config
        run_name = str(config.get("run_name") or datetime.now().strftime("%Y%m%d-%H%M%S"))
        self.output_dir = output_root / run_name
        suffix = 1
        while self.output_dir.exists():
            self.output_dir = output_root / f"{run_name}-{suffix}"
            suffix += 1
        self.output_dir.mkdir(parents=True)
        self.instance_dir = self.output_dir / "instances"
        self.lp_dir = self.output_dir / "models"
        self.records: list[dict[str, object]] = []
        self.completed_experiments: list[str] = []
        solver = dict(config.get("solver", {}))
        self.time_limit = float(solver.get("time_limit", 30))
        self.threads = int(solver.get("threads", 1))

    def _record(self, record: dict[str, object]) -> None:
        """Append a measurement and atomically checkpoint the run."""
        self.records.append(record)
        write_records(self.records, self.output_dir / "records.csv")
        self._write_progress(record)

    def _write_progress(self, last_record: dict[str, object] | None = None) -> None:
        progress = {
            "records": len(self.records),
            "completed_experiments": self.completed_experiments,
            "last_record": last_record or (self.records[-1] if self.records else {}),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        target = self.output_dir / "progress.json"
        temporary = self.output_dir / "progress.json.tmp"
        temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)

    def _solve_milp(self, instance: Instance, formulation: str) -> Solution:
        return solve_lp(instance, self.lp_dir, formulation, self.time_limit, self.threads)

    def correctness(self, cfg: dict[str, object]) -> None:
        count = int(cfg.get("instances", 4))
        families = [str(x) for x in cfg.get("families", ["erdos_renyi"])]
        for idx in range(count):
            n = int(cfg.get("n", 5))
            family = families[idx % len(families)]
            graph = _make_graph(family, n, 1000 + idx, {**cfg, "weight_mode": "ties"}, 2, 3, int(cfg.get("delta", 3)))
            for r in (2, 3):
                instance = Instance(graph, k=2, r=r, delta=min(graph.m, int(cfg.get("delta", 3))), name=f"correct_{idx}_r{r}")
                _save_instance(instance, self.instance_dir)
                enum = solve_by_enumeration(instance, max_trees=int(cfg.get("max_trees", 1000)), max_families=int(cfg.get("max_families", 500000)))
                direct = self._solve_milp(instance, "direct_milp")
                self._record(_solution_record("correctness", instance, "exhaustive", enum))
                self._record(_solution_record("correctness", instance, "direct_milp", direct))
                if enum.status == direct.status == "optimal" and abs(float(enum.objective) - float(direct.objective)) > 1e-6:
                    raise AssertionError(f"enumeration/direct mismatch on {instance.name}")
                if r == 2:
                    copy = self._solve_milp(instance, "r2_copy_milp")
                    self._record(_solution_record("correctness", instance, "r2_copy_milp", copy))
                    if direct.status == copy.status == "optimal" and abs(float(direct.objective) - float(copy.objective)) > 1e-6:
                        raise AssertionError(f"direct/copy mismatch on {instance.name}")
        # A dedicated tiny r=3 instance keeps parity-basis enumeration independent
        # and complete instead of letting a random graph silently hit a search cap.
        triangle = Graph.from_dict(
            {
                "n": 3,
                "name": "parity_triangle",
                "edges": [
                    {"u": 0, "v": 1, "weight": 1, "label": "a"},
                    {"u": 1, "v": 2, "weight": 2, "label": "b"},
                    {"u": 0, "v": 2, "weight": 3, "label": "c"}
                ]
            }
        )
        parity_instance = Instance(triangle, 2, 3, 1, name="correct_parity_triangle")
        _save_instance(parity_instance, self.instance_dir)
        enum = solve_by_enumeration(parity_instance)
        direct = self._solve_milp(parity_instance, "direct_milp")
        parity = enumerate_minimum_parity_basis(parity_instance, int(cfg.get("max_parity_candidates", 500000)))
        for method, solution in (("exhaustive", enum), ("direct_milp", direct), ("r3_parity_enumeration", parity)):
            self._record(_solution_record("correctness", parity_instance, method, solution))
        objectives = [solution.objective for solution in (enum, direct, parity) if solution.status == "optimal"]
        if len(objectives) == 3 and max(objectives) - min(objectives) > 1e-6:
            raise AssertionError("tiny r=3 parity validation mismatch")

    def budget_curve(self, cfg: dict[str, object]) -> None:
        n = int(cfg.get("n", 9))
        k = int(cfg.get("k", 3))
        r = int(cfg.get("r", 3))
        step = max(1, int(cfg.get("step", 1)))
        families = [str(x) for x in cfg.get("families", ["geometric"])]
        seed = int(cfg.get("seed", 22))
        for family_idx, family in enumerate(families):
            graph = _make_graph(family, n, seed + family_idx, cfg, k, r, int(cfg.get("plant_delta", max(1, n // 3))))
            max_delta = min(graph.m, int(cfg.get("max_delta", graph.m)))
            group = graph.name
            for delta in range(0, max_delta + 1, step):
                instance = Instance(graph, k, r, delta, name=f"budget_{group}_d{delta}")
                if delta == 0:
                    _save_instance(instance, self.instance_dir)
                solution = self._solve_milp(instance, "direct_milp")
                record = _solution_record("budget_curve", instance, "direct_milp", solution)
                record["instance_group"] = group
                self._record(record)

    def mds_compression(self, cfg: dict[str, object]) -> None:
        n_values = [int(x) for x in cfg.get("n_values", [6, 8, 10])]
        for idx, n in enumerate(n_values):
            graph = erdos_renyi_connected(n, float(cfg.get("p", 0.65)), 3000 + idx, "uniform")
            k = int(cfg.get("k", 2))
            min_delta = max(0, (k * (n - 1) - graph.m + 1) // 2)
            deltas = sorted(set([min_delta, min(graph.m, min_delta + max(1, graph.m // 4)), graph.m]))
            for delta in deltas:
                instance = Instance(graph, k, 3, delta, name=f"mds_n{n}_d{delta}")
                if not instance.capacity_screen():
                    continue
                started = time.perf_counter()
                represented = build_compressed_r3(instance, materialize=bool(cfg.get("materialize", True)))
                elapsed = time.perf_counter() - started
                metrics = compression_metrics(instance)
                self._record(
                    {
                        "experiment": "mds_compression",
                        "instance": instance.name,
                        "n": graph.n,
                        "m": graph.m,
                        "k": k,
                        "delta": delta,
                        "prime": represented.prime,
                        "construction_seconds": elapsed,
                        **metrics,
                    }
                )

    def source_defect(self, cfg: dict[str, object]) -> None:
        trials = int(cfg.get("trials", 4))
        for trial in range(trials):
            n = int(cfg.get("n", 3))
            graph = erdos_renyi_connected(n, float(cfg.get("p", 1.0)), 5000 + trial, "ties")
            instance = Instance(graph, int(cfg.get("k", 2)), 3, int(cfg.get("delta", 1)), name=f"source_{trial}")
            represented = build_compressed_r3(instance)
            exact = exact_source_defect(represented, int(cfg.get("max_nodes", 1000000)))
            greedy_values = []
            for seed in range(int(cfg.get("greedy_repetitions", 12))):
                greedy_values.append(source_lines(represented, greedy_minimum_basis(represented, seed)))
            self._record(
                {
                    "experiment": "source_defect",
                    "instance": instance.name,
                    "trial": trial,
                    "n": graph.n,
                    "m": graph.m,
                    "k": instance.k,
                    "delta": instance.delta,
                    **exact,
                    "greedy_sources": statistics.mean(greedy_values),
                    "greedy_min": min(greedy_values),
                    "greedy_max": max(greedy_values),
                }
            )

    def r2_scaling(self, cfg: dict[str, object]) -> None:
        families = [str(x) for x in cfg.get("families", ["erdos_renyi"])]
        for family_idx, family in enumerate(families):
            for idx, n in enumerate(int(x) for x in cfg.get("n_values", [8, 12, 16])):
                k = int(cfg.get("k", 3))
                requested_delta = int(cfg.get("delta", max(1, n // 2)))
                graph = _make_graph(family, n, 6000 + 100 * family_idx + idx, cfg, k, 2, requested_delta)
                delta = max(0, min(graph.m, requested_delta))
                instance = Instance(graph, k, 2, delta, name=f"r2scale_{family}_n{graph.n}")
                _save_instance(instance, self.instance_dir)
                for method in ("direct_milp", "r2_copy_milp"):
                    solution = self._solve_milp(instance, method)
                    self._record(_solution_record("r2_scaling", instance, method, solution))

    def hardness(self, cfg: dict[str, object]) -> None:
        r0 = int(cfg.get("r0", 4))
        k = int(cfg.get("k", r0 + 1))
        for q in (int(x) for x in cfg.get("q_values", [1, 2])):
            for want_yes in (True, False):
                try:
                    xc = random_xcd(r0 - 1, q, int(cfg.get("extra_sets", 1)), seed=7000 + 10 * q + int(want_yes), want_yes=want_yes)
                except RuntimeError:
                    continue
                graph = reduction_graph(xc, r0, k)
                instance = Instance(graph, k, r0, q, name=f"hard_q{q}_{'yes' if want_yes else 'no'}")
                _save_instance(instance, self.instance_dir)
                solution = self._solve_milp(instance, "direct_milp")
                record = _solution_record("hardness", instance, "direct_milp", solution)
                record.update(
                    {
                        "q": q,
                        "xcd_yes": graph.metadata["has_exact_cover"],
                        "global_identity_lhs": k * (graph.n - 1) - graph.m,
                        "global_identity_rhs": (r0 - 1) * q,
                    }
                )
                self._record(record)

    def run(self) -> Path:
        experiments = dict(self.config.get("experiments", {}))
        dispatch = {
            "correctness": self.correctness,
            "budget_curve": self.budget_curve,
            "mds_compression": self.mds_compression,
            "source_defect": self.source_defect,
            "r2_scaling": self.r2_scaling,
            "hardness": self.hardness,
        }
        started = time.time()
        for name, method in dispatch.items():
            cfg = dict(experiments.get(name, {}))
            if cfg.get("enabled", False):
                method(cfg)
                self.completed_experiments.append(name)
                self._write_progress()
        write_records(self.records, self.output_dir / "records.csv")
        status_counts: dict[str, int] = {}
        for record in self.records:
            status = str(record.get("status", "measurement"))
            status_counts[status] = status_counts.get(status, 0) + 1
        summary = {
            "run_name": self.output_dir.name,
            "records": len(self.records),
            "status_counts": status_counts,
            "wall_seconds": time.time() - started,
            "gurobi_cl": shutil.which("gurobi_cl"),
            "config": self.config,
            "methodological_note": "MILP formulations are exact reference implementations, not implementations of Frank or Iwata-Kobayashi.",
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        figures = build_figures(self.records, self.output_dir / "figures")
        build_html_report(self.records, summary, figures, self.output_dir / "report.html")
        return self.output_dir
