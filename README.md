# Experiments for bounded-overlap spanning-tree families

This repository contains a reproducible experimental framework for the model

\[
\min \sum_{e\in E}\mu_e w_e,
\qquad \mu_e\le r,
\qquad |\{e:\mu_e\ge 2\}|\le \delta,
\]

where an ordered family of `k` spanning trees is selected in an undirected graph.

The implementation deliberately distinguishes between:

- `direct_milp`: an exact reference formulation solved by Gurobi;
- `r2_copy_milp`: an exact MILP realization of the two-copy reduction, used to validate the `r=2` modeling equivalence;
- `r3` matrix construction and tiny-instance enumeration: validation and ablation tools for the compressed MDS parity representation;
- exhaustive enumeration: an independent oracle for very small graphs;
- exact-cover reduction generators for the `r >= 4` experiments.

The repository does **not** claim that the MILP realizations are implementations of Frank's weighted matroid-intersection algorithm or the full Iwata--Kobayashi weighted matroid-parity algorithm. Those are separate, substantial algorithm-engineering projects. The current framework makes that distinction explicit in every result file.

## Why Python

Python is used for experiment orchestration, instance generation, validation, statistics, and report generation. The exact optimization work is delegated to the installed Gurobi executable. The finite-field routines are intentionally small and dependency-free; a C++ implementation can replace them later if profiling shows that they dominate runtime.

## Quick start

Run the unit tests:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
```

Run the smoke experiment suite:

```powershell
$env:PYTHONPATH = "$PWD\src"
python run_experiments.py --config configs/smoke.json
```

Results are written under `results/<run-id>/`:

- `records.csv`: tidy raw measurements;
- `summary.json`: run metadata and aggregate counts;
- `report.html`: self-contained report;
- `figures/*.svg`: dependency-free vector plots;
- `instances/*.json`: serialized generated instances used by the suite.

Gurobi must be runnable as `gurobi_cl`. If it is unavailable, non-MILP experiments still run and MILP records are marked `solver_unavailable`.

## Experiment families

1. **Correctness**: direct MILP versus exhaustive enumeration, plus the `r=2` copy-reduction formulation.
2. **Budget curve**: optimal cost, feasibility, and overlap as `delta` varies.
3. **MDS compression**: rank/column/line reductions, dense MDS storage, and construction time.
4. **Source defect**: exact minimum source defect on tiny represented parity instances and greedy tie-breaking baselines.
5. **`r=2` scaling**: direct and copy formulations on increasing graph sizes.
6. **`r>=4` hardness instances**: XCd reduction graphs, solver time, node count, and structural saturation checks.

`configs/smoke.json` is designed to finish quickly and exercise all paths. `configs/full.json` is a larger template for publication runs; tune its time limits after profiling on the final machine.

`configs/pilot.json` sits between them: it is suitable for checking trends and the
final reporting pipeline before committing several hours to a publication run.
