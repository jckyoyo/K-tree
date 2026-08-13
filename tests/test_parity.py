from __future__ import annotations

from itertools import combinations
import unittest

from kspanning.finite_field import columns_rank
from kspanning.model import Edge, Graph, Instance, validate_solution
from kspanning.parity import (
    build_compressed_r3,
    compression_metrics,
    enumerate_minimum_parity_basis,
    exact_source_defect,
    greedy_minimum_basis,
    source_lines,
)


class ParityTests(unittest.TestCase):
    def setUp(self) -> None:
        graph = Graph(3, [Edge(0, 1, 1), Edge(1, 2, 2), Edge(0, 2, 3)], name="triangle")
        self.instance = Instance(graph, k=2, r=3, delta=1, name="triangle_r3")

    def test_dimensions(self) -> None:
        represented = build_compressed_r3(self.instance)
        self.assertEqual(represented.R, 4)
        self.assertEqual(represented.L, 2)
        self.assertEqual(represented.h, 8)
        self.assertEqual(represented.rank, 12)
        self.assertEqual(represented.line_count, 21)
        self.assertEqual(represented.column_count, 42)
        self.assertEqual(columns_rank(represented.columns, represented.prime), represented.rank)

    def test_compression_identity(self) -> None:
        metrics = compression_metrics(self.instance)
        self.assertEqual(metrics["rank_saved"], 2 * metrics["t"])
        self.assertEqual(metrics["columns_saved"], 6 * self.instance.graph.m)

    def test_parity_enumeration_matches_known_optimum(self) -> None:
        result = enumerate_minimum_parity_basis(self.instance, max_candidates=100000)
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.objective, 7.0)
        self.assertEqual(validate_solution(self.instance, result), [])

    def test_source_defect_dominates_greedy(self) -> None:
        tiny = Instance(self.instance.graph, k=1, r=3, delta=3, name="source_tiny")
        represented = build_compressed_r3(tiny)
        exact = exact_source_defect(represented, max_nodes=100000)
        greedy = source_lines(represented, greedy_minimum_basis(represented, seed=3))
        self.assertLessEqual(exact["sigma_pi"], greedy)
        self.assertEqual(exact["sigma_pi"] % 2, 0)

    def test_positive_source_defect_case(self) -> None:
        represented = build_compressed_r3(self.instance)
        exact = exact_source_defect(represented, max_nodes=100000)
        self.assertEqual(exact["sigma_pi"], 2)


if __name__ == "__main__":
    unittest.main()
