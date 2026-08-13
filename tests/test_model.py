from __future__ import annotations

import unittest

from kspanning.enumeration import enumerate_spanning_trees, solve_by_enumeration
from kspanning.model import Edge, Graph, Instance, Solution, is_spanning_tree, validate_solution


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.triangle = Graph(
            3,
            [Edge(0, 1, 1, "a"), Edge(1, 2, 2, "b"), Edge(0, 2, 3, "c")],
            name="triangle",
        )

    def test_spanning_tree_predicate(self) -> None:
        self.assertTrue(is_spanning_tree(self.triangle, [0, 1]))
        self.assertFalse(is_spanning_tree(self.triangle, [0, 1, 2]))
        self.assertFalse(is_spanning_tree(self.triangle, [0]))

    def test_enumerates_triangle_trees(self) -> None:
        self.assertEqual(len(enumerate_spanning_trees(self.triangle)), 3)

    def test_bounded_overlap_optimum(self) -> None:
        instance = Instance(self.triangle, k=2, r=2, delta=1, name="tiny")
        solution = solve_by_enumeration(instance)
        self.assertEqual(solution.status, "optimal")
        self.assertEqual(solution.objective, 7.0)
        self.assertEqual(validate_solution(instance, solution), [])

    def test_capacity_screen(self) -> None:
        self.assertFalse(Instance(self.triangle, k=2, r=2, delta=0).capacity_screen())
        self.assertTrue(Instance(self.triangle, k=2, r=2, delta=1).capacity_screen())


if __name__ == "__main__":
    unittest.main()
