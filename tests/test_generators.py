from __future__ import annotations

import unittest

from kspanning.exact_cover import ExactCoverInstance, has_exact_cover, reduction_graph
from kspanning.generators import erdos_renyi_connected, grid_with_shortcuts, planted_tree_union, random_geometric_connected
from kspanning.model import Instance, Solution, validate_solution


class GeneratorTests(unittest.TestCase):
    def test_random_families_are_connected(self) -> None:
        self.assertTrue(erdos_renyi_connected(10, 0.1, 1).is_connected())
        self.assertTrue(random_geometric_connected(10, 0.1, 2).is_connected())
        self.assertTrue(grid_with_shortcuts(3, 4, 2, 3).is_connected())

    def test_planted_family_validates(self) -> None:
        graph = planted_tree_union(7, 2, 2, 4, 3, 11)
        instance = Instance(graph, 2, 2, 4)
        trees = graph.metadata["planted_trees"]
        objective = sum(graph.edges[e].weight for tree in trees for e in tree)
        solution = Solution(status="optimal", trees=trees, objective=float(objective))
        self.assertEqual(validate_solution(instance, solution), [])

    def test_exact_cover_reduction_counts(self) -> None:
        xc = ExactCoverInstance(3, 1, [(0, 1, 2)], planted_cover=[0])
        self.assertTrue(has_exact_cover(xc))
        graph = reduction_graph(xc, r0=4, k=5)
        self.assertEqual(graph.n, 10 + 3 + 4)
        self.assertEqual(5 * (graph.n - 1) - graph.m, 3)
        self.assertEqual(len({(min(e.u, e.v), max(e.u, e.v)) for e in graph.edges}), graph.m)


if __name__ == "__main__":
    unittest.main()

