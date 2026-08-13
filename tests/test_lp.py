from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from kspanning.lp import write_direct_lp, write_r2_copy_lp
from kspanning.model import Edge, Graph, Instance


class LPTests(unittest.TestCase):
    def setUp(self) -> None:
        graph = Graph(3, [Edge(0, 1, 1), Edge(1, 2, 2), Edge(0, 2, 3)])
        self.instance = Instance(graph, 2, 2, 1, name="lp_tiny")

    def test_writes_direct_and_copy_models(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            direct = root / "direct.lp"
            copy = root / "copy.lp"
            write_direct_lp(self.instance, direct)
            write_r2_copy_lp(self.instance, copy)
            direct_text = direct.read_text(encoding="ascii")
            copy_text = copy.read_text(encoding="ascii")
            self.assertIn("shared_budget", direct_text)
            self.assertIn("copy_once", copy_text)
            self.assertTrue(direct_text.endswith("End\n"))
            self.assertTrue(copy_text.endswith("End\n"))


if __name__ == "__main__":
    unittest.main()

