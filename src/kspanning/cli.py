from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import ExperimentRunner


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run bounded-overlap spanning-tree experiments")
    result.add_argument("--config", type=Path, required=True, help="JSON experiment configuration")
    result.add_argument("--output", type=Path, default=Path("results"), help="output root")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = ExperimentRunner(config, args.output).run()
    print(output.resolve())
    return 0

