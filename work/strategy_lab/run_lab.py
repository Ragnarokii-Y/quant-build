"""Run the exploratory study with the authorized course panel. Never overwrite the published snapshot."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = (
    "setup_lab",
    "train",
    "universe",
    "trade",
    "conditional",
    "joint",
    "evaluate_lab",
    "publish",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    args = parser.parse_args()
    if not args.panel.is_file():
        parser.error("Supply an existing instructor panel via --panel.")
    env = dict(
        os.environ, LAB_PANEL=str(args.panel.resolve()), PYTHONDONTWRITEBYTECODE="1"
    )
    env.pop("PYTHONOPTIMIZE", None)
    for stage in STAGES:
        print("Running", stage, flush=True)
        subprocess.run(
            [sys.executable, "-B", HERE / (stage + ".py")], env=env, check=True
        )
    print("Generated", HERE.parent / "dev_results/strategy_lab")


if __name__ == "__main__":
    main()
