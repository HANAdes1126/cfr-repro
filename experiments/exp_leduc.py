"""Experiment E2: CFR on Leduc hold'em, exploitability vs iterations."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cfr import LeducHoldem  # noqa: E402
from common import default_results_dir, run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-iterations", type=int, default=5_000)
    ap.add_argument("--out-dir", default=str(default_results_dir()))
    ap.add_argument("--variant", choices=["cfr", "cfr+"], default="cfr")
    args = ap.parse_args()

    run_experiment(LeducHoldem(), args.variant, args.max_iterations, args.out_dir,
                   tag="leduc_%s" % args.variant.replace("+", "plus"))


if __name__ == "__main__":
    main()
