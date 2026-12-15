"""Experiment E3 (extension): vanilla CFR vs CFR+ on Kuhn and Leduc."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cfr import GameTree, CFRSolver, exploitability  # noqa: E402
from cfr.kuhn import KuhnPoker  # noqa: E402
from cfr.leduc import LeducHoldem  # noqa: E402
from common import default_results_dir, make_checkpoints, plot_curves  # noqa: E402


def run_pair(game_cls, max_iterations, checkpoints, out_dir, tag):
    rows_by_variant = {}
    for variant in ("cfr", "cfr+"):
        tree = GameTree(game_cls())
        solver = CFRSolver(tree, variant)
        rows = []
        done = 0
        for cp in checkpoints:
            if cp > max_iterations:
                break
            solver.train(cp - done)
            done = cp
            expl = exploitability(tree, solver.average_strategy())
            rows.append((cp, expl))
            print("%-5s %-4s iter=%-7d exploitability=%.6f"
                  % (game_cls.name, variant, cp, expl), flush=True)
        rows_by_variant[variant] = rows

    csv_path = Path(out_dir) / (tag + ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "exploitability_cfr", "exploitability_cfr_plus"])
        a = rows_by_variant["cfr"]
        b = rows_by_variant["cfr+"]
        for (it, e1), (_, e2) in zip(a, b):
            w.writerow([it, "%.10g" % e1, "%.10g" % e2])

    plot_curves(
        [("CFR", [r[0] for r in a], [r[1] for r in a]),
         ("CFR+", [r[0] for r in b], [r[1] for r in b])],
        "iterations", "exploitability",
        Path(out_dir) / (tag + ".png"),
        "%s: CFR vs CFR+" % game_cls.name,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kuhn-iterations", type=int, default=10_000)
    ap.add_argument("--leduc-iterations", type=int, default=1_000)
    ap.add_argument("--out-dir", default=str(default_results_dir()))
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    run_pair(KuhnPoker, args.kuhn_iterations,
             make_checkpoints(args.kuhn_iterations), args.out_dir, "extension_kuhn")
    run_pair(LeducHoldem, args.leduc_iterations,
             make_checkpoints(args.leduc_iterations), args.out_dir, "extension_leduc")


if __name__ == "__main__":
    main()
