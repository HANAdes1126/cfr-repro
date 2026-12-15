"""Shared helpers for experiment scripts (stdlib only, plotting optional)."""

import csv
import os
from pathlib import Path

from cfr import GameTree, CFRSolver, exploitability, expected_value


def make_checkpoints(max_iterations):
    """Log-spaced checkpoints: 1, 2, 5, 10, 20, 50, ... up to max_iterations."""
    points = []
    decade = 1
    while decade <= max_iterations:
        for m in (1, 2, 5):
            v = m * decade
            if v <= max_iterations:
                points.append(v)
        decade *= 10
    if max_iterations not in points:
        points.append(max_iterations)
    return sorted(set(points))


def run_experiment(game, variant, max_iterations, out_dir, tag, title=None):
    """Train `variant` on `game`, record exploitability at checkpoints.

    Writes <out_dir>/<tag>.csv with columns iteration,exploitability,value and
    optionally <out_dir>/<tag>.png (requires matplotlib).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = GameTree(game)
    solver = CFRSolver(tree, variant)

    rows = []
    done = 0
    for cp in make_checkpoints(max_iterations):
        solver.train(cp - done)
        done = cp
        avg = solver.average_strategy()
        expl = exploitability(tree, avg)
        val = expected_value(tree, avg)
        rows.append((cp, expl, val))
        print("%-6s %-4s iter=%-8d exploitability=%.6f value=%.6f"
              % (game.name, variant, cp, expl, val), flush=True)

    csv_path = out_dir / (tag + ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "exploitability", "value_player0"])
        w.writerows(rows)

    plot_curves(
        [(tag, [r[0] for r in rows], [r[1] for r in rows])],
        "iterations", "exploitability",
        out_dir / (tag + ".png"),
        title or ("%s - %s" % (game.name, variant)),
    )
    return rows


def plot_curves(series, xlabel, ylabel, out_png, title=""):
    """Log-log plot.  Skips silently if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on environment
        print("matplotlib not available, skipped plotting: %s" % exc)
        return False
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for label, xs, ys in series:
        ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.4, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def default_results_dir():
    return Path(__file__).resolve().parent.parent / "results"
