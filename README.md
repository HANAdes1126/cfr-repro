# CFR reproduction: Regret Minimization in Games with Incomplete Information

Repository: <https://github.com/HANAdes1126/cfr-repro>

A dependency-free (Python standard library only) implementation of
Counterfactual Regret Minimization (CFR) reproducing the experiments of

> M. Zinkevich, M. Johanson, M. Bowling, C. Piccione.
> *Regret Minimization in Games with Incomplete Information.* NIPS 2007.

Games: Kuhn poker and Leduc hold'em.  The extension experiment compares
vanilla CFR with CFR+ (alternating updates, regret flooring, linear averaging).

## Layout

```
cfr/
  game.py            abstract two-player zero-sum game + GameTree builder
  kuhn.py            Kuhn poker rules
  leduc.py           Leduc hold'em rules (fixed limit 2/4, 6-card deck)
  cfr.py             CFRSolver: variant "cfr" or "cfr+"
  exploitability.py  exact expected value, best response, exploitability
experiments/
  common.py          checkpoint schedule, CSV output, optional plotting
  exp_kuhn.py        E1: Kuhn exploitability vs iterations
  exp_leduc.py       E2: Leduc exploitability vs iterations
  exp_extension.py   E3: CFR vs CFR+ on both games
tests/               unit tests (unittest)
results/             generated CSV and PNG files
```

## Run

Python 3.10+ is enough; matplotlib is only needed for the PNG plots.

```bash
python -m unittest discover -s tests -v

python experiments/exp_kuhn.py --max-iterations 100000
python experiments/exp_leduc.py --max-iterations 5000
python experiments/exp_extension.py --kuhn-iterations 10000 --leduc-iterations 1000
```

Each script prints a table and writes `results/<tag>.csv`; if matplotlib is
installed it also writes `results/<tag>.png`.

## What is computed

* **Exploitability** of the average strategy profile:
  `(BR_0(sigma_1) + BR_1(sigma_0)) / 2`, where `BR_i` is the exact best
  response value computed bottom-up over the full game tree.  It is 0 at a Nash
  equilibrium and non-negative otherwise.
* **Counterfactual regret**: at information set `I` the update for action `a`
  is weighted by `pi_chance * pi_opponent`; the acting player's own reach
  probability is excluded.
* **Average strategy**: at each visited decision node the current strategy is
  added with weight `own_reach * iteration_weight` (1 for CFR, `t` for CFR+),
  summed over all histories of the information set.

## Implementation notes

* Game trees are small and materialised once: Kuhn has 55 nodes / 12
  information sets; Leduc has 9451 nodes / 288 information sets.
* Pure Python is fast enough on a laptop CPU: 100k Kuhn iterations take a few
  seconds, 5k Leduc iterations take about 15 s.
* Regret matching uses uniform play when all cumulative regrets are <= 0.
* CFR+ follows Tammelin's formulation: alternating player updates, regrets
  floored at zero after each update, linear weighting `t` of the average
  strategy.
* Best-response code selects one action per information set by maximising the
  opponent/chance-reach-weighted action value, so imperfect-information
  consistency is respected (not a per-history max).

## Results from the default runs

Measured on Python 3.13, CPU only (CSV files in `results/`):

| experiment | iterations | exploitability | wall time |
|---|---|---|---|
| Kuhn, CFR | 1,000,000 | 2.19e-4 | 28.6 s |
| Leduc, CFR | 50,000 | 4.05e-3 | 5 m 45 s |
| Kuhn, CFR+ | 1,000,000 | 4.31e-7 | - |
| Leduc, CFR+ | 10,000 | 6.95e-6 | - |

For reference, at 1,000 iterations vanilla CFR reaches 7.27e-3 on Kuhn and
3.98e-2 on Leduc, while CFR+ reaches 8.74e-5 on Kuhn and 2.49e-4 on Leduc.
The average-strategy value on Kuhn settles at -0.055555 (-1/18 = -0.055556).

The log-log curves are straight lines with slope near -0.5, matching the
theoretical O(1/sqrt(T)) trend of the paper; CFR+ is several orders of
magnitude lower at the same iteration count.

## References

* Zinkevich et al., NIPS 2007.
* Tammelin, *Solving Large Imperfect Information Games Using CFR+*, 2014.
