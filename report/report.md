# Reproducibility Report: Regret Minimization in Games with Incomplete Information

**Weixiang Zhan** (Student ID: 23336299)
Reinforcement Learning and Game Theory — Final Project

---

## Reproducibility Summary

**Scope of reproducibility.** We test the central claims of Zinkevich et al. (NIPS 2007) on Kuhn poker and Leduc hold'em. Counterfactual regret minimization (CFR) should produce an average strategy whose exploitability decays as $O(1/\sqrt{T})$; on Kuhn poker that strategy should be worth $-1/18$ to player 0; and on both games it should converge to a Nash equilibrium. As an extension outside the original paper we also test whether CFR+ (regret flooring, alternating updates, linear averaging) improves the convergence rate at equal iteration counts.

**Methodology.** We re-implement both games, CFR with regret matching, and an exact best-response evaluator from scratch in pure Python (standard library only). No author code was used: the experiments in the paper are described in enough detail to be re-implemented directly. All evaluations are exact tree traversals, without sampling or seed dependence.

**Results.** On Kuhn poker the average strategy reaches exploitability $2.19\times10^{-4}$ after $10^6$ iterations and value $-0.055555$ (exact: $-1/18=-0.055556$). On Leduc hold'em exploitability drops from $2.374$ at the uniform strategy to $4.05\times10^{-3}$ after $50{,}000$ iterations. Log-log slopes of the convergence curves are $-0.49$ to $-0.54$ on Kuhn and $-0.55$ to $-0.64$ on Leduc, consistent with the reported $T^{-1/2}$ trend. CFR+ lowers exploitability at equal iterations by factors of $83$ to $508$ on Kuhn and $160$ to $1{,}360$ on Leduc.

**What was easy.** The algorithm itself is short, and both benchmark games are small enough to materialise as explicit trees. Nothing is sampled, so every run is deterministic; when a formula is wrong, exploitability stops decreasing and the bug is easy to find. The pieces that could have been wrong are covered by unit tests (Section 3.4).

**What was difficult.** The Leduc rules are stated only briefly in the paper, so the exact bet sizes and raise cap had to be inferred from the usual description of the game. The paper's figures contain no tables of numbers, so the comparison is by convergence rate and trend rather than point by point. The average-strategy weighting is easy to get wrong, and so is the per-information-set constraint in the best-response computation, which yields non-converging exploitability when implemented carelessly. Speed was the other limit: $50{,}000$ Leduc iterations take about six minutes in pure Python.

**Communication.** None. The paper is self-contained for these experiments, no author code or data was needed, and no clarification was requested from the authors.

**Verdict.** Claims confirmed on both benchmark games, with the caveats above on numerical (not trend-level) agreement. The CFR+ extension is also confirmed: it is a large practical improvement.

---

## 1. Introduction

Solving games with imperfect information is harder than solving perfect information games because a strategy has to prescribe one action for every information set, that is, for every set of histories a player cannot distinguish. Zinkevich et al. [1] introduced counterfactual regret minimization (CFR), which applies regret minimisation independently at each information set and still bounds the regret of the whole game. For two-player zero-sum games this yields an average strategy whose exploitability goes to zero at rate $O(1/\sqrt{T})$, where $T$ is the number of iterations.

This report is a reproducibility study of that paper. We re-implemented CFR from the paper's description and ran it on the two benchmark games the authors use, Kuhn poker and Leduc hold'em. The convergence curves are compared against the original claims, both in rate and in the reported game value. As an extension we implemented CFR+, a later variant of the same algorithm, and tested whether it converges faster at the same iteration count.

**Code availability.** The repository <https://github.com/HANAdes1126/cfr-repro> contains the library, the three experiment scripts, unit tests and the CSV and PNG files produced by the experiments reported below.

---

## 2. Scope of reproducibility

The paper makes a general convergence claim and evaluates it experimentally on two games. We turn this into three testable claims:

**Claim 1.** The exploitability of CFR's average strategy decreases as $O(1/\sqrt{T})$ on Kuhn poker and Leduc hold'em; on a log-log plot of exploitability against iterations this corresponds to a slope of approximately $-0.5$.
*Evidence in the original paper:* the convergence experiments on Kuhn poker and Leduc hold'em.
*Status:* tested on both games, trend confirmed (Section 4).

**Claim 2.** On Kuhn poker the average strategy approaches the known game value $-1/18$ for player 0.
*Evidence in the original paper:* the Kuhn poker experiment and the known analytic value.
*Status:* tested, confirmed to six decimals (Section 4.1).

**Claim 3.** CFR's average strategy converges to a Nash equilibrium on both games, i.e. exploitability tends to zero as iterations increase.
*Evidence in the original paper:* the convergence figures for both games.
*Status:* tested on both games up to $10^6$ (Kuhn) and $50{,}000$ (Leduc) iterations; confirmed (Sections 4.1–4.2).

**Claim 4 (extension, not in the original paper).** CFR+ converges faster than CFR at equal iteration counts on the same games.
*Status:* tested as our extension; confirmed (Section 4.4).

---

## 3. Methodology

### 3.1 Model descriptions

**CFR.** CFR applies regret minimisation at every information set. The quantity that is compared with the alternative action is not the ordinary value of the node but the *counterfactual value*: the expected utility for player $i$ if the player's own reach probability is ignored. For an information set $I$ of player $i$ and an action $a\in A(I)$,

$$
v_i^{\sigma}(I,a) = \sum_{h\in I} \pi_{-i}^{\sigma}(h) \sum_{z \in Z_h}
\pi^{\sigma}(h,a,z)\, u_i(z), \tag{1}
$$

where $\pi_{-i}^{\sigma}(h)$ is the product of the chance reach and the opponent's reach (the player's own probability is excluded) and $Z_h$ is the set of terminal histories reachable through $(h,a)$. The counterfactual value of the information set is

$$
v_i^{\sigma}(I) = \sum_{a\in A(I)} \sigma(I,a)\, v_i^{\sigma}(I,a). \tag{2}
$$

The instantaneous counterfactual regret of action $a$ at iteration $t$ is the difference between the value of playing $a$ and the value of the current strategy:

$$
r_i^t(I,a) = v_i^{\sigma^t}(I,a) - v_i^{\sigma^t}(I), \qquad
R_i^T(I,a) = \sum_{t=1}^{T} r_i^t(I,a). \tag{3}
$$

In iteration $T+1$ the strategy at $I$ is obtained from $R^T(I,\cdot)$ by regret matching [4]: with $R^+(I,a)=\max\{R(I,a),0\}$,

$$
\sigma(I,a) =
\begin{cases}
\dfrac{R^+(I,a)}{\sum_{b} R^+(I,b)}, & \text{if } \sum_b R^+(I,b) > 0,\\[6pt]
\dfrac{1}{\lvert A(I)\rvert}, & \text{otherwise.}
\end{cases} \tag{4}
$$

Because the update in Equation (3) is weighted by the counterfactual reach $\pi_c(h)\pi_{-i}^{\sigma}(h)$ and excludes the player's own reach, the regret at $I$ is the regret the player would have had at $I$ given how often the opponents and chance bring the game there.

Zinkevich et al. show that the counterfactual regret of every information set grows as $O(\sqrt{T})$, and that regret at the individual information sets sums up to the full regret of the game. Dividing by $T$, the average regret is $O(1/\sqrt{T})$, so the average strategy converges to a Nash equilibrium. The average strategy is the weighted average of the strategies played at iterations $1,\dots,T$, with weights equal to the player's own reach probability:

$$
\bar{\sigma}_i^T(I,a) = \frac{\sum_{t=1}^{T} \pi_i^{\sigma^t}(I)\,
\sigma^t(I,a)}{\sum_{t=1}^{T} \pi_i^{\sigma^t}(I)}, \tag{5}
$$

where $\pi_i^{\sigma^t}(I)$ is player $i$'s reach probability of $I$ under $\sigma^t$. The full procedure is given in Algorithm 1.

**Algorithm 1: Vanilla CFR for a two-player zero-sum game**

```
Initialise R_I(a) <- 0 and S_I(a) <- 0 for all I and a in A(I).
for t = 1, ..., T:
    for every information set I:
        sigma(I, .) <- regret matching on R_I using Equation (4)
    for each player i in {0, 1}:
        Traverse the tree; at a node of player i in information set I:
            compute v_i^sigma(I, a) for every action a
            R_I(a) <- R_I(a) + pi_c(h) * pi_{-i}^sigma(h) * (v_i^sigma(I, a) - v_i^sigma(I))
            S_I(a) <- S_I(a) + pi_i^sigma(h) * sigma(I, a)
Return sigma_bar(I, a) = S_I(a) / sum_b S_I(b) (uniform if the denominator is zero).
```

**CFR+ (extension).** CFR+ [2] is a family of small changes to CFR. We implement three and test them together:

1. *Regret flooring.* After each update, negative cumulative regrets are set to zero, $R^t(I,a) = \max\{R^{t-1}(I,a) + r^t(I,a), 0\}$.
2. *Alternating updates.* Player 0 and then player 1 are updated in two separate traversals per iteration; the player not being updated keeps its current strategy.
3. *Linear averaging.* The average in Equation (5) is weighted by the iteration index, $S_I(a) \leftarrow S_I(a) + t\cdot \pi_i^{\sigma^t}(I)\,\sigma^t(I,a)$.

Changes 1 and 2 are standard in CFR+ implementations; change 3 (linear CFR weighting) was proposed together with CFR+ and is widely used.

### 3.2 Benchmark games

The paper uses two poker variants as benchmarks. We re-implemented both from the rules in the paper.

**Kuhn poker.** Three cards $J<Q<K$. Each player antes $1$ and receives one private card. Player 0 acts first; legal actions are pass/check/fold ($p$) and bet/call ($b$), single bet size $1$. A showdown after one bet each has payoff $\pm2$ to player 0, a showdown after two passes has payoff $\pm1$, and a fold gives the non-folding player $+1$. The game has $6$ equally likely deals, $12$ information sets and $55$ nodes in our materialised tree. Its equilibrium value for player 0 is $-1/18$.

**Leduc hold'em.** Deck $J,J,Q,Q,K,K$. Each player antes $1$ and receives one private card, followed by a first betting round with bet size $2$. One public card is then dealt, followed by a second betting round with bet size $4$. Each round allows a bet and one raise (two raises in total); actions are check/call ($c$), bet/raise ($r$) and fold ($f$). At showdown a pair with the public card beats a non-paired hand; otherwise the higher private card wins and equal ranks split the pot. Our tree has $9{,}451$ nodes and $288$ information sets. Table 1 summarises both trees.

**Table 1.** Size of the materialised game trees.

| Game | Cards | Bet sizes | Decision nodes | Terminal nodes | Information sets |
|---|---|---|---|---|---|
| Kuhn poker | 3 | 1 | 24 | 30 | 12 |
| Leduc hold'em | 6 | 2, 4 | 3,780 | 5,520 | 288 |

### 3.3 Hyperparameters

CFR itself has no tunable hyperparameters. The settings that had to be chosen are listed in Table 2.

**Table 2.** Experimental settings.

| Setting | Value |
|---|---|
| Iteration schedule | $1, 2, \dots, T$; checkpoints at powers of ten and at $500$, $5{,}000$, $50{,}000$ |
| Averaging | Own-reach-weighted average (Equation 5); linear weighting $t$ for CFR+ |
| Initial strategy | Uniform at iteration $1$ for both variants |
| CFR+ update order | Player 0 then player 1, two traversals per iteration |
| Number of runs | One per configuration (deterministic, no random seeds) |
| Hardware/software | Laptop CPU, one core; Python 3.13 standard library; matplotlib for plots |

### 3.4 Experimental setup and evaluation

We report two numbers after each checkpoint: the exploitability of the average strategy, and the expected utility of player 0 under that profile. Both are computed exactly on the full tree, without sampling.

Exploitability is defined as

$$
\mathrm{expl}(\sigma) = \frac{1}{2}\Big(\mathrm{BR}_0(\sigma_1) + \mathrm{BR}_1(\sigma_0)\Big) \ge 0, \qquad
\mathrm{BR}_i(\sigma_{-i}) = \max_{\sigma'_i} u_i(\sigma'_i,\sigma_{-i}), \tag{6}
$$

which is zero at a Nash equilibrium of a two-player zero-sum game and non-negative otherwise. The best-response value is calculated with a bottom-up pass: for each information set of the responding player, action values are aggregated over all histories in the set with weights equal to the opponent and chance reach, and one single action is chosen per information set. This respects the constraint that a player cannot choose different actions for histories that look identical. A top-down pass first computes the reach weights; nodes are then evaluated from the leaves towards the root. The implementation is checked by unit tests on legal actions, terminal payoffs of both games, probability sums at chance nodes, regret matching, and the converged Kuhn value matching $-1/18$.

### 3.5 Computational requirements

The library uses only the Python standard library; matplotlib is used only to draw the plots. Game trees are built once and stored as flat arrays, so a CFR iteration is a recursive traversal over integer node indices. No random numbers are involved, and therefore no seeds need to be fixed. Table 3 lists the commands and runtimes on one laptop CPU core.

**Table 3.** Commands used for the reported experiments and measured wall-clock time on the test machine (Python 3.13, one laptop CPU core).

| Command | Iterations | Time |
|---|---|---|
| `exp_kuhn.py --max-iterations 1000000` | $10^6$ | 28.6 s |
| `exp_leduc.py --max-iterations 50000` | $50{,}000$ | 5 min 45 s |
| `exp_extension.py` (Kuhn) | $10^6$ | 8 min 16 s total |
| `exp_extension.py` (Leduc) | $10{,}000$ | (included above) |

Every experiment writes a CSV file with one row per checkpoint and a PNG plot; both are stored in the `results/` directory of the repository.

---

## 4. Results

### 4.1 Kuhn poker

Figure 1 shows the exploitability of the average strategy against the number of iterations on a log-log scale. The curve is close to a straight line. Fitting the slope between consecutive decades gives $-0.496$ between $10^3$ and $10^4$, $-0.535$ between $10^4$ and $10^5$, and $-0.490$ between $10^5$ and $10^6$ iterations. The theoretical rate of CFR is $T^{-1/2}$, i.e. a slope of $-0.5$ on these axes, so the measured slopes match it closely. Table 4 lists selected checkpoints together with the value of the average strategy for player 0. The value is $-0.0352$ at $10$ iterations, $-0.0556$ from $10^2$ iterations on, and $-0.055555$ at $10^6$ iterations, which differs from the exact value $-1/18=-0.055556$ in the sixth decimal place.

![Figure 1. Kuhn poker: exploitability of the average strategy versus CFR iterations (log-log scale).](figures/kuhn_cfr.png)

**Table 4.** Kuhn poker, vanilla CFR: exploitability and expected utility of player 0 under the average strategy.

| Iterations | Exploitability | Value for player 0 |
|---:|---:|---:|
| $10$ | $9.62\times10^{-2}$ | $-0.035193$ |
| $10^2$ | $2.57\times10^{-2}$ | $-0.055987$ |
| $10^3$ | $7.27\times10^{-3}$ | $-0.055557$ |
| $10^4$ | $2.32\times10^{-3}$ | $-0.055546$ |
| $10^5$ | $6.76\times10^{-4}$ | $-0.055555$ |
| $10^6$ | $2.19\times10^{-4}$ | $-0.055555$ |

### 4.2 Leduc hold'em

Figure 2 and Table 5 report the corresponding results. Starting from the uniform strategy, whose exploitability is $2.374$ in our metric, the average strategy is already reasonably close to equilibrium after a few hundred iterations: exploitability is $0.0558$ at $500$ iterations, $0.0144$ at $5{,}000$, and $4.05\times10^{-3}$ after $50{,}000$ iterations. The player-0 value at $50{,}000$ iterations is $-0.0866$; at $1{,}000$ iterations CFR+ (Section 4.4) gives $-0.0856$, so the estimates settle in the same range. In Leduc hold'em the first player is in a slightly disadvantageous position, consistent with a negative value near $-0.086$.

On the log-log plot the Leduc curve is also close to a straight line, with slopes of $-0.638$ between $10^2$ and $10^3$, $-0.625$ between $10^3$ and $10^4$, and $-0.550$ between $5\times10^3$ and $5\times10^4$ iterations. These values are somewhat steeper than $-0.5$. Since CFR's guarantee is an upper bound of the form $C/\sqrt{T}$ with a game-dependent constant $C$, the empirical slope in a finite range is not required to be exactly $-0.5$, and the curve shows no sign of flattening prematurely.

![Figure 2. Leduc hold'em: exploitability of the average strategy versus CFR iterations (log-log scale).](figures/leduc_cfr.png)

**Table 5.** Leduc hold'em, vanilla CFR: exploitability and expected utility of player 0 under the average strategy.

| Iterations | Exploitability | Value for player 0 |
|---:|---:|---:|
| $10$ | $9.27\times10^{-1}$ | $-0.036755$ |
| $10^2$ | $1.73\times10^{-1}$ | $-0.091611$ |
| $10^3$ | $3.98\times10^{-2}$ | $-0.091212$ |
| $10^4$ | $9.45\times10^{-3}$ | $-0.087350$ |
| $5\times10^4$ | $4.05\times10^{-3}$ | $-0.086613$ |

### 4.3 Reproducibility and comparison with the original paper

The original paper evaluates CFR on Kuhn poker and Leduc hold'em and reports that the strategies converge as the number of iterations grows, with the log-log convergence plots following a line of slope close to $-1/2$. Our re-implementation reproduces this behaviour on both games: exploitability decreases monotonically at every checkpoint we measure, the slopes on Kuhn poker agree with $-0.5$ to within $0.04$, and the Kuhn game value reproduces the analytic value $-1/18$.

We did not digitise the data points from the original figures, so the comparison is made at the level of convergence rate and qualitative shape rather than point-by-point numerical equality. Small differences between our numbers and the published curves are expected, and some of them come from definitions. Exploitability can be defined with or without the factor $1/2$ in Equation (6), which shifts the curve vertically on a log scale. Implementation details matter too: the order of actions inside an information set, tie-breaking in best responses, and the exact history encoding leave the theoretical rate unchanged while altering finite-iteration values. The largest uncertainty is in the Leduc rules, which the paper states in a few lines. We used bet sizes $2$ and $4$ with at most two raises per round, following the usual description of the game; another raise cap or betting order would move the absolute exploitability without touching the convergence behaviour.

### 4.4 Extension: CFR+ versus CFR

Figures 3 and 4 compare vanilla CFR with CFR+ on the same iteration schedule, and Table 6 lists exploitability values and speed-up ratios at selected checkpoints. At iteration $1$ the two curves start from the same point, as both methods begin with uniform strategies and the linear weight of the first average is $1$. After that the difference appears quickly. On Kuhn poker CFR+ is $83$ times better at $1{,}000$ iterations and $508$ times better at $10^6$ iterations. On Leduc hold'em the gap is larger: $160$ times at $1{,}000$ iterations and $1{,}360$ times at $10{,}000$ iterations. The CFR+ curve on Leduc hold'em reaches an exploitability of $6.95\times10^{-6}$ after $10{,}000$ iterations, while vanilla CFR is still at $9.45\times10^{-3}$ at the same point.

![Figure 3. Kuhn poker: exploitability of CFR and CFR+ at equal iteration counts (log-log scale).](figures/extension_kuhn.png)

![Figure 4. Leduc hold'em: exploitability of CFR and CFR+ at equal iteration counts (log-log scale).](figures/extension_leduc.png)

**Table 6.** Exploitability of CFR and CFR+ at equal iteration counts and the ratio $\mathrm{expl}(\text{CFR})/\mathrm{expl}(\text{CFR+})$.

| Game | Iterations | CFR | CFR+ | Ratio |
|---|---:|---:|---:|---:|
| Kuhn | $10^3$ | $7.27\times10^{-3}$ | $8.74\times10^{-5}$ | 83 |
| Kuhn | $10^4$ | $2.32\times10^{-3}$ | $9.63\times10^{-6}$ | 241 |
| Kuhn | $10^6$ | $2.19\times10^{-4}$ | $4.31\times10^{-7}$ | 508 |
| Leduc | $10^3$ | $3.98\times10^{-2}$ | $2.49\times10^{-4}$ | 160 |
| Leduc | $10^4$ | $9.45\times10^{-3}$ | $6.95\times10^{-6}$ | 1,360 |

Qualitatively the gain matches what the three changes are meant to do, though we did not run an ablation to separate their contributions. Regret flooring stops an action's cumulative regret from staying negative for many iterations. Under vanilla CFR a negative running total only begins to constrain the strategy once the positive regrets of other actions grow, so play can drift for a long time. Alternating updates shorten the lag between the two players: the second player in a round reacts to regrets that were just updated rather than to those of the previous iteration. Linear averaging pushes weight towards later iterations, when the strategy is less noisy. The extra work of a second traversal per iteration is small next to the observed difference, which exceeds two orders of magnitude in exploitability at $10^6$ iterations on Kuhn poker.

---

## 5. Discussion

### 5.1 What claims are supported

Both Kuhn and Leduc support Claim 1. On Kuhn the measured slopes sit close to $-0.5$; Leduc gives steeper slopes in the window we measured, which the $C/\sqrt{T}$ bound allows, since the constant is game-dependent and a finite-window slope need not equal $-0.5$. The game value in Claim 2 stabilises at $-0.055555$ on Kuhn poker, six decimals from $-1/18$. For Claim 3, exploitability falls monotonically on both games and no checkpoint shows the curve levelling off, so the convergence claim holds in the range tested. Claim 4 is the one with the least doubt: CFR+ is ahead by two orders of magnitude or more at the larger iteration counts.

### 5.2 What was not supported or not tested

We did not verify the published numbers point by point (no data values are available in the paper), and we did not test any game beyond the two benchmarks, so claims about scaling to larger games are outside the scope of this report. We also did not compare the CFR+ implementation against an independent implementation.

### 5.3 Limitations

**Computational cost.** Vanilla CFR traverses the complete game tree at every iteration. The Leduc tree has $9{,}451$ nodes, and $50{,}000$ iterations took about six minutes in pure Python on one CPU core. This is acceptable for the two small benchmarks but would not scale to large poker games without sampling [3] or a vectorised implementation. We did not implement Monte Carlo CFR or any other sampling variant; the experiments here are all exact, which makes the results deterministic and easy to check, but also limits the size of games we can handle.

**Equal iterations versus equal time.** The CFR+ comparison uses the same number of iterations. Because one CFR+ iteration performs two traversals, the fair wall-clock comparison would give CFR+ roughly a factor of two fewer iterations for the same time. Given that the measured exploitability ratios at matched iterations range from $83$ to $1{,}360$, the factor of two does not change the conclusion, but a dedicated timing study would be needed to state an exact speed-up in seconds.

**Rules and evaluation choices.** Our Leduc implementation follows the common description (six cards, bets $2$ and $4$, at most two raises per round, player 0 first in both rounds). The paper states the rules in a few lines; a different raise cap or betting order would change absolute exploitability values. Likewise, our exploitability uses the average of the two best-response improvements. We verified the best-response code on the Kuhn value and on a simple uniform profile, but did not compare it against an independent solver; a cross-check against an existing CFR library would be a useful addition.

**Reproducibility.** All experiments are deterministic and can be re-run with the commands in Table 3. The CSV files in the repository contain every plotted point, so the figures can be regenerated without re-training. One practical note: the Leduc CFR run with $50{,}000$ iterations takes several minutes, so a quick check of the code is better done with $5{,}000$ iterations first.

---

## 6. Conclusion

We reproduced counterfactual regret minimization on Kuhn poker and Leduc hold'em with a dependency-free Python implementation and an exact exploitability evaluator. Convergence follows the $O(1/\sqrt{T})$ behaviour the original paper reports, and on Kuhn the game value lands on the analytic $-1/18$ to six decimals. The CFR+ extension lowers exploitability by two to three orders of magnitude at equal iteration counts, at the cost of two traversals per iteration. The implementation, the test suite and the CSV files behind every figure are at <https://github.com/HANAdes1126/cfr-repro>.

---

## References

[1] M. Zinkevich, M. Johanson, M. Bowling, and C. Piccione. Regret minimization in games with incomplete information. *Advances in Neural Information Processing Systems (NIPS)*, 2007.

[2] O. Tammelin. Solving large imperfect information games using CFR+. arXiv:1407.5042, 2014.

[3] M. Lanctot, K. Waugh, M. Zinkevich, and M. Bowling. Monte Carlo sampling for regret minimization in extensive games. *Advances in Neural Information Processing Systems (NIPS)*, 2009.

[4] S. Hart and A. Mas-Colell. A simple adaptive procedure leading to correlated equilibrium. *Econometrica*, 68(5):1127–1150, 2000.
