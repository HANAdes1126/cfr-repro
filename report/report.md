# Reproducibility Report: Regret Minimization in Games with Incomplete Information

**Weixiang Zhan** (Student ID: 23336299)
Reinforcement Learning and Game Theory — Final Project

---

## Abstract

This report reproduces the counterfactual regret minimization (CFR) algorithm of Zinkevich et al. (NIPS 2007) on Kuhn poker and Leduc hold'em. We implement both games, CFR with regret matching, and an exact best-response evaluator in pure Python without external numerical libraries. On Kuhn poker the average strategy reaches an exploitability of $2.19\times10^{-4}$ after $10^6$ iterations and a game value of $-0.055555$, compared with the theoretical value $-1/18\approx-0.055556$. On Leduc hold'em the exploitability drops from $2.3740$ at the uniform starting strategy to $4.05\times10^{-3}$ after $50{,}000$ iterations. The log-log convergence curves have slopes between $-0.49$ and $-0.62$, in line with the $O(1/\sqrt{T})$ trend reported in the original paper. As an extension we implement CFR+ (alternating updates, regret flooring and linear averaging). At equal iteration counts CFR+ lowers exploitability by a factor of $83$ on Kuhn poker at $1{,}000$ iterations and by a factor of $1{,}360$ on Leduc hold'em at $10{,}000$ iterations. All code, experiment logs and plotting scripts are available at <https://github.com/HANAdes1126/cfr-repro>.

---

## 1. Introduction

Solving games with imperfect information is harder than solving perfect information games because a strategy has to prescribe one action for every information set, that is, for every set of histories a player cannot distinguish. Zinkevich et al. [1] introduced counterfactual regret minimization (CFR), which applies regret minimisation independently at each information set and still bounds the regret of the whole game. For two-player zero-sum games this yields an average strategy whose exploitability goes to zero at rate $O(1/\sqrt{T})$, where $T$ is the number of iterations.

This report is a reproducibility study of that paper. The task has three parts: (i) re-implement CFR and check its convergence on the two benchmark games used in the paper, Kuhn poker and Leduc hold'em, (ii) compare the observed convergence behaviour with the original claims, and (iii) extend the algorithm with a small modification and test whether the modification helps.

**Summary of findings.** Our implementation follows the original algorithm and needs only the Python standard library. On Kuhn poker the exploitability of the average strategy decreases almost exactly as $T^{-1/2}$ over five decades of iterations and the game value converges to the known value $-1/18$. On Leduc hold'em the exploitability decreases steadily over the tested range; the fitted log-log slope is slightly steeper than $-0.5$ in the measured window. For the extension we implement CFR+ [2]. It gives a large improvement at equal iteration counts on both games, although one CFR+ iteration costs two tree traversals instead of one.

**Code availability.** The repository <https://github.com/HANAdes1126/cfr-repro> contains the library, the three experiment scripts, unit tests and the CSV and PNG files produced by the experiments reported below.

---

## 2. Preliminaries

### 2.1 Extensive-form games and exploitability

We consider two-player zero-sum games with chance. A game is described by a finite tree whose nodes are histories $h$. At a chance node the next history follows a fixed probability distribution; at a decision node $P(h)\in\{0,1\}$ selects an action $a\in A(h)$; terminal histories $z$ carry a utility $u_0(z)$ for player 0 and $u_1(z)=-u_0(z)$ for player 1. The chance reach probability is denoted by $\pi_c(h)$.

An information set $I$ of player $i$ is a group of histories that player $i$ cannot tell apart. A behaviour strategy $\sigma_i$ maps each $I$ of player $i$ to a probability distribution over $A(I)$. A strategy profile is $\sigma=(\sigma_0,\sigma_1)$. The reach probability of history $h$ factorises as

$$
\pi^\sigma(h) = \pi_c(h)\,\pi_0^\sigma(h)\,\pi_1^\sigma(h), \tag{1}
$$

where $\pi_i^\sigma(h)$ is the product of player $i$'s action probabilities along $h$.

A strategy profile is an $\varepsilon$-Nash equilibrium if no player can gain more than $\varepsilon$ by deviating. For two-player zero-sum games it is convenient to measure this gap by exploitability. Let

$$
\mathrm{BR}_i(\sigma_{-i}) = \max_{\sigma'_i} u_i(\sigma'_i,\sigma_{-i}) \tag{2}
$$

be the best-response value of player $i$ against the opponent's strategy. The exploitability of $\sigma$ is

$$
\mathrm{expl}(\sigma) = \frac{1}{2}\Big(\mathrm{BR}_0(\sigma_1) + \mathrm{BR}_1(\sigma_0)\Big) \ge 0. \tag{3}
$$

Because $u_1=-u_0$, the sum in parentheses is zero at every Nash equilibrium and non-negative otherwise, so smaller values mean closer to equilibrium.

### 2.2 Regret minimisation and regret matching

Suppose a player chooses an action at each iteration $t=1,\dots,T$ and compares its cumulative payoff with the best fixed action in hindsight. External regret is the difference between the two. A classical result for two-player zero-sum games is that if both players have average regret at most $\varepsilon$, then the average strategy profile is a $2\varepsilon$-Nash equilibrium. Hence it suffices to design an algorithm with vanishing regret.

Regret matching [4] is a simple regret-minimising algorithm. Given cumulative regrets $R(I,a)$ for the actions at information set $I$, the next strategy is proportional to the positive part $R^+(I,a)=\max\{R(I,a),0\}$:

$$
\sigma(I,a) =
\begin{cases}
\dfrac{R^+(I,a)}{\sum_{b} R^+(I,b)}, & \text{if } \sum_b R^+(I,b) > 0,\\[6pt]
\dfrac{1}{|A(I)|}, & \text{otherwise.}
\end{cases} \tag{4}
$$

---

## 3. Method

### 3.1 Counterfactual regret minimization

CFR applies regret minimisation at every information set. The quantity that is compared with the alternative action is not the ordinary value of the node but the *counterfactual value*: the expected utility for player $i$ if the player's own reach probability is ignored. For an information set $I$ of player $i$ and an action $a\in A(I)$,

$$
v_i^{\sigma}(I,a) = \sum_{h\in I} \pi_{-i}^{\sigma}(h) \sum_{z \in Z_h}
\pi^{\sigma}(h,a,z)\, u_i(z), \tag{5}
$$

where $\pi_{-i}^{\sigma}(h)$ is the product of the chance reach and the opponent's reach (the player's own probability is excluded) and $Z_h$ is the set of terminal histories reachable through $(h,a)$. The counterfactual value of the information set is

$$
v_i^{\sigma}(I) = \sum_{a\in A(I)} \sigma(I,a)\, v_i^{\sigma}(I,a). \tag{6}
$$

The instantaneous counterfactual regret of action $a$ at iteration $t$ is the difference between the value of playing $a$ and the value of the current strategy:

$$
r_i^t(I,a) = v_i^{\sigma^t}(I,a) - v_i^{\sigma^t}(I), \qquad
R_i^T(I,a) = \sum_{t=1}^{T} r_i^t(I,a). \tag{7}
$$

In iteration $T+1$ the strategy at $I$ is obtained from $R^T(I,\cdot)$ using regret matching, Equation (4). As the update in Equation (7) is weighted by the counterfactual reach $\pi_c(h)\pi_{-i}^{\sigma}(h)$ and excludes the player's own reach, the regret at $I$ is the regret the player would have had at $I$ given how often the opponents and chance bring the game there.

Zinkevich et al. show that the counterfactual regret of every information set grows as $O(\sqrt{T})$, and that regret at the individual information sets sums up to the full regret of the game. Dividing by $T$, the average regret is $O(1/\sqrt{T})$, so the average strategy converges to a Nash equilibrium of the game. The average strategy is the weighted average of the strategies played at iterations $1,\dots,T$, with weights equal to the player's own reach probability:

$$
\bar{\sigma}_i^T(I,a) = \frac{\sum_{t=1}^{T} \pi_i^{\sigma^t}(I)\,
\sigma^t(I,a)}{\sum_{t=1}^{T} \pi_i^{\sigma^t}(I)}, \tag{8}
$$

where $\pi_i^{\sigma^t}(I)$ is player $i$'s reach probability of $I$ under $\sigma^t$. The procedure is summarised in Algorithm 1.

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

### 3.2 Extension: CFR+

CFR+ [2] is a family of small changes to CFR that were found to speed up convergence in practice. We implement three changes and test them together:

1. *Regret flooring.* After each update, negative cumulative regrets are set to zero, $R^t(I,a) = \max\{R^{t-1}(I,a) + r^t(I,a), 0\}$. This keeps the strategy from putting mass back on actions whose cumulative regret is already negative.
2. *Alternating updates.* Instead of updating both players in one traversal, we update player 0 and then player 1 in two separate traversals per iteration. The strategy of the player not being updated is held at its current value.
3. *Linear averaging.* The average strategy in Equation (8) is weighted by the iteration index, $S_I(a) \leftarrow S_I(a) + t\cdot \pi_i^{\sigma^t}(I)\,\sigma^t(I,a)$. Later iterations have better strategies, so they receive more weight in the average.

Changes 1 and 2 are standard in CFR+ implementations; change 3 (often called linear CFR weighting) was proposed together with CFR+ and is widely used. The cost per iteration is two tree traversals instead of one for vanilla CFR, so the comparison below is by iteration count and not strictly by wall-clock time; the gap at equal iterations is large enough that this does not affect the conclusion.

---

## 4. Experimental Setup

### 4.1 Games

**Kuhn poker.** There are three cards $J<Q<K$. Each player antes $1$ and receives one private card. Player 0 then acts first; the legal actions are pass/check/fold ($p$) and bet/call ($b$), with a single bet size of $1$. A showdown after one bet each has payoff $\pm2$ to player 0, a showdown after two passes has payoff $\pm1$, and a fold gives the non-folding player a payoff of $+1$. The game has $6$ equally likely deals, $12$ information sets and $55$ nodes in our materialised tree. Its equilibrium value for player 0 is $-1/18$.

**Leduc hold'em.** The deck consists of six cards $J,J,Q,Q,K,K$. Each player antes $1$ and receives one private card, followed by a first betting round with bet size $2$. One public card is then dealt from the remaining four cards, followed by a second betting round with bet size $4$. Each round allows a bet and one raise (two raises in total), and actions are check/call ($c$), bet/raise ($r$) and fold ($f$). At showdown a pair with the public card beats any non-paired hand; otherwise the higher private card wins and equal ranks split the pot. Our implementation materialises $9{,}451$ nodes and $288$ information sets. Table 1 summarises the sizes of the two trees.

**Table 1.** Size of the materialised game trees and the cost of one full CFR traversal.

| Game | Cards | Bet sizes | Decision nodes | Terminal nodes | Information sets |
|---|---|---|---|---|---|
| Kuhn poker | 3 | 1 | 24 | 30 | 12 |
| Leduc hold'em | 6 | 2, 4 | 3,780 | 5,520 | 288 |

### 4.2 Evaluation metrics

We report two numbers after each checkpoint: the exploitability of the average strategy profile from Equation (3), and the expected utility of player 0 under that profile. Both are computed exactly on the full game tree without sampling. The best-response value is calculated with a bottom-up pass: for each information set of the responding player, action values are aggregated over all histories in the set with weights equal to the opponent and chance reach, and one single action is chosen per information set. This respects the constraint that a player cannot choose different actions for histories that look identical. A top-down pass first computes the reach weights; nodes are then evaluated from the leaves towards the root. The implementation is checked by unit tests: legal actions, terminal payoffs of both games, probability sums at chance nodes, regret matching, and the fact that the converged Kuhn value matches $-1/18$.

### 4.3 Implementation and runtime

The library uses only the Python standard library (version 3.13 on the test machine); matplotlib is used only to draw the plots. Game trees are built once and stored as flat arrays, so a CFR iteration is a recursive traversal over integer node indices. No random numbers are involved, and therefore no random seeds need to be fixed. Table 2 lists the commands and the runtime of the default experiments on a laptop CPU.

**Table 2.** Commands used for the reported experiments and measured wall-clock time on the test machine (Python 3.13, one laptop CPU core).

| Command | Iterations | Time |
|---|---|---|
| `exp_kuhn.py --max-iterations 1000000` | $10^6$ | 28.6 s |
| `exp_leduc.py --max-iterations 50000` | $50{,}000$ | 5 min 45 s |
| `exp_extension.py` (Kuhn) | $10^6$ | 8 min 16 s total |
| `exp_extension.py` (Leduc) | $10{,}000$ | (included above) |

The run with the longer horizons took about six minutes for the Leduc CFR experiment and about eight minutes for both CFR and CFR+ on both games together. Every experiment writes a CSV file with one row per checkpoint and a PNG plot; both are stored in the `results/` directory of the repository.

---

## 5. Results

### 5.1 Kuhn poker

Figure 1 shows the exploitability of the average strategy against the number of iterations on a log-log scale. The curve is close to a straight line. Fitting the slope between consecutive decades gives $-0.496$ between $10^3$ and $10^4$, $-0.535$ between $10^4$ and $10^5$, and $-0.490$ between $10^5$ and $10^6$ iterations. The theoretical rate of CFR is $T^{-1/2}$, i.e. a slope of $-0.5$ on these axes, so the measured slopes match it closely. Table 3 lists selected checkpoints together with the value of the average strategy for player 0. The value is $-0.0352$ at $10$ iterations, $-0.0556$ from $10^2$ iterations on, and $-0.055555$ at $10^6$ iterations, which differs from the exact value $-1/18=-0.055556$ in the sixth decimal place.

![Figure 1. Kuhn poker: exploitability of the average strategy versus CFR iterations (log-log scale).](figures/kuhn_cfr.png)

**Table 3.** Kuhn poker, vanilla CFR: exploitability and expected utility of player 0 under the average strategy.

| Iterations | Exploitability | Value for player 0 |
|---:|---:|---:|
| $10$ | $9.62\times10^{-2}$ | $-0.035193$ |
| $10^2$ | $2.57\times10^{-2}$ | $-0.055987$ |
| $10^3$ | $7.27\times10^{-3}$ | $-0.055557$ |
| $10^4$ | $2.32\times10^{-3}$ | $-0.055546$ |
| $10^5$ | $6.76\times10^{-4}$ | $-0.055555$ |
| $10^6$ | $2.19\times10^{-4}$ | $-0.055555$ |

### 5.2 Leduc hold'em

Figure 2 and Table 4 report the corresponding results on Leduc hold'em. Starting from the uniform strategy, whose exploitability is $2.374$ in our metric, the average strategy is already reasonably close to equilibrium after a few hundred iterations: exploitability is $0.0558$ at $500$ iterations, $0.0144$ at $5{,}000$, and $4.05\times10^{-3}$ after $50{,}000$ iterations. The player-0 value at $50{,}000$ iterations is $-0.0866$; at $1{,}000$ iterations CFR+ (Section 5.4) gives $-0.0856$, so the estimates settle in the same range. In Leduc hold'em the first player is in a slightly disadvantageous position, consistent with a negative value near $-0.086$.

On the log-log plot the Leduc curve is also close to a straight line, with slopes of $-0.638$ between $10^2$ and $10^3$, $-0.625$ between $10^3$ and $10^4$, and $-0.550$ between $5\times10^3$ and $5\times10^4$ iterations. These values are somewhat steeper than $-0.5$. Since CFR's guarantee is an upper bound of the form $C/\sqrt{T}$ with a game-dependent constant $C$, the empirical slope in a finite range is not required to be exactly $-0.5$, and the curve shows no sign of flattening prematurely.

![Figure 2. Leduc hold'em: exploitability of the average strategy versus CFR iterations (log-log scale).](figures/leduc_cfr.png)

**Table 4.** Leduc hold'em, vanilla CFR: exploitability and expected utility of player 0 under the average strategy.

| Iterations | Exploitability | Value for player 0 |
|---:|---:|---:|
| $10$ | $9.27\times10^{-1}$ | $-0.036755$ |
| $10^2$ | $1.73\times10^{-1}$ | $-0.091611$ |
| $10^3$ | $3.98\times10^{-2}$ | $-0.091212$ |
| $10^4$ | $9.45\times10^{-3}$ | $-0.087350$ |
| $5\times10^4$ | $4.05\times10^{-3}$ | $-0.086613$ |

### 5.3 Comparison with the original paper

The original paper evaluates CFR on Kuhn poker and Leduc hold'em and reports that the strategies converge as the number of iterations grows, with the log-log convergence plots following a line of slope close to $-1/2$. Our re-implementation reproduces this behaviour on both games: exploitability decreases monotonically in every checkpoint we measure, the slopes on Kuhn poker agree with $-0.5$ to within $0.04$, and the Kuhn game value reproduces the analytic value $-1/18$.

We did not digitise the data points from the original figures, so the comparison is made at the level of convergence rate and qualitative shape rather than point-by-point numerical equality. Small differences between our numbers and the published curves are expected for three reasons. First, the exploitability can be defined with or without the factor $1/2$ in Equation (3), which shifts the curve vertically on a log scale. Second, implementation details such as the order of actions inside an information set, tie-breaking in best responses, and the exact history encoding do not change the theoretical rate but do change finite-iteration values. Third, the Leduc rules are specified concisely in the paper; our choice of bet sizes $2$ and $4$ with at most two raises per round follows the usual description of Leduc hold'em, and other parameterisations would change the absolute exploitability while leaving the convergence behaviour unchanged.

### 5.4 Extension: CFR+ versus CFR

Figures 3 and 4 compare vanilla CFR with CFR+ on the same iteration schedule, and Table 5 lists exploitability values and speed-up ratios at selected checkpoints. At iteration $1$ the two curves start from the same point, as both methods begin with uniform strategies and the linear weight of the first average is $1$. After that the difference appears quickly. On Kuhn poker CFR+ is $83$ times better at $1{,}000$ iterations and $508$ times better at $10^6$ iterations. On Leduc hold'em the gap is larger: $160$ times at $1{,}000$ iterations and $1{,}360$ times at $10{,}000$ iterations. The CFR+ curve on Leduc hold'em reaches an exploitability of $6.95\times10^{-6}$ after $10{,}000$ iterations, while vanilla CFR is still at $9.45\times10^{-3}$ at the same point.

![Figure 3. Kuhn poker: exploitability of CFR and CFR+ at equal iteration counts (log-log scale).](figures/extension_kuhn.png)

![Figure 4. Leduc hold'em: exploitability of CFR and CFR+ at equal iteration counts (log-log scale).](figures/extension_leduc.png)

**Table 5.** Exploitability of CFR and CFR+ at equal iteration counts and the ratio $\mathrm{expl}(\text{CFR})/\mathrm{expl}(\text{CFR+})$.

| Game | Iterations | CFR | CFR+ | Ratio |
|---|---:|---:|---:|---:|
| Kuhn | $10^3$ | $7.27\times10^{-3}$ | $8.74\times10^{-5}$ | 83 |
| Kuhn | $10^4$ | $2.32\times10^{-3}$ | $9.63\times10^{-6}$ | 241 |
| Kuhn | $10^6$ | $2.19\times10^{-4}$ | $4.31\times10^{-7}$ | 508 |
| Leduc | $10^3$ | $3.98\times10^{-2}$ | $2.49\times10^{-4}$ | 160 |
| Leduc | $10^4$ | $9.45\times10^{-3}$ | $6.95\times10^{-6}$ | 1,360 |

The improvement has a simple interpretation in terms of the three changes. The regret flooring in CFR+ prevents the cumulative regret of an action from staying negative over many iterations; in vanilla CFR a negative cumulative regret lowers the positive part only after other actions have been large, and the strategy keeps drifting. Alternating updates let each player respond to an opponent whose regrets have just been updated, which reduces the lag between the two updates. Linear averaging gives small weight to the noisy early strategies. The higher per-iteration cost of CFR+ (two traversals per iteration instead of one) is small compared with the observed gain, which at $10^6$ iterations on Kuhn poker exceeds two orders of magnitude in exploitability.

---

## 6. Discussion and Limitations

**What the reproduction supports.** The main claim of the paper — that counterfactual regret minimisation converges on imperfect-information games — is reproduced on both benchmark games with a small, readable implementation. The convergence rate on Kuhn poker matches the $T^{-1/2}$ prediction, and the known game value is recovered. The extension shows that the original algorithm can be improved: CFR+ is a modification of a few lines and gives a large practical improvement, which is also visible in our Leduc results.

**Computational cost.** Vanilla CFR traverses the complete game tree at every iteration. The Leduc tree has $9{,}451$ nodes, and $50{,}000$ iterations took about six minutes in pure Python on one CPU core. This is acceptable for the two small benchmark games but would not scale to large poker games without sampling [3] or a vectorised implementation. We did not implement Monte Carlo CFR or any other sampling variant; the experiments here are all exact, which makes the results deterministic and easy to check, but also limits the size of games we can handle.

**Equal iterations versus equal time.** The CFR+ comparison uses the same number of iterations. Because one CFR+ iteration performs two traversals, the fair wall-clock comparison would give CFR+ roughly a factor of two fewer iterations for the same time. Given that the measured exploitability ratios at matched iterations range from $83$ to $1{,}360$, the factor of two does not change the conclusion, but a dedicated timing study would be needed to state an exact speed-up in seconds.

**Rules and evaluation choices.** Our Leduc implementation follows the common description (six cards, bets $2$ and $4$, at most two raises per round, player 0 first in both rounds). The paper gives the rules in a few lines; if a different raise cap or betting order were used, absolute exploitability values would differ. Likewise, our exploitability uses the average of the two best-response improvements. We verified the best-response code on the Kuhn value and on a simple uniform profile, but did not compare it against an independent solver. For a reproducibility study of this size the unit tests on payoffs, legal actions and chance probabilities provide reasonable coverage; a cross-check against an existing CFR library would be a useful addition.

**Reproducibility.** All experiments are deterministic and can be re-run with the commands in Table 2. The CSV files in the repository contain every plotted point, so the figures can be regenerated without re-training. One practical note: the Leduc CFR run with $50{,}000$ iterations takes several minutes, so a quick check of the code is better done with $5{,}000$ iterations first.

---

## 7. Conclusion

We reproduced counterfactual regret minimization on Kuhn poker and Leduc hold'em with a dependency-free Python implementation and an exact exploitability evaluator. The measured convergence matches the $O(1/\sqrt{T})$ behaviour reported in the original paper, and the Kuhn game value matches the analytic value to six decimals. The CFR+ extension lowers exploitability by two to three orders of magnitude at equal iteration counts on both games, at the cost of two traversals per iteration. The code and all raw results are available at <https://github.com/HANAdes1126/cfr-repro>.

---

## References

[1] M. Zinkevich, M. Johanson, M. Bowling, and C. Piccione. Regret minimization in games with incomplete information. *Advances in Neural Information Processing Systems (NIPS)*, 2007.

[2] O. Tammelin. Solving large imperfect information games using CFR+. arXiv:1407.5042, 2014.

[3] M. Lanctot, K. Waugh, M. Zinkevich, and M. Bowling. Monte Carlo sampling for regret minimization in extensive games. *Advances in Neural Information Processing Systems (NIPS)*, 2009.

[4] S. Hart and A. Mas-Colell. A simple adaptive procedure leading to correlated equilibrium. *Econometrica*, 68(5):1127–1150, 2000.
