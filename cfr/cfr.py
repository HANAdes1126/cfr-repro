"""Counterfactual regret minimisation (CFR) and its CFR+ variant.

Vanilla CFR follows Zinkevich et al. (2007):
  * one simultaneous traversal per iteration,
  * regrets are accumulated and can become negative,
  * average strategy uses uniform iteration weights.

CFR+ (Tammelin 2014; used as the extension experiment) changes three things:
  * alternating updates (one traversal per player per iteration),
  * regrets are floored at zero after every update,
  * the average strategy is weighted linearly by the iteration index.
"""


def regret_matching(regret):
    """Return the strategy induced by a vector of cumulative regrets."""
    total = 0.0
    positive = []
    for r in regret:
        if r > 0.0:
            positive.append(r)
            total += r
        else:
            positive.append(0.0)
    if total > 0.0:
        return [p / total for p in positive]
    n = len(regret)
    return [1.0 / n] * n


class CFRSolver:
    def __init__(self, tree, variant="cfr"):
        if variant not in ("cfr", "cfr+"):
            raise ValueError("variant must be 'cfr' or 'cfr+'")
        self.tree = tree
        self.variant = variant
        self.n_infosets = len(tree.infoset_keys)
        self.n_actions = list(tree.infoset_n_actions)
        self.infoset_players = list(tree.infoset_players)
        self.regret = [[0.0] * k for k in self.n_actions]
        self.strategy_sum = [[0.0] * k for k in self.n_actions]
        self.iterations = 0

    # ------------------------------------------------------------------ utils
    def _current_strategies(self):
        return [regret_matching(r) for r in self.regret]

    def average_strategy(self):
        """Strategy obtained from the accumulated strategy sums."""
        out = []
        for I, ss in enumerate(self.strategy_sum):
            total = sum(ss)
            if total > 0.0:
                out.append([x / total for x in ss])
            else:
                k = self.n_actions[I]
                out.append([1.0 / k] * k)
        return out

    # --------------------------------------------------------------- traversal
    def _walk(self, idx, r0, r1, rc, update_player, strat, delta, avg_weight):
        node = self.tree.nodes[idx]
        kind = node.kind
        if kind == 0:  # terminal
            return node.payoff
        if kind == 1:  # chance
            value = 0.0
            for child, prob in zip(node.children, node.probs):
                value += prob * self._walk(
                    child, r0, r1, rc * prob, update_player, strat, delta, avg_weight
                )
            return value

        # decision node
        p = node.player
        I = node.infoset
        s = strat[I]
        n = len(s)

        if update_player == -1 or update_player == p:
            own_reach = r0 if p == 0 else r1
            w = avg_weight * own_reach
            if w != 0.0:
                ss = self.strategy_sum[I]
                for a in range(n):
                    ss[a] += w * s[a]

        children = node.children
        values = [0.0] * n
        if p == 0:
            for a in range(n):
                values[a] = self._walk(
                    children[a], r0 * s[a], r1, rc,
                    update_player, strat, delta, avg_weight,
                )
        else:
            for a in range(n):
                values[a] = self._walk(
                    children[a], r0, r1 * s[a], rc,
                    update_player, strat, delta, avg_weight,
                )

        node_value = 0.0
        for a in range(n):
            node_value += s[a] * values[a]

        if update_player == -1 or update_player == p:
            # counterfactual reach: chance * opponent reach (own reach excluded)
            cf = rc * (r1 if p == 0 else r0)
            if cf != 0.0:
                sign = 1.0 if p == 0 else -1.0
                d = delta[I]
                if sign > 0.0:
                    for a in range(n):
                        d[a] += cf * (values[a] - node_value)
                else:
                    for a in range(n):
                        d[a] -= cf * (values[a] - node_value)

        return node_value

    # ----------------------------------------------------------------- training
    def train(self, iterations, callback=None, callback_every=0):
        """Run `iterations` more iterations.

        `callback(solver, total_iterations)` is called every `callback_every`
        iterations when both are given.
        """
        nodes_root = self.tree.root
        for _ in range(iterations):
            self.iterations += 1
            t = self.iterations

            if self.variant == "cfr":
                strat = self._current_strategies()
                delta = [[0.0] * k for k in self.n_actions]
                self._walk(nodes_root, 1.0, 1.0, 1.0, -1, strat, delta, 1.0)
                for I in range(self.n_infosets):
                    r = self.regret[I]
                    d = delta[I]
                    for a in range(len(r)):
                        r[a] += d[a]
            else:  # cfr+
                for p in (0, 1):
                    strat = self._current_strategies()
                    delta = [[0.0] * k for k in self.n_actions]
                    self._walk(nodes_root, 1.0, 1.0, 1.0, p, strat, delta, float(t))
                    players = self.infoset_players
                    for I in range(self.n_infosets):
                        if players[I] != p:
                            continue
                        r = self.regret[I]
                        d = delta[I]
                        for a in range(len(r)):
                            v = r[a] + d[a]
                            r[a] = v if v > 0.0 else 0.0

            if callback is not None and callback_every and t % callback_every == 0:
                callback(self, t)
