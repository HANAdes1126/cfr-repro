"""Kuhn poker as used in Zinkevich et al. (2007).

Three cards J < Q < K, one card each, one betting round with a single bet
size.  Actions are encoded as 'p' (pass / check / fold) and 'b' (bet / call).

Terminal histories and payoffs for player 0:
    'pp'  -> showdown, +/-1
    'bp'  -> player 1 folds, +1
    'bb'  -> showdown, +/-2
    'pbp' -> player 0 folds, -1
    'pbb' -> showdown, +/-2
"""

from .game import Game

CARD_NAMES = ("J", "Q", "K")
TERMINALS = {"pp", "bp", "bb", "pbp", "pbb"}


class KuhnPoker(Game):
    name = "kuhn"

    def initial_state(self):
        # (card of player 0, card of player 1, action history)
        # (None, None, "") is the chance node that deals the two private cards.
        return (None, None, "")

    def is_terminal(self, state):
        return state[2] in TERMINALS

    def is_chance(self, state):
        return state[0] is None

    def chance_outcomes(self, state):
        out = []
        for c0 in range(3):
            for c1 in range(3):
                if c0 != c1:
                    out.append(((c0, c1, ""), 1.0 / 6.0))
        return out

    def current_player(self, state):
        return len(state[2]) % 2

    def actions(self, state):
        return ("p", "b")

    def next_state(self, state, action):
        c0, c1, hist = state
        return (c0, c1, hist + action)

    def infoset_key(self, state):
        c0, c1, hist = state
        player = len(hist) % 2
        card = c0 if player == 0 else c1
        return player, (card, hist)

    def payoff(self, state):
        c0, c1, hist = state
        win = 1 if c0 > c1 else -1
        if hist == "pp":
            return win
        if hist == "bp":
            return 1
        if hist == "pbp":
            return -1
        if hist in ("bb", "pbb"):
            return 2 * win
        raise ValueError("not a terminal state: %r" % (state,))
