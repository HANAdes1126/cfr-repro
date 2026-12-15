"""Leduc hold'em as used in Zinkevich et al. (2007).

Deck of 6 cards: J, J, Q, Q, K, K (card ids 0..5, rank = id % 3).
Each player antes 1 and receives one private card.  There are two betting
rounds with fixed limit bets: round 1 bet size 2, round 2 bet size 4, at most
two raises (bet + one raise) per round.  After round 1 a single public card is
dealt from the remaining 4 cards.  At showdown a pair with the public card
wins, otherwise the higher private card wins, equal ranks split the pot.

Actions: 'c' = check / call, 'r' = bet / raise, 'f' = fold.
"""

from .game import Game

RANK_NAMES = ("J", "Q", "K")
BET_SIZE = (2, 4)
NUM_CARDS = 6
MAX_RAISES = 2


def card_rank(card):
    return card % 3


def _parse_round(hist):
    """Inspect a (possibly partial) single-round history.

    Returns (raises_so_far, facing_bet, closed, folded).
    """
    raises = 0
    facing = False
    checked_once = False
    for ch in hist:
        if ch == "r":
            raises += 1
            facing = True
            checked_once = False
        elif ch == "c":
            if facing or checked_once:
                return raises, facing, True, False
            checked_once = True
        elif ch == "f":
            return raises, facing, False, True
        else:
            raise ValueError("bad action %r in history %r" % (ch, hist))
    return raises, facing, False, False


def _split_history(hist):
    """Split a full history into (round1_actions, round2_actions)."""
    raises = 0
    facing = False
    checked_once = False
    for i, ch in enumerate(hist):
        if ch == "r":
            raises += 1
            facing = True
            checked_once = False
        elif ch == "c":
            if facing or checked_once:
                return hist[: i + 1], hist[i + 1 :]
            checked_once = True
        elif ch == "f":
            return hist[: i + 1], ""
        else:
            raise ValueError("bad action %r in history %r" % (ch, hist))
    return hist, ""


def _apply_round(hist, bet, spent):
    """Apply one round of betting to `spent` (list of two totals).

    Returns (spent, status) where status is 'open', ('fold', folder) or
    'closed'.
    """
    in_round = [0, 0]
    facing = False
    checked_once = False
    for i, ch in enumerate(hist):
        p = i % 2
        o = 1 - p
        if ch == "r":
            add = in_round[o] + bet - in_round[p]
            in_round[p] += add
            spent[p] += add
            facing = True
            checked_once = False
        elif ch == "c":
            if facing:
                add = in_round[o] - in_round[p]
                in_round[p] += add
                spent[p] += add
                return spent, "closed"
            if checked_once:
                return spent, "closed"
            checked_once = True
        elif ch == "f":
            return spent, ("fold", p)
        else:
            raise ValueError("bad action %r" % ch)
    return spent, "open"


class LeducHoldem(Game):
    name = "leduc"

    def initial_state(self):
        # (private0, private1, public, full_history)
        # private cards are None at the root chance node; public is None until
        # it is dealt.
        return (None, None, None, "")

    def _round_info(self, state):
        c0, c1, pub, hist = state
        if pub is None:
            return hist, 0
        h1, h2 = _split_history(hist)
        return h2, 1

    def is_terminal(self, state):
        c0, c1, pub, hist = state
        if c0 is None:
            return False
        if pub is None:
            _, _, closed, folded = _parse_round(hist)
            return folded
        h1, h2 = _split_history(hist)
        _, _, closed, folded = _parse_round(h2)
        return folded or closed

    def is_chance(self, state):
        c0, c1, pub, hist = state
        if c0 is None:
            return True
        if pub is None:
            _, _, closed, folded = _parse_round(hist)
            return closed and not folded
        return False

    def chance_outcomes(self, state):
        c0, c1, pub, hist = state
        if c0 is None:
            out = []
            for i in range(NUM_CARDS):
                for j in range(NUM_CARDS):
                    if i != j:
                        out.append(((i, j, None, ""), 1.0 / (NUM_CARDS * (NUM_CARDS - 1))))
            return out
        remaining = [k for k in range(NUM_CARDS) if k != c0 and k != c1]
        return [((c0, c1, k, hist), 1.0 / len(remaining)) for k in remaining]

    def current_player(self, state):
        hist, _ = self._round_info(state)
        return len(hist) % 2

    def actions(self, state):
        hist, _ = self._round_info(state)
        raises, facing, closed, folded = _parse_round(hist)
        if closed or folded:
            raise ValueError("no actions at non-decision state %r" % (state,))
        if facing:
            acts = ["f", "c"]
        else:
            acts = ["c"]
        if raises < MAX_RAISES:
            acts.append("r")
        return tuple(acts)

    def next_state(self, state, action):
        c0, c1, pub, hist = state
        return (c0, c1, pub, hist + action)

    def infoset_key(self, state):
        c0, c1, pub, hist = state
        player = self.current_player(state)
        private = c0 if player == 0 else c1
        pub_rank = -1 if pub is None else card_rank(pub)
        # Full history is part of the key because of perfect recall.
        return player, (card_rank(private), pub_rank, hist)

    def payoff(self, state):
        c0, c1, pub, hist = state
        if pub is None:
            h1, h2 = hist, ""
        else:
            h1, h2 = _split_history(hist)

        spent = [1, 1]  # antes
        spent, status = _apply_round(h1, BET_SIZE[0], spent)
        if isinstance(status, tuple):  # fold in round 1
            folder = status[1]
            return float(spent[1]) if folder == 1 else -float(spent[0])

        if pub is None:
            raise ValueError("payoff requested at non-terminal state %r" % (state,))

        spent, status = _apply_round(h2, BET_SIZE[1], spent)
        if isinstance(status, tuple):  # fold in round 2
            folder = status[1]
            return float(spent[1]) if folder == 1 else -float(spent[0])
        if status != "closed":
            raise ValueError("payoff requested at non-terminal state %r" % (state,))

        # Showdown
        r0 = card_rank(c0)
        r1 = card_rank(c1)
        rp = card_rank(pub)
        p0_pair = r0 == rp
        p1_pair = r1 == rp
        if p0_pair and not p1_pair:
            return float(spent[1])
        if p1_pair and not p0_pair:
            return -float(spent[0])
        if r0 > r1:
            return float(spent[1])
        if r1 > r0:
            return -float(spent[0])
        return 0.0
