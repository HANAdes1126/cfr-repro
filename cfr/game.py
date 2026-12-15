"""Generic extensive-form game interface and tree materialisation.

A game only describes rules (states, legal actions, payoffs).  GameTree walks
the whole game once and stores it as an indexed array of nodes so that the CFR
traversal can run over plain integer indices.
"""

TERMINAL = 0
CHANCE = 1
DECISION = 2


class Game:
    """Subclass this to define a two-player zero-sum extensive-form game.

    States are opaque hashable tuples.  Payoffs are utilities for player 0
    (player 1's utility is the negative).
    """

    name = "abstract"

    def initial_state(self):
        raise NotImplementedError

    def is_terminal(self, state):
        raise NotImplementedError

    def is_chance(self, state):
        raise NotImplementedError

    def chance_outcomes(self, state):
        """Return a list of (next_state, probability)."""
        raise NotImplementedError

    def current_player(self, state):
        raise NotImplementedError

    def actions(self, state):
        raise NotImplementedError

    def next_state(self, state, action):
        raise NotImplementedError

    def infoset_key(self, state):
        """Return (player, hashable_key).  Two states in the same information
        set must produce the same key."""
        raise NotImplementedError

    def payoff(self, state):
        """Utility of player 0 at a terminal state."""
        raise NotImplementedError


class Node:
    __slots__ = ("kind", "depth", "player", "infoset", "children", "probs", "payoff")

    def __init__(self, kind, depth, player=-1, infoset=-1, payoff=0.0):
        self.kind = kind
        self.depth = depth
        self.player = player
        self.infoset = infoset
        self.children = ()
        self.probs = ()
        self.payoff = payoff


class GameTree:
    """Materialised game tree.

    Nodes are appended in pre-order, so every parent index is smaller than any
    of its children indices.  Training and best-response code rely on this.
    """

    def __init__(self, game):
        self.game = game
        self.nodes = []
        self.infoset_keys = []
        self.infoset_players = []
        self.infoset_n_actions = []
        self._infoset_id = {}
        self.root = self._build(game.initial_state(), 0)

    def _build(self, state, depth):
        g = self.game

        if g.is_terminal(state):
            idx = len(self.nodes)
            self.nodes.append(Node(TERMINAL, depth, payoff=float(g.payoff(state))))
            return idx

        if g.is_chance(state):
            idx = len(self.nodes)
            node = Node(CHANCE, depth)
            self.nodes.append(node)
            children = []
            probs = []
            for next_state, prob in g.chance_outcomes(state):
                children.append(self._build(next_state, depth + 1))
                probs.append(float(prob))
            node.children = tuple(children)
            node.probs = tuple(probs)
            return idx

        player = g.current_player(state)
        key = g.infoset_key(state)
        acts = tuple(g.actions(state))

        infoset = self._infoset_id.get(key)
        if infoset is None:
            infoset = len(self.infoset_keys)
            self._infoset_id[key] = infoset
            self.infoset_keys.append(key)
            self.infoset_players.append(player)
            self.infoset_n_actions.append(len(acts))
        else:
            if self.infoset_n_actions[infoset] != len(acts):
                raise ValueError("inconsistent number of actions within infoset %r" % (key,))

        idx = len(self.nodes)
        node = Node(DECISION, depth, player=player, infoset=infoset)
        self.nodes.append(node)
        node.children = tuple(
            self._build(g.next_state(state, action), depth + 1) for action in acts
        )
        return idx
